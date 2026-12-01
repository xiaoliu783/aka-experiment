"""EXP-5: settle the N=2560 question with paired statistics.

Four arms, same process, interleaved, 5 rounds x 50 reps each (250 paired
samples per arm):

  aka_winner : the vendored AKA module shipped by the campaign (guard-free,
               one 2560-thread CTA, NVRTC/ctypes launch)
  v1_recon   : v1's winner config for this dimension ({"vec":1,"block":1024,
               "variant":"exact"}) through v1's launch path (load_inline)
  best_form  : guard-free, one 2560-thread CTA, but *no* per-call ctx work
  torch      : aten reference

Also reports, per arm, the fraction of samples below v1's recorded floor
(3.8115 us for grad_add, 3.7173 us for grad_scale) so it is visible whether that
floor is reachable at all on this host.
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import cpu_time_us, time_span  # noqa: E402
from exp2_winners import build_v1, load_aka  # noqa: E402
from launch_paths import NvrtcLauncher, inline_launcher  # noqa: E402

BEST_ADD = br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
"""
BEST_SCALE = br"""
extern "C" __global__ void k(const float* __restrict__ g,
                             float* __restrict__ out, float s) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = g[i] * s;
}
"""

INLINE_BEST = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void k_add(const float* __restrict__ mg,
                      const unsigned short* __restrict__ g,
                      float* __restrict__ out) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
__global__ void k_scale(const float* __restrict__ g, float* __restrict__ out, float s) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = g[i] * s;
}
void call(torch::Tensor a, torch::Tensor b, torch::Tensor o, double s, int64_t variant) {
    cudaStream_t st = c10::cuda::getCurrentCUDAStream();
    const float* mg = static_cast<const float*>(a.data_ptr());
    const unsigned short* g = static_cast<const unsigned short*>(b.data_ptr());
    float* out = static_cast<float*>(o.data_ptr());
    if (variant == 0) k_add<<<1, 2560, 0, st>>>(mg, g, out);
    else              k_scale<<<1, 2560, 0, st>>>(mg, out, (float)s);
}
"""
INLINE_BEST_CPP = r"""
#include <torch/extension.h>
void call(torch::Tensor a, torch::Tensor b, torch::Tensor o, double s, int64_t variant);
"""

N = 2560


def run(kind):
    mg = torch.randn(N, device="cuda", dtype=torch.float32)
    g = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)
    truth = (mg + g) if kind == "add" else (mg * 0.5)
    ptrs = lambda: (mg.data_ptr(), g.data_ptr(), out.data_ptr())

    v1 = build_v1()
    from torch.utils import cpp_extension as _ce
    _ce.COREX_HOME = "/usr/local/corex"; _ce.CUDA_HOME = "/usr/local/corex"
    inl_best = _ce.load_inline(name="exp5_best3", cpp_sources=INLINE_BEST_CPP,
                               cuda_sources=INLINE_BEST, functions=["call"],
                               extra_cuda_cflags=["-x", "ivcore", "-O3"], verbose=False).call

    if kind == "add":
        lx = NvrtcLauncher(BEST_ADD, "k")
        best = lx.launcher(2560, 1, 3)
        aka = load_aka("grad_add__norm_2560")
        arms = {
            "aka_winner": lambda: aka.run(mg, g, out),
            "v1_recon": lambda: v1.add_ip_v1(mg, g, out),
            "best_form_nvrtc": lambda: best(*ptrs()),
            "best_form_inline": lambda: inl_best(mg, g, out, 0.0, 0),
            "torch_add_out": lambda: torch.add(mg, g, out=out),
        }
        floor = 3.811538452282548
    else:
        lx = NvrtcLauncher(BEST_SCALE, "k")
        best = lx.launcher(2560, 1, 2)  # g, out, then scalar s packed separately
        # scale body takes a float param; use the inline arm for the scalar case
        aka = load_aka("grad_scale__norm_2560")
        arms = {
            "aka_winner": lambda: aka.run(mg, 0.5, out),
            "v1_recon": lambda: v1.scale_ip_v1(mg, 0.5, out),
            "best_form_inline": lambda: inl_best(mg, g, out, 0.5, 1),
            "torch_mul_out": lambda: torch.mul(mg, 0.5, out=out),
        }
        floor = 3.7173076998442416

    for name, f in arms.items():
        out.zero_(); f(); torch.cuda.synchronize()
        ok = bool(torch.equal(out, truth))
        print(f"  {name:18s} bit-exact={ok}", flush=True)
        assert ok, name

    samples = {k: [] for k in arms}
    for _ in range(5):
        for name, f in arms.items():
            _m, s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            samples[name] += s

    host = {k: cpu_time_us(f, [], []) for k, f in arms.items()}
    rows = {}
    print(f"\n  {'arm':18s} {'median':>8s} {'mean':>8s} {'p10':>8s} {'min':>8s} "
          f"{'<floor':>7s} {'host':>7s}")
    for name in arms:
        v = samples[name]
        med = statistics.median(v)
        below = sum(1 for x in v if x < floor) / len(v)
        rows[name] = {"median_us": med, "mean_us": statistics.fmean(v),
                      "p10_us": statistics.quantiles(v, n=10)[0], "min_us": min(v),
                      "frac_below_floor": below, "host_us": host[name],
                      "n": len(v), "samples": v}
        print(f"  {name:18s} {med:8.3f} {statistics.fmean(v):8.3f} "
              f"{statistics.quantiles(v, n=10)[0]:8.3f} {min(v):8.3f} "
              f"{below:7.0%} {host[name]:7.2f}", flush=True)
    print(f"  recorded v1 floor = {floor:.3f} us", flush=True)
    return rows, floor


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    out = {}
    for kind in ("add", "scale"):
        print(f"\n=== grad_{kind}__norm_2560 ===", flush=True)
        rows, floor = run(kind)
        out[kind] = {"rows": rows, "v1_recorded_floor_us": floor, "n_elements": N}
    with open(os.path.join(HERE, "exp5_n2560.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote exp5_n2560.json")


if __name__ == "__main__":
    main()
