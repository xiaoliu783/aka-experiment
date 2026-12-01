"""EXP-10: the remaining two "AKA slower" dimensions, same-host head-to-head.

  grad_add__o_2560x1280   N=3,276,800   recorded v1 floor 78.00 us / AKA 78.74
  grad_scale__fc1_3200x2560 N=8,192,000 recorded v1 floor 126.14 us / AKA 126.74

The AKA side is the vendored winner module (verbatim).  The v1 side is v1's
recorded winner config for that dimension, reconstructed through v1's template
family and launch path:

  o_2560x1280     : {"vec":1,"block":1024,"variant":"exact"}   -> flat one-shot
  fc1_3200x2560   : v5 = {"src":"v0"} = {"vec":1,"block":256,
                                        "variant":"stride"}   -> grid-stride
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import cpu_time_us, time_span  # noqa: E402
def load_aka(name):
    """Prefer the vendored e2e copy; fall back to the campaign workspace."""
    import importlib.util
    cands = [
        os.path.join(os.path.dirname(HERE), "e2e", "runtime", "replace",
                     "kernels", name + ".py"),
        os.path.join(os.path.dirname(HERE), "aka_runs_tp4pp2",
                     "kernel_opt_%s_cuda_bi_v150_production" % name, "kernel.py"),
    ]
    for path in cands:
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("aka_" + name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(name + ": " + ", ".join(cands))

V1_CPP = r"""
#include <torch/extension.h>
void add_v1(torch::Tensor mg, torch::Tensor g, torch::Tensor out);
void scale_v1(torch::Tensor g, double s, torch::Tensor out);
"""

V1_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
#define STREAM c10::cuda::getCurrentCUDAStream()
#define GRID_FOR(n, V, B) ({ \
    const long chunk_ = (long)(B) * (V); \
    long g_ = ((n) + chunk_ - 1) / chunk_; \
    const long mg_ = 65535L * 16; \
    if (g_ > mg_) g_ = mg_; \
    g_; })

template <int VEC, int BLOCK>
__global__ void add_exact_t(const float* __restrict__ m,
                            const c10::BFloat16* __restrict__ g,
                            float* __restrict__ o, long n) {
    const long i = (long)blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) o[i] = m[i] + float(g[i]);
}

// out-of-place twin of v1's scale_t (vec=1, block=256, "stride" variant --
// v1's v5 winner for this dimension is {"src":"v0"} = (1,256,stride)).
template <int VEC, int BLOCK>
__global__ void scale_t(const float* __restrict__ g, float* __restrict__ o,
                        float s, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) o[i] = g[i] * s;
        }
    }
}

void add_v1(torch::Tensor mg_, torch::Tensor g_, torch::Tensor out) {
    const long n = mg_.numel();
    const float* m = static_cast<const float*>(mg_.data_ptr());
    const c10::BFloat16* g = static_cast<const c10::BFloat16*>(g_.data_ptr());
    float* o = static_cast<float*>(out.data_ptr());
    const long grid = GRID_FOR(n, 1, 1024);
    add_exact_t<1, 1024><<<grid, 1024, 0, STREAM>>>(m, g, o, n);
}

void scale_v1(torch::Tensor g_, double s, torch::Tensor out) {
    const long n = g_.numel();
    const float* g = static_cast<const float*>(g_.data_ptr());
    float* o = static_cast<float*>(out.data_ptr());
    const long grid = GRID_FOR(n, 1, 256);
    scale_t<1, 256><<<grid, 256, 0, STREAM>>>(g, o, (float)s, n);
}
"""


def build():
    from torch.utils import cpp_extension as _ce
    _ce.COREX_HOME = "/usr/local/corex"; _ce.CUDA_HOME = "/usr/local/corex"
    return _ce.load_inline(name="exp10_v1b", cpp_sources=V1_CPP, cuda_sources=V1_CU,
                           functions=["add_v1", "scale_v1"],
                           extra_cuda_cflags=["-x", "ivcore", "-O3"], verbose=False)


def measure(arms, rounds=3):
    s = {k: [] for k in arms}
    for _ in range(rounds):
        for k, f in arms.items():
            _m, v = time_span(f, [], [], warmup=10, rep=50, seed=200)
            s[k] += v
    return s


def case(name, n, kind, floor, v1ext):
    mod = load_aka(name)
    print(f"\n=== {name} (N={n}, recorded v1 floor {floor} us) ===", flush=True)
    if kind == "add":
        mg = torch.randn(n, device="cuda", dtype=torch.float32)
        g = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        out = torch.zeros(n, device="cuda", dtype=torch.float32)
        truth = mg + g
        arms = {
            "v1_recon": lambda: v1ext.add_v1(mg, g, out),
            "aka": lambda: mod.run(mg, g, out),
            "torch_add_out": lambda: torch.add(mg, g, out=out),
        }
    else:
        src = torch.randn(n, device="cuda", dtype=torch.float32)
        out = torch.zeros(n, device="cuda", dtype=torch.float32)
        truth = src * 0.5
        arms = {
            "v1_recon": lambda: v1ext.scale_v1(src, 0.5, out),
            "aka": lambda: mod.run(src, 0.5, out),
            "torch_mul_out": lambda: torch.mul(src, 0.5, out=out),
        }

    for nm, f in arms.items():
        out.zero_(); f(); torch.cuda.synchronize()
        ok = bool(torch.equal(out, truth))
        print(f"  {nm:16s} bit-exact={ok}", flush=True)
        assert ok, nm

    host = {k: cpu_time_us(f, [], []) for k, f in arms.items()}
    s = measure(arms)
    rows = {}
    for k in arms:
        v = s[k]
        med = statistics.median(v)
        rows[k] = {"median_us": med, "p10_us": statistics.quantiles(v, n=10)[0],
                   "min_us": min(v), "host_us": host[k]}
        print(f"  {k:16s} median {med:9.3f}  p10 {rows[k]['p10_us']:9.3f} "
              f"min {rows[k]['min_us']:9.3f}  host {host[k]:7.2f}", flush=True)
    key = "v1_recon"
    print(f"  -> aka/v1_recon = {rows['aka']['median_us']/rows[key]['median_us']:.3f} "
          f"| aka/recorded_floor = {rows['aka']['median_us']/floor:.3f}", flush=True)
    rows["_floor_recorded_us"] = floor
    return n, rows


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    v1ext = build()
    out = {}
    for name, n, kind, floor in (
        ("grad_add__o_2560x1280", 3276800, "add", 78.0000016093254),
        ("grad_scale__fc1_3200x2560", 8192000, "scale", 126.1384636163711),
    ):
        n_, rows = case(name, n, kind, floor, v1ext)
        out[name] = {"n": n_, "rows": rows}
    with open(os.path.join(HERE, "exp10_rest.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote exp10_rest.json")


if __name__ == "__main__":
    main()
