"""EXP-6: is the 4 M-element gap a *codegen* difference rather than a body?

EXP-3 held the body and the launch path fixed and found no difference between
AKA's grid-stride body and v1's one-shot body (92.7 us both).  EXP-2 found v1's
reconstruction at 85.0 us for the same body -- i.e. the gap opened when the
*same source* went through load_inline (nvcc, -O3) instead of NVRTC (whatever
options the AKA module passes).

This experiment isolates the compiler:
  * NVRTC with the option ladder AKA actually uses (no -O flag)
  * NVRTC with -O3 explicitly
  * NVRTC cubin vs ptx (load path)
  * load_inline (nvcc -O3) with the identical body
and reports the span plus achieved bandwidth for each.
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import time_span  # noqa: E402
import launch_paths  # noqa: E402
from launch_paths import NvrtcLauncher  # noqa: E402

N = 4096000
B = 1024
GRID = (N + B - 1) // B

BODY = br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
"""

INLINE_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void k_inl(const float* __restrict__ mg,
                      const unsigned short* __restrict__ g,
                      float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
void call(torch::Tensor a, torch::Tensor b, torch::Tensor o) {
    const float* mg = static_cast<const float*>(a.data_ptr());
    const unsigned short* g = static_cast<const unsigned short*>(b.data_ptr());
    float* out = static_cast<float*>(o.data_ptr());
    const long long n = a.numel();
    k_inl<<<(n + 1023) / 1024, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(mg, g, out, n);
}
"""
INLINE_CPP = r"""
#include <torch/extension.h>
void call(torch::Tensor a, torch::Tensor b, torch::Tensor o);
"""


def make(attempts, tag):
    """Build an NvrtcLauncher with a specific option ladder."""
    old = launch_paths.NVCC_ATTEMPTS
    launch_paths.NVCC_ATTEMPTS = attempts
    try:
        return NvrtcLauncher(BODY, "k")
    finally:
        launch_paths.NVCC_ATTEMPTS = old


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)

    mg = torch.randn(N, device="cuda", dtype=torch.float32)
    g = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)
    truth = mg + g
    ptrs = lambda: (mg.data_ptr(), g.data_ptr(), out.data_ptr())

    from torch.utils import cpp_extension as _ce
    _ce.COREX_HOME = "/usr/local/corex"; _ce.CUDA_HOME = "/usr/local/corex"

    arms = {}

    def add_nvrtc(tag, attempts):
        try:
            lu = make(attempts, tag)
            call = lu.launcher(B, GRID, 3, with_param_n=True)
            arms[tag] = lambda call=call: call(*ptrs(), N)
        except Exception as e:
            print(f"  {tag:34s} BUILD FAILED: {str(e)[:120]}", flush=True)

    add_nvrtc("nvrtc_default(no -O)", (([b"--std=c++14", b"-x", b"ivcore"], "cubin"),))
    add_nvrtc("nvrtc_O3", (([b"--std=c++14", b"-x", b"ivcore", b"-O3"], "cubin"),))
    add_nvrtc("nvrtc_O2", (([b"--std=c++14", b"-x", b"ivcore", b"-O2"], "cubin"),))
    add_nvrtc("nvrtc_O3_ptx", (([b"--std=c++14", b"-x", b"ivcore", b"-O3"], "ptx"),))

    for tag, flags in (("inline_O3", ["-x", "ivcore", "-O3"]),
                       ("inline_O0", ["-x", "ivcore", "-O0"]),
                       ("inline_default", ["-x", "ivcore"])):
        try:
            fn = _ce.load_inline(name="exp6_" + tag, cpp_sources=INLINE_CPP,
                                 cuda_sources=INLINE_SRC, functions=["call"],
                                 extra_cuda_cflags=flags, verbose=False).call
            arms[tag] = lambda fn=fn: fn(mg, g, out)
        except Exception as e:
            print(f"  {tag:34s} BUILD FAILED: {str(e)[:120]}", flush=True)

    good = {}
    for tag, f in arms.items():
        out.zero_(); f(); torch.cuda.synchronize()
        ok = bool(torch.equal(out, truth))
        print(f"  {tag:34s} bit-exact={ok}", flush=True)
        if ok:
            good[tag] = f

    samples = {k: [] for k in good}
    for _ in range(3):
        for tag, f in good.items():
            _m, s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            samples[tag] += s

    print(f"\n{'build':34s} {'span us':>9s} {'p10':>8s} {'GB/s@10B':>9s}")
    rows = {}
    for tag in good:
        v = samples[tag]
        med = statistics.median(v)
        p10 = statistics.quantiles(v, n=10)[0]
        rows[tag] = {"median_us": med, "p10_us": p10,
                     "GB_per_s": N * 10 / (med * 1e-6) / 1e9, "samples": v}
        print(f"{tag:34s} {med:9.3f} {p10:8.3f} {N*10/(med*1e-6)/1e9:9.1f}", flush=True)

    with open(os.path.join(HERE, "exp6_codegen.json"), "w") as fh:
        json.dump({"n": N, "block": B, "grid": GRID, "rows": rows}, fh, indent=1)
    print("wrote exp6_codegen.json")


if __name__ == "__main__":
    main()
