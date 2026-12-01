"""EXP-8: cross-process reproducibility of the 4 M-element measurement.

EXP-3 and EXP-6 measured the *same* kernel body at 4.096e6 elements in two
different processes and got 92.7 us and 86.5-88.2 us respectively -- a 7% swing
with no code difference.  This script runs ONE arm per process (the geometry is
fixed by argv), repeatedly, so the between-process variance can be separated
from the within-process variance that all the earlier numbers were quoted with.

usage: python3 exp8_processes.py <arm> [reps]
  arm: aka_grstride | oneshot_guard | inline_guard
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import time_span  # noqa: E402
from launch_paths import NvrtcLauncher  # noqa: E402

N = 4096000
B = 1024
GRID = (N + B - 1) // B

AKA = br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
    }
}
"""
ONESHOT = br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
"""
INLINE = r"""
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


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "aka_grstride"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    torch.cuda.init()

    mg = torch.randn(N, device="cuda", dtype=torch.float32)
    g = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)
    truth = mg + g
    ptrs = lambda: (mg.data_ptr(), g.data_ptr(), out.data_ptr())

    if arm.startswith("inline"):
        from torch.utils import cpp_extension as _ce
        _ce.COREX_HOME = "/usr/local/corex"; _ce.CUDA_HOME = "/usr/local/corex"
        fn = _ce.load_inline(name="exp8_inline", cpp_sources=INLINE_CPP,
                             cuda_sources=INLINE, functions=["call"],
                             extra_cuda_cflags=["-x", "ivcore", "-O3"],
                             verbose=False).call
        call = lambda: fn(mg, g, out)
    else:
        src = AKA if arm == "aka_grstride" else ONESHOT
        lu = NvrtcLauncher(src, "k")
        l = lu.launcher(B, GRID, 3, with_param_n=True)
        call = lambda: l(*ptrs(), N)

    call(); torch.cuda.synchronize()
    assert bool(torch.equal(out, truth)), "not bit-exact"

    meds = []
    for _ in range(reps):
        med, _s = time_span(call, [], [], warmup=10, rep=50, seed=200)
        meds.append(med)
    print(json.dumps({
        "arm": arm, "pid": os.getpid(),
        "mg_ptr": mg.data_ptr(), "g_ptr": g.data_ptr(), "out_ptr": out.data_ptr(),
        "medians_us": meds, "median_of_medians": statistics.median(meds),
        "min": min(meds), "max": max(meds),
    }))


if __name__ == "__main__":
    main()
