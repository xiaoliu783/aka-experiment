"""EXP-1: how much of the AKA-vs-v1 gap is the launch path, and how much the body?

Same three device bodies, two launch paths:

  bodies
    guard   : flat one-shot, 32-bit index, `if (i < n)`  -- v1 kgen "exact"
    stride  : grid-stride loop, 64-bit index           -- v1 kgen "stride"
    noguard : flat one-shot, no `i < n`, one 2560 CTA  -- AKA v4 winner hot path

  paths
    inline  : load_inline -> pybind11 -> <<<>>>         (v1 kgen.py)
    nvrtc   : NVRTC -> cuLaunchKernel via ctypes       (every AKA v2 candidate)

So:
    A_* = v1's real configuration (load_inline + guard/stride)
    B_* = the same bodies through AKA's launch path
    C_* = AKA's winner body through AKA's launch path (what the campaign measured)
    D_* = AKA's winner body through v1's launch path (path-only swap)

All spans use ix_bench's CUDA-event loop (seed 200 / warmup 10 / rep 50 /
2x L2 flush / median), interleaved.  A host busy-wait is then injected inside
the span to test whether host submission time is inside the measurement.
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import cpu_time_us, time_span  # noqa: E402
from launch_paths import NvrtcLauncher, inline_launcher  # noqa: E402

N = 2560

BODY_GUARD = br"""
extern "C" __global__ void k_guard(const float* __restrict__ mg,
                                   const unsigned short* __restrict__ g,
                                   float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
"""

BODY_STRIDE = br"""
extern "C" __global__ void k_stride(const float* __restrict__ mg,
                                    const unsigned short* __restrict__ g,
                                    float* __restrict__ out, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
    }
}
"""

BODY_NOGUARD = br"""
extern "C" __global__ void k_noguard(const float* __restrict__ mg,
                                     const unsigned short* __restrict__ g,
                                     float* __restrict__ out) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
"""

INLINE_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void k_guard_inl(const float* __restrict__ mg,
                            const unsigned short* __restrict__ g,
                            float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}

__global__ void k_stride_inl(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
    }
}

__global__ void k_noguard_inl(const float* __restrict__ mg,
                              const unsigned short* __restrict__ g,
                              float* __restrict__ out) {
    const unsigned int i = blockIdx.x * 2560u + threadIdx.x;
    out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}

void call(torch::Tensor a, torch::Tensor b, torch::Tensor o, int64_t variant) {
    const float* mg = static_cast<const float*>(a.data_ptr());
    const unsigned short* g = static_cast<const unsigned short*>(b.data_ptr());
    float* out = static_cast<float*>(o.data_ptr());
    const long long n = a.numel();
    cudaStream_t s = c10::cuda::getCurrentCUDAStream();
    if (variant == 0)      k_guard_inl<<<(n + 1023) / 1024, 1024, 0, s>>>(mg, g, out, n);
    else if (variant == 1) k_stride_inl<<<(n + 1023) / 1024, 1024, 0, s>>>(mg, g, out, n);
    else                   k_noguard_inl<<<1, 2560, 0, s>>>(mg, g, out);
}
"""


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)

    mg = torch.randn(N, device="cuda", dtype=torch.float32)
    g = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)
    ptrs = lambda: (mg.data_ptr(), g.data_ptr(), out.data_ptr())

    inl = inline_launcher(INLINE_SRC, "exp1_inline")
    lg = NvrtcLauncher(BODY_GUARD, "k_guard")
    ls = NvrtcLauncher(BODY_STRIDE, "k_stride")
    ln = NvrtcLauncher(BODY_NOGUARD, "k_noguard")
    call_g = lg.launcher(1024, 3, 3, with_param_n=True)
    call_s = ls.launcher(1024, 3, 3, with_param_n=True)
    call_n = ln.launcher(2560, 1, 3)

    arms = {
        "A1_inline_guard_3x1024":  lambda: inl(mg, g, out, 0),
        "A2_inline_stride_3x1024": lambda: inl(mg, g, out, 1),
        "A3_inline_noguard_1x2560": lambda: inl(mg, g, out, 2),
        "B1_nvrtc_guard_3x1024":   lambda: call_g(*ptrs(), N),
        "B2_nvrtc_stride_3x1024":  lambda: call_s(*ptrs(), N),
        "C_nvrtc_noguard_1x2560":  lambda: call_n(*ptrs()),
        "D_torch_add_out":         lambda: torch.add(mg, g, out=out),
    }

    ref = mg + g
    for name, f in arms.items():
        out.zero_()
        f()
        torch.cuda.synchronize()
        ok = bool(torch.equal(out, ref))
        print(f"  {name:26s} bit-exact={ok}", flush=True)
        assert ok, name

    samples = {k: [] for k in arms}
    host = {}
    for name, f in arms.items():
        host[name] = cpu_time_us(f, [], [])
    for _ in range(3):
        for name, f in arms.items():
            _m, s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            samples[name] += s

    print(f"\n{'arm':28s} {'span us':>9s} {'ratio/A1':>9s} {'host us':>9s}")
    rows = {}
    base = statistics.median(samples["A1_inline_guard_3x1024"])
    for name in arms:
        med = statistics.median(samples[name])
        rows[name] = {"median_us": med, "host_us": host[name], "samples": samples[name]}
        print(f"{name:28s} {med:9.3f} {med/base:9.3f} {host[name]:9.2f}", flush=True)

    print("\nhost-delay injection (busy-wait between start.record and the call):")
    inj = {}
    for delay in (0.0, 20.0, 100.0):
        for tag, f in (("inline_guard", arms["A1_inline_guard_3x1024"]),
                       ("nvrtc_guard", arms["B1_nvrtc_guard_3x1024"])):
            med, _ = time_span(f, [], [], warmup=10, rep=50, seed=200,
                               host_delay_us=delay)
            inj[f"{tag}@{delay:.0f}us"] = med
            print(f"  {tag:14s} +{delay:5.0f} us host -> span {med:8.3f} us", flush=True)

    with open(os.path.join(HERE, "exp1_launch_path.json"), "w") as fh:
        json.dump({"rows": rows, "host_delay_injection": inj, "N": N}, fh, indent=1)
    print("\nwrote exp1_launch_path.json")


if __name__ == "__main__":
    main()
