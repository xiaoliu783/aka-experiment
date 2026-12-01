"""EXP-3: why does the AKA winner lose to v1's config at N=4.096e6?

`grad_add__fc2_2560x1600` (N=4,096,000, 10 B/elem of irreducible traffic) is the
one dimension where the AKA winner loses to v1's reconstruction by a margin that
is stable and far outside noise (~+9%).  Both kernels move the same bytes and use
the same 1024-thread CTA, so the difference has to be in the *body*:

  AKA winner : grid-stride `for` loop, 64-bit index and stride, runtime `n`
  v1 "exact" : one-shot flat body, no loop, `if (i < n)` guard

This experiment holds block size, grid size, stride, dtype and launch path fixed
and varies only the body, then reports achieved DRAM bandwidth so the result can
be checked against the device roofline.
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import cpu_time_us, time_span  # noqa: E402
from launch_paths import NvrtcLauncher  # noqa: E402

N = 4096000
B = 1024

BODIES = {
    # exactly what the AKA winner ships (e2e/runtime/replace/kernels/...fc2...)
    "A1_aka_grstride_64bit": br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
    }
}
""",
    # one-shot flat body, 64-bit index, guard -- v1 kgen "exact"
    "A2_oneshot_64bit_guard": br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
""",
    # one-shot flat body, 32-bit index, guard (grid <= 4000 CTAs -> fits)
    "A3_oneshot_32bit_guard": br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (unsigned int)n) out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
}
""",
    # grid-stride with a *trip-count* loop (compiler can hoist the bound)
    "A4_grstride_tripcount": br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long start = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (start >= n) return;
    const long long trips = (n - start + stride - 1) / stride;
    long long i = start;
    for (long long t = 0; t < trips; ++t, i += stride) {
        out[i] = mg[i] + __uint_as_float(((unsigned int)g[i]) << 16);
    }
}
""",
    # one-shot, 4 elements per thread contiguously (float4-style load of fp32)
    "A5_oneshot_vec4": br"""
extern "C" __global__ void k(const float* __restrict__ mg,
                             const unsigned short* __restrict__ g,
                             float* __restrict__ out, long long n) {
    const long long base = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 3 < n) {
        float4 m4 = *reinterpret_cast<const float4*>(mg + base);
        ushort4 g4 = *reinterpret_cast<const ushort4*>(g + base);
        float4 o4;
        o4.x = m4.x + __uint_as_float((unsigned int)g4.x << 16);
        o4.y = m4.y + __uint_as_float((unsigned int)g4.y << 16);
        o4.z = m4.z + __uint_as_float((unsigned int)g4.z << 16);
        o4.w = m4.w + __uint_as_float((unsigned int)g4.w << 16);
        *reinterpret_cast<float4*>(out + base) = o4;
    }
}
""",
}


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)

    mg = torch.randn(N, device="cuda", dtype=torch.float32)
    g = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)
    truth = mg + g
    ptrs = lambda: (mg.data_ptr(), g.data_ptr(), out.data_ptr())

    grid = (N + B - 1) // B
    arms = {}
    for name, src in BODIES.items():
        kname = "k"
        launcher = NvrtcLauncher(src, kname)
        if name == "A5_oneshot_vec4":
            vgrid = (N // 4 + B - 1) // B
            call = launcher.launcher(B, vgrid, 3, with_param_n=True)
        else:
            call = launcher.launcher(B, grid, 3, with_param_n=True)
        arms[name] = (lambda call=call: call(*ptrs(), N))
        out.zero_()
        arms[name]()
        torch.cuda.synchronize()
        ok = bool(torch.equal(out, truth))
        print(f"  {name:26s} bit-exact={ok}", flush=True)
        assert ok, name

    host = {k: cpu_time_us(f, [], []) for k, f in arms.items()}
    samples = {k: [] for k in arms}
    for _ in range(3):
        for k, f in arms.items():
            _m, s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            samples[k] += s

    bytes_moved = N * 10  # 4 B fp32 read + 2 B bf16 read + 4 B fp32 write
    ref = statistics.median(samples["A1_aka_grstride_64bit"])
    print(f"\n{'body':26s} {'span us':>9s} {'vs AKA':>8s} {'p10':>8s} "
          f"{'GB/s':>8s} {'host us':>8s}")
    rows = {}
    for k in arms:
        med = statistics.median(samples[k])
        p10 = statistics.quantiles(samples[k], n=10)[0]
        gbs = bytes_moved / (med * 1e-6) / 1e9
        rows[k] = {"median_us": med, "p10_us": p10, "GB_per_s": gbs,
                   "host_us": host[k], "samples": samples[k]}
        print(f"{k:26s} {med:9.3f} {med/ref:8.3f} {p10:8.3f} {gbs:8.1f} {host[k]:8.2f}",
              flush=True)

    # a pure fp32 copy gives the device's streaming ceiling on this host
    src = mg.clone()
    dst = torch.empty_like(src)
    copy_med, _ = time_span(lambda: dst.copy_(src), [], [], warmup=10, rep=50, seed=200)
    copy_gbs = (N * 8) / (copy_med * 1e-6) / 1e9
    print(f"\nreference: torch fp32 copy_ {copy_med:.3f} us -> {copy_gbs:.1f} GB/s "
          f"(8 B/elem)")

    with open(os.path.join(HERE, "exp3_body_4m.json"), "w") as fh:
        json.dump({"n": N, "block": B, "grid": grid, "rows": rows,
                   "copy_us": copy_med, "copy_GB_per_s": copy_gbs}, fh, indent=1)
    print("wrote exp3_body_4m.json")


if __name__ == "__main__":
    main()
