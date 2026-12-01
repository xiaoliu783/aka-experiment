"""EXP-7: how much of the 4 M-element latency is decided by the *address*?

EXP-3 (one fixed address per arm) put AKA's body and v1's body at the same
92.7 us; EXP-6 (same source, different compilers, different process) put the
same body at 86.4-88.2 us.  Neither the body nor the compiler should matter for
a streaming kernel, so the remaining variable is where the buffers land.

This walks the base address in the same 256 B / up-to-2048 B steps the ix_bench
ShiftingPool uses, and reports the spread.  If the spread is bigger than the
recorded AKA-vs-v1 gap for this dimension (91.69 vs 92.75 us, i.e. 1.1%), then
that gap cannot be attributed to kernel quality.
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

AKA_BODY = br"""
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


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    lu = NvrtcLauncher(AKA_BODY, "k")
    call = lu.launcher(B, GRID, 3, with_param_n=True)

    # one big arena per dtype, padded in BYTES so every shift below fits
    max_shift_b = 32768
    pad_f = max_shift_b // 4 + 64          # fp32 elements of slack
    pad_h = max_shift_b // 2 + 64          # bf16 elements of slack
    arena_mg = torch.randn(N + pad_f, device="cuda", dtype=torch.float32)
    arena_g = torch.randn(N + pad_h, device="cuda", dtype=torch.bfloat16)
    arena_o = torch.zeros(N + pad_f, device="cuda", dtype=torch.float32)
    print(f"  arena ptrs: mg={arena_mg.data_ptr():#x} g={arena_g.data_ptr():#x} "
          f"out={arena_o.data_ptr():#x}", flush=True)

    shifts = [0, 512, 1024, 1536, 2048, 4096, 8192, 16384, 32768]
    results = {}
    for shift_b in shifts:
        # shift in BYTES, converted per dtype
        off_mg = shift_b // 4
        off_g = shift_b // 2
        mg = arena_mg[off_mg:off_mg + N]
        g = arena_g[off_g:off_g + N]
        out = arena_o[off_mg:off_mg + N]
        f = lambda: call(mg.data_ptr(), g.data_ptr(), out.data_ptr(), N)
        f()
        torch.cuda.synchronize()
        ok = bool(torch.allclose(out.float(), (mg + g).float()))
        med, samples = time_span(f, [], [], warmup=10, rep=50, seed=200)
        results[shift_b] = {"median_us": med,
                            "p10_us": statistics.quantiles(samples, n=10)[0],
                            "min_us": min(samples), "addr_mod_4096": mg.data_ptr() % 4096,
                            "ok": ok}
        print(f"  shift {shift_b:6d} B  ptr%4096={mg.data_ptr()%4096:4d}  "
              f"median {med:8.3f} us  p10 {results[shift_b]['p10_us']:8.3f}  "
              f"min {min(samples):8.3f}  ok={ok}", flush=True)

    meds = [v["median_us"] for v in results.values()]
    print(f"\n  spread: min {min(meds):.3f} / max {max(meds):.3f} / "
          f"range {max(meds)-min(meds):.3f} us ({(max(meds)/min(meds)-1)*100:.1f}%)",
          flush=True)

    with open(os.path.join(HERE, "exp7_address.json"), "w") as fh:
        json.dump({"n": N, "block": B, "by_shift": results,
                   "spread_us": max(meds) - min(meds),
                   "spread_pct": (max(meds) / min(meds) - 1) * 100}, fh, indent=1)
    print("wrote exp7_address.json")


if __name__ == "__main__":
    main()
