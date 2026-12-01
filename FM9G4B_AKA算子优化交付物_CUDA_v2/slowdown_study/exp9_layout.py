"""EXP-9: is the 4 M-element spread an L2-aliasing artefact of the buffer layout?

Facts to explain:
  * exp3/exp8 (one NVRTC arm, buffers allocated back-to-back by the caching
    allocator): 92.4-93.1 us, stable across processes.
  * exp6 (same body, several modules built first): 86.4-88.2 us.
  * exp2 (v1 load_inline arm + AKA arm, same process): 85.0 vs 92.7 us.

32 MiB of fp32 data (4.096e6 x 4 B) against a 16 MiB L2 says the layout may
matter: the caching allocator hands out 16 MiB-aligned blocks, so `mg` and `g`
can sit exactly 16 MiB apart -- identical L2 set index for every pair of
elements, which streams three arrays through the same sets.

This experiment varies ONLY the relative base offset of the three buffers
(0 .. 16 MiB) with the kernel, geometry, launch path and element count fixed.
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

BODY = br"""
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

MB = 1024 * 1024


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    lu = NvrtcLauncher(BODY, "k")
    call = lu.launcher(B, GRID, 3, with_param_n=True)

    # One arena per dtype, sized so any relative skew up to 16 MiB fits.
    slack = 16 * MB
    a_mg = torch.randn(N + slack // 4, device="cuda", dtype=torch.float32)
    a_g = torch.randn(N + slack // 2, device="cuda", dtype=torch.bfloat16)
    a_o = torch.zeros(N + slack // 4, device="cuda", dtype=torch.float32)
    print(f"arena: mg={a_mg.data_ptr():#x} g={a_g.data_ptr():#x} "
          f"out={a_o.data_ptr():#x}", flush=True)
    print(f"arenas are {abs(a_g.data_ptr()-a_mg.data_ptr())/MB:.1f} MiB apart "
          f"(mg<->g), {abs(a_o.data_ptr()-a_g.data_ptr())/MB:.1f} MiB (g<->out)",
          flush=True)

    results = {}
    for skew_mb in (0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 16):
        off_f = skew_mb * MB // 4
        off_h = skew_mb * MB // 2
        g_view = a_g[off_h:off_h + N]
        mg_view = a_mg[:N]
        out_view = a_o[:N]
        rel = abs(g_view.data_ptr() - mg_view.data_ptr()) / MB
        f = lambda: call(mg_view.data_ptr(), g_view.data_ptr(),
                         out_view.data_ptr(), N)
        f(); torch.cuda.synchronize()
        ref = mg_view + g_view
        ok = bool(torch.equal(out_view, ref))
        meds = []
        for _ in range(2):
            med, _s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            meds.append(med)
        med = statistics.median(meds)
        results[skew_mb] = {"rel_gap_MiB": rel, "median_us": med, "runs": meds,
                            "ok": ok}
        print(f"  skew {skew_mb:2d} MiB (mg<->g gap {rel:5.1f} MiB): "
              f"{med:8.3f} us  ({N*10/(med*1e-6)/1e9:6.1f} GB/s)  ok={ok}",
              flush=True)

    meds = [v["median_us"] for v in results.values()]
    print(f"\n  spread {min(meds):.2f} .. {max(meds):.2f} us "
          f"({(max(meds)/min(meds)-1)*100:.1f}%)", flush=True)

    with open(os.path.join(HERE, "exp9_layout.json"), "w") as fh:
        json.dump({"n": N, "block": B, "by_skew_MiB": results,
                   "min_us": min(meds), "max_us": max(meds)}, fh, indent=1)
    print("wrote exp9_layout.json")


if __name__ == "__main__":
    main()
