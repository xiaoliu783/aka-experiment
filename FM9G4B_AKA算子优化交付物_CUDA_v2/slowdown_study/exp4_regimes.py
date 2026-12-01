"""EXP-4: the aliasing regime (out-of-place vs in-place) and why it matters for 4 M.

The ix_bench harness always allocates a SEPARATE output tensor, so every campaign
number -- v1's and v2's alike -- is out-of-place.  Production (and the e2e
runtime) calls `main_grad.add_(grad)`, i.e. the store lands in the line the load
just fetched.  At 4.096e6 elements that is the difference between paying and not
paying a write-allocate read of a 16 MB output.

Kernel, geometry, launch path and element count are held fixed; only the output
pointer varies.  Repeated 3x to show the effect is stable.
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
B = 1024


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    lu = NvrtcLauncher(BODY, "k")
    all_rows = {}

    for n in (2560, 4096000):
        grid = (n + B - 1) // B
        call = lu.launcher(B, grid, 3, with_param_n=True)
        print(f"\n=== N={n} ===", flush=True)

        src = torch.randn(n, device="cuda", dtype=torch.float32)
        g = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        oop = torch.empty(n, device="cuda", dtype=torch.float32)
        truth = src + g

        arms = {
            "oop": lambda: call(src.data_ptr(), g.data_ptr(), oop.data_ptr(), n),
            "inplace": lambda: call(src.data_ptr(), g.data_ptr(), src.data_ptr(), n),
        }
        # correctness of both regimes (each starts from the pristine input)
        oop.zero_(); arms["oop"](); torch.cuda.synchronize()
        ok_oop = bool(torch.equal(oop, truth))
        src_orig = src.clone()
        arms["inplace"](); torch.cuda.synchronize()
        ok_ip = bool(torch.equal(src, truth))
        src.copy_(src_orig)       # restore the input for the timing loop
        print(f"  bit-exact: oop={ok_oop} inplace={ok_ip}", flush=True)
        assert ok_oop and ok_ip

        rows = {}
        for name, f in arms.items():
            meds = []
            for _ in range(3):
                med, _s = time_span(f, [], [], warmup=10, rep=50, seed=200)
                meds.append(med)
            med = statistics.median(meds)
            rows[name] = {"median_us": med, "runs": meds,
                          "GB_per_s@10B": n * 10 / (med * 1e-6) / 1e9}
            print(f"  {name:8s} {med:9.3f} us   runs={[round(x,3) for x in meds]}   "
                  f"{n*10/(med*1e-6)/1e9:6.1f} GB/s @10B/elem", flush=True)
        rows["inplace_over_oop"] = rows["inplace"]["median_us"] / rows["oop"]["median_us"]
        print(f"  -> inplace/oop = {rows['inplace_over_oop']:.3f}", flush=True)
        all_rows[n] = rows
        del src, g, oop, truth
        torch.cuda.empty_cache()

    with open(os.path.join(HERE, "exp4_regimes.json"), "w") as fh:
        json.dump(all_rows, fh, indent=1)
    print("\nwrote exp4_regimes.json")


if __name__ == "__main__":
    main()
