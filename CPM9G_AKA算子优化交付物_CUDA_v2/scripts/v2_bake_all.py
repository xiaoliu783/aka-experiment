#!/usr/bin/env python3
"""v2 batch baker: write a sweep-best config into every workspace's kernel.py.

Usage: v2_bake_all.py --version v1
Reads scripts/dispatch/best_configs.json, maps each ops/<op>__<shape> workspace
to its family + shape, and calls the v2_kernel_writer templates to regenerate
kernel.py with the winning config for that exact dimension.
"""
import json
import os
import sys

ND = "/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA_v2"
sys.path.insert(0, os.path.join(ND, "scripts"))
from v2_kernel_writer import write_flat, write_l2norm, write_seq  # noqa: E402

SHAPE2N = {"embed_29925x4096": 122572800, "gateup_7168x4096": 29360128,
           "down_4096x3584": 14680064, "qkv_3072x4096": 12582912,
           "outproj_4096x1024": 4194304, "norm_4096": 4096,
           "misc_264": 264, "scalar_1": 1}


def main(version):
    best = json.load(open(f"{ND}/scripts/dispatch/best_configs.json"))
    written = []
    for ws in sorted(os.listdir(f"{ND}/ops")):
        d = f"{ND}/ops/{ws}"
        if not os.path.isdir(d) or "__" not in ws:
            continue
        op, shape = ws.split("__", 1)
        out = f"{d}/kernel.py"
        name = f"v2_{op}_{shape}_{version}".replace("x", "_").replace(".", "_")
        if op == "grad_l2norm":
            cfg = best["grad_l2norm"][str(SHAPE2N[shape])]
            src = write_l2norm(cfg["block"], cfg["nb"], cfg["vec"], name)
        elif op in ("rmsnorm_bwd", "swiglu_bwd", "resid_rmsnorm"):
            cfg = best[op]["seq"]
            src = write_seq(op, cfg["block"], cfg.get("vec", 1), name)
        else:
            cfg = best[op][str(SHAPE2N[shape])]
            src = write_flat(op, cfg["vec"], cfg["block"], name)
        open(out, "w").write(src)
        written.append((ws, name))
    for ws, name in written:
        print(f"baked {ws} -> {name}")
    print(f"total {len(written)} workspaces baked to {version}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1")
