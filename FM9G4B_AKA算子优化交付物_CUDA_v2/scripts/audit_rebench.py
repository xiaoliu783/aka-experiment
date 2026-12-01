#!/usr/bin/env python3
"""Controlled re-benchmark of finished TP4PP2 workspaces.

Why: the campaign runs 8 lanes concurrently, so a workspace's recorded latency
can be inflated by neighbouring activity and by card-to-card variance. This
audit re-measures each finished workspace's final kernel on one GPU, several
repeats, with `--no-memory` (nothing is overwritten), and reports the median.

Two modes
  canary : same workspace measured on every GPU, to quantify card variance
  ops    : every finished workspace measured on one GPU, N repeats each

Usage
  python3 scripts/audit_rebench.py canary --op grad_add__norm_2560 [--gpus 0-7]
  python3 scripts/audit_rebench.py ops --gpu 0 [--repeats 3] [--out audit.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
R = V2 / "aka_runs_tp4pp2"
ENV = {
    "LD_LIBRARY_PATH": "/usr/local/openmpi/lib:/usr/local/corex/lib64:"
                       "/usr/local/iluvatar/lib64:/private/gzh/AKA/corex-rt/lib64",
    "PATH": f"{R}/bin:/usr/local/corex/bin:/usr/local/bin:/usr/bin:/bin",
    "CUDA_HOME": "/usr/local/corex",
    "IX_BENCH_HOME": "/private/gzh/AKA/bench/ixbench",
    "PYTHONUNBUFFERED": "1",
}
RESULT = re.compile(r"RESULT_JSON=(\{.*\})")


def workspace(op: str) -> Path:
    return R / f"kernel_opt_{op}_cuda_bi_v150_production"


def bench(op: str, gpu: int) -> float | None:
    ws = workspace(op)
    if not (ws / "test_kernel.py").is_file():
        return None
    env = dict(os.environ)
    for k, v in ENV.items():
        env[k] = v + (":" + env[k] if k == "LD_LIBRARY_PATH" and env.get(k) else "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        p = subprocess.run(
            [sys.executable, "test_kernel.py", "--version", "v_audit", "--no-memory"],
            cwd=ws, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None
    m = RESULT.search(p.stdout)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return d.get("latency_us_geomean")


def finished_ops() -> list[str]:
    out = []
    for d in sorted(R.glob("kernel_opt_*_cuda_bi_v150_production")):
        op = d.name[len("kernel_opt_"):-len("_cuda_bi_v150_production")]
        if (d / "memory" / "v5.json").exists() or (d / "submission.json").exists():
            out.append(op)
    return out


def parse_gpus(spec: str) -> list[int]:
    gpus = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            gpus += list(range(int(a), int(b) + 1))
        else:
            gpus.append(int(part))
    return gpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("canary", "ops"))
    ap.add_argument("--op")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default="0-7")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.mode == "canary":
        op = args.op or "grad_add__norm_2560"
        res = {}
        for g in parse_gpus(args.gpus):
            vals = [v for v in (bench(op, g) for _ in range(args.repeats)) if v]
            res[g] = dict(median=statistics.median(vals) if vals else None,
                          samples=vals)
            print(f"gpu{g}: {res[g]['median']}")
        out = Path(args.out or (R / "reports" / "canary.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"op": op, "by_gpu": res}, indent=1))
        print("->", out)
        return

    ops = [args.op] if args.op else finished_ops()
    res = {}
    for i, op in enumerate(ops, 1):
        vals = [v for v in (bench(op, args.gpu) for _ in range(args.repeats)) if v]
        res[op] = dict(median=statistics.median(vals) if vals else None,
                       samples=vals)
        print(f"[{i}/{len(ops)}] {op}: {res[op]['median']} ({vals})", flush=True)
    out = Path(args.out or (R / "reports" / "audit.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": args.gpu, "repeats": args.repeats,
                               "results": res}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
