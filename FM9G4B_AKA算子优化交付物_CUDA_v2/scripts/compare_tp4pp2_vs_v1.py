#!/usr/bin/env python3
"""AKA v2 (TP4/PP2, 8x BI-V150) vs v1 scripted-sweep floor, same input dims.

Reads
  v1 floor        : .../FM9G4B_..._v1/logs/final_best.json  (score, lat_us, ver, cfg)
  v2 AKA results  : aka_runs_tp4pp2/kernel_opt_<op>_cuda_bi_v150_production/
                      memory/v*.json   (canonical per-version metrics)
                      kernel.py        (winning source)
                    aka_runs_tp4pp2/logs/campaign_<op>.log   (episodes, baselines)
                    aka_runs_tp4pp2/logs/lane*.log           (which agent model)

Writes
  aka_runs_tp4pp2/reports/op_latency_compare.{md,csv}
  aka_runs_tp4pp2/reports/summary.md
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

V1 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1")
V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
R = V2 / "aka_runs_tp4pp2"
OUT = R / "reports"


def lane_models() -> dict[str, str]:
    """op -> agent model, from the lane driver logs."""
    out = {}
    for f in (R / "logs").glob("lane*.log"):
        for line in f.read_text(errors="replace").splitlines():
            m = re.search(r"=== (\S+) start .*model=(\w+) ===", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def memory_versions(op: str) -> list[tuple[str, dict]]:
    mem = R / f"kernel_opt_{op}_cuda_bi_v150_production" / "memory"
    out = []
    if not mem.is_dir():
        return out
    for f in mem.glob("v*.json"):
        if not re.fullmatch(r"v\d+\.json", f.name):
            continue
        try:
            out.append((f.stem, json.loads(f.read_text())))
        except json.JSONDecodeError:
            continue
    return sorted(out, key=lambda kv: int(kv[0][1:]))


def metrics(rec: dict):
    p = rec.get("performance") or {}
    lat = p.get("latency_us")
    if lat is None:
        lat = p.get("latency_us_geomean")
    score = p.get("performance_score")
    corr = str((rec.get("correctness") or {}).get("status", "PASS")).upper()
    gate = str((rec.get("quality_gate") or {}).get("result", "PASS")).upper()
    return lat, score, corr == "PASS" and gate == "PASS"


def log_info(op: str) -> dict:
    p = R / "logs" / f"campaign_{op}.log"
    d = {"eps": 0, "acc": 0, "stopped": False, "err": None, "action": {}}
    if not p.exists():
        return d
    txt = p.read_text(errors="replace")
    eps = re.findall(r"episode=(\d+) mode=(\w+) status=(\w+) accepted=(\w+) version=(v\d+)", txt)
    d["eps"] = len(eps)
    d["acc"] = sum(1 for e in eps if e[3] == "True")
    d["stopped"] = "STOP" in txt
    for pat in ("Traceback", "CUDA error", "no structured RESULT_JSON"):
        if pat in txt:
            d["err"] = pat
    for line in txt.splitlines():
        m = re.match(r"(v\d+)\s.*\s(PASS/PASS|PASS/FAIL|FAIL/FAIL|FAIL/PASS)\s+(\S+)", line)
        if m:
            d["action"][m.group(1)] = (m.group(2), m.group(3))
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    floor = json.loads((V1 / "logs" / "final_best.json").read_text())
    models = lane_models()
    ops = sorted(p.name for p in (R / "ops_src").iterdir() if p.is_dir())

    rows = []
    for op in ops:
        fl = floor.get(op, {})
        vers = memory_versions(op)
        log = log_info(op)
        v0 = v1 = None
        best = final = best_ep = None
        for name, rec in vers:
            lat, score, ok = metrics(rec)
            if name == "v0":
                v0 = lat
                continue          # PyTorch reference wrapper: baseline, not a candidate
            if name == "v1":
                v1 = lat
            if lat is None or not ok:
                continue
            entry = (lat, score, name)
            if best is None or lat < best[0]:
                best = entry
            if name != "v1" and (best_ep is None or lat < best_ep[0]):
                best_ep = entry
            final = entry
        rows.append({
            "op": op,
            "family": op.split("__")[0],
            "dim": op.split("__", 1)[1],
            "model": models.get(op, ""),
            "v1_floor_lat": fl.get("lat_us"),
            "v1_floor_score": fl.get("score"),
            "v1_floor_ver": fl.get("version"),
            "aka_v0": v0,
            "aka_v1": v1,
            "aka_best": best[0] if best else None,
            "aka_best_score": best[1] if best else None,
            "aka_best_ver": best[2] if best else None,
            "aka_ep_best": best_ep[0] if best_ep else None,
            "aka_ep_ver": best_ep[2] if best_ep else None,
            "aka_v1_to_floor": (
                (fl["lat_us"] / v1 - 1) * 100
                if (fl.get("lat_us") and v1) else None),
            "aka_final": final[0] if final else None,
            "aka_final_ver": final[2] if final else None,
            "eps": log["eps"], "acc": log["acc"],
            "stopped": log["stopped"], "err": log["err"],
            "n_versions": len(vers),
        })

    with (OUT / "op_latency_compare.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def f2(x):
        return "" if x is None else f"{x:.2f}"

    md = ["# AKA v2 (TP4/PP2, 8×BI-V150) vs v1 脚本扫描地板 — 同输入维度延迟对照", ""]
    md += [
        "## 口径",
        "",
        "- **同一输入维度**：PP2 只切层数（62 → 31+31），TP 仍为 4；因此每个算子的单次调用形状与 "
        "v1 的 4 卡 TP4 完全相同，表中的 v1 地板与 AKA 测量是同一形状、同一评测器"
        "（ix_bench，seed200/warmup10/iters50，CUDA-event）。",
        "- **唯一被 PP 改变的维度**：每卡梯度缓冲元素数 1032660480 → **539834880**"
        "（31 层 + 一份 tied embedding），即 `grad_fill__buffer_tp4pp2`；v1 的 tp4/tp2 buffer "
        "维度在 TP4PP2 下不存在。",
        "- v1 地板 = v1 五轮脚本扫描冠军（模板内核 × vec/block 网格），来自 "
        "`FM9G4B_..._v1/logs/final_best.json`。",
        "- AKA 值 = 五个 AKA 版本（v1 框架基线 + 4 个 LLM 优化 episode）中**通过 harness 且延迟最低**者。",
        "",
        "## 逐算子对照",
        "",
        "「最优/地板」= v1 地板 ÷ AKA 最优 − 1：**正值 = AKA 比 v1 快**，负值 = AKA 更慢。",
        "「AKA 最优」取 v1 框架基线**与** 4 个 LLM episode 中通过 harness 的最低延迟；"
        "若要单看 LLM episode 的贡献，见 CSV 的 `aka_ep_best` / `aka_ep_ver` 列。",
        "",
        "| 算子×维度 | 模型 | v1 地板 (us) | AKA v0 (us) | AKA v1 基线 (us) | AKA 最优 (us) | 最优/地板 | 最优版本 | 纯 episode 最优 | episode(接受) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in rows:
        d = ""
        if r["v1_floor_lat"] and r["aka_best"]:
            d = f"{(r['v1_floor_lat'] / r['aka_best'] - 1) * 100:+.1f}%"
        md.append(
            f"| {r['op']} | {r['model']} | {f2(r['v1_floor_lat'])} | "
            f"{f2(r['aka_v0'])} | {f2(r['aka_v1'])} | {f2(r['aka_best'])} | "
            f"{d} | {r['aka_best_ver'] or ''} | "
            f"{f2(r['aka_ep_best'])} {r['aka_ep_ver'] or ''} | {r['acc']}/{r['eps']} |"
        )
    (OUT / "op_latency_compare.md").write_text("\n".join(md) + "\n")
    print(f"rows={len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
