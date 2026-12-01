#!/usr/bin/env python3
"""Projected end-to-end for the combined-best kernel set.

The real jiuge-training A/B (v1 style) cannot be re-run on this host: the
FM9G-4B checkpoint (/private/models/FM9G-4B/9G4B), the audited CPT data and the
pinned Megatron checkout at /private/jiuge-megatron-trace-20261018 are all
absent. What we CAN do rigorously:

  v1 recorded a real ixsys trace of the jiuge-training AKA arm (v1's baked
  kernels) with per-kernel device ms and launch counts, plus the base arm.
  Replaying that trace with per-workspace latency ratios gives the projected
  effect of swapping in the combined-best kernel set.

Method
  1. combined-best latency per workspace = min(v1 scripted floor, AKA audit).
  2. Per-family per-iteration weight = number of calls of that workspace per
     training iteration, derived from the FM9G-4B parameter structure (62
     layers x TP4 shards) and from the trace's own launch counts.
  3. scale_i = sum_d w_d * lat_best_d / sum_d w_d * lat_v1_d
     family_new_ms = family_trace_ms * scale_i
  4. non-comm GPU time -> full GPU time by adding v1's measured communication
     time, then to wall clock with v1's measured launch-gap factor.

Only TP4 dimensions are weighted: under TP4/PP2 the TP2 variants are never
called, so they are excluded from the end-to-end arithmetic (they are still
reported per-op).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

V1 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1")
V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
R = V2 / "aka_runs_tp4pp2"
OUT = V2 / "reports"
AUDIT = R / "reports"

# ---- per-iteration call weights (TP4, from the FM9G-4B structure) ----------
LAYERS = 62
# tensors per layer per dimension (TP4 shard sizes)
TENSORS = {"qkv": 1, "o": 1, "fc1": 1, "fc2": 1, "norm": 2}
EMBED = 1

# workspace suffix -> (family weight key, tensors per iteration)
FLAT_DIMS = {
    "embed_18362x2560": ("embed", EMBED),
    "qkv_768x2560": ("qkv", TENSORS["qkv"] * LAYERS),
    "o_2560x640": ("o", TENSORS["o"] * LAYERS),
    "fc1_3200x2560": ("fc1", TENSORS["fc1"] * LAYERS),
    "fc2_2560x1600": ("fc2", TENSORS["fc2"] * LAYERS),
    "norm_2560": ("norm", TENSORS["norm"] * LAYERS),
}
# TP2-only workspaces: never called under TP4/PP2
TP2_ONLY = {"embed_36724x2560", "qkv_1536x2560", "o_2560x1280",
            "fc1_6400x2560", "fc2_2560x3200"}

# row-family calls per iteration
ROW_CALLS = {
    "rmsnorm_fwd__seq512_h2560": 2 * LAYERS,
    "rmsnorm_bwd__seq512_h2560": 2 * LAYERS,
    "swiglu_fwd__seq512_f1600": LAYERS,
    "swiglu_fwd__seq512_f3200": LAYERS,
    "swiglu_bwd__seq512_f1600": LAYERS,
    "swiglu_bwd__seq512_f3200": LAYERS,
    "msoftmax_fwd__tp4_10h512": 2 * LAYERS,
    "msoftmax_bwd__tp4_10h512": LAYERS,
    "rope__q_tp4_512x10x64": LAYERS,
    "rope__k_tp4_512x1x64": LAYERS,
    "rope_bwd__q_tp4_512x10x64": LAYERS,
    "rope_bwd__k_tp4_512x1x64": LAYERS,
    "bda_add__seq512_h2560": 2 * LAYERS,
    "bda_dxscale__seq512_h2560": 2 * LAYERS,
    "grad_fill__buffer_tp4pp2": 1,
}

# trace family key -> workspaces that produce that family's time
FAMILY_OPS = {
    "grad_add": ["grad_add__" + d for d in FLAT_DIMS] ,
    "grad_scale": ["grad_scale__" + d for d in FLAT_DIMS],
    "grad_l2norm": ["grad_l2norm__" + d for d in FLAT_DIMS],
}


def load() -> tuple[dict, dict, dict]:
    floors = json.loads((V1 / "logs" / "final_best.json").read_text())
    audit = json.loads((AUDIT / "audit.json").read_text())["results"]
    winners = json.loads((R / "reports" / "winners.json").read_text())
    aka = {}
    for op, rec in winners.items():
        a = (audit.get(op) or {}).get("median")
        aka[op] = a if a else rec["latency_us"]
    return floors, aka, winners


def family_weights() -> dict[str, list[tuple[str, int]]]:
    """family key -> [(workspace, calls per iteration)] for TP4 dims only."""
    w: dict[str, list[tuple[str, int]]] = {}
    for fam in ("grad_add", "grad_scale", "grad_l2norm"):
        for suffix, (_k, n) in FLAT_DIMS.items():
            w.setdefault(fam, []).append((f"{fam}__{suffix}", n))
    for op, n in ROW_CALLS.items():
        w.setdefault(op.split("__")[0], []).append((op, n))
    return w


def trace_ms() -> dict[str, float]:
    """Per-family device ms in v1's AKA arm trace (v1 baked kernels)."""
    d = json.loads((V1 / "logs" / "op_aggregation_aka_nocomm.json").read_text())
    fam = {}
    for row in d["family_phase"]:
        fam[row["family"]] = fam.get(row["family"], 0.0) + row["ms"]
    return fam


def main() -> None:
    floors, aka, winners = load()
    weights = family_weights()
    fam_ms = trace_ms()

    # family trace key -> our family name
    alias = {
        "grad_add": "elementwise",       # add_t lives here; refined below
        "grad_scale": "grad-scale/norm(apex)",
        "grad_l2norm": "grad-scale/norm(apex)",
        "rmsnorm_fwd": "other",
        "rmsnorm_bwd": "other",
        "swiglu_fwd": "elementwise",
        "swiglu_bwd": "elementwise",
        "msoftmax_fwd": "other",
        "msoftmax_bwd": "other",
        "rope": "RoPE",
        "rope_bwd": "RoPE",
        "bda_add": "other",
        "bda_dxscale": "other",
        "grad_fill": "memset",
    }

    # For families that share a trace bucket with others we cannot separate the
    # bucket by name, so instead take each workspace's own share from v1's
    # per-kernel table (kernel names identify the family), and fall back to the
    # family bucket only where the mapping is one-to-one.
    kd = json.loads((V1 / "logs" / "op_aggregation_aka_nocomm.json").read_text())
    kmap: dict[str, float] = {}
    for k in kd["kernels"]:
        name = k["kernel"]
        if "add_t" in name:
            kmap["grad_add"] = kmap.get("grad_add", 0.0) + k["ms"]
        elif "scale_t" in name:
            kmap["grad_scale"] = kmap.get("grad_scale", 0.0) + k["ms"]
        elif any(t in name for t in ("l2_p1", "l2_p2", "l2_p1i")):
            kmap["grad_l2norm"] = kmap.get("grad_l2norm", 0.0) + k["ms"]
        elif "rn_k" in name:
            kmap["rmsnorm_fwd"] = kmap.get("rmsnorm_fwd", 0.0) + k["ms"]
        elif "rmb_k" in name:
            kmap["rmsnorm_bwd"] = kmap.get("rmsnorm_bwd", 0.0) + k["ms"]
        elif "swf_k" in name:
            kmap["swiglu_fwd"] = kmap.get("swiglu_fwd", 0.0) + k["ms"]
        elif "swb2_k" in name or "swb_k" in name:
            kmap["swiglu_bwd"] = kmap.get("swiglu_bwd", 0.0) + k["ms"]
        elif "msm_k" in name:
            kmap["msoftmax_fwd"] = kmap.get("msoftmax_fwd", 0.0) + k["ms"]
        elif "msb_k" in name:
            kmap["msoftmax_bwd"] = kmap.get("msoftmax_bwd", 0.0) + k["ms"]
        elif "rope_k" in name:
            kmap["rope"] = kmap.get("rope", 0.0) + k["ms"]
        elif "ropeb_k" in name:
            kmap["rope_bwd"] = kmap.get("rope_bwd", 0.0) + k["ms"]
        elif "bda_t" in name:
            kmap["bda_add"] = kmap.get("bda_add", 0.0) + k["ms"]

    rows = []
    new_noncomm = 0.0
    old_noncomm = 0.0
    for fam, ops in sorted(weights.items()):
        if fam not in kmap:
            continue
        t_old = t_new = 0.0
        detail = []
        for op, calls in ops:
            v1 = (floors.get(op) or {}).get("lat_us")
            ak = aka.get(op)
            if not v1 or not ak:
                continue
            best = min(v1, ak)
            t_old += calls * v1
            t_new += calls * best
            detail.append((op, calls, v1, ak, best))
        if t_old <= 0:
            continue
        scale = t_new / t_old
        ms_old = kmap[fam]
        ms_new = ms_old * scale
        rows.append((fam, ms_old, ms_new, scale, detail))
        old_noncomm += ms_old
        new_noncomm += ms_new

    # Base state = v1's baked-kernel AKA arm. Families we cannot isolate from
    # that trace are carried unchanged at their AKA-arm cost.
    AKARM_TOTAL = 21848.42
    rest = AKARM_TOTAL - old_noncomm

    print(f"{'family':14s} {'trace ms':>10s} {'best ms':>10s} {'scale':>7s}")
    for fam, a, b, s, _d in rows:
        print(f"{fam:14s} {a:10.1f} {b:10.1f} {s:7.3f}")
    print(f"{'unmapped':14s} {rest:10.1f} {rest:10.1f} {1.0:7.3f}")
    total_new = new_noncomm + rest
    print(f"\nnon-comm GPU: {AKARM_TOTAL:.1f} -> {total_new:.1f} ms "
          f"({AKARM_TOTAL / total_new:.3f}x)  [base = v1 baked kernels]")
    comm = 47848.0 - AKARM_TOTAL   # v1 measured communication time
    full_old = AKARM_TOTAL + comm
    full_new = total_new + comm
    fg = full_old / full_new
    print(f"full GPU:     {full_old:.0f} -> {full_new:.0f} ms ({fg:.3f}x)")
    # v1 measured: full-GPU 1.359x translated to wall 1.313x; carry that ratio.
    wall = 1.313 * fg       # v1's measured 1.313x, scaled by this delta
    print(f"projected wall speedup over production baseline: "
          f"1.313 x {fg:.3f} = {wall:.3f}x")

    json.dump({
        "per_family": [
            {"family": f, "trace_ms": a, "best_ms": b, "scale": s,
             "ops": [{"op": o, "calls_per_iter": c, "v1_us": v1,
                      "aka_us": ak, "best_us": be}
                     for o, c, v1, ak, be in d]}
            for f, a, b, s, d in rows],
        "unmapped_trace_ms": rest,
        "base": "v1 baked-kernel AKA arm (ixsys trace)",
        "noncomm_old_ms": AKARM_TOTAL, "noncomm_new_ms": total_new,
        "noncomm_speedup": AKARM_TOTAL / total_new,
        "comm_ms": comm,
        "full_gpu_speedup": full_old / full_new,
        "wall_speedup_over_production": wall,
        "v1_measured_wall_speedup": 1.313,
    }, open(OUT / "e2e_projection.json", "w"), indent=1, ensure_ascii=False)
    print("->", OUT / "e2e_projection.json")


if __name__ == "__main__":
    main()
