#!/usr/bin/env python3
"""Generate AKA --notes for every TP4PP2 workspace.

Notes carry: (a) BI-V150 hardware quirks, (b) the op semantics, (c) the v1
(TP4 / 4-card) scripted-sweep floor for the SAME input dimension, (d) the
decision rule (raw latency, not score) and (e) the PP2-specific context.
"""
from __future__ import annotations

import json
from pathlib import Path

V1 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1")
V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
OPS = V2 / "aka_runs_tp4pp2" / "ops_src"
OUT = V2 / "aka_runs_tp4pp2" / "notes"

HW = ("BI-V150 (Iluvatar CoreX, torch 2.10+corex): WarpSize=64, 16 SMs, "
      "16MB L2, reports borrowed sm_71; nvcc is clang -x ivcore; no CUPTI - "
      "profile via tools/profile_iluvatar.sh (ixkn-cli/ixsys). ")

POLICY = (" DECISION RULE: minimize RAW LATENCY (latency_us). The speedup "
          "score re-measures the reference on every run and is noisy at these "
          "sizes -- use latency_us. The floor below was produced by a scripted "
          f"CUDA load_inline grid sweep ({V1.name}, 5 rounds, template kernels "
          "x vec/block configs) measured with the SAME evaluator and the SAME "
          "input dimension. Beat it on latency, or prove with ixkn profiling "
          "that it is the bandwidth/latency floor for this shape. ")

FAMILY = {
    "grad_add": "Flat elementwise fp32 += bf16 (out-of-place). Memory-bound: 6 B/elem traffic. Large-N variants are bandwidth-bound; N=2560 is pure launch overhead.",
    "grad_scale": "Flat elementwise fp32 * scalar. Memory-bound: 8 B/elem. Small N = launch-overhead dominated.",
    "grad_fill": "Flat fp32 fill (memset-equivalent), write-only: 4 B/elem. Write-stream bandwidth bound; small block sizes won in the scripted sweep.",
    "grad_l2norm": "Per-tensor L2 norm: sum of squares reduction then sqrt. Reduction-bound; small dimensions are dominated by the apex multi_tensor call overhead.",
    "rmsnorm_fwd": "RMSNorm forward R x H: fp32 variance + rsqrt scale, two bf16 rounding points (normalized then y). Eager production chain is 5 kernels.",
    "rmsnorm_bwd": "RMSNorm backward R x H: per-row dx through a row-mean reduction plus a dW rowsum. Two-stage reduction.",
    "swiglu_fwd": "SwiGLU forward silu(gate)*up, fp32 internal for silu with a single bf16 round. Eager = sigmoid+mul+mul.",
    "swiglu_bwd": "SwiGLU backward, packed dX = cat([dgate, dup], -1) over 2F columns. Eager autograd chain is 8+ kernels.",
    "bda_add": "Residual + x*scale fusion for the bda site. Must be bitwise-identical to the eager double bf16 rounding: out = bf16(f32(r) + f32(bf16(f32(x)*s))).",
    "bda_dxscale": "bda backward dx = g*scale in bf16. Pure memory-bound (~5.2 MB traffic/call); aten vectorized mul already saturates it -- the scripted floor is BELOW parity, so a win here means beating aten's launch path.",
    "msoftmax_fwd": "Causal masked softmax forward over NH x S x S: fused kernel must reproduce masked_fill+softmax(fp32)+to(bf16) with the causal mask implicit in the row index (do not materialize the mask).",
    "msoftmax_bwd": "Causal softmax backward: dS = P*(dP - rowsum(dP*P)) row-wise. Two S x S reads, one write.",
    "rope": "RoPE forward over [NH,S,D] bf16 with fp32 cos/sin. Numerics contract: fp32 internal math, single bf16 round at the end, __fmul_rn/__fadd_rn stepwise rounding, no FMA contraction -- the scripted winner matched the eager chain bitwise.",
    "rope_bwd": "RoPE backward = rotation by -theta, same bitwise-rounding contract as the forward.",
    "grad_fill_oom": "",
}

PP2 = (" PP2 CONTEXT: 62 layers are split 31/31 across two pipeline stages "
       "(same TP4 sharding inside each stage), so every per-call tensor shape "
       "here is IDENTICAL to the 4-card TP4 run -- the floor numbers were "
       "measured on exactly these shapes. ")


def main() -> None:
    floors = json.loads((V1 / "logs" / "final_best.json").read_text())
    # v1 has no TP4/PP2 grad_fill (its buffers were 1.03e9/2.07e9 elements);
    # the PP2 per-rank buffer is a new, benchmarkable dimension.
    floors.setdefault("grad_fill__buffer_tp4pp2", {
        "score": float("nan"), "lat_us": float("nan"), "version": "n/a",
        "config": {},
    })
    OUT.mkdir(parents=True, exist_ok=True)
    made = 0
    for op_dir in sorted(p for p in OPS.iterdir() if p.is_dir()):
        op = op_dir.name
        fam = op.split("__")[0]
        defn = json.loads((op_dir / "definition.json").read_text())
        fl = floors.get(op, {})
        lat = fl.get("lat_us")
        floor_txt = (
            f"v1 (4-card TP4) scripted floor: {fl.get('score', float('nan')):.3f}x / "
            f"{lat:.2f}us (winner {fl.get('version')} config "
            f"{json.dumps(fl.get('config', {}), separators=(',', ':'))}). "
            if lat == lat else
            "v1 scripted floor: N/A (this dimension did not exist under 4-card "
            "TP4 -- 62 layers x TP4 = 1032660480 elements; PP2 stage = 539834880). "
        )
        note = (HW + "Op: " + defn["description"].split(". ")[0] + ". "
                + FAMILY.get(fam, "") + " " + floor_txt + PP2 + POLICY)
        (OUT / f"{op}.txt").write_text(note)
        made += 1
    print(f"notes: {made} -> {OUT}")


if __name__ == "__main__":
    main()
