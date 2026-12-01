#!/usr/bin/env python3
"""为每个「算子×维度」工作区生成 AKA campaign 的 --notes 文本。

内容 = 硬件要点(BI-V150 实测怪癖)+ 算子语义(definition.json)+
v1 脚本扫描地板(final_best.json / r5_rounds_table.json)+ 决策口径
(latency 为主指标,score 有 reference 重测噪声)。

用法: python3 gen_notes.py            # 全部 45 区 -> aka_runs/notes/<op>.txt
"""
import json
from pathlib import Path

V1 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1")
V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
OUT = V2 / "aka_runs" / "notes"

HW = ("BI-V150 (Iluvatar CoreX 4.4, torch 2.7.1+corex): WarpSize=64, "
      "MaxThreadsPerBlock=4096, 16 SMs, 16MB L2, reports borrowed sm_71; "
      "nvcc is clang -x ivcore; no CUPTI - profile via "
      "tools/profile_iluvatar.sh (ixkn-cli/ixsys). ")
POLICY = (" A prior scripted CUDA load_inline grid sweep (template kernels x "
          "vec/block configs) already ran 5 rounds on this op; its floor is "
          "below. Beat it on RAW LATENCY (the speedup score is noisy because "
          "the reference is re-measured each run; use latency_us for "
          "decisions), or establish via ixkn profiling that it is the floor. ")

FAMILY_HINTS = {
    "grad_add": "Flat elementwise bf16 add (grad += src). Memory-bound; small-N variants are launch-overhead dominated.",
    "grad_scale": "Flat elementwise scale (grad *= fp32 scalar, bf16 out). Memory-bound; small N = launch-overhead dominated.",
    "grad_l2norm": "Grad L2-norm pipeline: partial sum-of-squares then scale. Two-kernel split for large N, single kernel for small N.",
    "grad_fill": "Grad buffer fill (memset-equivalent). EXCLUDED from AKA runs (harness correctness phase OOMs at N>1e9 on 32GB).",
    "bda_add": "Attention-bwd fused bias-dx add: dx += bias-grad broadcast (bf16), optional scale. Elementwise + broadcast.",
    "bda_dxscale": "Elementwise bf16 grad x fp32 scalar (dx*scale), completing fused bda autograd. Pure memory-bound, ~5.2MB/call.",
    "rope": "RoPE forward: rotate paired halves with fp32 cos/sin, bf16 in/out; eager chain is fp32 single-round, kernel uses __fmul_rn/__fadd_rn stepwise rounding for bitwise parity.",
    "rope_bwd": "RoPE backward (rotation by -theta): dt = d*cos + rotT(d*sin). Same bitwise-rounding contract as rope fwd.",
    "msoftmax_fwd": "Masked softmax forward over NH heads x S rows; masked rows are pass-through/zeroed per definition. Row-wise reduction.",
    "msoftmax_bwd": "Masked softmax backward: dS = P*(dP - rowsum(dP*P)) with mask handling. Row-wise reductions, read P and dP.",
    "rmsnorm_fwd": "Plain RMSNorm forward (rows R x H): rsqrt(mean(x^2)+eps) scale, bf16 in/out fp32 accumulate.",
    "rmsnorm_bwd": "RMSNorm backward (rows R x H): two-stage reduction (dW accumulation across rows + per-row dx). dW output fp32/bf16 per definition.",
    "swiglu_fwd": "SwiGLU forward: silu(gate)*up, bf16, fp32 internal for silu.",
    "swiglu_bwd": "SwiGLU backward: dgate = dout*up*silu'(gate), dup = dout*silu(gate). Row-stride aware variant avoids .contiguous() materialization.",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((V1 / "logs" / "final_best.json").read_text())
    table = {r["ws"]: r for r in
             json.loads((V1 / "logs" / "r5_rounds_table.json").read_text())}
    made = 0
    for op_dir in sorted((V1 / "ops").iterdir()):
        if not op_dir.is_dir() or "__" not in op_dir.name:
            continue
        op = op_dir.name
        fam = op.split("__")[0]
        defn = json.loads((op_dir / "definition.json").read_text())
        b = best.get(op, {})
        t = table.get(op, {})
        vs = " ".join(f"v{i}={t[f'v{i}']:.3f}" for i in range(6)
                      if t.get(f"v{i}") is not None)
        desc = defn.get("description", "").split(". ")[0]
        note = (
            HW
            + f"Op: {desc}. "
            + FAMILY_HINTS.get(fam, "")
            + f" Scripted-sweep floor: {b.get('score', float('nan')):.4f}x / "
            + f"{b.get('lat_us', float('nan')):.2f}us (winner {b.get('version')} "
            + f"config {json.dumps(b.get('config', {}), separators=(',', ':'))}); "
            + f"round scores: {vs}."
            + POLICY
        )
        (OUT / f"{op}.txt").write_text(note)
        made += 1
    print(f"notes generated: {made} -> {OUT}")


if __name__ == "__main__":
    main()
