#!/usr/bin/env python3
"""Build the 10-op CUDA-round workspaces.

- 6 elementwise ops: definition/workload/config/test_kernel already copied from
  the first (triton) deliverable; here we only write v0 solution.json + kernel.py.
- 4 new ops (gemm / flash_attn_bwd / rmsnorm_bwd / swiglu_bwd): full workspace.
  Their production kernels are closed-source (ixblas/ixattnbkd/ixte SASS-only),
  so per task instruction the AKA solution line is torch.compile-mode PyTorch.

All dims are the real per-rank training dims from
CPM9G_ixsys_四卡交付物/01_CPM9G_算子耗时占比与实际输入维度.md §4.2.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
TEST_KERNEL_SRC = OPS / "cpm9g_grad_add" / "test_kernel.py"

CONFIG = {"seed": 200, "warmup_runs": 10, "iterations": 50,
          "benchmark_reference": True}


def wl(uuid, axes, inputs=None, tolerance=None):
    d = {"uuid": uuid, "axes": axes,
         "inputs": inputs or {k: {"type": "random"} for k in ()}}
    if tolerance:
        d["tolerance"] = tolerance
    return d


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")


def write_jsonl(p, rows):
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                 encoding="utf-8")


def v0_solution(op, reference_code):
    """v0 = reference-as-solution (pytorch, return-style, non-DPS)."""
    return {
        "name": f"{op}_v0_pytorch",
        "definition": op,
        "author": "aka-claude-session",
        "description": "v0 framework baseline: reference implementation itself",
        "spec": {
            "languages": ["pytorch"],
            "target_hardware": ["LOCAL"],
            "entry_point": "kernel.py::run",
            "dependencies": [],
            "destination_passing_style": False,
        },
        "sources": [{"path": "kernel.py"}],
    }, reference_code


# ── 1. cpm9g_gemm ────────────────────────────────────────────────────────────
GEMM_REF = '''import torch


def run(act, weight):
    return act @ weight
'''

GEMM_DEF = {
    "name": "cpm9g_gemm",
    "description": (
        "CPM-9G bf16 GEMM (top-1 math operator, 1910.4ms / 37.2% of non-comm GPU "
        "time). Production kernel is closed-source ixblas Gemm_tcu_mr_kernel (SASS "
        "only), so per task spec the AKA solution line here is torch.compile-mode "
        "PyTorch. Workloads are the 15 real [M,K]x[K,N] signatures observed in the "
        "ixsys trace (5 projections x fwd/dX/dW, per-rank TP=4 shapes, seq 256)."
    ),
    "axes": {
        "M": {"type": "var", "description": "output rows"},
        "K": {"type": "var", "description": "contraction dim"},
        "N": {"type": "var", "description": "output cols"},
    },
    "inputs": {
        "act": {"dtype": "bfloat16", "shape": ["M", "K"],
                "description": "activation operand"},
        "weight": {"dtype": "bfloat16", "shape": ["K", "N"],
                   "description": "weight operand"},
    },
    "outputs": {"out": {"dtype": "bfloat16", "shape": ["M", "N"]}},
    "reference": GEMM_REF,
    "hf_id": None,
}

GEMM_WL = [
    wl("qkv_fwd_256x4096x3072", {"M": 256, "K": 4096, "N": 3072}),
    wl("qkv_dx_256x3072x4096", {"M": 256, "K": 3072, "N": 4096}),
    wl("qkv_dw_3072x256x4096", {"M": 3072, "K": 256, "N": 4096}),
    wl("outproj_fwd_256x1024x4096", {"M": 256, "K": 1024, "N": 4096}),
    wl("outproj_dx_256x4096x1024", {"M": 256, "K": 4096, "N": 1024}),
    wl("outproj_dw_4096x256x1024", {"M": 4096, "K": 256, "N": 1024}),
    wl("gateup_fwd_256x4096x7168", {"M": 256, "K": 4096, "N": 7168}),
    wl("gateup_dx_256x7168x4096", {"M": 256, "K": 7168, "N": 4096}),
    wl("gateup_dw_7168x256x4096", {"M": 7168, "K": 256, "N": 4096}),
    wl("down_fwd_256x3584x4096", {"M": 256, "K": 3584, "N": 4096}),
    wl("down_dx_256x4096x3584", {"M": 256, "K": 4096, "N": 3584}),
    wl("down_dw_4096x256x3584", {"M": 4096, "K": 256, "N": 3584}),
    wl("lmhead_fwd_256x4096x29925", {"M": 256, "K": 4096, "N": 29925}),
    wl("lmhead_dx_256x29925x4096", {"M": 256, "K": 29925, "N": 4096}),
    wl("lmhead_dw_29925x256x4096", {"M": 29925, "K": 256, "N": 4096}),
]

# ── 2. cpm9g_flash_attn_bwd ─────────────────────────────────────────────────
ATTN_REF = '''import math

import torch


def _causal_attn(q, k, v):
    """Eager causal attention, fp32 softmax. q/k/v: [B,S,H,D] bf16, leaves."""
    B, S, H, D = q.shape
    qt, kt, vt = (t.permute(0, 2, 1, 3) for t in (q, k, v))  # [B,H,S,D]
    scores = qt @ kt.transpose(-1, -2) / math.sqrt(D)
    mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool),
                      diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    p = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return p @ vt  # [B,H,S,D]


def run(dout, q, k, v):
    q = q.detach().clone().requires_grad_(True)
    k = k.detach().clone().requires_grad_(True)
    v = v.detach().clone().requires_grad_(True)
    o = _causal_attn(q, k, v)
    o.backward(dout.permute(0, 2, 1, 3))
    return q.grad, k.grad, v.grad  # each [B,S,H,D]
'''

ATTN_DEF = {
    "name": "cpm9g_flash_attn_bwd",
    "description": (
        "CPM-9G causal FlashAttention backward (top-8, 83.2ms / 1.6%). Production "
        "kernel is closed-source ixattnbkd FlashAttnBwd (SASS only), so per task "
        "spec the AKA solution line here is torch.compile-mode PyTorch. Reference "
        "is the mathematically-equivalent eager causal attention VJP (fp32 "
        "softmax). Real per-rank dims: B=1 S=256 H=8 D=128, bf16, causal."
    ),
    "axes": {
        "B": {"type": "var", "description": "batch"},
        "S": {"type": "var", "description": "sequence length"},
        "H": {"type": "var", "description": "heads per rank"},
        "D": {"type": "var", "description": "head dim"},
    },
    "inputs": {
        "dout": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"],
                 "description": "grad of attention output"},
        "q": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"],
              "description": "saved query"},
        "k": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"],
              "description": "saved key"},
        "v": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"],
              "description": "saved value"},
    },
    "outputs": {
        "dq": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"]},
        "dk": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"]},
        "dv": {"dtype": "bfloat16", "shape": ["B", "S", "H", "D"]},
    },
    "reference": ATTN_REF,
    "hf_id": None,
}

ATTN_WL = [wl("bwd_1x256x8x128", {"B": 1, "S": 256, "H": 8, "D": 128})]

# ── 3. cpm9g_rmsnorm_bwd ────────────────────────────────────────────────────
RMSNORM_REF = '''import torch


def run(gy, xn, rstd, norm_weight):
    """RMSNorm VJP (matches Megatron/TE FusedRMSNormAffineFunction backward
    semantics as expressed by model_ops_pytorch RMSNormFunc.backward):
      dgrad = rstd * (gy*w - xn * mean(xn*gy*w, dim=-1))
      wgrad = sum_rows(xn * gy)
    xn (normalized x) and rstd are the forward-saved tensors.
    """
    gyf, xnf, rstdf, wf = (t.float() for t in (gy, xn, rstd, norm_weight))
    gyw = gyf * wf
    dgrad = rstdf * (gyw - xnf * (xnf * gyw).mean(-1, keepdim=True))
    wgrad = (xnf * gyf).sum(dim=(0, 1))
    return dgrad.to(gy.dtype), wgrad.to(gy.dtype)
'''

RMSNORM_DEF = {
    "name": "cpm9g_rmsnorm_bwd",
    "description": (
        "CPM-9G RMSNorm backward (top-9, 77.0ms / 1.5%). Production kernels are "
        "closed-source ixte fusedGradInputWeights + ComputeGradGammaBeta_opt "
        "(SASS only), so per task spec the AKA solution line here is "
        "torch.compile-mode PyTorch. Real per-rank dims: [256,1,4096] bf16, "
        "eps folded into saved rstd; norm_weight=gamma [4096]."
    ),
    "axes": {
        "R": {"type": "var", "description": "token rows (seq x mbs)"},
        "H": {"type": "var", "description": "hidden size"},
    },
    "inputs": {
        "gy": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
               "description": "grad of norm output"},
        "xn": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
               "description": "forward-saved normalized input x*rstd"},
        "rstd": {"dtype": "bfloat16", "shape": ["R", "1", "1"],
                 "description": "forward-saved positive reciprocal rms"},
        "norm_weight": {"dtype": "bfloat16", "shape": ["H"],
                        "description": "RMSNorm gamma"},
    },
    "outputs": {
        "dgrad": {"dtype": "bfloat16", "shape": ["R", "1", "H"]},
        "wgrad": {"dtype": "bfloat16", "shape": ["H"]},
    },
    "reference": RMSNORM_REF,
    "hf_id": None,
}

RMSNORM_WL = [wl("bwd_256x4096", {"R": 256, "H": 4096})]

# ── 4. cpm9g_swiglu_bwd ─────────────────────────────────────────────────────
SWIGLU_REF = '''import torch


def run(gy, gate, up):
    """SwiGLU VJP (matches model_ops_pytorch SwiGLUFunc.backward / production
    ixte SwiGLUPackedBwdKernel semantics):
      dgrad_gate = gy * up * sig * (1 + gate*(1-sig)),  sig = sigmoid(gate)
      dgrad_up   = gy * gate * sig
    packed output = cat([dgrad_gate, dgrad_up], -1), as returned to the
    gate+up GEMM dX in production ([R,1,2F]).
    """
    gyf, g, u = (t.float() for t in (gy, gate, up))
    s = torch.sigmoid(g)
    dgrad_gate = gyf * u * s * (1 + g * (1 - s))
    dgrad_up = gyf * g * s
    return torch.cat([dgrad_gate, dgrad_up], dim=-1).to(gy.dtype)
'''

SWIGLU_DEF = {
    "name": "cpm9g_swiglu_bwd",
    "description": (
        "CPM-9G SwiGLU backward (top-10, 28.0ms / 0.5%). Production kernel is "
        "closed-source ixte SwiGLUPackedBwdKernel<2,bf16> (SASS only), so per "
        "task spec the AKA solution line here is torch.compile-mode PyTorch. "
        "Real per-rank dims: grad [256,1,3584], saved gate/up [256,1,3584] "
        "(packed fwd input [256,1,7168] split in half), bf16."
    ),
    "axes": {
        "R": {"type": "var", "description": "token rows (seq x mbs)"},
        "F": {"type": "var", "description": "per-rank FFN hidden"},
    },
    "inputs": {
        "gy": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
               "description": "grad of swiglu output"},
        "gate": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                 "description": "forward-saved gate half"},
        "up": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
               "description": "forward-saved up half"},
    },
    "outputs": {"out": {"dtype": "bfloat16", "shape": ["R", "1", "2 * F"]}},
    "reference": SWIGLU_REF,
    "hf_id": None,
}

SWIGLU_WL = [wl("bwd_256x3584", {"R": 256, "F": 3584})]


def build_new_op(op, definition, workloads, reference):
    d = OPS / op
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "definition.json", definition)
    write_jsonl(d / "workload.jsonl", workloads)
    write_json(d / "config.json", CONFIG)
    shutil.copy(TEST_KERNEL_SRC, d / "test_kernel.py")
    sol, code = v0_solution(op, reference)
    write_json(d / "solution.json", sol)
    (d / "kernel.py").write_text(code, encoding="utf-8")
    print(f"built {op}: {len(workloads)} workloads")


def build_v0_for_copied(op):
    """The 6 elementwise ops: write v0 solution.json + kernel.py (reference)."""
    d = OPS / op
    definition = json.loads((d / "definition.json").read_text())
    sol, code = v0_solution(op, definition["reference"])
    write_json(d / "solution.json", sol)
    (d / "kernel.py").write_text(code, encoding="utf-8")
    print(f"v0 ready {op}")


def main():
    build_new_op("cpm9g_gemm", GEMM_DEF, GEMM_WL, GEMM_REF)
    build_new_op("cpm9g_flash_attn_bwd", ATTN_DEF, ATTN_WL, ATTN_REF)
    build_new_op("cpm9g_rmsnorm_bwd", RMSNORM_DEF, RMSNORM_WL, RMSNORM_REF)
    build_new_op("cpm9g_swiglu_bwd", SWIGLU_DEF, SWIGLU_WL, SWIGLU_REF)
    for op in ("cpm9g_grad_add", "cpm9g_sgd_update", "cpm9g_grad_l2norm",
               "cpm9g_grad_scale", "cpm9g_param_copy_cast", "cpm9g_grad_fill"):
        build_v0_for_copied(op)


if __name__ == "__main__":
    main()
