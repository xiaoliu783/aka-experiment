#!/usr/bin/env python3
"""Generate the TP4/PP2 (8x BI-V150) op workspace inputs for the AKA v2 campaign.

Dimension recomputation for PP2 (62 layers -> 31 per rank, TP stays 4):
  * per-call tensor shapes are UNCHANGED by PP (TP slices hidden/ffn/heads;
    PP slices layers), so every TP4 workspace keeps the v1 dimension set --
    which is exactly what makes the head-to-head latency comparison with v1
    valid ("same input dimension").
  * the ONE dimension that PP does change is the per-rank gradient-buffer
    element count:  62-layer TP4 rank = 1032660480 fp32 elements,
    PP2 stage = 31 layers + one tied-embedding copy = 539834880.
    (v1's grad_fill__buffer_tp4 = 1032660480 and __buffer_tp2 = 2065320960
    are therefore both replaced by __buffer_tp4pp2 = 539834880. It is also
    the only grad_fill dim below the 1e9-element harness OOM threshold, so
    it is the first grad_fill workspace that can be benchmarked through the
    unmodified harness at all.)
  * TP2 variants (msoftmax tp2 / rope tp2) are not exercised under TP4PP2
    and are not rebuilt.

Writes ops_src/<op>/{definition.json,reference.py,workload.jsonl,config.json}.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

V2 = Path("/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2")
OUT = V2 / "aka_runs_tp4pp2" / "ops_src"

CONFIG = {"seed": 200, "warmup_runs": 10, "iterations": 50,
          "benchmark_reference": True}

TAG = ("FM9G-4B (jiuge-training, 62L/h2560/ffn6400/vocab73448/GQA40+4) "
       "TP4 x PP2 CPT seq512 mbs1 gbs16 full-recompute, per-rank dimension "
       "(31 layers/stage, tied embedding copy on each stage).")

RAND = {"type": "random"}


def dump(op: str, name: str, desc: str, axes: dict, inputs: dict,
         outputs: dict, reference: str, uuid: str, wl_axes: dict,
         wl_inputs: dict) -> None:
    d = OUT / op
    d.mkdir(parents=True, exist_ok=True)
    (d / "definition.json").write_text(json.dumps({
        "name": name,
        "description": desc + " " + TAG,
        "axes": axes,
        "inputs": inputs,
        "outputs": outputs,
        "reference": reference,
        "hf_id": None,
    }, indent=1, ensure_ascii=False) + "\n")
    (d / "reference.py").write_text(reference)
    (d / "workload.jsonl").write_text(json.dumps(
        {"uuid": uuid, "axes": wl_axes, "inputs": wl_inputs}) + "\n")
    (d / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")


N_AXIS = {"N": {"type": "var", "description": "flattened element count"}}

# ---------------------------------------------------------------- grad_add
GRAD_ADD_REF = "import torch\n\ndef run(main_grad, grad):\n    return main_grad + grad\n"
GRAD_ADD_DIMS = [
    ("embed_18362x2560", 47006720), ("embed_36724x2560", 94013440),
    ("fc1_3200x2560", 8192000), ("fc1_6400x2560", 16384000),
    ("fc2_2560x1600", 4096000), ("fc2_2560x3200", 8192000),
    ("norm_2560", 2560), ("o_2560x1280", 3276800), ("o_2560x640", 1638400),
    ("qkv_1536x2560", 3932160), ("qkv_768x2560", 1966080),
]
for name, n in GRAD_ADD_DIMS:
    dump(f"grad_add__{name}", "fm9g4b_grad_add",
         "DDP fp32 main-grad accumulation: out = main_grad + grad "
         "(fp32 += bf16, out-of-place equivalent of main_grad.add_(grad)). "
         "Production kernel: aten elementwise_kernel<512,4,add<float>> "
         "(non-vectorized due to mixed fp32/bf16 operands).",
         N_AXIS,
         {"main_grad": {"dtype": "float32", "shape": ["N"],
                        "description": "fp32 DDP main grad accumulator"},
          "grad": {"dtype": "bfloat16", "shape": ["N"],
                   "description": "bf16 microbatch grad"}},
         {"out": {"dtype": "float32", "shape": ["N"]}},
         GRAD_ADD_REF, name, {"N": n},
         {"main_grad": RAND, "grad": RAND})

# -------------------------------------------------------------- grad_scale
GRAD_SCALE_REF = ("import torch\n\ndef run(grad, scale):\n"
                  "    return grad * scale\n")
GRAD_SCALE_DIMS = [
    ("embed_18362x2560", 47006720), ("fc1_3200x2560", 8192000),
    ("fc2_2560x1600", 4096000), ("norm_2560", 2560),
    ("o_2560x640", 1638400), ("qkv_768x2560", 1966080),
]
for name, n in GRAD_SCALE_DIMS:
    dump(f"grad_scale__{name}", "fm9g4b_grad_scale",
         "Clip-grad scaling: out = grad * scale (fp32). Production kernel: "
         "apex multi_tensor_apply_kernel<ScaleFunctor<float,float>>",
         N_AXIS,
         {"grad": {"dtype": "float32", "shape": ["N"],
                   "description": "fp32 main grad"},
          "scale": {"dtype": "float32", "shape": None,
                    "description": "clip coefficient (~1e-3 observed)"}},
         {"out": {"dtype": "float32", "shape": ["N"]}},
         GRAD_SCALE_REF, name, {"N": n},
         {"grad": RAND, "scale": {"type": "scalar", "value": 0.001}})

# ------------------------------------------------------------- grad_l2norm
GRAD_L2_REF = ("import torch\n\ndef run(grad_flat):\n"
               "    return torch.linalg.vector_norm(grad_flat).reshape(1)\n")
GRAD_L2_DIMS = GRAD_SCALE_DIMS
for name, n in GRAD_L2_DIMS:
    dump(f"grad_l2norm__{name}", "fm9g4b_grad_l2norm",
         "Gradient L2 norm (per-tensor reduction unit): "
         "norm = sqrt(sum(x^2)) over one real fp32 param-grad tensor. "
         "Production: aten reduce_kernel + apex L2NormFunctor per-tensor list "
         "path. Return-style solution (scalar output).",
         N_AXIS,
         {"grad_flat": {"dtype": "float32", "shape": ["N"],
                        "description": "one fp32 param-grad tensor"}},
         {"norm": {"dtype": "float32", "shape": [1]}},
         GRAD_L2_REF, name, {"N": n}, {"grad_flat": RAND})

# --------------------------------------------------------------- grad_fill
# per-rank PP2 stage: 31 layers * 15897600 + tied embedding copy (47006720)
dump("grad_fill__buffer_tp4pp2", "fm9g4b_grad_fill",
     "Gradient-buffer reset/zeroing: out = value (fp32). Production: aten "
     "FillFunctor elementwise + driver memset. N is the PP2 per-rank buffer "
     "(31 layers + one tied-embedding copy); v1's TP4 (62-layer) and TP2 "
     "buffers no longer exist under TP4PP2.",
     N_AXIS,
     {"buffer": {"dtype": "float32", "shape": ["N"],
                 "description": "existing fp32 buffer (values unused)"},
      "value": {"dtype": "float32", "shape": None,
                "description": "fill value (0.0 in production)"}},
     {"out": {"dtype": "float32", "shape": ["N"]}},
     "import torch\n\ndef run(buffer, value):\n"
     "    return torch.full_like(buffer, value)\n",
     "buffer_tp4pp2", {"N": 539834880},
     {"buffer": RAND, "value": {"type": "scalar", "value": 0.0}})

# ----------------------------------------------------------------- rmsnorm
RH_AXES = {"R": {"type": "var", "description": "token rows (seq x mbs)"},
           "H": {"type": "var", "description": "hidden size"}}
RMS_FWD_REF = '''import torch


def run(x, weight, eps):
    """jiuge_ops.rms_norm (reference backend): variance in FP32, normalized
    activations round to x.dtype before multiplying the weight."""
    xf = x.float()
    normalized = (
        x * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    ).to(x.dtype)
    return (normalized * weight).to(x.dtype)
'''
dump("rmsnorm_fwd__seq512_h2560", "fm9g4b_rmsnorm_fwd",
     "RMSNorm forward (R rows x H): y = (x/sqrt(mean(x^2)+eps))*w. Production: "
     "jiuge_ops eager reference backend (no TE on this stack) = square + mean "
     "+ rsqrt + mul + 2 casts, 5 kernels.",
     RH_AXES,
     {"x": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
            "description": "norm input"},
      "weight": {"dtype": "bfloat16", "shape": ["H"],
                 "description": "RMSNorm gamma"},
      "eps": {"dtype": "float32", "shape": None,
              "description": "1e-6"}},
     {"y": {"dtype": "bfloat16", "shape": ["R", "1", "H"]}},
     RMS_FWD_REF, "seq512_h2560", {"R": 512, "H": 2560},
     {"x": RAND, "weight": RAND, "eps": {"type": "scalar", "value": 1e-6}})

RMS_BWD_REF = '''import torch


def run(gy, xn, rstd, norm_weight):
    """RMSNorm VJP (Megatron/TE FusedRMSNormAffineFunction semantics):
      dgrad = rstd * (gy*w - xn * mean(xn*gy*w, dim=-1))
      wgrad = sum_rows(xn * gy)
    xn (normalized x) and rstd are the forward-saved tensors (rstd fp32).
    """
    gyf, xnf, rstdf, wf = (t.float() for t in (gy, xn, rstd, norm_weight))
    gyw = gyf * wf
    dgrad = rstdf * (gyw - xnf * (xnf * gyw).mean(-1, keepdim=True))
    wgrad = (xnf * gyf).sum(dim=(0, 1))
    return dgrad.to(gy.dtype), wgrad.to(gy.dtype)
'''
dump("rmsnorm_bwd__seq512_h2560", "fm9g4b_rmsnorm_bwd",
     "RMSNorm backward (R x H): two-stage reduction (per-row dx + dW rowsum) "
     "with fp32 rstd saved by the forward.",
     RH_AXES,
     {"gy": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
             "description": "grad of norm output"},
      "xn": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
             "description": "forward-saved normalized input x*rstd"},
      "rstd": {"dtype": "float32", "shape": ["R", "1", "1"],
               "description": "forward-saved positive reciprocal rms"},
      "norm_weight": {"dtype": "bfloat16", "shape": ["H"],
                      "description": "RMSNorm gamma"}},
     {"dgrad": {"dtype": "bfloat16", "shape": ["R", "1", "H"]},
      "wgrad": {"dtype": "bfloat16", "shape": ["H"]}},
     RMS_BWD_REF, "seq512_h2560", {"R": 512, "H": 2560},
     {"gy": RAND, "xn": RAND, "rstd": RAND, "norm_weight": RAND})

# ------------------------------------------------------------------ swiglu
RF_AXES = {"R": {"type": "var", "description": "token rows (seq x mbs)"},
           "F": {"type": "var", "description": "per-rank FFN hidden"}}
SW_FWD_REF = '''import torch


def run(gate, up):
    """SwiGLU forward (Megatron eager glu branch): silu(gate)*up, fp32
    internal for silu, single bf16 round on the result."""
    g = gate.float()
    return (g * torch.sigmoid(g) * up.float()).to(gate.dtype)
'''
SW_BWD_REF = '''import torch


def run(gy, gate, up):
    """SwiGLU VJP (packed gate+up GEMM dX semantics):
      dgrad_gate = gy * up * sig * (1 + gate*(1-sig)),  sig = sigmoid(gate)
      dgrad_up   = gy * gate * sig
    packed output = cat([dgrad_gate, dgrad_up], -1) as returned to the
    gate+up GEMM dX in production ([R,1,2F]).
    """
    gyf, g, u = (t.float() for t in (gy, gate, up))
    s = torch.sigmoid(g)
    dgrad_gate = gyf * u * s * (1 + g * (1 - s))
    dgrad_up = gyf * g * s
    return torch.cat([dgrad_gate, dgrad_up], dim=-1).to(gy.dtype)
'''
for f in (1600, 3200):
    dump(f"swiglu_fwd__seq512_f{f}", "fm9g4b_swiglu_fwd",
         "SwiGLU forward: silu(gate)*up over R x F (eager production path = "
         "sigmoid + mul + mul, 3 kernels).",
         RF_AXES,
         {"gate": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                   "description": "fc1 gate half"},
          "up": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                 "description": "fc1 up half"}},
         {"out": {"dtype": "bfloat16", "shape": ["R", "1", "F"]}},
         SW_FWD_REF, f"seq512_f{f}", {"R": 512, "F": f},
         {"gate": RAND, "up": RAND})
    dump(f"swiglu_bwd__seq512_f{f}", "fm9g4b_swiglu_bwd",
         "SwiGLU backward: packed dX = cat([dgate, dup], -1) over R x F.",
         RF_AXES,
         {"gy": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                 "description": "grad of swiglu output"},
          "gate": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                   "description": "forward-saved gate half"},
          "up": {"dtype": "bfloat16", "shape": ["R", "1", "F"],
                 "description": "forward-saved up half"}},
         {"out": {"dtype": "bfloat16", "shape": ["R", "1", "2 * F"]}},
         SW_BWD_REF, f"seq512_f{f}", {"R": 512, "F": f},
         {"gy": RAND, "gate": RAND, "up": RAND})

# --------------------------------------------------------------------- bda
BDA_XHS = {"x": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
                 "description": "sublayer output"},
           "residual": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
                        "description": "residual stream"},
           "scale": {"dtype": "float32", "shape": None,
                     "description": "1.4/sqrt(62)"}}
dump("bda_add__seq512_h2560", "fm9g4b_bda_add",
     "Bias-dropout-add site (dropout p=0): out = residual + x*scale, "
     "scale = scale_depth/sqrt(L) = 1.4/sqrt(62). Eager = mul + add "
     "(2 full passes); fused = 1 kernel with bitwise-identical double bf16 "
     "rounding. 2 sites x 31 layers x 16 microbatches x (fwd+recompute+bwd).",
     RH_AXES, BDA_XHS,
     {"out": {"dtype": "bfloat16", "shape": ["R", "1", "H"]}},
     "import torch\n\n\ndef run(x, residual, scale):\n"
     "    return residual + x * scale\n",
     "seq512_h2560", {"R": 512, "H": 2560},
     {"x": RAND, "residual": RAND,
      "scale": {"type": "scalar", "value": 1.4 / 62 ** 0.5}})

dump("bda_dxscale__seq512_h2560", "fm9g4b_bda_dxscale",
     "bda backward dx = grad * scale (bf16), bitwise-equal to eager "
     "`g * scale`; completes the fused bda autograd Function. Pure "
     "memory-bound, ~2.6 MB in + 2.6 MB out per call at PP2.",
     RH_AXES,
     {"grad": {"dtype": "bfloat16", "shape": ["R", "1", "H"],
               "description": "grad of bda output"},
      "scale": {"dtype": "float32", "shape": None,
                "description": "1.4/sqrt(62)"}},
     {"out": {"dtype": "bfloat16", "shape": ["R", "1", "H"]}},
     "import torch\n\n\ndef run(grad, scale):\n    return grad * scale\n",
     "seq512_h2560", {"R": 512, "H": 2560},
     {"grad": RAND, "scale": {"type": "scalar", "value": 1.4 / 62 ** 0.5}})

# --------------------------------------------------------------- msoftmax
MS_AXES = {"NH": {"type": "var", "description": "heads per rank (B=1)"},
           "S": {"type": "var", "description": "sequence length"}}
MS_FWD_REF = '''import torch


def run(scores):
    """Causal masked softmax forward (jiuge HFCompatibleAttention eager):
    masked_fill(triu) + F.softmax(fp32) + .to(bf16) = 3 kernels."""
    S = scores.shape[-1]
    mask = torch.triu(torch.ones(S, S, device=scores.device,
                                 dtype=torch.bool), diagonal=1)
    x = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    return torch.nn.functional.softmax(
        x, dim=-1, dtype=torch.float32).to(scores.dtype)
'''
MS_BWD_REF = '''import torch


def run(p, dp):
    """Softmax backward over the causal row: dS = P*(dP - rowsum(dP*P)).
    P comes from the fused forward, so masked (j>i) entries are already 0
    and their gradient is 0 by construction."""
    pf, dpf = p.float(), dp.float()
    return (pf * (dpf - (dpf * pf).sum(dim=-1, keepdim=True))).to(p.dtype)
'''
dump("msoftmax_fwd__tp4_10h512", "fm9g4b_masked_softmax_fwd",
     "Causal attention softmax forward over NH heads x S rows "
     "(TP4: 40 heads / 4 = 10 per rank).",
     MS_AXES,
     {"scores": {"dtype": "bfloat16", "shape": ["NH", "S", "S"],
                 "description": "q@k^T output (pre-scale folded)"}},
     {"p": {"dtype": "bfloat16", "shape": ["NH", "S", "S"]}},
     MS_FWD_REF, "tp4_10h512", {"NH": 10, "S": 512}, {"scores": RAND})

dump("msoftmax_bwd__tp4_10h512", "fm9g4b_masked_softmax_bwd",
     "Causal attention softmax backward over NH heads x S rows "
     "(TP4: 10 heads per rank); row-wise reduction reading P and dP.",
     MS_AXES,
     {"p": {"dtype": "bfloat16", "shape": ["NH", "S", "S"],
            "description": "softmax probabilities from the fused forward"},
      "dp": {"dtype": "bfloat16", "shape": ["NH", "S", "S"],
             "description": "grad of the softmax output"}},
     {"ds": {"dtype": "bfloat16", "shape": ["NH", "S", "S"]}},
     MS_BWD_REF, "tp4_10h512", {"NH": 10, "S": 512},
     {"p": RAND, "dp": RAND})

# --------------------------------------------------------------------- rope
RD_AXES = {"S": {"type": "var", "description": "sequence length"},
           "NH": {"type": "var", "description": "heads per rank (B=1)"},
           "D": {"type": "var", "description": "head dim"}}
ROPE_FWD_REF = '''import torch


def run(t, cos, sin):
    """RoPE forward, production chain bit-for-bit: t.float() -> fp32
    rotate_half + (t*cos + rot(t)*sin) -> single bf16 round.
    t: [NH, S, D] bf16; cos/sin: [S, D] fp32 (cos/sin of the rope freqs)."""
    x = t.float()
    D = t.shape[-1]
    half = D // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * cos + rot * sin).to(t.dtype)
'''
ROPE_BWD_REF = '''import torch


def run(dt, cos, sin):
    """RoPE backward = rotation by -theta: d = dt*cos + rotT(dt*sin), fp32
    internal with a single bf16 round (same contract as the forward)."""
    x = dt.float()
    D = dt.shape[-1]
    half = D // 2
    r = x * sin
    r1, r2 = r[..., :half], r[..., half:]
    rotT = torch.cat([r2, -r1], dim=-1)
    return (x * cos + rotT).to(dt.dtype)
'''
for kind, nh in (("q_tp4", 10), ("k_tp4", 1)):
    uuid = f"512x{nh}x64"
    for fam, ref, desc in (
        ("rope", ROPE_FWD_REF,
         "RoPE forward: rotate paired halves with fp32 cos/sin, bf16 in/out. "
         "Production eager chain is fp32 with a single bf16 round "
         "(rotate_half cat/neg + 2 muls + add = 4-5 kernels)."),
        ("rope_bwd", ROPE_BWD_REF,
         "RoPE backward (rotation by -theta): same bitwise-rounding contract "
         "as the forward."),
    ):
        dump(f"{fam}__{kind}_{uuid}", f"fm9g4b_{fam}",
             desc + f" TP4 heads/rank: NH={nh}.",
             RD_AXES,
             {"t" if fam == "rope" else "dt": {
                 "dtype": "bfloat16", "shape": ["NH", "S", "D"],
                 "description": "q or k tensor (bf16)"},
              "cos": {"dtype": "float32", "shape": ["S", "D"],
                      "description": "rope cos table"},
              "sin": {"dtype": "float32", "shape": ["S", "D"],
                      "description": "rope sin table"}},
             {"out": {"dtype": "bfloat16", "shape": ["NH", "S", "D"]}},
             ref, uuid, {"S": 512, "NH": nh, "D": 64},
             {("t" if fam == "rope" else "dt"): RAND,
              "cos": RAND, "sin": RAND})


def main() -> None:
    ops = sorted(p.name for p in OUT.iterdir() if p.is_dir())
    print(f"ops_src written: {len(ops)}")
    for op in ops:
        print("  ", op)


if __name__ == "__main__":
    main()
