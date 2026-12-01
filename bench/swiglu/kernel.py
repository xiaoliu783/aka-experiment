"""swiglu — torch.compile(mode="max-autotune") execution style.

Semantics identical to reference.py:
    out[m, n] = silu(x @ w_gate.T)[m, n] * (x @ w_up.T)[m, n]
run() is return-style: out = run(x, w_gate, w_up), shape [M, N], dtype fp16.
"""
import torch


@torch.compile(mode="max-autotune", dynamic=False)
def _swiglu(x, w_gate, w_up):
    gate = torch.matmul(x, w_gate.transpose(-2, -1))
    up = torch.matmul(x, w_up.transpose(-2, -1))
    return torch.nn.functional.silu(gate) * up


def run(x, w_gate, w_up):
    return _swiglu(x, w_gate, w_up)
