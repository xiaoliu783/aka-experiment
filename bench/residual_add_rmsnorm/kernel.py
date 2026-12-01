"""residual_add_rmsnorm — torch.compile(mode="max-autotune") execution style.

Semantics identical to reference.py:
    y = x + residual; out = y * rsqrt(mean(y^2) + eps) * weight
run() is return-style: out = run(x, residual, weight), shape [M, N], dtype fp16.
"""
import torch


@torch.compile(mode="max-autotune", dynamic=False)
def _residual_add_rmsnorm(x, residual, weight):
    y = x + residual
    rms = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
    return y * rms * weight


def run(x, residual, weight):
    return _residual_add_rmsnorm(x, residual, weight)
