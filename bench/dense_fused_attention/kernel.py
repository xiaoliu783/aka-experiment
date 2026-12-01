"""dense_fused_attention — torch.compile(mode="max-autotune") execution style.

Semantics identical to reference.py:
    out = softmax(q @ k.T / sqrt(D)) @ v   (batched over [B, H])
run() is return-style: out = run(q, k, v), shape [B, H, S, D], dtype fp16.
"""
import math

import torch


@torch.compile(mode="max-autotune", dynamic=False)
def _attention(q, k, v):
    scale = 1.0 / math.sqrt(q.shape[-1])
    return torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1).matmul(v)


def run(q, k, v):
    return _attention(q, k, v)
