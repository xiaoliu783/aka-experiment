"""vocab_parallel_cross_entropy — torch.compile(mode="max-autotune") execution style.

Semantics identical to reference.py:
    out = F.cross_entropy(logits, targets, reduction="none")  (per-token loss)
run() is return-style: out = run(logits, targets), shape [B], dtype fp16.
"""
import torch


@torch.compile(mode="max-autotune", dynamic=False)
def _vocab_parallel_cross_entropy(logits, targets):
    return torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def run(logits, targets):
    return _vocab_parallel_cross_entropy(logits, targets)
