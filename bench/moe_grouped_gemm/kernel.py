"""moe_grouped_gemm — torch.compile(mode="max-autotune") execution style.

Semantics identical to reference.py: each token m is routed to expert
expert_ids[m] and out[m] = x[m] @ weights[expert_ids[m]].T.

The reference implements this as a per-expert masked loop with data-dependent
control flow (`if mask.any()`, boolean-mask assignment), which graph-breaks
under torch.compile. This formulation is the compile-clean equivalent:
gather each token's expert weight and run one batched matmul, so the whole
op is a single fused compiled graph.

run() is return-style: out = run(x, weights, expert_ids), shape [M, N], fp16.
"""
import torch


@torch.compile(mode="max-autotune", dynamic=False)
def _moe_grouped_gemm(x, weights, expert_ids):
    w = weights[expert_ids].transpose(1, 2)  # [M, N, K] -> [M, K, N]
    return torch.bmm(x.unsqueeze(1), w).squeeze(1)  # [M, 1, K] @ [M, K, N] -> [M, N]


def run(x, weights, expert_ids):
    return _moe_grouped_gemm(x, weights, expert_ids)
