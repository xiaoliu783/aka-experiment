import torch

def generate_inputs(axes_and_scalars, device):
    M = axes_and_scalars["M"]
    K = axes_and_scalars["K"]
    E = axes_and_scalars["E"]
    N = axes_and_scalars["N"]
    x = torch.randn((M, K), device=device, dtype=torch.float16)
    weights = torch.randn((E, N, K), device=device, dtype=torch.float16)
    # expert_ids must be valid expert indices in [0, E)
    expert_ids = torch.randint(0, E, (M,), device=device, dtype=torch.int64)
    return {"x": x, "weights": weights, "expert_ids": expert_ids}

def run(x, weights, expert_ids):
    # Grouped GEMM reference: each token is routed to one expert.
    out = torch.empty((x.shape[0], weights.shape[1]), device=x.device, dtype=x.dtype)
    for expert in range(weights.shape[0]):
        mask = expert_ids == expert
        if mask.any():
            out[mask] = x[mask].matmul(weights[expert].transpose(-2, -1))
    return out
