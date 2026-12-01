import torch

def run(x, residual, weight):
    y = x + residual
    rms = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
    return y * rms * weight
