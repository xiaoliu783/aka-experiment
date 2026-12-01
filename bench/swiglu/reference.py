import torch

def run(x, w_gate, w_up):
    gate = torch.matmul(x, w_gate.transpose(-2, -1))
    up = torch.matmul(x, w_up.transpose(-2, -1))
    return torch.nn.functional.silu(gate) * up
