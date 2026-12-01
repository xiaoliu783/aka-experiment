import torch

def generate_inputs(axes_and_scalars, device):
    B = axes_and_scalars["B"]
    V = axes_and_scalars["V"]
    logits = torch.randn((B, V), device=device, dtype=torch.float16)
    # targets must be valid class indices in [0, V)
    targets = torch.randint(0, V, (B,), device=device, dtype=torch.int64)
    return {"logits": logits, "targets": targets}

def run(logits, targets):
    return torch.nn.functional.cross_entropy(logits, targets, reduction="none")
