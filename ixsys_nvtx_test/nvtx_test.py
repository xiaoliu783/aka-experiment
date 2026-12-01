import torch, time
torch.cuda.init()
a = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16)
b = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16)
for i in range(3):
    torch.cuda.nvtx.range_push(f"FWD_iter{i}")
    c = a @ b
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push(f"BWD_iter{i}")
    c = c * 2
    torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
print("OK", c.float().mean().item())
