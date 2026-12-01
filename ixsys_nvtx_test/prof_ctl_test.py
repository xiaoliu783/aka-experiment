import torch
torch.cuda.init()
a = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
c = a @ b   # should NOT be traced (before profiler start)
torch.cuda.synchronize()
torch.cuda.profiler.start()
for i in range(2):
    torch.cuda.nvtx.range_push("WINDOW")
    c = a @ b
    torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
torch.cuda.profiler.stop()
c = a @ b   # should NOT be traced (after stop)
torch.cuda.synchronize()
print("OK")
