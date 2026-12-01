import time, torch, triton, triton.language as tl
from triton.runtime import driver

@triton.jit
def _add(m_ptr, g_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        m = tl.load(m_ptr + offs); g = tl.load(g_ptr + offs)
        tl.store(m_ptr + offs, m + g)
    else:
        mask = offs < n
        m = tl.load(m_ptr + offs, mask=mask, other=0.)
        g = tl.load(g_ptr + offs, mask=mask, other=0.)
        tl.store(m_ptr + offs, m + g, mask=mask)

dev='cuda'
mg = torch.randn(4096, device=dev); gr = torch.randn(4096, device=dev)

def bench(fn, iters=3000):
    for _ in range(100): fn()
    torch.cuda.synchronize()
    t0=time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter()-t0)/iters*1e6

c = _add.warmup(mg, gr, 4096, BLOCK=1024, EVEN=True, num_warps=16, grid=(4,))
c._init_handles()
run=c.run; fnh=c.function; pm=c.packed_metadata; dev_idx=torch.cuda.current_device()

# cached stream
stream_cached = driver.active.get_current_stream(dev_idx)
t_cached = bench(lambda: run(4,1,1, stream_cached, fnh, pm, None,None,None, mg, gr, 4096))
print(f'cached stream        : {t_cached:.2f} us')

# per-call stream fetch (driver)
def launch_drv():
    s = driver.active.get_current_stream(dev_idx)
    run(4,1,1, s, fnh, pm, None,None,None, mg, gr, 4096)
t_drv = bench(launch_drv)
print(f'driver stream / call : {t_drv:.2f} us')

# per-call stream fetch (torch)
def launch_torch():
    s = torch.cuda.current_stream().cuda_stream
    run(4,1,1, s, fnh, pm, None,None,None, mg, gr, 4096)
t_torch = bench(launch_torch)
print(f'torch stream / call  : {t_torch:.2f} us')

# correctness of per-call stream version
mg2 = torch.randn(4096, device=dev); ref = mg2 + gr
launch_torch.__globals__  # noop
mg.zero_(); mg.copy_(torch.zeros(4096,device=dev))
base = torch.randn(4096, device=dev)
mg.copy_(base); run(4,1,1, driver.active.get_current_stream(dev_idx), fnh, pm, None,None,None, mg, gr, 4096)
torch.cuda.synchronize()
print('add correct:', torch.allclose(mg, base+gr))

# does warmup+init work for a NON-even (masked) variant too?
cm = c  # same
mgc = torch.randn(5000, device=dev); grc = torch.randn(5000, device=dev)
c2 = _add.warmup(mgc, grc, 5000, BLOCK=1024, EVEN=False, num_warps=16, grid=(5,))
c2._init_handles()
basec = mgc.clone()
c2.run(5,1,1, driver.active.get_current_stream(dev_idx), c2.function, c2.packed_metadata, None,None,None, mgc, grc, 5000)
torch.cuda.synchronize()
print('masked add correct:', torch.allclose(mgc, basec+grc))
print('torch raw stream int type:', type(torch.cuda.current_stream().cuda_stream))
