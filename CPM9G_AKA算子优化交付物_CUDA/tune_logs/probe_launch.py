import time, torch, triton, triton.language as tl

@triton.jit
def _fill(o_ptr, value, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.zeros((BLOCK,), dtype=tl.float32) + value
    if EVEN:
        tl.store(o_ptr + offs, v)
    else:
        tl.store(o_ptr + offs, v, mask=offs < n)

dev = 'cuda'
out = torch.empty(1, device=dev)
n = 1

def bench(fn, iters=2000):
    for _ in range(50): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

_fill[(1,)](out, 0.0, n, BLOCK=256, EVEN=False, num_warps=1)
torch.cuda.synchronize()
t_jit = bench(lambda: _fill[(1,)](out, 0.0, n, BLOCK=256, EVEN=False, num_warps=1))
t_aten = bench(lambda: out.fill_(0.0))
print(f'JITFunction path : {t_jit:.2f} us/launch')
print(f'aten fill_       : {t_aten:.2f} us/launch')

try:
    compiled = _fill.warmup(out, 0.0, n, BLOCK=256, EVEN=False, num_warps=1, grid=(1,))
    print('warmup ->', type(compiled).__name__)
    compiled._init_handles()
    runner = compiled[(1, 1, 1)]
    out.fill_(7.0)
    runner(out, 0.0, n)
    torch.cuda.synchronize()
    assert float(out.abs().max()) == 0.0, 'direct launch incorrect'
    t_direct = bench(lambda: compiled[(1, 1, 1)](out, 0.0, n))
    print(f'CompiledKernel[grid] path: {t_direct:.2f} us/launch  (correct)')
    r = compiled[(1, 1, 1)]
    t_bound = bench(lambda: r(out, 0.0, n))
    print(f'pre-bound runner : {t_bound:.2f} us/launch')
except Exception as e:
    import traceback; traceback.print_exc()
    print('CompiledKernel path FAILED:', e)

# what does the runner arg list need? try tensor vs data_ptr
try:
    import inspect
    src = inspect.getsource(type(compiled).__getitem__)
    print(src)
except Exception as e:
    print('no source:', e)

# medium shape sanity: correctness of pre-bound runner on 4096 elems
o2 = torch.randn(4096, device=dev)
c2 = _fill.warmup(o2, 0.0, 4096, BLOCK=256, EVEN=True, num_warps=1, grid=(16,))
c2._init_handles()
r2 = c2[(16, 1, 1)]
r2(o2, 0.0, 4096)
torch.cuda.synchronize()
print('4096-elem direct fill correct:', bool((o2 == 0).all().item()))
t2 = bench(lambda: r2(o2, 0.0, 4096))
print(f'4096 fill pre-bound: {t2:.2f} us/launch')
