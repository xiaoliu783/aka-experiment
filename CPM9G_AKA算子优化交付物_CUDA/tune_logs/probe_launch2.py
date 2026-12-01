import time, torch, triton, triton.language as tl
from triton.runtime import driver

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
out = torch.randn(4096, device=dev)

def bench(fn, iters=3000):
    for _ in range(100): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

c = _fill.warmup(out, 0.0, 4096, BLOCK=256, EVEN=True, num_warps=1, grid=(16,))
c._init_handles()
r = c[(16, 1, 1)]
t_bound = bench(lambda: r(out, 0.0, 4096))
print(f'pre-bound runner      : {t_bound:.2f} us')

# ultra path: cache everything, call compiled.run directly
dev_idx = torch.cuda.current_device()
stream = driver.active.get_current_stream(dev_idx)
lm = c.launch_metadata((16, 1, 1), stream, out, 0.0, 4096)
print('launch_metadata =', lm)
run = c.run
fn_handle = c.function
pm = c.packed_metadata
out.fill_(9.0)
run(16, 1, 1, stream, fn_handle, pm, None, None, None, out, 0.0, 4096)
torch.cuda.synchronize()
assert bool((out == 0).all().item()), 'ultra path incorrect'
t_ultra = bench(lambda: run(16, 1, 1, stream, fn_handle, pm, None, None, None, out, 0.0, 4096))
print(f'ultra compiled.run    : {t_ultra:.2f} us  (correct)')

# ultra with data_ptr ints instead of tensors?
try:
    p = out.data_ptr()
    out.fill_(9.0)
    run(16, 1, 1, stream, fn_handle, pm, None, None, None, p, 0.0, 4096)
    torch.cuda.synchronize()
    print('raw data_ptr works:', bool((out == 0).all().item()))
    t_ptr = bench(lambda: run(16, 1, 1, stream, fn_handle, pm, None, None, None, p, 0.0, 4096))
    print(f'ultra + raw ptr       : {t_ptr:.2f} us')
except Exception as e:
    print('raw ptr failed:', repr(e))

# does stream change break it? (graph capture uses a different current stream)
s = torch.cuda.Stream()
out.fill_(9.0)
with torch.cuda.stream(s):
    st2 = driver.active.get_current_stream(dev_idx)
    run(16, 1, 1, st2, fn_handle, pm, None, None, None, out, 0.0, 4096)
torch.cuda.synchronize()
print('side-stream launch correct:', bool((out == 0).all().item()))

# cuda graph capture of the ultra path
out.fill_(9.0)
try:
    g = torch.cuda.CUDAGraph()
    gs = torch.cuda.Stream()
    gs.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(gs):
        run(16, 1, 1, driver.active.get_current_stream(dev_idx), fn_handle, pm, None, None, None, out, 0.0, 4096)
    torch.cuda.current_stream().wait_stream(gs)
    out.fill_(9.0)
    with torch.cuda.graph(g):
        st3 = driver.active.get_current_stream(dev_idx)
        run(16, 1, 1, st3, fn_handle, pm, None, None, None, out, 0.0, 4096)
    out.fill_(9.0)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    print('graph replay correct:', bool((out == 0).all().item()))
    t_replay = bench(lambda: g.replay(), iters=1000)
    print(f'graph replay (1 kernel): {t_replay:.2f} us')
except Exception as e:
    import traceback; traceback.print_exc()
    print('GRAPH CAPTURE FAILED:', repr(e))
