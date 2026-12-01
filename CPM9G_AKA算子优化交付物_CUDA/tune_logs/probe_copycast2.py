import sys
sys.path.insert(0, '/home/zhouao/AKA/CPM9G_AKA算子优化交付物/scripts')
import torch
import aka_opt_kernels as A

A.apply(verbose=False)
import megatron.core.optimizer.clip_grads as cg
dev = 'cuda'
noop = torch.zeros(1, dtype=torch.int, device=dev)
SMALL_SHAPES = [1, 264, 4096, 999999, 4194304]

# replicate test_scale exactly: scale path first
grads = [torch.randn(n, device=dev) for n in SMALL_SHAPES]
cg.multi_tensor_scale_impl(32*1024*1024, noop, [grads, grads], 0.001)
cg.multi_tensor_scale_impl(32*1024*1024, noop, [grads, grads], 0.5)
coef_t = torch.tensor(0.25, device=dev)
cg.multi_tensor_scale_impl(32*1024*1024, noop, [grads, grads], coef_t)

# now the copy path
mains = [torch.randn(n, device=dev) for n in SMALL_SHAPES]
models = [torch.zeros(n, device=dev, dtype=torch.bfloat16) for n in SMALL_SHAPES]
cg.multi_tensor_scale_impl(32*1024*1024, noop, [mains, models], 1.0)
for i, (m, mm) in enumerate(zip(mains, models)):
    ok = torch.equal(mm, m.to(torch.bfloat16))
    print(f'first  n={SMALL_SHAPES[i]:8d} ok={ok}')

for m in mains:
    m.mul_(3.0)
cg.multi_tensor_scale_impl(32*1024*1024, noop, [mains, models], 1.0)
for i, (m, mm) in enumerate(zip(mains, models)):
    exp = m.to(torch.bfloat16)
    ok = torch.equal(mm, exp)
    nbad = (mm != exp).sum().item()
    print(f'relaunch n={SMALL_SHAPES[i]:8d} ok={ok} nbad={nbad}')
    if not ok and SMALL_SHAPES[i] < 100000:
        print('   model:', mm.flatten()[:8].tolist())
        print('   expct:', exp.flatten()[:8].tolist())
        print('   main :', m.flatten()[:8].tolist())
print('counters:', {k: v for k, v in A.COUNTERS.items() if 'scale' in k or 'copy' in k})
