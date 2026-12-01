import sys
sys.path.insert(0, '/home/zhouao/AKA/CPM9G_AKA算子优化交付物/scripts')
import torch
import aka_opt_kernels as A

A.apply(verbose=False)
import megatron.core.optimizer.clip_grads as cg
dev = 'cuda'
noop = torch.zeros(1, dtype=torch.int, device=dev)

for n in [4096, 264, 999999, 4194304]:
    mains = [torch.randn(n, device=dev)]
    models = [torch.zeros(n, device=dev, dtype=torch.bfloat16)]
    cg.multi_tensor_scale_impl(32*1024*1024, noop, [mains, models], 1.0)
    exp1 = mains[0].to(torch.bfloat16)
    ok1 = torch.equal(models[0], exp1)
    # mutate in place
    mains[0].mul_(3.0)
    cg.multi_tensor_scale_impl(32*1024*1024, noop, [mains, models], 1.0)
    exp2 = mains[0].to(torch.bfloat16)
    ok2 = torch.equal(models[0], exp2)
    # how far off is the relaunch?
    md = (models[0].float() - exp2.float()).abs()
    print(f"n={n:8d} first={ok1} relaunch={ok2} maxdiff={md.max().item():.4e} "
          f"nbad={(md>0).sum().item()}/{n}", flush=True)
    if not ok2:
        idx = (md > 0).nonzero()[:5].flatten().tolist()
        for i in idx:
            print(f"    [{i}] model={models[0][i].item():.6f} exp={exp2[i].item():.6f} "
                  f"main={mains[0][i].item():.6f}", flush=True)
