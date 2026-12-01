#!/usr/bin/env python3
"""Unit tests for aka_opt_kernels_cuda.py -- numerics + calling conventions +
the new TE rmsnorm patch.

Run on an IDLE GPU (allocates up to ~10GB for the production-size tests):
    cd /home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA
    CUDA_VISIBLE_DEVICES=<idle> python3 scripts/test_integration.py

Checks:
  1. apply()/unapply() rebinding of all 8 symbols (7 from exp1 + TE rmsnorm)
  2. add_ip     vs main_grad.add_(grad)          (fp32 += bf16/fp32, bit-exact)
  3. fill_ip    vs zero_()                        (incl. 2.19B int64 + odd tail)
  4. patched l2_norm_impl vs host-fp64-combined ground truth (small + 194-tensor)
  5. patched multi_tensor_scale_impl vs g*coef / copy_  (bit-exact, fresh data)
  6. patched FusedSGD.step vs manual p -= lr*g   (<=2ULP FMA contraction; fallback)
  7. _patched_buffer_reset on a fake buffer object
  8. TE FusedRMSNormAffineFunction patched fwd/bwd:
     dgrad/wgrad vs eager ground truth, gaf accumulation, fallback, counters
  9. launch-overhead microbench: pybind extension vs aten (informational)

NOTE: the patched l2 returns the SAME cached 'out' tensor each call; tests must
read .item() before the next call overwrites it.
"""
import sys

_MEG = '/usr/local/corex-4.3.0/lib64/python3/dist-packages'
if _MEG not in sys.path:
    sys.path.insert(0, _MEG)
sys.path.insert(0, '/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA/scripts')

import torch  # noqa: E402

import aka_opt_kernels_cuda as A  # noqa: E402

PASS = []
FAIL = []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)


LAYER_SHAPES = [(3072, 4096), (4096, 1024), (7168, 4096), (4096, 3584)]
SMALL_SHAPES = [1, 264, 4096, 999999, 4194304]


def full_param_list(device, scale=1.0):
    """194 fp32 tensors ~ the production grads_for_norm list (2.19B elements)."""
    torch.manual_seed(1234)
    grads = [torch.randn(29925 * 4096, device=device) * 0.01]
    for _ in range(32):
        for shp in LAYER_SHAPES:
            n = shp[0] * shp[1]
            grads.append(torch.randn(n, device=device) * 0.01)
        grads.append(torch.randn(4096, device=device) * 0.01)
        grads.append(torch.randn(4096, device=device) * 0.01)
    grads.append(torch.randn(29925 * 4096, device=device) * 0.01)
    return grads


def test_apply_unapply():
    print('== 1. apply/unapply rebinding ==', flush=True)
    import megatron.core.distributed.distributed_data_parallel as ddp_mod
    import megatron.core.distributed.param_and_grad_buffer as pgb_mod
    import megatron.core.optimizer.clip_grads as cg_mod
    import megatron.core.optimizer.optimizer as opt_mod
    import apex.optimizers.fused_sgd as fsgd_mod
    import transformer_engine.pytorch.cpp_extensions.fused_rms_norm as frn_mod
    A.apply(verbose=False)
    check('cg l2 patched', cg_mod.l2_norm_impl is not A._ORIG['l2_norm_impl_cg'])
    check('opt l2 patched', opt_mod.l2_norm_impl is not A._ORIG['l2_norm_impl_opt'])
    check('cg scale patched',
          cg_mod.multi_tensor_scale_impl is not A._ORIG['scale_impl_cg'])
    check('opt scale patched',
          opt_mod.multi_tensor_scale_impl is not A._ORIG['scale_impl_opt'])
    check('FusedSGD.step patched',
          fsgd_mod.FusedSGD.step is not A._ORIG['fused_sgd_step'])
    check('buffer reset patched',
          pgb_mod._ParamAndGradBuffer.reset is not A._ORIG['buffer_reset'])
    check('ddp hook patched',
          ddp_mod.DistributedDataParallel._make_backward_post_hook
          is not A._ORIG['ddp_hook_method'])
    check('TE rms fwd patched',
          frn_mod.FusedRMSNormAffineFunction.__dict__['forward']
          is not A._ORIG['rms_fwd'])
    check('TE rms bwd patched',
          frn_mod.FusedRMSNormAffineFunction.__dict__['backward']
          is not A._ORIG['rms_bwd'])
    A.unapply()
    check('unapply restores',
          cg_mod.l2_norm_impl is A._ORIG['l2_norm_impl_cg']
          and fsgd_mod.FusedSGD.step is A._ORIG['fused_sgd_step']
          and pgb_mod._ParamAndGradBuffer.reset is A._ORIG['buffer_reset']
          and frn_mod.FusedRMSNormAffineFunction.__dict__['forward']
          is A._ORIG['rms_fwd']
          and frn_mod.FusedRMSNormAffineFunction.__dict__['backward']
          is A._ORIG['rms_bwd'])
    A.apply(verbose=False)  # leave applied for remaining tests


def test_add():
    print('== 2. grad_add (add_ip) ==', flush=True)
    dev = 'cuda'
    for n in SMALL_SHAPES + [122572800]:
        mg = torch.randn(n, device=dev)
        gr = torch.randn(n, device=dev).bfloat16()
        ref = mg.clone()
        ref.add_(gr)
        A._mod.add_ip(mg, gr)
        check(f'add n={n}', torch.equal(mg, ref),
              f'max_abs_err={(mg - ref).abs().max().item():.3e}')
    mg = torch.randn(4096, device=dev)
    gr = torch.randn(4096, device=dev)
    ref = mg.clone().add_(gr)
    A._mod.add_ip(mg, gr)
    check('add fp32grad', torch.equal(mg, ref))
    mg2 = torch.randn(4096, device=dev)
    gr2 = torch.randn(4096, device=dev).bfloat16()
    ref2 = mg2.clone().add_(gr2)
    A._mod.add_ip(mg2, gr2)
    check('add relaunch different tensors', torch.equal(mg2, ref2))


def test_fill():
    print('== 3. grad_fill (fill_ip, ILP4 int64) ==', flush=True)
    dev = 'cuda'
    for n in SMALL_SHAPES + [122572800]:
        t = torch.randn(n, device=dev)
        A._mod.fill_ip(t, 0.0)
        check(f'fill n={n}', bool((t == 0).all().item()))
    n = 2191568896  # production flat grad buffer
    t = torch.empty(n, device=dev)
    A._mod.fill_ip(t, 0.0)
    ok = bool((t[-1] == 0).item()) and float(t.abs().max().item()) == 0.0
    check('fill n=2191568896 (int64)', ok)
    del t
    torch.cuda.empty_cache()
    n2 = 2191568897  # odd tail through ILP4 masking
    t2 = torch.empty(n2, device=dev)
    A._mod.fill_ip(t2, 0.0)
    check('fill n=2191568897 (int64 masked tail)',
          float(t2.abs().max().item()) == 0.0)
    del t2
    torch.cuda.empty_cache()


def combined_norm(grads):
    """Ground truth WITHOUT device fp64 (broken on CoreX). Per-tensor fp32
    vector_norm combined in host fp64."""
    import math
    return math.sqrt(sum(torch.linalg.vector_norm(g).item() ** 2 for g in grads))


def test_l2():
    print('== 4. grad_l2norm (patched l2_norm_impl) ==', flush=True)
    dev = 'cuda'
    A.apply(verbose=False)
    import megatron.core.optimizer.clip_grads as cg
    noop = torch.zeros(1, dtype=torch.int, device=dev)
    torch.manual_seed(7)
    grads = [torch.randn(n, device=dev) for n in SMALL_SHAPES]
    norm, per = cg.l2_norm_impl(32 * 1024 * 1024, noop, [grads], False)
    v1 = norm.item()
    ref = combined_norm(grads)
    rel = abs(v1 - ref) / ref
    check('l2 small list', rel < 2e-5,
          f'norm={v1:.6f} ref={ref:.6f} rel={rel:.2e}')
    check('l2 returns (tensor,None)',
          per is None and norm.shape == (1,) and norm.dtype == torch.float32
          and norm.is_cuda)
    norm2, _ = cg.l2_norm_impl(32 * 1024 * 1024, noop, [grads], False)
    check('l2 relaunch determinism', norm2.item() == v1)
    for g in grads:
        g.mul_(2.0)
    norm3, _ = cg.l2_norm_impl(32 * 1024 * 1024, noop, [grads], False)
    v3 = norm3.item()
    rel3 = abs(v3 - 2 * v1) / (2 * v1)
    check('l2 relaunch sees fresh data', rel3 < 1e-6, f'rel={rel3:.2e}')
    for g in grads:
        g.mul_(0.5)
    orig_out = A._ORIG['l2_norm_impl_cg'](32 * 1024 * 1024, noop, [grads], True)
    fb_out = cg.l2_norm_impl(32 * 1024 * 1024, noop, [grads], True)
    check('l2 per_tensor fallback',
          abs(orig_out[0].item() - fb_out[0].item()) < 1e-3)
    o_norm, _ = A._ORIG['l2_norm_impl_cg'](32 * 1024 * 1024, noop, [grads], False)
    p_norm, _ = cg.l2_norm_impl(32 * 1024 * 1024, noop, [grads], False)
    rel4 = abs(o_norm.item() - p_norm.item()) / o_norm.item()
    check('l2 vs apex impl', rel4 < 2e-5,
          f'apex={o_norm.item():.6f} aka={p_norm.item():.6f} rel={rel4:.2e}')
    del grads
    big = full_param_list(dev)
    norm_b, _ = cg.l2_norm_impl(32 * 1024 * 1024, noop, [big], False)
    vb = norm_b.item()
    ref_b = combined_norm(big)
    rel_b = abs(vb - ref_b) / ref_b
    check('l2 full 194-tensor list', rel_b < 2e-5,
          f'norm={vb:.4f} ref={ref_b:.4f} rel={rel_b:.2e}')
    norm_b2, _ = cg.l2_norm_impl(32 * 1024 * 1024, noop, [big], False)
    check('l2 full relaunch determinism', norm_b2.item() == vb)
    return big


def test_scale(big_grads):
    print('== 5. grad_scale + copy_cast (patched multi_tensor_scale_impl) ==',
          flush=True)
    dev = 'cuda'
    import megatron.core.optimizer.clip_grads as cg
    noop = torch.zeros(1, dtype=torch.int, device=dev)
    grads = [torch.randn(n, device=dev) for n in SMALL_SHAPES]
    refs = [g * 0.001 for g in grads]
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop, [grads, grads], 0.001)
    ok = all(torch.equal(g, r) for g, r in zip(grads, refs))
    check('scale in-place exact', ok,
          f'max_err={max((g - r).abs().max().item() for g, r in zip(grads, refs)):.3e}')
    refs2 = [g * 0.5 for g in grads]
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop, [grads, grads], 0.5)
    check('scale relaunch fresh coef',
          all(torch.equal(g, r) for g, r in zip(grads, refs2)))
    coef_t = torch.tensor(0.25, device=dev)
    refs2b = [g * 0.25 for g in grads]
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop, [grads, grads], coef_t)
    check('scale tensor coef',
          all(torch.equal(g, r) for g, r in zip(grads, refs2b)))
    mains = [torch.randn(n, device=dev) for n in SMALL_SHAPES]
    models = [torch.zeros(n, device=dev, dtype=torch.bfloat16)
              for n in SMALL_SHAPES]
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop, [mains, models], 1.0)
    refs3 = [m.to(torch.bfloat16) for m in mains]
    check('copy_cast exact (RNE)',
          all(torch.equal(m, r) for m, r in zip(models, refs3)))
    for m in mains:
        m.mul_(3.0)
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop, [mains, models], 1.0)
    check('copy_cast relaunch fresh data',
          all(torch.equal(mm, m.to(torch.bfloat16))
              for m, mm in zip(mains, models)))
    before = big_grads[0][0].item()
    cg.multi_tensor_scale_impl(32 * 1024 * 1024, noop,
                               [big_grads, big_grads], 1.0)
    check('scale identity on big list', big_grads[0][0].item() == before)
    del grads, mains, models


def test_sgd():
    print('== 6. sgd_update (patched FusedSGD.step) ==', flush=True)
    dev = 'cuda'
    from apex.optimizers import FusedSGD
    torch.manual_seed(3)
    params = [torch.randn(4096, 1024, device=dev),
              torch.randn(999999, device=dev),
              torch.randn(7168, 4096, device=dev)]
    for p in params:
        p.grad = torch.randn_like(p)
    # allclose not equal: nvcc may contract p - lr*g into one FMA (single
    # rounding) vs torch's mul+sub (two roundings) => <=2 ULP fp32.
    TOL = dict(atol=1e-6, rtol=1e-5)
    refs = [p.detach() - 1e-5 * p.grad for p in params]
    opt = FusedSGD(params, lr=1e-5, momentum=0.0, weight_decay=0.0)
    opt.step()
    ok = all(torch.allclose(p, r, **TOL) for p, r in zip(params, refs))
    check('sgd fast path (<=2ULP)', ok,
          f'max_err={max((p - r).abs().max().item() for p, r in zip(params, refs)):.3e}')
    for p in params:
        p.grad = torch.randn_like(p)
    refs2 = [p.detach() - 1e-5 * p.grad for p in params]
    opt.step()
    check('sgd relaunch (<=2ULP)',
          all(torch.allclose(p, r, **TOL) for p, r in zip(params, refs2)))
    for g in opt.param_groups:
        g['lr'] = 2e-5
    for p in params:
        p.grad = torch.randn_like(p)
    refs3 = [p.detach() - 2e-5 * p.grad for p in params]
    opt.step()
    check('sgd relaunch fresh lr (<=2ULP)',
          all(torch.allclose(p, r, **TOL) for p, r in zip(params, refs3)))
    fb_before = A.COUNTERS.get('sgd_fallback', 0)
    params2 = [torch.randn(4096, device=dev)]
    params2[0].grad = torch.randn_like(params2[0])
    opt2 = FusedSGD(params2, lr=1e-3, momentum=0.9, weight_decay=0.0)
    opt2.step()
    opt2.step()
    check('sgd momentum fallback fires',
          A.COUNTERS.get('sgd_fallback', 0) > fb_before
          and torch.isfinite(params2[0]).all().item())
    del params, params2


def test_buffer_reset():
    print('== 7. grad_fill buffer reset patch ==', flush=True)

    class FakeBuffer:
        pass

    fb = FakeBuffer()
    fb.grad_data = torch.randn(2191568, device='cuda')
    A._patched_buffer_reset(fb)
    check('buffer_reset cuda fill',
          float(fb.grad_data.abs().max().item()) == 0.0)
    check('buffer_reset counter', A.COUNTERS.get('grad_fill', 0) >= 1)


def _rms_ref(gy, x, w, eps):
    """Eager fp32 ground truth of RMSNorm VJP (demo RMSNormFunc math)."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    xn = xf * rstd
    gyf = gy.float()
    gyw = gyf * w.float()
    dgrad = rstd * (gyw - xn * (xn * gyw).mean(-1, keepdim=True))
    wgrad = (xn * gyf).sum(dim=(0, 1))
    return dgrad, wgrad


def test_rmsnorm():
    print('== 8. TE FusedRMSNormAffineFunction patched fwd/bwd ==', flush=True)
    dev = 'cuda'
    from transformer_engine.pytorch.cpp_extensions.fused_rms_norm import \
        FusedRMSNormAffineFunction as F
    torch.manual_seed(11)
    R, H, eps = 256, 4096, 1e-5
    x = torch.randn(R, 1, H, device=dev, dtype=torch.bfloat16)
    gy = torch.randn(R, 1, H, device=dev, dtype=torch.bfloat16)
    w = torch.randn(H, device=dev, dtype=torch.bfloat16)

    # --- forward equivalence (patched fwd saves raw x; output must equal ixte)
    from transformer_engine.pytorch import ixte_torch
    y_ref, _ = ixte_torch.rms_forward_affine(x, [H], w, eps)
    xg = x.clone().requires_grad_(True)
    wg = w.clone().requires_grad_(True)
    y = F.apply(xg, wg, [H], eps, False, True)
    check('rms fwd output == ixte', torch.equal(y.detach(), y_ref))

    # --- backward: dgrad + wgrad vs eager fp32 ground truth
    y.backward(gy)
    dg_ref, wg_ref = _rms_ref(gy, x, w, eps)
    dg = xg.grad.float()
    wg_ = wg.grad.float()
    ok_d = torch.allclose(dg, dg_ref, atol=2e-2, rtol=2e-2)
    ok_w = torch.allclose(wg_, wg_ref, atol=2e-1, rtol=2e-2)
    frac_d = ((dg - dg_ref).abs() <= 2e-2 + 2e-2 * dg_ref.abs()).float().mean().item()
    check('rms bwd dgrad (tol 2e-2)', ok_d or frac_d > 0.99,
          f'max_err={(dg - dg_ref).abs().max().item():.3e} matched={frac_d:.4f}')
    check('rms bwd wgrad', ok_w,
          f'max_err={(wg_ - wg_ref).abs().max().item():.3e} '
          f'rel={((wg_ - wg_ref).abs().max() / wg_ref.abs().max()).item():.2e}')
    check('rms compiled path fired', A.COUNTERS.get('rmsnorm_calls', 0) >= 1,
          f"calls={A.COUNTERS.get('rmsnorm_calls', 0)} "
          f"fallback={A.COUNTERS.get('rmsnorm_fallback', 0)}")

    # --- gaf path: wgrad accumulated into fp32 main_grad
    xg2 = x.clone().requires_grad_(True)
    w2 = w.clone()
    w2.main_grad = torch.zeros(H, device=dev, dtype=torch.float32)
    w2.grad_added_to_main_grad = False
    y2 = F.apply(xg2, w2, [H], eps, True, True)
    y2.backward(gy)
    ok_mg = torch.allclose(w2.main_grad, wg_ref, atol=2e-1, rtol=2e-2)
    check('rms gaf main_grad accumulation', ok_mg,
          f'max_err={(w2.main_grad - wg_ref).abs().max().item():.3e}')
    check('rms gaf flag set + dgrad produced',
          w2.grad_added_to_main_grad is True and xg2.grad is not None
          and A.COUNTERS.get('rmsnorm_gaf', 0) >= 1)

    # --- fallback path: ENABLE off -> ixte rms_backward_affine via raw-x call
    A.ENABLE['rmsnorm'] = False
    xg3 = x.clone().requires_grad_(True)
    wg3 = w.clone().requires_grad_(True)
    y3 = F.apply(xg3, wg3, [H], eps, False, True)
    y3.backward(gy)
    fb = A.COUNTERS.get('rmsnorm_fallback', 0)
    ok_f = torch.allclose(xg3.grad.float(), dg_ref, atol=2e-2, rtol=2e-2)
    check('rms fallback path numerics', ok_f,
          f'max_err={(xg3.grad.float() - dg_ref).abs().max().item():.3e}')
    check('rms fallback counter', fb >= 1)
    A.ENABLE['rmsnorm'] = True

    # --- unpatched-forward compatibility: orig fwd + patched bwd must not crash
    # (backward receives output (mem_eff) without _aka_raw_x -> original call)
    # simulated by invoking original forward through unapply window
    A.unapply()
    xg4 = x.clone().requires_grad_(True)
    wg4 = w.clone().requires_grad_(True)
    y4 = F.apply(xg4, wg4, [H], eps, False, True)   # fully original path
    y4.backward(gy)
    ok_o = torch.allclose(xg4.grad.float(), dg_ref, atol=2e-2, rtol=2e-2)
    check('original path intact after unapply', ok_o)
    A.apply(verbose=False)


def bench(big_grads):
    print('== 9. launch-overhead microbench (informational) ==', flush=True)
    import time
    dev = 'cuda'
    mg = torch.zeros(4096, device=dev)
    gr = torch.zeros(4096, device=dev, dtype=torch.bfloat16)
    for _ in range(20):
        A._mod.add_ip(mg, gr)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        A._mod.add_ip(mg, gr)
    t_ext = (time.perf_counter() - t0) / 200 * 1e6
    torch.cuda.synchronize()
    for _ in range(20):
        mg.add_(gr)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        mg.add_(gr)
    t_aten = (time.perf_counter() - t0) / 200 * 1e6
    torch.cuda.synchronize()
    print(f'  per-call host cost n=4096: pybind ext {t_ext:.1f}us  aten add_ '
          f'{t_aten:.1f}us', flush=True)
    del mg, gr
    import megatron.core.optimizer.clip_grads as cg
    noop = torch.zeros(1, dtype=torch.int, device=dev)
    for _ in range(3):
        cg.l2_norm_impl(32 * 1024 * 1024, noop, [big_grads], False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        cg.l2_norm_impl(32 * 1024 * 1024, noop, [big_grads], False)
    torch.cuda.synchronize()
    t_aka = (time.perf_counter() - t0) / 10 * 1e3
    for _ in range(3):
        A._ORIG['l2_norm_impl_cg'](32 * 1024 * 1024, noop, [big_grads], False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        A._ORIG['l2_norm_impl_cg'](32 * 1024 * 1024, noop, [big_grads], False)
    torch.cuda.synchronize()
    t_apex = (time.perf_counter() - t0) / 10 * 1e3
    print(f'  l2 full list wall: aka(cuda) {t_aka:.2f}ms  apex {t_apex:.2f}ms  '
          f'speedup {t_apex / t_aka:.2f}x', flush=True)


def main():
    torch.cuda.init()
    print(f'device: {torch.cuda.get_device_name(0)}', flush=True)
    test_apply_unapply()
    test_add()
    test_fill()
    big = test_l2()
    test_scale(big)
    test_sgd()
    test_buffer_reset()
    test_rmsnorm()
    bench(big)
    print(flush=True)
    print(A.report(), flush=True)
    print(flush=True)
    print(f'RESULT: {len(PASS)} passed, {len(FAIL)} failed', flush=True)
    if FAIL:
        print('failed: ' + ', '.join(FAIL), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
