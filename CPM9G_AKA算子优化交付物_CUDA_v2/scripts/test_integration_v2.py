#!/usr/bin/env python3
"""v2 replace 包集成测试 —— 符号绑定 + 数值正确性 + 回退路径。

在空闲 GPU 上运行（峰值显存 ~12GB，含生产尺寸张量）:
    cd /home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA_v2/scripts
    CUDA_VISIBLE_DEVICES=<idle> python3 test_integration_v2.py

覆盖:
  1. registry.apply()/unapply() 对 13 个 target 的绑定/还原
  2. add_ip / fill_ip / scale_ip / copy_ip / sgd_ip 数值（生产 7 个维度 + 未知维度回退）
  3. grad_l2norm 两段式 vs fp64 ground truth
  4. rmsnorm_bwd / rmsnorm_bwd_raw vs eager ground truth（bf16/fp32 rstd 两种输入）
  5. swiglu_bwd vs eager ground truth
  6. resid_rmsnorm Function: fwd vs ixte rms_pre_norm_residual_forward,
     bwd 梯度 vs ixte RMSNormResidualOrNotFunction
  7. ssb_ip 融合链 vs 生产舍入顺序 g*=coeff; m-=lr*g; model=bf16(m)（逐位）
  8. patch 后生产符号行为（FusedRMSNormAffineFunction fwd/bwd、l2_norm_impl、
     multi_tensor_scale_impl、_multi_tensor_copy_this_to_that）
"""
import sys

_MEG = '/usr/local/corex-4.3.0/lib64/python3/dist-packages'
if _MEG not in sys.path:
    sys.path.insert(0, _MEG)
sys.path.insert(0, '/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA_v2/scripts')

import torch  # noqa: E402

from replace import registry, base  # noqa: E402
from replace.ext import mod, PMAX  # noqa: E402

PASS = []
FAIL = []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)


DEV = 'cuda'
PROD_DIMS = [122572800, 29360128, 14680064, 12582912, 4194304, 4096]
ALL_DIMS = PROD_DIMS + [123457]          # 含一个未知维度走 generic fallback


def section(t):
    print(f"\n== {t} ==", flush=True)


# ---------------------------------------------------------------- 1. binding
section("1. registry apply/unapply 绑定")
orig_snapshot = {}
for op in registry.OPS:
    for tgt in op.targets:
        owner, attr, orig = base.resolve_target(*tgt)
        orig_snapshot[tgt] = orig
registry.apply(verbose=False, warmup=False)
bound_ok = True
for op in registry.OPS:
    for tgt in op.targets:
        owner, attr, _ = base.resolve_target(*tgt)
        cur = getattr(owner, attr)
        if attr == 'forward' and hasattr(owner, attr):
            cur = owner.__dict__.get(attr, cur)
        if cur is orig_snapshot[tgt]:
            bound_ok = False
            print(f"    not rebound: {tgt}")
check("apply: all targets rebound", bound_ok)
registry.unapply()
restored = all(getattr(base.resolve_target(*t)[0], t[1], None) is o
               or base.resolve_target(*t)[2] is o
               for t, o in orig_snapshot.items())
# resolve_target returns orig too; simpler: re-resolve and compare against snapshot
restored = True
for tgt, o in orig_snapshot.items():
    owner, attr, _ = base.resolve_target(*tgt)
    cur = owner.__dict__.get(attr, getattr(owner, attr, None))
    if cur is not o:
        restored = False
        print(f"    not restored: {tgt}")
check("unapply: all targets restored", restored)
registry.apply(verbose=False, warmup=True)   # 重新 apply 供后续测试
check("re-apply for subsequent tests", base._APPLIED)

# ---------------------------------------------------------------- 2. flat ops
section("2. add/fill/scale/copy/sgd 数值（生产维度 + generic）")
torch.manual_seed(0)
ok_add = ok_fill = ok_scale = ok_copy = ok_sgd = True
for n in ALL_DIMS:
    a32 = torch.randn(n, device=DEV) * 0.01
    b16 = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    ref = a32.clone().add_(b16)
    mod.add_ip(a32, b16)
    ok_add &= bool((a32 == ref).all())
    t = torch.randn(n, device=DEV)
    mod.fill_ip(t, 0.0)
    ok_fill &= bool((t == 0).all())
    s = torch.randn(n, device=DEV)
    ref_s = s.clone().mul_(0.37)
    mod.scale_ip(s, 0.37)
    ok_scale &= bool((s == ref_s).all())
    m32 = torch.randn(n, device=DEV)
    mb = torch.zeros(n, device=DEV, dtype=torch.bfloat16)
    mod.copy_ip(m32, mb)
    ok_copy &= bool((mb == m32.to(torch.bfloat16)).all())
    p = torch.randn(n, device=DEV)
    g = torch.randn(n, device=DEV)
    ref_p = p.clone().add_(g, alpha=-1e-5)
    mod.sgd_ip(p, g, 1e-5)
    ok_sgd &= bool((p == ref_p).all())
check("add_ip  fp32+=bf16 逐位", ok_add)
check("fill_ip zero 逐位", ok_fill)
check("scale_ip 逐位", ok_scale)
check("copy_ip fp32->bf16 RNE 逐位", ok_copy)
check("sgd_ip p-=lr*g 逐位", ok_sgd)

# ---------------------------------------------------------------- 3. l2norm
section("3. grad_l2norm vs fp64 ground truth")
torch.manual_seed(1)
grads = [torch.randn(29925 * 4096, device=DEV) * 0.01]
for _ in range(2):                       # 缩小层数，验证逻辑即可
    for shp in [(3072, 4096), (4096, 1024), (7168, 4096), (4096, 3584)]:
        grads.append(torch.randn(shp[0] * shp[1], device=DEV) * 0.01)
    grads.append(torch.randn(4096, device=DEV) * 0.01)
    grads.append(torch.randn(4096, device=DEV) * 0.01)
part = torch.zeros((len(grads), PMAX), device=DEV)
out = torch.zeros(1, device=DEV)
for i, g in enumerate(grads):
    mod.sqsum_row(g, part[i])
mod.l2_stage2(part, out, len(grads) * PMAX)
torch.cuda.synchronize()
# fp64 ground truth 在 host 端算（CoreX 设备端 fp64 不可靠，exp2 同为 host 方案）
acc = 0.0
for g in grads:
    acc += float((g.cpu().double() ** 2).sum())
gt = acc ** 0.5
ours = out.item()
rel = abs(ours - gt) / max(gt, 1e-30)
check("l2 两段式 vs fp64", rel < 1e-5 and gt > 0,
      f"rel={rel:.2e} ours={ours:.4f} gt={gt:.4f}")

# ---------------------------------------------------------------- 4. rmsnorm_bwd
section("4. rmsnorm_bwd / rmsnorm_bwd_raw vs eager")
torch.manual_seed(2)
R, H = 256, 4096
gy = torch.randn(R, 1, H, device=DEV, dtype=torch.bfloat16)
x = torch.randn(R, 1, H, device=DEV, dtype=torch.bfloat16)
inv = (torch.rand(R, device=DEV, dtype=torch.float32) + 0.5)
w = torch.randn(H, device=DEV, dtype=torch.bfloat16)

# eager ground truth (fp32 accumulate)
xn_f = x.float() * inv.view(-1, 1, 1)
gy_f = gy.float()
w_f = w.float()
dgrad_ref = (gy_f * w_f
             - xn_f * (gy_f * w_f * xn_f).mean(-1, keepdim=True)) * inv.view(-1, 1, 1)
wgrad_ref = (gy_f * xn_f).sum((0, 1))

dg = torch.empty_like(gy)
wg = torch.zeros(H, device=DEV, dtype=torch.float32)
mod.rmsnorm_bwd(gy, (x.float() * inv.view(-1, 1, 1)).to(torch.bfloat16),
                inv, w, dg, wg)
torch.cuda.synchronize()
e1 = (dg.float() - dgrad_ref).abs().max().item()
e2 = (wg - wgrad_ref).abs().max().item() / wgrad_ref.abs().max().item()
check("rmsnorm_bwd dgrad", e1 < 0.05, f"maxerr={e1:.5f}")
# xn 物化版输入被舍入到 bf16，wgrad 误差高于 raw 版属预期（生产走 raw 版）
check("rmsnorm_bwd wgrad", e2 < 5e-3, f"rel={e2:.2e}")

dg2 = torch.empty_like(gy)
wg2 = torch.zeros(H, device=DEV, dtype=torch.float32)
mod.rmsnorm_bwd_raw(gy, x, inv, w, dg2, wg2)
torch.cuda.synchronize()
e3 = (dg2.float() - dgrad_ref).abs().max().item()
e4 = (wg2 - wgrad_ref).abs().max().item() / wgrad_ref.abs().max().item()
check("rmsnorm_bwd_raw dgrad", e3 < 0.05, f"maxerr={e3:.5f}")
check("rmsnorm_bwd_raw wgrad", e4 < 1e-3, f"rel={e4:.2e}")

# ---------------------------------------------------------------- 5. swiglu_bwd
section("5. swiglu_bwd vs eager")
torch.manual_seed(3)
F = 3584
inp = torch.randn(S_ := 256, 1, 2 * F, device=DEV, dtype=torch.bfloat16)
gout = torch.randn(S_, 1, F, device=DEV, dtype=torch.bfloat16)
gate = inp[..., :F].float()
up = inp[..., F:].float()
g = gout.float()
sig = torch.sigmoid(gate)
silu = gate * sig
d_gate = g * up * (sig + gate * sig * (1 - sig))
d_up = g * silu
ref_bwd = torch.cat([d_gate, d_up], dim=-1)
out_bwd = torch.empty_like(inp)
# kernel 要求连续输入（生产 wrapper 里也先 .contiguous()）
mod.swiglu_bwd(gout.contiguous(), inp[..., :F].contiguous(),
               inp[..., F:].contiguous(), out_bwd)
torch.cuda.synchronize()
# bf16 输出：用相对误差（d_gate 量级可达几十，绝对阈值不合理）
e5 = (out_bwd.float() - ref_bwd).abs().max().item()
r5 = ((out_bwd.float() - ref_bwd).abs() / ref_bwd.abs().clamp(min=1.0)).max().item()
check("swiglu_bwd", r5 < 0.02, f"maxerr={e5:.5f} rel={r5:.2e}")

# ---------------------------------------------------------------- 6. resid_rmsnorm
section("6. resid_rmsnorm Function fwd/bwd vs ixte")
from replace.ops.resid_rmsnorm import _ResidRmsNormFused  # noqa: E402
from transformer_engine.pytorch import ixte_torch  # noqa: E402
from transformer_engine.pytorch.cpp_extensions.fused_rms_norm import (  # noqa: E402
    RMSNormResidualOrNotFunction)

torch.manual_seed(4)
eps = 1e-5
x = torch.randn(S_, 1, H, device=DEV, dtype=torch.bfloat16)
st = torch.randn(S_, 1, H, device=DEV, dtype=torch.bfloat16)
wn = torch.randn(H, device=DEV, dtype=torch.bfloat16)
o_ref, iv_ref, sum_ref = ixte_torch.rms_pre_norm_residual_forward(x, st, (H,), wn, eps)
normed = torch.empty_like(x)
sum_out = torch.empty_like(x)
mod.resid_rmsnorm(x, st, wn, eps, normed, sum_out)
torch.cuda.synchronize()
check("resid_rmsnorm sum 逐位", bool((sum_out == sum_ref).all()))
e6 = (normed.float() - o_ref.float()).abs().max().item()
check("resid_rmsnorm normed bf16-ULP", e6 <= 0.0625, f"maxerr={e6:.5f}")

x1 = x.clone().requires_grad_(True)
s1 = st.clone().requires_grad_(True)
w1 = wn.clone().requires_grad_(True)
n_ref2, sum_ref2 = RMSNormResidualOrNotFunction.apply(x1, w1, s1, (H,), eps, False, True)
g_n = torch.randn_like(n_ref2)
g_s = torch.randn_like(sum_ref2)
torch.autograd.backward([n_ref2, sum_ref2], [g_n, g_s])
x2 = x.clone().requires_grad_(True)
s2 = st.clone().requires_grad_(True)
w2 = wn.clone().requires_grad_(True)
n_ours, sum_ours = _ResidRmsNormFused.apply(x2, s2, w2, (H,), eps, False)
torch.autograd.backward([n_ours, sum_ours], [g_n, g_s])
dx = (x1.grad.float() - x2.grad.float()).abs().max().item()
ds = (s1.grad.float() - s2.grad.float()).abs().max().item()
dw = ((w1.grad.float() - w2.grad.float()).abs().max()
      / w1.grad.float().abs().max()).item()
check("resid_rmsnorm bwd d_x/d_s bf16-ULP", dx <= 0.0315 and ds <= 0.0315,
      f"dx={dx:.5f} ds={ds:.5f}")
check("resid_rmsnorm bwd d_w rel", dw < 0.01, f"rel={dw:.2e}")

# ---------------------------------------------------------------- 7. ssb 融合
section("7. ssb_ip vs 生产舍入顺序（逐位）")
torch.manual_seed(5)
ok_ssb = True
for n in ALL_DIMS:
    m = torch.randn(n, device=DEV)
    g7 = torch.randn(n, device=DEV)
    bo = torch.zeros(n, device=DEV, dtype=torch.bfloat16)
    lr, coeff = 1e-5, 0.37
    g_ref = g7.clone().mul_(coeff)
    m_ref = m.clone().add_(g_ref, alpha=-lr)
    bo_ref = m_ref.to(torch.bfloat16)
    mod.ssb_ip(m, g7, lr, coeff, bo)
    torch.cuda.synchronize()
    ok_ssb &= bool((m == m_ref).all() and (bo == bo_ref).all())
check("ssb_ip master+bf16 逐位", ok_ssb)

# ---------------------------------------------------------------- 8. patched 生产符号
section("8. patch 后生产符号行为")
from megatron.core.optimizer import clip_grads as _cg  # noqa: E402
from megatron.core.optimizer import optimizer as _opt  # noqa: E402

# l2_norm_impl (patched) —— multi_tensor_applier 调用约定
g8 = [torch.randn(4096, device=DEV), torch.randn(12582912, device=DEV)]
noop8 = torch.zeros(1, dtype=torch.int32, device=DEV)
out8, _ = _cg.l2_norm_impl(65536, noop8, [g8], False, 2.0)
v = out8.item()
gt8 = (float((g8[0].cpu().double() ** 2).sum())
       + float((g8[1].cpu().double() ** 2).sum())) ** 0.5
check("patched l2_norm_impl", abs(v - gt8) / gt8 < 1e-5, f"v={v:.4f} gt={gt8:.4f}")

# multi_tensor_scale_impl (patched, scale path)
src = [torch.randn(4096, device=DEV)]
ref8 = src[0].clone().mul_(0.5)
_cg.multi_tensor_scale_impl(65536, torch.zeros(1, dtype=torch.int32, device=DEV),
                            [src, src], 0.5)
check("patched multi_tensor_scale scale 逐位", bool((src[0] == ref8).all()))

# _multi_tensor_copy_this_to_that (patched copy path)
a8 = [torch.randn(4096, device=DEV), torch.randn(4194304, device=DEV)]
b8 = [torch.zeros(4096, device=DEV, dtype=torch.bfloat16),
      torch.zeros(4194304, device=DEV, dtype=torch.bfloat16)]
_opt._multi_tensor_copy_this_to_that(a8, b8)
ok8 = all((bb == aa.to(torch.bfloat16)).all().item() for aa, bb in zip(a8, b8))
check("patched _multi_tensor_copy_this_to_that 逐位", ok8)
check("copy_cast counter fired", base.COUNTERS.get('copy_cast_calls', 0) > 0,
      f"copy_cast_calls={base.COUNTERS.get('copy_cast_calls', 0)}")

# TE FusedRMSNormAffineFunction patched fwd/bwd
from transformer_engine.pytorch.cpp_extensions.fused_rms_norm import (  # noqa: E402
    FusedRMSNormAffineFunction)
xa = torch.randn(S_, 1, H, device=DEV, dtype=torch.bfloat16, requires_grad=True)
wa = torch.randn(H, device=DEV, dtype=torch.bfloat16, requires_grad=True)
oa = FusedRMSNormAffineFunction.apply(xa, wa, (H,), eps, False, True)
ga = torch.randn_like(oa)
oa.backward(ga)
check("patched TE rmsnorm fwd/bwd finite",
      bool(torch.isfinite(xa.grad.float()).all() and torch.isfinite(wa.grad.float()).all()))
check("rmsnorm counter fired", base.COUNTERS.get('rmsnorm_calls', 0) > 0,
      f"rmsnorm_calls={base.COUNTERS.get('rmsnorm_calls', 0)}")

registry.unapply()

# ---------------------------------------------------------------- summary
section("总结")
print(f"PASS {len(PASS)} / FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
print("ALL OK")
