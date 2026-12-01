"""统一注册器：apply()/unapply()/report()。

替换关系一目了然——每个算子在 ops/<op>.py 顶部用 targets 声明要替换的生产符号，
这里只做三件事：resolve -> 存 orig -> setattr(op.wrap(orig))。

v2 新增算子（相对 exp2）：
  swiglu_bwd       —— TE SwiGLU 反向（CUDA kernel 替换闭源 ixte dswiglu）
  resid_rmsnorm    —— RMSNorm+residual 前向融合（CUDA kernel 替换 ixte residual fwd）
  ssb_fused        —— Gradient Scale+SGD+BF16 回写整条链融合（3 个 patch 协同）
"""
import torch

from .base import COUNTERS, ENABLE, _ORIG, resolve_target
from . import base

# 算子注册表：新增算子 = 在 ops/ 加一个文件 + 这里加一行 import
from .ops.grad_add import Patch as GradAdd
from .ops.sgd_update import Patch as SgdUpdate
from .ops.grad_fill import Patch as GradFill
from .ops.grad_scale_copy import Patch as GradScaleCopy, PatchCopyMTCTT
from .ops.grad_l2norm import Patch as GradL2Norm
from .ops.rmsnorm_bwd import PatchFwd as RmsFwd, PatchBwd as RmsBwd, warmup as _rms_warmup
from .ops.swiglu_bwd import Patch as SwigluBwd
from .ops.resid_rmsnorm import Patch as ResidRmsNorm
from .ops.ssb_fused import PatchClipNorm as SsbClip, PatchScaleCapture as SsbScale, \
    PatchSsbStep as SsbStep

OPS = [GradAdd(), SgdUpdate(), GradFill(), GradScaleCopy(), PatchCopyMTCTT(),
       GradL2Norm(),
       RmsFwd(), RmsBwd(), SwigluBwd(), ResidRmsNorm(),
       SsbClip(), SsbScale(), SsbStep()]


def apply(verbose=True, sites=None, warmup=True):
    """按注册表替换所有生产符号。pretrain() 前调一次。"""
    if base._APPLIED:
        return
    if sites is not None:
        ENABLE.update(sites)
    for op in OPS:
        if op.enable_key is not None and not ENABLE.get(op.enable_key, True):
            continue
        for target in op.targets:
            owner, attr, orig = resolve_target(*target)
            # 同一 target 可能被多个 op 叠加 patch（如 multi_tensor_scale_impl
            # 同时被 GradScaleCopy 和 SsbScale 包装）：只记录最原始的 orig，
            # unapply 才能还原到真正的生产实现。
            if target not in _ORIG:
                _ORIG[target] = (owner, attr, orig)
            setattr(owner, attr, op.wrap(orig, target))
        op.on_apply()
    base._APPLIED = True
    if warmup and torch.cuda.is_available():
        _rms_warmup()
    if verbose:
        patched = [f"{op.name} -> {t[1]}" for op in OPS for t in op.targets]
        print('[aka v2 replace] applied patches:', flush=True)
        for p in patched:
            print(f'    {p}', flush=True)
        print(f'    sites enabled: {[k for k, v in ENABLE.items() if v]}', flush=True)


def unapply():
    if not base._APPLIED:
        return
    for target, (owner, attr, orig) in _ORIG.items():
        setattr(owner, attr, orig)
    # 保留 _ORIG 条目：测试/调用方在 unapply 后仍需通过旧键访问原函数
    base._APPLIED = False


def report():
    lines = ['[aka v2 replace] patch hit counts:']
    for k in sorted(COUNTERS):
        lines.append(f'  {k:28s} {COUNTERS[k]}')
    return '\n'.join(lines)
