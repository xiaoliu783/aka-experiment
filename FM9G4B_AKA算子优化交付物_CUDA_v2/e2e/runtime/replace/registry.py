"""Patch registry: apply() / unapply() / report().

Every operator's replacement relationship is declared in its own ops/<op>.py via
``targets``; this module only resolves each target, stores the original and
installs the wrapped callable.  Optional targets (third tuple element True) that
do not exist in the pinned checkout are recorded as skipped instead of failing.
"""
import torch

from . import base
from .base import COUNTERS, ENABLE, _ORIG, resolve_target, SKIPPED

from .ops.grad_add import Patch as GradAdd
from .ops.grad_fill import Patch as GradFill
from .ops.grad_l2norm import Patch as GradL2Norm
from .ops.grad_scale import Patch as GradScale
from .ops.grad_l2norm import Patch as GradL2Norm
from .ops.rmsnorm import Patch as RmsNorm
from .ops.swiglu import Patch as SwiGLU
from .ops.provider import Patch as Provider
from .ops.bda_add import Patch as Bda
from .ops.rope import Patch as Rope
from .ops.attention import Patch as Attention

# NOTE on the two attention-side patches, measured against this stack:
#
#   * ``provider`` strips the FP32 q/k cast that FM9G's attention subclass
#     applies.  v1 could only do that because it paired the strip with a fused
#     RoPE whose *internals* stayed fp32 and rounded once at the end.  The
#     vendored rope kernel here needs a contiguous bf16 tensor, and Megatron
#     hands RoPE the strided ``[S, B, NH, D]`` view of the packed qkv GEMM, so
#     the fused rope declines -- and stripping the cast *without* it would move
#     RoPE to bf16 arithmetic.  The provider patch is therefore not applied:
#     q/k keep their production precision.
#
#   * ``attention`` needs contiguous bf16 q/k/v at the core-attention entry,
#     which the same strided views do not provide, so it declines on every call
#     (the fatal_mask check never even runs).  It stays registered but inert,
#     with an attn_fallback counter that proves it.
# NOTE on ``grad_l2norm``: production binds the multi-tensor L2 norm from
# Transformer Engine, which reduces *every* shard of the clip list in one fused
# launch.  The campaign's L2 kernels are per-dimension single-tensor norms (the
# isolated area measured them against a per-tensor baseline), so under the real
# clip list -- 375-561 shards per step here -- the replacement becomes that many
# launches plus a stack/sum/sqrt and measured ~350 ms/iteration slower than
# production.  ``ops/grad_l2norm.py`` is kept (with its counters) but the patch
# is not registered.
OPS = [Provider(), GradAdd(), GradFill(), GradScale(), GradL2Norm(),
       RmsNorm(), SwiGLU(), Bda(), Rope(), Attention()]


def apply(verbose=True, sites=None):
    """Install every registered replacement.  Call once before pretrain()."""
    if base._APPLIED:
        return
    if sites is not None:
        ENABLE.update(sites)
    for op in OPS:
        if op.enable_key is not None and not ENABLE.get(op.enable_key, True):
            continue
        for target in op.targets:
            module_path, qualname = target[0], target[1]
            optional = len(target) > 2 and bool(target[2])
            try:
                owner, attr, orig = resolve_target(module_path, qualname)
            except (ImportError, AttributeError) as exc:
                if optional:
                    SKIPPED.append((op.name, module_path, qualname, str(exc)))
                    continue
                raise
            if (module_path, qualname) not in _ORIG:
                _ORIG[(module_path, qualname)] = (owner, attr, orig)
            setattr(owner, attr, op.wrap(orig, (module_path, qualname)))
        op.on_apply()
    base._APPLIED = True
    if verbose:
        print('[aka v2 tp4pp2 replace] applied patches:', flush=True)
        for op in OPS:
            for t in op.targets:
                print('    %-14s -> %s.%s' % (op.name, t[0], t[1]), flush=True)
        print('    sites enabled: %s' % [k for k, v in ENABLE.items() if v],
              flush=True)
        if SKIPPED:
            print('    skipped optional targets: %s' % [s[2] for s in SKIPPED],
                  flush=True)


def unapply():
    if not base._APPLIED:
        return
    for target, (owner, attr, orig) in _ORIG.items():
        setattr(owner, attr, orig)
    base._APPLIED = False


def report():
    lines = ['[aka v2 tp4pp2 replace] patch hit counts:']
    for k in sorted(COUNTERS):
        lines.append('  %-28s %d' % (k, COUNTERS[k]))
    from . import ext
    lines.append('  vendored kernels loaded: %s' % ext.loaded())
    return '\n'.join(lines)
