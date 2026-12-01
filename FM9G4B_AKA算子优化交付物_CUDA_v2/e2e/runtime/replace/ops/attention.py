"""attention: fused causal mask + softmax (forward and backward).

Target is ``jiuge_training.model.HFCompatibleAttention.forward``.  Production
runs, per call:

    scores  = matmul(q, k^T) / sqrt(d)                        bf16, ixblas
    scores  = scores.masked_fill(triu_mask, finfo.min)         1 kernel
    p       = F.softmax(scores, -1, dtype=float32).to(q.dtype) 2 kernels
    context = matmul(p, v)

``repeat_interleave`` also materialises k and v to full head count (and sums
them back in the backward).  This patch keeps the GEMMs and the GQA broadcast,
and replaces the three-kernel mask+softmax stage with one launch of the fused
causal kernel (the mask is implicit in the row index, so the mask tensor is never
read) plus one launch for its backward.  The kernel's fp32 internal arithmetic and
single bf16 final rounding match ``softmax(..., dtype=float32).to(bf16)``.

Why it needs the cast strip: the kernel consumes bf16 scores, which only exist
once the ``FP32RotarySelfAttention`` overrides are removed (they return fp32 q/k).
With the cast in place, ``query.dtype`` is fp32 and this patch declines -- the
mask arithmetic also has to accept the fp32 mask view that ``train.py`` builds
once per step, so the causal check below compares shapes and dtypes rather than
requiring a particular storage layout.

Safety: the patch declines unless the mask really is the causal upper triangle
for this shape, dropout is zero, and the scores are bf16 with a contiguous last
dim.  The verdict is cached per (shape, device) and a non-causal mask permanently
disables the patch for that shape.
"""
import math
import os

import torch

from .. import ext
from ..base import OpPatch, bump, Fallback
from .provider import _CAST_STRIPPED

_M = 'jiuge_training.model'

_VERIFIED = {}
_NOTED = set()
_DEBUG_LOG = os.environ.get('AKA_DEBUG_LOG', '')


def _dbg(msg):
    if not _DEBUG_LOG:
        return
    try:
        with open(_DEBUG_LOG, 'a') as fh:
            fh.write('pid=%d %s\n' % (os.getpid(), msg))
    except OSError:
        pass


class _CausalSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        b, h, s, _ = scores.shape
        sc = scores if scores.is_contiguous() else scores.contiguous()
        flat = sc.reshape(b * h, s, s)
        p = torch.empty_like(flat)
        ext.msoftmax_fwd(flat, p)
        ctx.save_for_backward(p)
        ctx.shape = scores.shape
        return p.reshape(scores.shape)

    @staticmethod
    def backward(ctx, dp):
        (p,) = ctx.saved_tensors
        b, h, s, _ = ctx.shape
        dpc = dp if dp.is_contiguous() else dp.contiguous()
        ds = torch.empty_like(p)
        ext.msoftmax_bwd(p, dpc.reshape(b * h, s, s), ds)
        return ds.reshape(ctx.shape)


def _mask_is_causal(mask, scores_shape):
    """True iff `mask` broadcasts to the strict upper triangle of `scores_shape`.

    The producer in ``jiuge_training.train`` builds it once per step as
    ``torch.triu(ones((1, 1, S, S), bool), 1)`` -- leading broadcast dims, so the
    comparison is against the trailing two dims, not against the full shape.
    """
    key = (tuple(scores_shape), tuple(mask.shape), mask.device, mask.dtype)
    verdict = _VERIFIED.get(key)
    if verdict is None:
        s = scores_shape[-1]
        expected = torch.triu(torch.ones(s, s, device=mask.device,
                                         dtype=torch.bool), diagonal=1)
        lead_ok = all(d == 1 for d in mask.shape[:-2])
        tail = mask.reshape(-1, *mask.shape[-2:])
        verdict = (lead_ok and tuple(mask.shape[-2:]) == (s, s)
                   and all(bool(torch.equal(row, expected)) for row in tail))
        _VERIFIED[key] = verdict
        bump('mask_verified' if verdict else 'mask_not_causal')
    return verdict


class Patch(OpPatch):
    name = 'attention'
    enable_key = 'attn'
    targets = [(_M, 'HFCompatibleAttention.forward')]

    def wrap(self, orig, target):
        def forward(self, query, key, value, attention_mask, attn_mask_type=None,
                    attention_bias=None, packed_seq_params=None, **kwargs):
            usable = (
                _CAST_STRIPPED['on']
                and attention_bias is None and packed_seq_params is None
                and self.dropout == 0
                and query.dtype == torch.bfloat16 and query.is_cuda
                and query.dim() == 4 and key.dim() == 4 and value.dim() == 4
                and query.shape[-1] % 2 == 0
                and query.shape[1] % key.shape[1] == 0
                and query.stride(-1) == 1 and key.stride(-1) == 1
                and value.stride(-1) == 1
            )
            if not usable:
                if os.environ.get('AKA_DEBUG_SHAPES', '0') in ('1', 'true', 'yes'):
                    _k = ('attn', tuple(query.shape), query.dtype)
                    if _k not in _NOTED:
                        _NOTED.add(_k)
                        _dbg('[aka-debug] attn declined: q=%s %s str=%s '
                             'k=%s str=%s v=%s str=%s dropout=%s strip=%s'
                             % (tuple(query.shape), query.dtype, query.stride(),
                                tuple(key.shape), key.stride(),
                                tuple(value.shape), value.stride(),
                                self.dropout, _CAST_STRIPPED['on']))
                bump('attn_fallback')
                return orig(self, query, key, value, attention_mask,
                            attn_mask_type, attention_bias,
                            packed_seq_params, **kwargs)

            query, key = query.to(value.dtype), key.to(value.dtype)
            q, k, v = (t.permute(1, 2, 0, 3) for t in (query, key, value))
            repeats = q.shape[1] // k.shape[1]
            kx, vx = (k, v) if repeats == 1 else (
                k.repeat_interleave(repeats, dim=1),
                v.repeat_interleave(repeats, dim=1))
            scores = torch.matmul(q, kx.transpose(-1, -2)) / math.sqrt(q.shape[-1])

            mask = attention_mask
            if mask is None:
                mask = torch.triu(torch.ones(scores.shape[-2:],
                                             device=scores.device,
                                             dtype=torch.bool), diagonal=1)
            if not _mask_is_causal(mask, scores.shape):
                bump('attn_fallback')
                return orig(self, query, key, value, mask, attn_mask_type,
                            attention_bias, packed_seq_params, **kwargs)
            try:
                probabilities = _CausalSoftmax.apply(scores)
            except Fallback:
                bump('attn_fallback')
                return orig(self, query, key, value, mask, attn_mask_type,
                            attention_bias, packed_seq_params, **kwargs)
            bump('attn_fused')
            context = torch.matmul(probabilities, vx).permute(2, 0, 1, 3).contiguous()
            return context.flatten(2)

        return forward
