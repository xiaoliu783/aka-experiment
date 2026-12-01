"""rope: fused rotary embedding (forward + backward), stride aware.

Target is the binding *used by* ``megatron.core.transformer.attention`` -- that
module does ``from ..models.common.embeddings.rope_utils import
apply_rotary_pos_emb``, so patching the source module would have no effect.

Why this is the highest-value site, and why it needs the cast strip
------------------------------------------------------------------
FM9G's ``FP32RotarySelfAttention`` overrides ``get_query_key_value_tensors`` to
return ``query.float(), key.float(), value``.  Production therefore runs RoPE in
fp32 and rounds q/k once, at the attention entry.  v1 measured the chain that
this creates -- ``repeat_interleave`` materialisation, ``rotate_half`` concat,
cast round-trips -- as the largest non-GEMM cost in the model (its trace:
elementwise 20.6 s -> 4.4 s, reduce 2.7 s -> 0.42 s, i.e. 4.7x-6.4x on exactly
those families).  The ``provider`` patch removes the cast; this patch replaces
the fp32 eager chain with one kernel per direction whose *internal* arithmetic is
still fp32 with explicit per-operation rounding and a single bf16 round at the
end -- the same sequence of roundings as production.

Shape handling: Megatron passes the ``[S, B, NH, D]`` view of the packed qkv
GEMM, whose sequence stride is ``(NH_q + 2*NH_kv) * D``, not ``NH * D``.  The
kernel takes the input and output strides explicitly, so nothing is copied in
either direction -- that copy is what the campaign's contiguous-only kernel would
have needed, and why it declined on every training call (7936 declines in one
15-iteration run).
"""
import os

import torch

from .. import ext
from ..base import OpPatch, bump, Fallback
from .provider import _CAST_STRIPPED

_ATT = 'megatron.core.transformer.attention'
_FN = 'apply_rotary_pos_emb'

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


def _note_once(tag, t, freqs, config, cu_seqlens, mscale, mla):
    if os.environ.get('AKA_DEBUG_SHAPES', '0') not in ('1', 'true', 'yes'):
        return
    key = (tag, tuple(t.shape), t.dtype)
    if key in _NOTED:
        return
    _NOTED.add(key)
    _dbg('[aka-debug] %s declined: shape=%s dtype=%s contig=%s strides=%s '
         'freqs=%s mscale=%s cu_seqlens=%s interleaved=%s mla=%s strip=%s'
         % (tag, tuple(t.shape), t.dtype, t.is_contiguous(), t.stride(),
            tuple(freqs.shape), mscale, cu_seqlens,
            getattr(config, 'rotary_interleaved', None), mla,
            _CAST_STRIPPED['on']))


class _RopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, cos, sin):
        out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
        ext.rope_fwd(t, cos, sin, out)
        ctx.save_for_backward(cos, sin)
        return out

    @staticmethod
    def backward(ctx, gy):
        cos, sin = ctx.saved_tensors
        gc = gy if gy.stride(-1) == 1 else gy.contiguous()
        out = torch.empty(gc.shape, dtype=gc.dtype, device=gc.device)
        ext.rope_bwd(gc, cos, sin, out)
        return out, None, None


class Patch(OpPatch):
    name = 'rope'
    enable_key = 'rope'
    targets = [(_ATT, _FN)]

    def wrap(self, orig, target):
        def apply_rotary_pos_emb(t, freqs, config, cu_seqlens=None, mscale=1.0,
                                 cp_group=None, mla_rotary_interleaved=False):
            ok = (_CAST_STRIPPED['on']
                  and cu_seqlens is None and mscale == 1.0
                  and not getattr(config, 'rotary_interleaved', False)
                  and not mla_rotary_interleaved
                  and isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16
                  and t.is_cuda and t.dim() == 4 and t.shape[-1] % 2 == 0
                  and t.stride(-1) == 1
                  and freqs.dim() == 4 and freqs.shape[2] == 1
                  and freqs.dtype == torch.float32
                  and freqs.numel() == t.shape[0] * t.shape[-1])
            if not ok:
                _note_once('rope', t, freqs, config, cu_seqlens, mscale,
                           mla_rotary_interleaved)
                bump('rope_fallback')
                return orig(t, freqs, config, cu_seqlens, mscale, cp_group,
                            mla_rotary_interleaved)
            s_len, _, _, d = t.shape
            # cos/sin stay on the eager path so their values are bit-identical to
            # production's torch.cos/sin of the same freqs.
            cos = torch.cos(freqs).reshape(s_len, d).contiguous()
            sin = torch.sin(freqs).reshape(s_len, d).contiguous()
            try:
                out = _RopeFn.apply(t, cos, sin)
            except Fallback:
                bump('rope_fallback')
                return orig(t, freqs, config, cu_seqlens, mscale, cp_group,
                            mla_rotary_interleaved)
            bump('rope_fused')
            return out

        return apply_rotary_pos_emb
