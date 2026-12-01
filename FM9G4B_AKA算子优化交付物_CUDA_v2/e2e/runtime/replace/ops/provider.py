"""provider: strip the FP32 q/k cast that FM9G's attention subclass applies.

``jiuge_training.model.model_provider`` builds ``FP32RotarySelfAttention`` for
``model_type == 'fm9g'``, whose only difference from Megatron's ``SelfAttention``
is ``return query.float(), key.float(), value``.  Production then runs rope in
fp32 and rounds once at the attention entry.

The fused rope kernel does the fp32 arithmetic internally with the same
rounding sequence, so the cast can be removed: q/k stay bf16 and the kernel
performs exactly the arithmetic the cast chain performed.  This is a necessary
prerequisite -- with the cast in place the rope patch sees fp32 tensors and
declines, so nothing is silently changed without it.

The patch wraps ``model_provider`` and post-processes the built module tree; it
records a global flag that the rope / attention patches require, so a failed
strip disables both (fail-safe, no silent numeric drift).
"""
import torch

from .. import ext
from ..base import OpPatch, bump

_M = 'jiuge_training.model'
_CAST_STRIPPED = {'on': False}


class Patch(OpPatch):
    name = 'provider'
    enable_key = None
    targets = [(_M, 'model_provider')]

    def wrap(self, orig, target):
        def model_provider(*args, **kwargs):
            model = orig(*args, **kwargs)
            base = None
            for mod in model.modules():
                cls = type(mod)
                if cls.__name__ == 'FP32RotarySelfAttention':
                    if base is None:
                        from megatron.core.transformer.attention import SelfAttention
                        base = SelfAttention.get_query_key_value_tensors
                    mod.get_query_key_value_tensors = base.__get__(mod, cls)
                    bump('cast_stripped')
            _CAST_STRIPPED['on'] = True
            return model

        return model_provider
