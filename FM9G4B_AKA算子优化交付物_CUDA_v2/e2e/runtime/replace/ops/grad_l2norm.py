"""grad_l2norm: L2 norm of the whole clip list, in a handful of launches.

The pinned Megatron binds ``l2_norm_impl`` in ``clip_grads`` to a
multi-tensor L2 norm (Transformer Engine, or apex/local fallbacks) with the
``multi_tensor_applier(fn, noop, [tensor_list], per_tensor)`` convention.  The
contract is: return the norm of the *concatenation* of the shards as a 1-element
fp32 device tensor (plus the unused overflow flag), because the caller raises it
to ``norm_type`` and sums across the data- and model-parallel groups.

Why the campaign's per-dimension kernels are the wrong tool here: they are
single-tensor norms specialised to the isolated area's per-tensor baseline, but
the real clip list in this configuration holds 375-561 shards per step.  Driving
them one launch per shard (plus a stack/sum/sqrt) measured ~350 ms/iteration
*slower* than production's single fused multi-tensor pass.

So this module keeps the campaign's kernel contract (fp32 sum of squares, fp32
accumulation, exactly one host read's worth of device work) and changes the shape
of the launch: the extension takes the *whole list*, reads every shard in one
grid-strided sweep (shard pointers grouped by element count into a device-side
pointer table), and reduces the partial sums in a second launch.  That is two
launches per distinct shard size instead of one per shard.
"""
import torch

from .. import ext
from ..base import OpPatch, bump, Fallback

_CG = 'megatron.core.optimizer.clip_grads'


class Patch(OpPatch):
    name = 'grad_l2norm'
    enable_key = 'l2'
    targets = [(_CG, 'l2_norm_impl')]

    def wrap(self, orig, target):
        def l2_norm_impl(chunk_size, noop_flag, tensor_lists, per_tensor, *args):
            if (per_tensor or not isinstance(tensor_lists, list)
                    or len(tensor_lists) != 1 or noop_flag is None):
                bump('grad_l2_aten')
                return orig(chunk_size, noop_flag, tensor_lists, per_tensor, *args)
            shards = tensor_lists[0]
            for t in shards:
                if (not isinstance(t, torch.Tensor) or t.dtype != torch.float32
                        or not t.is_cuda or not t.is_contiguous()):
                    bump('grad_l2_aten')
                    return orig(chunk_size, noop_flag, tensor_lists,
                                per_tensor, *args)
            try:
                total = ext.l2_norm(shards)
            except Fallback:
                bump('grad_l2_aten')
                return orig(chunk_size, noop_flag, tensor_lists, per_tensor, *args)
            bump('grad_l2norm', len(shards))
            return total.reshape(1), None

        return l2_norm_impl
