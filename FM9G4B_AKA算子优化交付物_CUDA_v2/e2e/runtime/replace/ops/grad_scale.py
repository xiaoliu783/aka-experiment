"""grad_scale: clip scaling (grads *= clip_coeff) and the fp32->bf16 copy that
DistributedOptimizer performs on the shard view.

Two bindings are wrapped, both with the
``multi_tensor_applier(fn, noop, [src_list, dst_list], scale)`` convention:
  * megatron.core.optimizer.clip_grads.multi_tensor_scale_impl   (clip)
  * megatron.core.optimizer.optimizer.multi_tensor_scale_impl    (optimizer side)
A binding that does not exist in the pinned checkout is skipped (optional).
"""
import torch

from .. import ext
from ..base import OpPatch, bump, Fallback

_CG = 'megatron.core.optimizer.clip_grads'
_OP = 'megatron.core.optimizer.optimizer'


class Patch(OpPatch):
    name = 'grad_scale'
    enable_key = 'scale'
    targets = [(_CG, 'multi_tensor_scale_impl'),
               (_OP, 'multi_tensor_scale_impl', True)]

    def wrap(self, orig, target):
        def multi_tensor_scale_impl(chunk_size, noop_flag, tensor_lists, scale):
            if len(tensor_lists) != 2:
                bump('grad_scale_aten')
                return orig(chunk_size, noop_flag, tensor_lists, scale)
            srcs, dsts = tensor_lists
            if len(srcs) != len(dsts) or not srcs:
                bump('grad_scale_aten')
                return orig(chunk_size, noop_flag, tensor_lists, scale)
            plan = []
            for s, d in zip(srcs, dsts):
                if (s.dtype != torch.float32 or not s.is_cuda
                        or not s.is_contiguous() or d.numel() != s.numel()):
                    bump('grad_scale_aten')
                    return orig(chunk_size, noop_flag, tensor_lists, scale)
                if s.data_ptr() == d.data_ptr() and d.is_contiguous():
                    plan.append((s, None))
                elif d.dtype == torch.float32 and d.is_contiguous():
                    plan.append((s, d))
                else:
                    bump('grad_scale_aten')
                    return orig(chunk_size, noop_flag, tensor_lists, scale)
            try:
                for s, d in plan:
                    if d is None:
                        ext.scale_ip(s, float(scale))
                    else:
                        ext.copy_ip(s, d)
                        if float(scale) != 1.0:
                            ext.scale_ip(d, float(scale))
            except Fallback:
                bump('grad_scale_aten')
                return orig(chunk_size, noop_flag, tensor_lists, scale)
            bump('grad_scale', len(plan))
            return None

        return multi_tensor_scale_impl
