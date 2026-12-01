"""grad_fill: zero the DDP grad buffer before the next iteration.

Target is the pinned Megatron's _ParamAndGradBuffer.reset.  The pinned version
zeroes grad_data *and* every tensor in extra_main_grads; the AKA-era
implementation returned after the first, which would drop the extra grads, so
both are reproduced here and only the main buffer write is routed to the
vendored fill kernel (dimension 539834880 for TP4 x PP2: 31 layers plus the tied
embedding copy each stage holds).
"""
import torch

from .. import ext
from ..base import OpPatch, bump, Fallback

_PB = 'megatron.core.distributed.param_and_grad_buffer'


class Patch(OpPatch):
    name = 'grad_fill'
    enable_key = 'fill'
    targets = [(_PB, '_ParamAndGradBuffer.reset')]

    def wrap(self, orig, target):
        def reset(self):
            gd = self.grad_data
            done = False
            if (gd is not None and gd.dtype == torch.float32
                    and gd.is_cuda and gd.is_contiguous()):
                try:
                    ext.fill_ip(gd, 0.0)
                    bump('grad_fill')
                    done = True
                except Fallback:
                    pass
            if not done:
                gd.zero_()
                bump('grad_fill_aten')
            for grad in self.extra_main_grads:
                grad.zero_()

        return reset
