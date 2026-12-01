"""bda: residual + x * scale (scaled_bias_dropout_add) as one vendored kernel.

Target is ``jiuge_training.model.scaled_bias_dropout_add``: model_provider looks
the factory up through module globals when it builds the layer spec, so patching
the module attribute reaches both the attention and the MLP insertion points.

Numerics: the eager expression is ``residual + dropout(x + bias) * scale`` with a
weak fp32 scalar, which rounds twice -- once for ``x * scale`` and once for the
residual sum.  The campaign kernel reproduces that double rounding exactly.

The backward pass needs no kernel: d_residual is the incoming gradient (the add
is linear) and d_x = grad * scale, which the campaign's ``bda_dxscale`` area
measured to be *slower* than the aten vectorised multiply, so it stays on aten.
"""
import torch
import torch.nn.functional as F

from .. import ext
from ..base import OpPatch, bump, Fallback

_M = 'jiuge_training.model'


class _BdaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, scale):
        out = torch.empty_like(residual)
        ext.bda_add(x, residual, scale, out)
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx, g):
        return g * ctx.scale, g, None


class Patch(OpPatch):
    name = 'bda'
    enable_key = 'bda'
    targets = [(_M, 'scaled_bias_dropout_add')]

    def wrap(self, orig, target):
        def scaled_bias_dropout_add(scale):
            factory = orig(scale)

            def factory_patched(training, fused):
                apply = factory(training, fused)

                def apply_patched(x_with_bias, residual, prob):
                    x, bias = x_with_bias
                    if bias is not None:
                        x = x + bias
                    if prob:
                        x = F.dropout(x, p=prob, training=training)
                    if (x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
                            and x.is_cuda and x.shape == residual.shape
                            and x.is_contiguous() and residual.is_contiguous()):
                        try:
                            out = _BdaFn.apply(x, residual, float(scale))
                        except Fallback:
                            pass
                        else:
                            bump('bda_fused')
                            return out
                    return apply(x_with_bias, residual, prob)

                return apply_patched

            return factory_patched

        return scaled_bias_dropout_add
