"""swiglu fwd+bwd: replace Megatron's eager glu (chunk + silu + mul) with the
vendored per-feature-width kernels.

Target is ``megatron.core.transformer.mlp.MLP.forward`` (class-level).  The
pinned MLP computes the gated activation with the ``glu`` closure:
``chunk(x, 2, -1) -> activation_func(x_glu) * x_linear``, which materialises two
contiguous halves and runs three kernels.  The vendored kernel consumes the
packed ``[.., 2F]`` fc1 output directly (row stride aware, no chunk/contiguous
materialisation), and its VJP returns the packed ``[.., 2F]`` gradient the fc1
GEMM's backward expects.

Numerics contract (identical to the campaign reference, which was written to
match this eager chain): fp32 internal silu, single bf16 round on the result for
the forward; the backward uses fp32 internals and one rounding per output.
"""
import torch

from .. import ext
from ..base import OpPatch, bump, Fallback

_MLP = 'megatron.core.transformer.mlp'


def _fusable(module, hidden_states, bias, per_token_scale):
    cfg = module.config
    return (bias is None and per_token_scale is None
            and cfg.gated_linear_unit
            and cfg.activation_func is torch.nn.functional.silu
            and not cfg.bias_activation_fusion
            and not cfg.use_te_activation_func
            and getattr(cfg, 'activation_func_clamp_value', None) is None
            and getattr(cfg, 'glu_linear_offset', 0.0) == 0.0
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda)


class _SwiGLU(torch.autograd.Function):
    """Packed [.., 2F] -> [.., F], preserving the caller's leading dims.

    The kernel reads gate from the first half of each packed row and up from the
    second half by row stride, so the fc1 output is never sliced or copied.
    """

    @staticmethod
    def forward(ctx, packed, ffn_width):
        lead = packed.shape[:-1]
        rows = packed.reshape(-1, 2 * ffn_width)
        rows = rows if rows.is_contiguous() else rows.contiguous()
        out = torch.empty((rows.shape[0], ffn_width), dtype=rows.dtype,
                          device=rows.device)
        ext.swiglu_fwd(rows, out)
        ctx.save_for_backward(rows)
        ctx.lead = lead
        return out.reshape(*lead, ffn_width)

    @staticmethod
    def backward(ctx, gy):
        (rows,) = ctx.saved_tensors
        gyc = gy.reshape(-1, gy.shape[-1])
        gyc = gyc if gyc.is_contiguous() else gyc.contiguous()
        out = torch.empty((gyc.shape[0], 2 * gyc.shape[1]), dtype=gyc.dtype,
                          device=gyc.device)
        ext.swiglu_bwd(gyc, rows, out)
        return out.reshape(*ctx.lead, 2 * gyc.shape[1]), None


class Patch(OpPatch):
    name = 'swiglu'
    enable_key = 'swiglu'
    targets = [(_MLP, 'MLP.forward')]

    def wrap(self, orig, target):
        def forward(self, hidden_states, per_token_scale=None, **kwargs):
            inter, bias = self.linear_fc1(hidden_states)
            if not _fusable(self, inter, bias, per_token_scale):
                # Inline eager continuation (never re-run fc1).
                if bias is not None:
                    inter = inter + bias
                a, b = torch.chunk(inter, 2, dim=-1)
                inter = self.config.activation_func(a) * b
                if per_token_scale is not None:
                    od = inter.dtype
                    inter = (inter * per_token_scale.unsqueeze(-1)).to(od)
                out, obias = self.linear_fc2(inter)
                return out, obias
            f = int(inter.shape[-1]) // 2
            try:
                inter = _SwiGLU.apply(inter, f)
            except Fallback:
                bump('swiglu_fallback')
                a, b = torch.chunk(inter, 2, dim=-1)
                inter = self.config.activation_func(a) * b
            else:
                bump('swiglu_fused')
            out, obias = self.linear_fc2(inter)
            return out, obias

        return forward
