"""AKA experiment: fuse residual-add + RMSNorm via ixte rms_pre_norm_residual.

CPM9G real structure (TE spec, dense MLP): TransformerLayer's input_layernorm and
pre_mlp_layernorm are IdentityOp; both RMSNorms live INSIDE
TELayerNormColumnParallelLinear (linear_qkv / linear_fc1) via
FusedRMSNormAffineFunction (te linear.py:3763). Residual adds are the two bda sites.

Per layer the fused flow becomes:
    attn_out = self_attention(normed)              # qkv norm pre-computed upstream
    normed2, stream = fused_norm(stream, attn_out, fc1)   # bda add fused into fc1 norm
    mlp_out  = mlp(normed2)                        # fc1 norm pre-computed
    normed_next, stream = fused_norm(stream, mlp_out, next_qkv)  # mlp bda fused into
                                                                 # next layer qkv norm
Last layer: mlp bda add fused into the block's final_layernorm.

Monkeypatch points:
  - te LayerNormLinear.forward : `_aka_normed_override` skips the internal norm
  - TransformerBlock.forward   : deferred-stream layer loop (training path only;
                                 falls back to original for eval/recompute/cudagraph)
Counter: apply() returns dict; ["fused"] = fused add+norm sites executed.
Toggle:  AKA_RESID_RMSNORM_FUSE=0 disables (patch is a no-op).
"""
import os
import torch

_ENABLED = os.getenv("AKA_RESID_RMSNORM_FUSE", "1") == "1"
_COUNT = {"fused": 0, "fallback": 0}


def _norm_params(mod):
    """(weight, normalized_shape, eps, gaf) for TE RMSNorm or LayerNormLinear."""
    if hasattr(mod, "layer_norm_weight"):          # te LayerNormLinear
        w = mod.layer_norm_weight
        one_p = getattr(mod, "apply_layernorm_1p", False)
        gaf = getattr(mod, "fuse_wgrad_accumulation", False)
        shape, eps = mod.normalized_shape, mod.eps
    else:                                          # te RMSNorm (TENorm instance)
        w = mod.weight
        one_p = getattr(mod, "apply_layernorm_1p", False)
        gaf = getattr(mod, "fuse_wgrad_accumulation", False)
        shape, eps = mod.normalized_shape, mod.eps
    if one_p:
        w = w + 1
    return w, shape, eps, gaf


def apply():
    if not _ENABLED:
        return _COUNT
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.utils import make_viewless_tensor
    from megatron.core.transformer.identity_op import IdentityOp
    from transformer_engine.pytorch.linear import LayerNormLinear, Linear
    from transformer_engine.pytorch.cpp_extensions.fused_rms_norm import (
        RMSNormResidualOrNotFunction)

    def fused_norm(stream, x, norm_holder):
        """normed = rmsnorm(stream + x) * w ; new_stream = stream + x  (one kernel)."""
        w, shape, eps, gaf = _norm_params(norm_holder)
        normed, new_stream = RMSNormResidualOrNotFunction.apply(
            x.contiguous(), w, stream.contiguous(), shape, eps, gaf, True)
        _COUNT["fused"] += 1
        return normed, new_stream

    # ---- LayerNormLinear.forward: honor pre-computed norm override ----
    orig_lnlin_fwd = LayerNormLinear.forward

    def lnlinear_forward(self, inp, is_first_microbatch=None):
        override = getattr(self, "_aka_normed_override", None)
        if override is None:
            return orig_lnlin_fwd(self, inp, is_first_microbatch)
        self._aka_normed_override = None
        # skip internal RMSNorm; Linear.forward gets the pre-normed input directly
        return Linear.forward(self, override, is_first_microbatch=is_first_microbatch)

    LayerNormLinear.forward = lnlinear_forward

    # ---- TransformerBlock.forward: deferred-stream loop ----
    orig_block_fwd = TransformerBlock.forward

    def block_forward(self, hidden_states, attention_mask=None, context=None,
                      context_mask=None, rotary_pos_emb=None, rotary_pos_cos=None,
                      rotary_pos_sin=None, attention_bias=None, inference_params=None,
                      packed_seq_params=None, sequence_len_offset=None):
        ok = (self.training
              and self.config.recompute_granularity != 'full'
              and len(self.cuda_graphs) == 0
              and all(isinstance(l.input_layernorm, IdentityOp)
                      and isinstance(l.pre_mlp_layernorm, IdentityOp)
                      and isinstance(l.self_attention.linear_qkv, LayerNormLinear)
                      and isinstance(l.mlp.linear_fc1, LayerNormLinear)
                      for l in self.layers))
        if not ok:
            _COUNT["fallback"] += 1
            return orig_block_fwd(self, hidden_states, attention_mask, context,
                                  context_mask, rotary_pos_emb, rotary_pos_cos,
                                  rotary_pos_sin, attention_bias, inference_params,
                                  packed_seq_params, sequence_len_offset)

        # context_mask belongs to TransformerLayer (cross-attn), NOT Attention.forward.
        attn_kwargs = dict(attention_mask=attention_mask,
                           rotary_pos_emb=rotary_pos_emb, rotary_pos_cos=rotary_pos_cos,
                           rotary_pos_sin=rotary_pos_sin, attention_bias=attention_bias,
                           inference_params=inference_params,
                           packed_seq_params=packed_seq_params,
                           sequence_len_offset=sequence_len_offset)

        stream = hidden_states      # raw residual stream (pre-norm)
        normed = None               # pre-computed norm for current layer's qkv
        n_layers = len(self.layers)

        for l_no, layer in enumerate(self.layers):
            qkv = layer.self_attention.linear_qkv
            fc1 = layer.mlp.linear_fc1
            with self.offload_context:
                qkv._aka_normed_override = normed  # may be None (first layer -> internal norm)
                attn_out = layer.self_attention(stream, **attn_kwargs)[0]

                # site A: bda(attn_out, stream) fused into fc1's RMSNorm
                normed_fc1, stream = fused_norm(stream, attn_out, fc1)
                fc1._aka_normed_override = normed_fc1
                mlp_out = layer.mlp(stream)[0]     # arg ignored (override set)
                fc1._aka_normed_override = None    # clear so it never leaks to a later call

                # site B: bda(mlp_out, stream) fused into next qkv norm / final LN
                if l_no + 1 < n_layers:
                    normed, stream = fused_norm(stream, mlp_out,
                                                self.layers[l_no + 1].self_attention.linear_qkv)
                elif self.final_layernorm is not None:
                    hidden_states, stream = fused_norm(stream, mlp_out, self.final_layernorm)
                    hidden_states = make_viewless_tensor(inp=hidden_states,
                                                         requires_grad=True, keep_graph=True)
                    return hidden_states          # block returns a bare tensor, not a tuple
                else:
                    hidden_states = mlp_out + stream

        if self.final_layernorm is not None:
            hidden_states = self.final_layernorm(hidden_states)
            hidden_states = make_viewless_tensor(inp=hidden_states,
                                                 requires_grad=True, keep_graph=True)
        return hidden_states

    TransformerBlock.forward = block_forward
    print("[aka_resid_rmsnorm_fuse] patch installed (residual-add + RMSNorm fusion)")
    return _COUNT
