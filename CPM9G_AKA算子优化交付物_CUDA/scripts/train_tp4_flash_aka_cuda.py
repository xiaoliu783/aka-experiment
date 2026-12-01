#!/usr/bin/env python3
"""CPM-9G 8B, 4x BI-V150, Megatron top-level pretrain() -- AKA-optimized variant
(experiment 2: CUDA C++ / torch.compile kernels).

Identical to /home/zhouao/AKA/cpm9g_ixsys_run/train_tp4_flash.py (the production
delivery entry script) except for the AKA block below: before pretrain() runs,
aka_opt_kernels_cuda.apply() monkeypatches every top-10 production call site an
AKA kernel actually beats:
  - 6 source-extractable ops (#2 grad_add, #3 sgd_update, #4 grad_fill,
    #5 grad_scale, #6 copy_cast, #7 grad_l2norm) -> hand-written CUDA C++
    extension kernels (ivcore11-tuned: scalar block-256 for read-dominated ops,
    ILP4 for write-dominated, two-stage bounded grid-stride reduction for l2).
  - #10 rmsnorm_bwd (closed-source TE/ixte kernel; PyTorch torch.compile
    substitute per experiment requirement) -> replaces TE
    FusedRMSNormAffineFunction forward/backward; compiled VJP measured 1.199x
    faster than the production ixte rms_backward_affine kernel
    (logs/bench_vs_prod_v2.log).
  - gemm / flash_attn_bwd / swiglu_bwd compile-mode candidates are deliberately
    NOT patched in: bench_vs_production showed parity (gemm 1.00x -- both arms
    end in the same ixblas kernels; swiglu 0.99x) or slower than production
    (attn compiled-math 2x slower than the vendor flash-attn bwd kernel).
    Patching them in would regress training; they stay in AKA/ixbench only.
No model or training-loop changes -- the A/B latency delta vs the unmodified
script is purely attributable to the kernel swaps.
"""
import os, sys, functools
import torch

_MEG = '/usr/local/corex-4.3.0/lib64/python3/dist-packages'
if _MEG not in sys.path:
    sys.path.insert(0, _MEG)

# IXTE communicators conflict with single-node NCCL init on BI-V150; their fused
# compute kernels (RoPE etc.) are unaffected and remain in use.
from megatron.core import ixte_extensions
ixte_extensions._USE_IXTE = True  # TE spec 需 TE TP 通信器(init_ixte_comm)

from megatron.training import get_args, get_tokenizer, print_rank_0
from megatron.training.training import pretrain
from megatron.training.arguments import core_transformer_config_from_args
from megatron.core.enums import ModelType
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_block import TransformerBlock

# --------------------------------------------------------------------------
# NVTX phase markers (same as the baseline script; harmless without --profile)
# --------------------------------------------------------------------------
import megatron.core.pipeline_parallel.schedules as _sched

_orig_forward_step = _sched.forward_step
def _forward_step_nvtx(*a, **kw):
    torch.cuda.nvtx.range_push("FWD")
    try:
        return _orig_forward_step(*a, **kw)
    finally:
        torch.cuda.nvtx.range_pop()
_sched.forward_step = _forward_step_nvtx

_orig_backward_step = _sched.backward_step
def _backward_step_nvtx(*a, **kw):
    torch.cuda.nvtx.range_push("BWD")
    try:
        return _orig_backward_step(*a, **kw)
    finally:
        torch.cuda.nvtx.range_pop()
_sched.backward_step = _backward_step_nvtx


# --------------------------------------------------------------------------
# *** AKA optimized kernels (exp2 CUDA): monkeypatch the 7 beatable ops ***
# --------------------------------------------------------------------------
_AKA_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _AKA_SCRIPTS not in sys.path:
    sys.path.insert(0, _AKA_SCRIPTS)
import aka_opt_kernels_cuda
aka_opt_kernels_cuda.apply()
import atexit
atexit.register(lambda: print(aka_opt_kernels_cuda.report(), flush=True))
# Periodic gen-2 GC scans over the large import-time + torch.compile object set
# caused +100~460ms CPU stalls every ~3 iters (A/B rounds 1-2, AKA arm only).
# gc.freeze() moves all current objects to the permanent generation (standard
# torch.compile practice); cyclic GC stays fully enabled for training objects.
import gc
gc.collect()
gc.freeze()


class ApexRMSNorm:
    """build_module-compatible wrapper around apex MixedFusedRMSNorm (fused kernel)."""
    def __new__(cls, config, hidden_size, eps=1e-5, **kwargs):
        from apex.normalization import MixedFusedRMSNorm
        return MixedFusedRMSNorm(hidden_size, eps=eps)


def model_provider(pre_process=True, post_process=True):
    args = get_args()
    config = core_transformer_config_from_args(args)
    config.gradient_accumulation_fusion = False  # plain autograd; no DDP main_grad fusion
    # FlashAttention 版:换用 Transformer Engine 底层 spec(TEDotProductAttention),
    # TE 默认 NVTE_FLASH_ATTN=1 优先 flash-attn;local spec 硬编码 DotProductAttention 无法走 flash。
    spec = get_gpt_layer_with_transformer_engine_spec()
    model = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.seq_length,
        pre_process=pre_process,
        post_process=post_process,
        parallel_output=True,
        share_embeddings_and_output_weights=False,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
    )
    return model


def _is_last_rank():
    import megatron.core.parallel_state as ps
    return ps.is_pipeline_last_stage()


def forward_step(data_iterator, model):
    tokens = None
    batch = next(data_iterator)
    tokens = batch['text'].long().cuda() if 'text' in batch else batch['tokens'].long().cuda()
    labels = batch['labels'].long().cuda()
    loss_mask = batch['loss_mask'].float().cuda()
    position_ids = batch['position_ids'].long().cuda()
    out = model(tokens, position_ids, None, labels=labels)
    losses = out.float()

    def loss_func(lm_losses):
        lm_losses = lm_losses.view(-1) * loss_mask.view(-1)
        loss = torch.sum(lm_losses) / loss_mask.sum()
        return loss, {'lm loss': loss}

    return losses, loss_func


def train_valid_test_datasets_provider(train_val_test_num_samples):
    args = get_args()
    tokenizer = get_tokenizer()
    config = GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=(list(args.data_path), [1.0] * len(args.data_path)),
        blend_per_split=None,
        split=args.split,
        num_dataset_builder_threads=1,
        path_to_cache=None,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
    )
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        GPTDataset, train_val_test_num_samples,
        lambda: True, config).build()
    return train_ds, valid_ds, test_ds


if __name__ == '__main__':
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'NullTokenizer', 'vocab_size': 119696},
    )
