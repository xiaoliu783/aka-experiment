#!/usr/bin/env python3
"""CPM-9G 8B continued pretraining -- AKA v2 (dimension-specialized CUDA) arm.

与生产基线入口 $RUN/train_tp4_flash.py 唯一区别：pretrain() 前调用
replace.registry.apply()，把 8 个可优化算子替换为按输入维度分发最优 kernel 的
CUDA 实现（含 2 个新融合算子 scale_sgd_bf16 / resid_rmsnorm）。

接线清单（14 个 target，见 scripts/replace/ops/*.py）：
  grad_add        DDP backward hook main_grad.add_(grad)         -> ext.add_ip
  sgd_update      FusedSGD.step p-=lr*g                          -> ext.sgd_ip
  grad_fill       _ParamAndGradBuffer.reset grad_data.zero_()    -> ext.fill_ip
  grad_scale      clip multi_tensor_scale_impl [g,g] 原地缩放     -> ext.scale_ip
  copy_cast       optimizer copy main fp32 -> model bf16         -> ext.copy_ip
  grad_l2norm     l2_norm_impl                                   -> ext.sqsum_row+l2_stage2
  rmsnorm_fwd/bwd FusedRMSNormAffineFunction                     -> ext.rmsnorm_bwd
  swiglu_bwd      TE SwiGLUFunction.backward                     -> ext.swiglu_bwd
  resid_rmsnorm   RMSNormResidualOrNotFunction.forward (融合)    -> ext.resid_rmsnorm
  ssb_fused       clip scale + SGD + bf16 回写整条链 (融合)      -> ext.ssb_ip

gemm / flash_attn_bwd 按要求不优化（沿用生产闭源 kernel）。
"""
import os, sys
import torch

_MEG = '/usr/local/corex-4.3.0/lib64/python3/dist-packages'
if _MEG not in sys.path:
    sys.path.insert(0, _MEG)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from megatron.core import ixte_extensions
ixte_extensions._USE_IXTE = True

# --- AKA v2: dimension-specialized kernel replacement (before pretrain) ---
from replace import registry as _aka_reg
_aka_reg.apply(verbose=True, sites={'rmsnorm': False, 'swiglu': False, 'resid_rmsnorm': False})

from megatron.training import get_args, get_tokenizer, print_rank_0
from megatron.training.training import pretrain
from megatron.training.arguments import core_transformer_config_from_args
from megatron.core.enums import ModelType
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec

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


def model_provider(pre_process=True, post_process=True):
    args = get_args()
    config = core_transformer_config_from_args(args)
    config.gradient_accumulation_fusion = False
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
    # 训练结束打印 patch 命中计数（rank0）
    try:
        if torch.distributed.get_rank() == 0:
            print(_aka_reg.report(), flush=True)
    except Exception:
        pass
