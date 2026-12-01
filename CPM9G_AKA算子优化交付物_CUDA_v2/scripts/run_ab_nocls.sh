#!/bin/bash
# A/B 实验（复测）：AKA v2 去掉闭源算子替换臂（rmsnorm/swiglu/resid_rmsnorm 关闭，
# 只保留开源算子 patch：add/sgd/fill/scale/copy/l2/ssb）。
# 用法: bash run_ab_nocls.sh <tag>   日志: $RUN/logs/train_ab_nocls_<tag>.log
set -e
TAG=${1:-t0}
RUN=/home/zhouao/AKA/cpm9g_ixsys_run
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=/usr/local/corex-4.3.0/lib64/python3/dist-packages:$PYTHONPATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_P2P_DISABLE=1
export NCCL_PROTO=Simple
export PYTHONUNBUFFERED=1
mkdir -p $RUN/tb_logs_ab_nocls_v2 $RUN/logs

torchrun --nproc_per_node=4 --master_port=29894 $HERE/train_tp4_flash_aka_v2_nocls.py \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 1 \
  --num-layers 32 \
  --hidden-size 4096 \
  --num-attention-heads 32 \
  --ffn-hidden-size 14336 \
  --seq-length 256 \
  --max-position-embeddings 256 \
  --position-embedding-type rope \
  --rotary-base 10000 \
  --rotary-percent 1.0 \
  --swiglu \
  --normalization RMSNorm \
  --norm-epsilon 1e-5 \
  --disable-bias-linear \
  --untie-embeddings-and-output-weights \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --bf16 \
  --micro-batch-size 1 \
  --global-batch-size 4 \
  --train-iters 15 \
  --log-interval 1 \
  --lr 1e-5 \
  --min-lr 1e-5 \
  --lr-decay-style constant \
  --weight-decay 0.0 \
  --clip-grad 1.0 \
  --optimizer sgd \
  --sgd-momentum 0.0 \
  --data-path /home/zhouao/AKA/cpm9g_megatron_run/data/alpaca_zh_cpm9g \
  --split 100,0,0 \
  --tokenizer-type NullTokenizer \
  --vocab-size 119696 \
  --make-vocab-size-divisible-by 1 \
  --load /home/zhouao/AKA/cpm9g_tp4_run/ckpt_dist \
  --ckpt-format torch_dist --use-dist-ckpt \
  --finetune --no-load-optim --no-load-rng \
  --attention-backend flash \
  --tensorboard-dir $RUN/tb_logs_ab_nocls_v2 \
  2>&1 | tee $RUN/logs/train_ab_nocls_${TAG}.log
