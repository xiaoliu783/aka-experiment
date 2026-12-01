#!/bin/bash
# 逐卡可用性检查：每张卡独立进程 + timeout，单卡挂死不拖累其余卡。
# 用法: bash check_gpus.sh [每张卡超时秒数，默认50]
ROOT=/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1
source "$ROOT/scripts/env_ab.sh"
LIMIT=${1:-50}
for i in 0 1 2 3; do
  out=$(timeout "$LIMIT" python3 -u -I -c "
import torch
x = (torch.arange(4, device='cuda:$i') ** 2).sum().item()
assert x == 14
print('cuda:$i OK, result =', x, flush=True)
" 2>&1)
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "$out"
  elif [ $rc -eq 124 ]; then
    echo "cuda:$i TIMEOUT (>${LIMIT}s，挂死)"
  else
    echo "cuda:$i FAILED rc=$rc"
    echo "$out" | tail -3
  fi
done
