#!/bin/bash
# run_version.sh <op_name> <version> <gpu_id>
# Runs the immutable AKA harness (test_kernel.py) for one op version on one GPU,
# logging to ops/<op>/logs/<version>.log. SOL_EVAL_TIMEOUT raised to 7200s
# (grad_l2norm's 8.77GB workload + grad_add's 6 workloads need >1200s headroom).
OP=$1; VER=$2; GPU=$3
WS="/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA/ops/$OP"
mkdir -p "$WS/logs"
cd "$WS" || exit 9
PATH=/home/zhouao/AKA/.venv-ix/bin:$PATH \
CUDA_VISIBLE_DEVICES=$GPU \
SOL_EVAL_TIMEOUT=7200 CUDA_HOME=/usr/local/corex \
/home/zhouao/AKA/.venv-ix/bin/python test_kernel.py --version "$VER" \
  > "logs/${VER}.log" 2>&1
RC=$?
echo "[$OP $VER gpu$GPU] exit=$RC :: $(grep -E 'mean speedup vs ref|PASSED  ' logs/${VER}.log | tr '\n' ' ')"
