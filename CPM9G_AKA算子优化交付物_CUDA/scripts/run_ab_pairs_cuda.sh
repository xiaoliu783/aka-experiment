#!/bin/bash
# A/B training, exp2 (CUDA): 2 paired rounds, interleaved base->aka->base->aka
# so machine drift hits both arms equally. Each round: 15 iters via pretrain().
# After every run the tee'd log is archived with its round suffix for
# extract_ab_cuda.py, and the AKA arm's atexit counter report is saved too.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=/home/zhouao/AKA/cpm9g_ixsys_run
AB=$HERE/../training_ab
mkdir -p "$AB/logs" "$AB/run1" "$AB/run2"

for N in 1 2; do
  echo "=== round $N: baseline ==="
  bash "$HERE/run_ab_base_cuda.sh"
  cp "$RUN/logs/train_ab_base_cuda.log" "$AB/logs/train_ab_base_cuda_run$N.log"
  cp "$RUN/logs/train_ab_base_cuda.log" "$RUN/logs/train_ab_base_cuda_run$N.log"

  echo "=== round $N: AKA (CUDA) ==="
  bash "$HERE/run_ab_aka_cuda.sh"
  cp "$RUN/logs/train_ab_aka_cuda.log" "$AB/logs/train_ab_aka_cuda_run$N.log"
  cp "$RUN/logs/train_ab_aka_cuda.log" "$RUN/logs/train_ab_aka_cuda_run$N.log"
  # atexit counter report lines (rank prints at shutdown, land in the tee'd log)
  grep -A20 "AKA kernel replacement report" "$AB/logs/train_ab_aka_cuda_run$N.log" \
      > "$AB/run${N}_aka_counters.txt" || true

  python3 "$HERE/extract_ab_cuda.py" "_run$N"
done
echo "=== pairs done ==="
