#!/bin/bash
# 阶段 B 一键启动:39 区(45 − 4 试点 − 2 grad_fill[OOM 豁免])分 4 卡 lane,
# 每 lane 等本卡试点 campaign 退出后顺序跑,配方与试点一致(max-iters 5)。
# 用法: bash launch_all45.sh          (前台打印 lane 分配后退出,任务在后台)
set -uo pipefail

V1="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1"
V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
# gpu0/1/3 试点已结束(僵尸,不再等待);gpu2 等 msoftmax retry2
PILOT_PIDS=(0 0 1163372 0)

# 1) 生成全部 45 区 notes(含 v1 地板数据)
python3 "$V2/scripts/gen_notes.py"

# 2) 队列 = 45 区 − 试点 4 − grad_fill 2
EXCLUDE=" bda_dxscale__seq512_h2560 grad_scale__norm_2560 msoftmax_fwd__tp2_20h512 rmsnorm_bwd__seq512_h2560 grad_fill__buffer_tp2 grad_fill__buffer_tp4 "
QUEUE=()
while read -r op; do
  case "$EXCLUDE" in *" $op "*) continue ;; esac
  QUEUE+=("$op")
done < <(ls "$V1/ops" | grep '__' | sort)
echo "queued ops: ${#QUEUE[@]}"

# 3) 准备官方 SOL 输入(4 文件)
for op in "${QUEUE[@]}"; do
  d="$V2/aka_runs/ops_src/$op"; mkdir -p "$d"
  cp "$V1/ops/$op/definition.json" "$V1/ops/$op/reference.py" \
     "$V1/ops/$op/workload.jsonl" "$V1/ops/$op/config.json" "$d/"
done

# 4) round-robin 分 4 lane 并启动
declare -a LANE=("" "" "" "")
i=0
for op in "${QUEUE[@]}"; do
  g=$((i % 4)); LANE[$g]="${LANE[$g]} $op"; i=$((i + 1))
done
mkdir -p "$V2/aka_runs/logs"
for g in 0 1 2 3; do
  nohup bash "$V2/scripts/queue_lane.sh" "$g" "$((8000 + g))" "${PILOT_PIDS[$g]}" ${LANE[$g]} \
    > "$V2/aka_runs/logs/lane$g.log" 2>&1 &
  echo "lane$g pid=$! wait_pilot=${PILOT_PIDS[$g]} ops(${#LANE[$g]}):${LANE[$g]}"
done
echo "监控: tail -f $V2/aka_runs/logs/lane*.log"
