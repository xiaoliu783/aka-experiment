#!/bin/bash
# 单卡 lane:顺序跑一串 AKA campaign(等本卡试点进程退出后开始)。
# 用法: queue_lane.sh <gpu> <port> <wait_pid> <op1> [op2 ...]
set -uo pipefail

GPU=$1; PORT=$2; WAIT_PID=$3; shift 3
OPS=("$@")

P=/private/gzh/AKA/aka_pilot                      # 试点 bin(shim)/gateway 状态沿用
V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
AKA=/private/gzh/AKA/atrex-kernel-agent

export LD_PRELOAD="/usr/local/iluvatar/lib64/libcuda.so.1 /usr/local/iluvatar/lib64/libcudart.so.10.2 /usr/local/iluvatar/lib64/libixml.so /usr/local/iluvatar/lib64/libixthunk.so"
export LD_LIBRARY_PATH="/private/gzh/AKA/corex-rt/lib64:/usr/local/iluvatar/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$P/bin:/usr/local/corex/bin:$PATH"
export CUDA_HOME=/usr/local/corex
export GIT_AUTHOR_NAME="Claude Code"
export GIT_AUTHOR_EMAIL="noreply@anthropic.com"
export GIT_COMMITTER_NAME="Claude Code"
export GIT_COMMITTER_EMAIL="noreply@anthropic.com"
export TORCH_EXTENSIONS_DIR="$V2/aka_runs/.torch_ext_$GPU"
export CUDA_VISIBLE_DEVICES=$GPU

cd "$AKA"

# 等本卡前置 campaign 退出(僵尸态视为已退出:PID1 不 reap)
if [ -n "$WAIT_PID" ] && [ "$WAIT_PID" != "0" ]; then
  echo "[lane$GPU] waiting pid $WAIT_PID ..."
  while true; do
    st=$(ps -o stat= -p "$WAIT_PID" 2>/dev/null | tr -d ' ')
    if [ -z "$st" ] || echo "$st" | grep -q Z; then break; fi
    sleep 60
  done
  echo "[lane$GPU] pid $WAIT_PID exited, starting queue ($(date))"
fi

for OP in "${OPS[@]}"; do
  WS="$V2/aka_runs/kernel_opt_${OP}_cuda_bi_v150_production"
  if [ -d "$WS" ]; then
    echo "[lane$GPU] $OP: workspace exists, SKIP"; continue
  fi
  # gateway 健康检查(挂了则重启)
  if ! curl -s "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
    echo "[lane$GPU] gateway :$PORT down, restarting"
    nohup python3 tools/local_gateway.py serve --host 127.0.0.1 --port "$PORT" \
      --state-dir "$P/gateway$PORT" --gpu-alias BI-V150 \
      > "$V2/aka_runs/logs/gateway_$PORT.log" 2>&1 &
    sleep 5
  fi
  echo "[lane$GPU] === $OP start $(date) ==="
  NOTES="$(cat "$V2/aka_runs/notes/$OP.txt")"
  python3 orchestrator/optimize.py \
    --op-dir "$V2/aka_runs/ops_src/$OP" \
    --platform BI-V150 --sandbox-hardware local \
    --sandbox-url "http://127.0.0.1:$PORT" \
    --framework Cuda --agent-cli claude \
    --optimization-mode production \
    --max-iters 5 --convert-after 0 \
    --workspace "$V2/aka_runs" \
    --notes "$NOTES" \
    > "$V2/aka_runs/logs/campaign_$OP.log" 2>&1
  RC=$?
  echo "[lane$GPU] === $OP exit=$RC $(date) ==="
done
echo "[lane$GPU] QUEUE DONE $(date)"
