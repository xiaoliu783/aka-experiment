#!/bin/bash
# TP4/PP2 (8x BI-V150) AKA campaign queue driver.
#
# Lane g runs campaigns sequentially on physical GPU g through its own local
# gateway on port 8100+g (one worker, FIFO => benchmark exclusivity).
#
# Usage:  queue_lane_tp4pp2.sh <gpu_index> <port> <op1> [op2 ...]
# Env:    AKA_MODEL=sonnet|opus   (forwarded to the claude agent as
#                                 ATREX_CLAUDE_SESSION_SETTINGS={"model":...})
set -uo pipefail

GPU=$1; PORT=$2; shift 2
OPS=("$@")

V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
R="$V2/aka_runs_tp4pp2"
AKA=/private/gzh/AKA/atrex-kernel-agent
MODEL="${AKA_MODEL:-sonnet}"

# CoreX runtime (verified working set on this host: torch 2.10+corex 5.0.0).
export LD_LIBRARY_PATH="/usr/local/openmpi/lib:/usr/local/corex/lib64:/usr/local/iluvatar/lib64:/private/gzh/AKA/corex-rt/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$R/bin:/usr/local/corex/bin:$PATH"
export CUDA_HOME=/usr/local/corex
export IX_BENCH_HOME=/private/gzh/AKA/bench/ixbench
export GIT_AUTHOR_NAME="AKA"        GIT_AUTHOR_EMAIL="aka@local"
export GIT_COMMITTER_NAME="AKA"     GIT_COMMITTER_EMAIL="aka@local"
export ATREX_CLAUDE_SESSION_SETTINGS="{\"model\":\"$MODEL\"}"
export TORCH_EXTENSIONS_DIR="$R/.torch_ext_$GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1

mkdir -p "$R/logs" "$R/gw/$PORT"
cd "$AKA" || exit 1

# gateway for this lane (restart if down)
if ! curl -s -m 3 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
  echo "[lane$GPU] starting gateway :$PORT model=$MODEL $(date -Is)"
  nohup python3 tools/local_gateway.py serve --host 127.0.0.1 --port "$PORT" \
    --state-dir "$R/gw/$PORT" --gpu-alias BI-V150 \
    > "$R/logs/gateway_$PORT.log" 2>&1 &
  sleep 8
fi

for OP in "${OPS[@]}"; do
  WS="$R/kernel_opt_${OP}_cuda_bi_v150_production"
  if [ -f "$WS/submission.json" ] || [ -d "$WS/.atrex_long_horizon/episodes" ]; then
    echo "[lane$GPU] $OP: workspace already ran, SKIP"; continue
  fi
  echo "[lane$GPU] === $OP start $(date -Is) model=$MODEL ==="
  NOTES="$(cat "$R/notes/$OP.txt")"
  python3 orchestrator/optimize.py \
    --op-dir "$R/ops_src/$OP" \
    --platform BI-V150 --sandbox-hardware local \
    --sandbox-url "http://127.0.0.1:$PORT" \
    --framework Cuda --agent-cli claude \
    --optimization-mode production \
    --max-iters 5 --convert-after 0 \
    --workspace "$R" \
    --notes "$NOTES" \
    > "$R/logs/campaign_$OP.log" 2>&1
  RC=$?
  echo "[lane$GPU] === $OP exit=$RC $(date -Is) ==="
done
echo "[lane$GPU] QUEUE DONE $(date -Is)"
