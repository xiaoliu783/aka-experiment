#!/bin/bash
# AKA campaign launcher (pilot: bda_dxscale on BI-V150)
# 环境 = FM9G4B env_ab.sh 同款 LD_PRELOAD 修复 + pilot bin(sol-execbench shim) + CoreX 工具链
set -euo pipefail

export LD_PRELOAD="/usr/local/iluvatar/lib64/libcuda.so.1 /usr/local/iluvatar/lib64/libcudart.so.10.2 /usr/local/iluvatar/lib64/libixml.so /usr/local/iluvatar/lib64/libixthunk.so"
export LD_LIBRARY_PATH="/private/gzh/AKA/corex-rt/lib64:/usr/local/iluvatar/lib64:${LD_LIBRARY_PATH:-}"
export PATH="/private/gzh/AKA/aka_pilot/bin:/usr/local/corex/bin:$PATH"
export TORCH_EXTENSIONS_DIR=/private/gzh/AKA/aka_pilot/.torch_ext
export CUDA_HOME=/usr/local/corex
export CUDA_VISIBLE_DEVICES=0
# git 身份(仅本进程,campaign 会做 V0/晋升提交)
export GIT_AUTHOR_NAME="Claude Code"
export GIT_AUTHOR_EMAIL="noreply@anthropic.com"
export GIT_COMMITTER_NAME="Claude Code"
export GIT_COMMITTER_EMAIL="noreply@anthropic.com"

cd /private/gzh/AKA/atrex-kernel-agent

NOTES="BI-V150 (Iluvatar CoreX 4.4, torch 2.7.1+corex): WarpSize=64, MaxThreadsPerBlock=4096, 16 SMs, 16MB L2, sm_71 borrowed arch; nvcc is clang -x ivcore; no CUPTI (use tools/profile_iluvatar.sh -> ixkn-cli/ixsys). Eager reference = single torch bf16 mul (grad * fp32 scalar). A prior scripted CUDA load_inline grid sweep (vec 1-8 x block 128-1024, stride/exact) PLATEAUED at 0.970x (19.43us vs ref 18.85us) - no config reached parity; op moves only ~5.2MB/call so launch overhead likely dominates. Goal: beat parity with a leaner kernel (wide vectorized loads, minimal prologue, exact-fit grid, bf16 __hmul vs fp32 __fmul_rn paths) or establish via ixkn profiling that 0.97x is the floor."

python3 orchestrator/optimize.py \
  --op-dir /private/gzh/AKA/aka_pilot/ops/bda_dxscale__seq512_h2560 \
  --platform BI-V150 \
  --sandbox-hardware local \
  --sandbox-url http://127.0.0.1:8000 \
  --framework Cuda \
  --agent-cli claude \
  --optimization-mode production \
  --max-iters 5 \
  --convert-after 0 \
  --workspace /private/gzh/AKA/aka_pilot/runs \
  --notes "$NOTES"
