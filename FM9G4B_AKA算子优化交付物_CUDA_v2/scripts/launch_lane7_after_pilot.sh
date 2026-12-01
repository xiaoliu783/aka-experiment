#!/bin/bash
# After the GPU7 pilot campaign (grad_scale__norm_2560) exits, run the rest of
# lane 7's queue through the same gateway.
set -uo pipefail
V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
R="$V2/aka_runs_tp4pp2"
PILOT_LOG="$R/logs/campaign_grad_scale__norm_2560.log"
until grep -q "STOP — budget\|Traceback" "$PILOT_LOG" 2>/dev/null; do sleep 30; done
sleep 20
exec bash "$V2/scripts/queue_lane_tp4pp2.sh" 7 8107 \
  grad_scale__fc1_3200x2560 swiglu_bwd__seq512_f3200 swiglu_fwd__seq512_f3200 rope__q_tp4_512x10x64
