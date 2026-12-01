#!/bin/bash
# Wait for the whole TP4PP2 campaign to finish, then regenerate every report
# artifact (and, if the cards are idle, re-measure each op quietly).
set -uo pipefail
V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
R="$V2/aka_runs_tp4pp2"

# "Finished" = no queue driver and no campaign process left. Lane 7 runs in two
# segments (p, then the rest), so counting QUEUE DONE lines is unreliable.
while true; do
  if ! pgrep -f 'queue_lane_tp4pp2.sh' >/dev/null \
     && ! pgrep -f 'launch_lane7_after_pilot.sh' >/dev/null \
     && ! pgrep -f 'orchestrator/optimize.py' >/dev/null; then
    break
  fi
  sleep 300
done

echo "campaign finished $(date -Is)"
cd "$V2" || exit 1
python3 scripts/compare_tp4pp2_vs_v1.py
python3 scripts/make_report_tp4pp2.py
echo "reports refreshed $(date -Is)"

python3 scripts/audit_rebench.py ops --gpu 0 --repeats 3 \
  && echo "audit done $(date -Is)"
