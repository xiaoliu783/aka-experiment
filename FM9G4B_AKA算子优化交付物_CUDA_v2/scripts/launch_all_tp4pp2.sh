#!/bin/bash
# Launch all TP4PP2 op campaigns across the 8 BI-V150 cards.
#
# Lane model assignment: lanes 0-1 run the opus agent, lanes 2-7 run sonnet
# (A/B on which coding model produces better kernels; AKA_MODEL overrides all).
# Ops are distributed round-robin after sorting by descending v1 latency, so
# every lane gets a comparable mix of cheap and expensive shapes.
#
# Usage: bash launch_all_tp4pp2.sh [--dry]
set -uo pipefail

V2="/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2"
R="$V2/aka_runs_tp4pp2"
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1

# ---- lane split (opus vs sonnet) -----------------------------------------
# Lanes 0-1: opus.  Lanes 2-7: sonnet.
lane_model() { [ "$1" -le 1 ] && echo opus || echo sonnet; }

# ---- op queue, cheapest-first mix ---------------------------------------
mapfile -t OPS < <(python3 - "$V2" <<'PY'
import json, sys
from pathlib import Path
v2 = Path(sys.argv[1])
floors = json.loads((v2.parent / "FM9G4B_AKA算子优化交付物_CUDA_v1" / "logs" / "final_best.json").read_text())
ops = sorted(p.name for p in (v2 / "aka_runs_tp4pp2" / "ops_src").iterdir() if p.is_dir())
# descending v1 latency: longest jobs start first so lanes finish together
ops.sort(key=lambda o: -floors.get(o, {}).get("lat_us", 0.0))
for o in ops:
    print(o)
PY
)
echo "queued ops: ${#OPS[@]}"

declare -a LANE=()
for g in 0 1 2 3 4 5 6 7; do LANE[$g]=""; done
i=0
for op in "${OPS[@]}"; do
  g=$((i % 8)); LANE[$g]="${LANE[$g]} $op"; i=$((i + 1))
done

# The pilot campaign owns grad_scale__norm_2560 (already running on its lane),
# so every lane list drops it here; the pilot's own lane picks up the rest
# afterwards via launch_lane7_after_pilot.sh.
SKIP=" grad_scale__norm_2560 "
declare -a FILTERED=()
for g in 0 1 2 3 4 5 6 7; do
  keep=""
  for op in ${LANE[$g]}; do
    case "$SKIP" in *" $op "*) continue ;; esac
    keep="$keep $op"
  done
  FILTERED[$g]="$keep"
  LANE[$g]="$keep"
done

mkdir -p "$R/logs"
for g in ${LANES:-0 1 2 3 4 5 6 7}; do
  # shellcheck disable=SC2086
  set -- ${LANE[$g]}
  n=$#; m=$(lane_model "$g")
  echo "lane$g (gpu$g :$((8100 + g)) model=$m ops=$n): ${LANE[$g]}"
  [ "$DRY" = "1" ] && continue
  AKA_MODEL="$m" nohup bash "$V2/scripts/queue_lane_tp4pp2.sh" "$g" "$((8100 + g))" "$@" \
    > "$R/logs/lane$g.log" 2>&1 &
  echo "  launched pid=$!"
done
[ "$DRY" = "1" ] && exit 0
echo "monitor: tail -f $R/logs/campaign_*.log"
