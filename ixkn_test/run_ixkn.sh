#!/usr/bin/env bash
# ixkn-cli (IXplorer Kernel Analyzer, ncu counterpart) smoke test.
# Profiles a small number of kernel launches from the matmul workload and
# exports a report that can be reopened with `ixkn-cli -i matmul_report`.
# NOTE: uses the system python3 + Iluvatar torch (the AKA .venv is for
# NVIDIA/python3.12 and does not work on this BI-V150 machine).
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
export COREX_VERSION="${COREX_VERSION:-4.3.0}"
# the enable script expands unset LD_LIBRARY_PATH/PYTHONPATH, so relax -u around it
set +u
# shellcheck disable=SC1091
source /usr/local/corex/enable
set -u
PYTHON="${PYTHON:-/usr/local/bin/python3}"
if ! command -v ixkn-cli >/dev/null 2>&1; then
  echo "ixkn-cli not found (check /usr/local/corex/bin)" >&2
  exit 127
fi
# --set default: Occupancy,Instruction,LaunchStats,Memory,SpeedOfLight
# -c 1: profile a single kernel launch (keeps replay time short)
# add e.g. -k gemm to narrow the match to the matmul kernel
exec ixkn-cli --set default -c 1 -f -o "$ROOT/matmul_report" \
  "$PYTHON" "$ROOT/operator/matmul.py"
