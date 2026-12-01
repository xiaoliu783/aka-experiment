#!/usr/bin/env bash
# ixsys (Iluvatar CoreX system tracer, nsys counterpart) smoke test.
# NOTE: this machine has an Iluvatar BI-V150, not NVIDIA — the AKA .venv
# (torch 2.9.1+cu128, python3.12) is unusable here, so we run with the
# system python3 which ships the Iluvatar-adapted torch.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
export COREX_VERSION="${COREX_VERSION:-4.3.0}"
# the enable script expands unset LD_LIBRARY_PATH/PYTHONPATH, so relax -u around it
set +u
# shellcheck disable=SC1091
source /usr/local/corex/enable
set -u
PYTHON="${PYTHON:-/usr/local/bin/python3}"
if ! command -v ixsys >/dev/null 2>&1; then
  echo "ixsys not found (check /usr/local/corex/bin)" >&2
  exit 127
fi
# NOTE: the 'osrt' tracer needs tracefs (/sys/kernel/tracing) mounted, which
# this container lacks and mounting requires admin privileges. cuda,nvtx works.
exec ixsys -t cuda,nvtx -o "$ROOT/matmul_report" \
  "$PYTHON" "$ROOT/operator/matmul.py"
