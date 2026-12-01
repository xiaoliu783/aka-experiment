#!/bin/bash
# Iluvatar CoreX kernel profile tool (ixkn-cli / ixsys wrapper)
#
# Counterpart of tools/profile_nvidia.sh (ncu) and tools/profile_kernel.sh
# (rocprofv3) for 天数智芯 Iluvatar GPUs (e.g. BI-V150, CoreX SDK 4.3.0).
#
# Usage:
#     bash tools/profile_iluvatar.sh <driver.py> [options] [-- driver-args...]
#
# Examples:
#     bash tools/profile_iluvatar.sh profile_driver.py --output-dir profiles/v1
#     bash tools/profile_iluvatar.sh profile_driver.py --tool ixkn --kernel-name swiglu --launch-count 1
#     bash tools/profile_iluvatar.sh profile_driver.py --tool ixsys --output-dir profiles/v1
#
# Options:
#     --tool ixkn|ixsys|both   which profiler to run (default: both)
#     --output-dir DIR         artifact directory (default: ./profiles/iluvatar)
#     --kernel-name REGEX      ixkn-cli -k kernel-name filter
#     --launch-count N         ixkn-cli -c profiled-launch limit (default: 1)
#     --launch-skip N          ixkn-cli -s launches to skip (default: 0)
#     --set NAME               ixkn-cli section set: default|detailed|full (default: default)
#     --section LIST           ixkn-cli --section (comma separated, overrides --set)
#     --print-source VIEW      after ixkn collection, re-import with --print-source
#                              (IR|cuda|assembly|cuda,assembly)
#     --python PATH            python interpreter for the driver (default: python3 from PATH)
#
# Dependencies:
#     ixkn-cli, ixsys          (Iluvatar CoreX SDK, /usr/local/corex/bin)
#     The CoreX environment is sourced automatically (COREX_VERSION, default 4.3.0).
#
# Output:
#     <output-dir>/ixkn_report          ixkn-cli binary report (SQLite); reopen with
#                                       `ixkn-cli -i <output-dir>/ixkn_report --page details`
#     <output-dir>/ixkn_details.txt     text dump of the collected sections/rules
#     <output-dir>/ixkn_source.txt      optional (--print-source): source/asm correlation
#     <output-dir>/ixsys_trace          ixsys timeline trace (SQLite, Perfetto-compatible)
#     <output-dir>/ixsys_kernels.txt    per-kernel GPU-time summary + top CUDA API calls,
#                                       extracted from ixsys_trace with python sqlite3
#
# Notes:
#     * ixkn-cli 4.3.0 is known to dump core at exit AFTER writing a valid report
#       (both collection and re-import). The exit code is therefore ignored and
#       success is decided by the existence of the report file.
#     * Re-import (`-i ... --page details`) prints Python errors for the
#       SpeedOfLight/LaunchStatistics/Occupancy sections; Memory Access and
#       Instruction Statistics render fine. Partial output is expected.
#     * ixsys: only `-t cuda,nvtx` works in containers without tracefs; the
#       'osrt' tracer needs /sys/kernel/tracing mounted. Kernel activities land
#       in the cuda_kernel_data / cuda_api_data tables (not Perfetto's cu_kernel).
#     * Unlike profile_nvidia.sh there is no symptom classifier: read
#       ixkn_details.txt and ixsys_kernels.txt directly.

set -euo pipefail

TOOL="both"
OUTPUT_DIR="./profiles/iluvatar"
KERNEL_NAME=""
LAUNCH_COUNT=1
LAUNCH_SKIP=0
SET="default"
SECTION=""
PRINT_SOURCE=""
PYTHON="${PYTHON:-}"
DRIVER=""
DRIVER_ARGS=()

usage() {
  sed -n '2,45p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tool) TOOL="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --kernel-name) KERNEL_NAME="$2"; shift 2 ;;
    --launch-count) LAUNCH_COUNT="$2"; shift 2 ;;
    --launch-skip) LAUNCH_SKIP="$2"; shift 2 ;;
    --set) SET="$2"; shift 2 ;;
    --section) SECTION="$2"; shift 2 ;;
    --print-source) PRINT_SOURCE="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    --) shift; DRIVER_ARGS=("$@"); break ;;
    -*) echo "profile_iluvatar.sh: unknown option $1" >&2; usage 1 ;;
    *)
      if [[ -z "$DRIVER" ]]; then DRIVER="$1"; shift
      else DRIVER_ARGS+=("$1"); shift; fi
      ;;
  esac
done

if [[ -z "$DRIVER" ]]; then
  echo "profile_iluvatar.sh: missing driver script" >&2
  usage 1
fi
if [[ ! -f "$DRIVER" ]]; then
  echo "profile_iluvatar.sh: driver not found: $DRIVER" >&2
  exit 2
fi
case "$TOOL" in ixkn|ixsys|both) ;; *) echo "profile_iluvatar.sh: bad --tool $TOOL" >&2; exit 2 ;; esac

# --- CoreX environment -----------------------------------------------------
export COREX_VERSION="${COREX_VERSION:-4.3.0}"
if [[ -f /usr/local/corex/enable ]]; then
  # the enable script expands possibly-unset variables; relax -u around it
  set +u
  # shellcheck disable=SC1091
  source /usr/local/corex/enable
  set -u
fi
if [[ -z "$PYTHON" ]]; then
  PYTHON="$(command -v python3 || true)"
fi
if [[ -z "$PYTHON" ]]; then
  echo "profile_iluvatar.sh: no python3 found; pass --python" >&2
  exit 127
fi

mkdir -p "$OUTPUT_DIR"
STATUS=0

# --- ixkn-cli (ncu counterpart): per-kernel metrics ------------------------
run_ixkn() {
  if ! command -v ixkn-cli >/dev/null 2>&1; then
    echo "profile_iluvatar.sh: ixkn-cli not found (check /usr/local/corex/bin)" >&2
    return 127
  fi
  local report="$OUTPUT_DIR/ixkn_report"
  local -a cmd=(ixkn-cli)
  if [[ -n "$SECTION" ]]; then
    cmd+=(--section "$SECTION")
  else
    cmd+=(--set "$SET")
  fi
  # NB: ixkn-cli rejects --launch-skip 0, so only pass -s when skipping
  cmd+=(-c "$LAUNCH_COUNT" -f -o "$report")
  if [[ "$LAUNCH_SKIP" -gt 0 ]]; then cmd+=(-s "$LAUNCH_SKIP"); fi
  if [[ -n "$KERNEL_NAME" ]]; then cmd+=(-k "$KERNEL_NAME"); fi
  cmd+=("$PYTHON" "$DRIVER" ${DRIVER_ARGS[@]+"${DRIVER_ARGS[@]}"})
  echo "== ixkn-cli collect: ${cmd[*]}"
  # known bug: ixkn-cli may dump core at exit after writing a valid report
  "${cmd[@]}" || true
  if [[ ! -s "$report" ]]; then
    echo "profile_iluvatar.sh: ixkn-cli produced no report at $report" >&2
    return 1
  fi
  echo "== ixkn-cli import -> $OUTPUT_DIR/ixkn_details.txt"
  ixkn-cli -i "$report" --page details > "$OUTPUT_DIR/ixkn_details.txt" 2>&1 || true
  if [[ -n "$PRINT_SOURCE" ]]; then
    echo "== ixkn-cli source view ($PRINT_SOURCE) -> $OUTPUT_DIR/ixkn_source.txt"
    ixkn-cli -i "$report" --page source --print-source "$PRINT_SOURCE" \
      > "$OUTPUT_DIR/ixkn_source.txt" 2>&1 || true
  fi
  local n_sections
  n_sections="$(grep -c "^    Section:" "$OUTPUT_DIR/ixkn_details.txt" 2>/dev/null || true)"
  echo "== ixkn details: ${n_sections:-0} section results"
}

# --- ixsys (nsys counterpart): device timeline + per-kernel GPU time -------
run_ixsys() {
  if ! command -v ixsys >/dev/null 2>&1; then
    echo "profile_iluvatar.sh: ixsys not found (check /usr/local/corex/bin)" >&2
    return 127
  fi
  local trace="$OUTPUT_DIR/ixsys_trace"
  echo "== ixsys trace: -t cuda,nvtx -> $trace"
  ixsys -t cuda,nvtx -o "$trace" "$PYTHON" "$DRIVER" ${DRIVER_ARGS[@]+"${DRIVER_ARGS[@]}"} \
    > "$OUTPUT_DIR/ixsys_collect.log" 2>&1 || true
  if [[ ! -s "$trace" ]]; then
    echo "profile_iluvatar.sh: ixsys produced no trace at $trace" >&2
    return 1
  fi
  "$PYTHON" - "$trace" "$OUTPUT_DIR/ixsys_kernels.txt" <<'PYEOF'
"""Summarize an ixsys SQLite trace: per-kernel GPU time + top CUDA API calls."""
import sqlite3
import sys

trace, out = sys.argv[1], sys.argv[2]
con = sqlite3.connect(trace)
tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
lines = []


def rows(table):
    if table not in tables:
        return []
    try:
        return list(con.execute(f"SELECT * FROM '{table}'"))
    except sqlite3.Error:
        return []


names = {r[0]: r[1] for r in rows("function_name_map")}
kern = rows("cuda_kernel_data")
if kern:
    cols = [c[1] for c in con.execute("PRAGMA table_info('cuda_kernel_data')")]
    ix = {c: i for i, c in enumerate(cols)}
    per = {}
    for r in kern:
        name = names.get(r[ix["name_id"]], f"<id {r[ix['name_id']]}>")
        per.setdefault(name, []).append(r[ix["dur"]])
    lines.append(f"GPU kernel activity ({len(kern)} launches, durations in us):")
    lines.append(f"{'launches':>8} {'total':>10} {'avg':>9} {'min':>9} {'max':>9}  kernel")
    for name, durs in sorted(per.items(), key=lambda kv: -sum(kv[1])):
        t = [d / 1e3 for d in durs]
        lines.append(f"{len(t):>8} {sum(t):>10.2f} {sum(t)/len(t):>9.2f} "
                     f"{min(t):>9.2f} {max(t):>9.2f}  {name[:120]}")
api = rows("cuda_api_data")
if api:
    cols = [c[1] for c in con.execute("PRAGMA table_info('cuda_api_data')")]
    ix = {c: i for i, c in enumerate(cols)}
    per = {}
    for r in api:
        name = names.get(r[ix["name_id"]], f"<id {r[ix['name_id']]}>")
        per.setdefault(name, []).append((r[ix["dur"]] or 0) / 1e3)
    lines.append("")
    lines.append("Top CUDA API calls (CPU side, us):")
    for name, durs in sorted(per.items(), key=lambda kv: -sum(kv[1]))[:12]:
        lines.append(f"{len(durs):>8} {sum(durs):>10.2f} {sum(durs)/len(durs):>9.2f}  {name[:100]}")
if not lines:
    lines.append("no CUDA activity recorded (check ixsys_collect.log; the osrt "
                 "tracer needs tracefs and is unavailable in containers)")
text = "\n".join(lines)
with open(out, "w") as f:
    f.write(text + "\n")
print(text)
PYEOF
}

if [[ "$TOOL" == "ixkn" || "$TOOL" == "both" ]]; then
  run_ixkn || STATUS=$?
fi
if [[ "$TOOL" == "ixsys" || "$TOOL" == "both" ]]; then
  run_ixsys || STATUS=$?
fi

echo "== profile_iluvatar.sh done (status $STATUS); artifacts in $OUTPUT_DIR"
exit "$STATUS"
