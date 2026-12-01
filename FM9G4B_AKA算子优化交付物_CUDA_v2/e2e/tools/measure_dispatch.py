#!/usr/bin/env python3
"""Record which vendored kernel each production call site actually hits.

Runs one training iteration under the aka arm with the counters at INFO level
(the patch modules bump them) and prints the histogram.  Used to check that the
dispatch table covers every dimension the 4B model produces under TP4 x PP2 --
a miss shows up as a large ``*_fallback``/``*_aten`` count, not as a silent
slowdown.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    runs = sorted((ROOT / 'ab' / 'runs').glob('*/p1-aka/arm_aka.log'))
    if not runs:
        print('no aka arm log yet')
        return 1
    log = runs[-1]
    print('log:', log)
    lines = log.read_text(errors='replace').splitlines()
    counts = {}
    started = False
    for line in lines:
        if 'patch hit counts' in line:
            started = True
            counts = {}
            continue
        if started:
            parts = line.split()
            if len(parts) >= 2 and parts[-1].isdigit() and not line.startswith('  vendored'):
                counts[parts[0]] = int(parts[-1])
            elif 'vendored kernels loaded' in line:
                counts['_loaded'] = line.split('loaded:', 1)[1].strip()
                started = False
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
