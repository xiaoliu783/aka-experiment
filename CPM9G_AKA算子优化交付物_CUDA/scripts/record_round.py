#!/usr/bin/env python3
"""record_round.py <op_name> <version> <action_category> <action_description>

Post-evaluation bookkeeping for one AKA optimization round (mirrors what the
orchestrator writes into memory/v<N>.json):
  * merges an `optimization` section (category + description) into memory/vN.json
  * snapshots kernel.py/solution.json into versions/vN_{kernel.py,solution.json}
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    op, ver, cat = sys.argv[1], sys.argv[2], sys.argv[3]
    desc = sys.argv[4]
    ws = ROOT / "ops" / op
    mem = ws / "memory" / f"{ver}.json"
    d = json.loads(mem.read_text()) if mem.exists() else {"version": ver}
    d["optimization"] = {"action_category": cat, "action_description": desc}
    mem.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    shutil.copyfile(ws / "kernel.py", ws / "versions" / f"{ver}_kernel.py")
    shutil.copyfile(ws / "solution.json", ws / "versions" / f"{ver}_solution.json")
    score = (d.get("performance") or {}).get("performance_score")
    corr = (d.get("correctness") or {}).get("status")
    print(f"recorded {op} {ver}: score={score} correctness={corr}")


if __name__ == "__main__":
    main()
