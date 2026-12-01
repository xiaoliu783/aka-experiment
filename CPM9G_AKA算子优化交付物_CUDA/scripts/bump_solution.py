#!/usr/bin/env python3
"""bump_solution.py <op_name> <version> <languages(csv)> <description>

Updates ops/<op>/solution.json BEFORE running test_kernel.py for that version
(languages drive the ix-bench timing method: triton -> do_bench, pytorch ->
cuda_events). DPS/entry_point are left untouched.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    op, ver, langs, desc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    p = ROOT / "ops" / op / "solution.json"
    sol = json.loads(p.read_text())
    sol["name"] = f"{op}_{ver}_{'-'.join(langs.split(','))}"
    sol["description"] = desc
    sol["spec"]["languages"] = langs.split(",")
    sol["spec"]["dependencies"] = [l for l in langs.split(",") if l != "pytorch"]
    p.write_text(json.dumps(sol, indent=2, ensure_ascii=False) + "\n")
    print(f"solution.json -> {sol['name']} langs={sol['spec']['languages']}")


if __name__ == "__main__":
    main()
