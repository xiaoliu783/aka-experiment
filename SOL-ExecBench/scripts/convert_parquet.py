#!/usr/bin/env python3
"""Convert locally downloaded SOL-ExecBench parquet files into the
``data/benchmark/<subset>/<problem>/`` directory layout expected by
sol-execbench (same output as download_solexecbench.py, but reads local
parquet files instead of using the HF ``datasets`` library).

Usage: python scripts/convert_parquet.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SUBSETS = ["L1", "L2", "Quant", "FlashInfer-Bench"]
PARQUET_DIR = Path(__file__).resolve().parent.parent / "data" / "parquet"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmark"


def _build_definition(row: dict) -> dict:
    definition: dict = {
        "name": row["name"],
        "hf_id": row.get("hf_id", None),
        "description": row["description"],
        "axes": json.loads(row["axes"]),
        "custom_inputs_entrypoint": row.get("custom_inputs_entrypoint", None),
        "inputs": json.loads(row["inputs"]),
        "outputs": json.loads(row["outputs"]),
        "reference": row["reference"],
    }
    return definition


def _process_subset(subset: str) -> None:
    df = pd.read_parquet(PARQUET_DIR / f"{subset}.parquet")
    for row in df.to_dict(orient="records"):
        problem_dir = OUTPUT_DIR / subset / row["name"]
        problem_dir.mkdir(parents=True, exist_ok=True)

        (problem_dir / "definition.json").write_text(
            json.dumps(_build_definition(row), indent=4) + "\n"
        )
        (problem_dir / "reference.py").write_text(row["reference"])

        workloads = json.loads(row["workloads"])
        with open(problem_dir / "workload.jsonl", "w") as f:
            for workload in workloads:
                f.write(json.dumps(workload) + "\n")

    print(f"  -> {len(df)} problems written to {OUTPUT_DIR / subset}")


def main() -> None:
    for subset in SUBSETS:
        print(f"Converting {subset} ...")
        _process_subset(subset)
    print("Done.")


if __name__ == "__main__":
    main()
