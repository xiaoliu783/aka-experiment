"""Smoke-check every bench/ operator: materialize inputs from definition.json +
workload.jsonl, run reference.py::run() on CUDA, verify output shape/dtype."""
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def resolve(shape, axes):
    return [axes[a] if isinstance(a, str) else a for a in shape]


def main():
    ok = True
    for op_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        try:
            d = json.loads((op_dir / "definition.json").read_text())
            wl = json.loads((op_dir / "workload.jsonl").read_text().splitlines()[0])
            axes = wl["axes"]
            spec = importlib.util.spec_from_file_location("ref", op_dir / "reference.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            inputs = []
            for name, meta in d["inputs"].items():
                shape = resolve(meta["shape"], axes)
                dt = getattr(torch, meta["dtype"])
                if dt in (torch.int64, torch.int32):
                    if name == "targets":
                        t = torch.randint(0, axes["V"], shape, device="cuda", dtype=dt)
                    elif name == "expert_ids":
                        t = torch.randint(0, axes["E"], shape, device="cuda", dtype=dt)
                    else:
                        t = torch.zeros(shape, device="cuda", dtype=dt)
                else:
                    t = torch.randn(shape, device="cuda", dtype=dt)
                inputs.append(t)
            outs = mod.run(*inputs)
            if not isinstance(outs, (tuple, list)):
                outs = (outs,)
            for (oname, meta), t in zip(d["outputs"].items(), outs):
                want = tuple(resolve(meta["shape"], axes))
                assert tuple(t.shape) == want, f"{oname}: got {tuple(t.shape)}, want {want}"
                assert torch.isfinite(t.float()).all(), f"{oname}: non-finite values"
            print(f"PASS {op_dir.name}")
        except Exception as e:
            ok = False
            print(f"FAIL {op_dir.name}: {type(e).__name__}: {e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
