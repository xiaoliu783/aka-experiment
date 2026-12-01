# kernel_opt_swiglu_triton_a100_production

Profile-driven optimization of SOL-ExecBench op **swiglu**.

Swiglu

## Goal

**Minimize the GEOMEAN of per-workload kernel latency** (`performance.latency_us` in `memory/v<N>.json`), while keeping ALL workloads correct under their own SOL tolerances. A version that passes `test_kernel.py` is directly submittable to SOL-ExecBench.

## Config

- Target platform: `A100`
- Target framework: `Triton` (V0 starts as PyTorch; migrate the body of `run()` in `kernel.py`)
- gpu_wiki_path: ``
- Workloads (shape set): 1 in `workload.jsonl` (ground truth — do NOT edit)

## Ground truth (immutable)

- `definition.json`, `reference.py`, `workload.jsonl` — copied verbatim from the op dir.
- `test_kernel.py` — the SOL evaluator harness (immutable methodology).

## Workflow

- Edit `kernel.py` only (DPS `run()`; args = definition.inputs then definition.outputs).
- When migrating framework, also update `solution.json` `spec.languages` / `dependencies`.
- Validate + bench every iteration with `python test_kernel.py --version v<N>`.
