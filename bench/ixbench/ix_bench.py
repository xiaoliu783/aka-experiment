#!/usr/bin/env python3
"""ix-bench: SOL-ExecBench-compatible kernel evaluator for Iluvatar CoreX GPUs.

Runs an AKA/SOL operator workspace (definition.json + workload.jsonl +
solution.json + kernel.py [+ config.json]) end-to-end on a 天数智芯 (Iluvatar)
BI-V150 card and emits SOL-format traces JSONL, so the unmodified AKA harness
(`test_kernel.py` -> `sol-execbench` CLI) drives it unchanged.

Interface & semantics are ported from SOL-ExecBench (~/AKA/SOL-ExecBench):
  * evaluation flow        <- src/sol_execbench/driver/templates/eval_driver.py
  * input generation       <- src/sol_execbench/core/bench/io.py (gen_inputs)
  * shifting-pointer pool  <- src/sol_execbench/core/bench/io.py (ShiftingMemoryPoolAllocator)
  * correctness model      <- src/sol_execbench/core/bench/correctness.py
  * CUDA-event timing loop <- src/sol_execbench/core/bench/timing.py (bench_time_with_cuda_events)
  * trace schema           <- src/sol_execbench/core/data/trace.py (Trace/Evaluation/...)
Deviations from SOL are documented in RATIONALE.md next to this file.

Timing methodology (per solution `spec.languages`, see RATIONALE.md):
  * cuda_events (CUDA C++/pytorch/anything not triton): serialized CUDA-event
    span per iteration -- fresh shifting pointers, L2 flush (2x L2), sync,
    start.record() -> one call -> end.record(), sync; median of `iterations`.
    This mirrors the SOL "cupti" loop structure (serialized, cold-L2, span
    from just-before-first-kernel to just-after-last-kernel) as closely as
    CUDA events allow without a CUPTI activity API.
  * do_bench (triton/gluon): triton.testing.do_bench(warmup=25ms, rep=100ms,
    return_mode="median") -- the standard Triton pipelined methodology.
  The reference is always timed with the SAME methodology as the solution so
  `speedup_factor` is apples-to-apples within a trace.

Usage (CLI-compatible with `sol-execbench` as invoked by test_kernel.py):
    python ix_bench.py <problem_dir> --solution solution.json \
        [--config config.json] [-o traces.jsonl] [--timeout 1200] [-v] [--json]
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import datetime
import gc
import importlib.util
import json
import math
import operator as op
import random
import signal
import statistics
import sys
import tempfile
import traceback
from pathlib import Path

import torch

# --------------------------------------------------------------------------
# Data model (ported from sol_execbench.core.data)
# --------------------------------------------------------------------------

DTYPE_MAP = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float8_e4m3fn": getattr(torch, "float8_e4m3fn", None),
    "float8_e5m2": getattr(torch, "float8_e5m2", None),
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "bool": torch.bool,
}

DEFAULT_TOLERANCE = {
    "max_atol": 1e-2,
    "max_rtol": 1e-2,
    "required_matched_ratio": 0.99,
    "max_error_cap": None,
    "allow_negative_inf": False,
}

_BIN_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
            ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
            ast.Mod: op.mod, ast.Pow: op.pow}
_UNARY_OPS = {ast.UAdd: op.pos, ast.USub: op.neg}


def resolve_shape_expression(expr, vars: dict) -> int:
    """Safely evaluate an axis arithmetic expression (shapes.py in SOL)."""
    if isinstance(expr, int):
        return expr

    def eval_node(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise TypeError(f"Unsupported constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in vars:
                v = vars[node.id]
                if not isinstance(v, int):
                    raise TypeError(f"Variable '{node.id}' must be int")
                return v
            raise NameError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](eval_node(node.operand))
        raise TypeError(f"Unsupported expression node: {type(node).__name__}")

    value = eval_node(ast.parse(str(expr), mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f"Expression '{expr}' must evaluate to an integer")
    return value


def dtype_of(spec: dict) -> torch.dtype:
    name = spec["dtype"] if isinstance(spec, dict) else spec
    dt = DTYPE_MAP.get(name)
    if dt is None:
        raise ValueError(f"Unsupported dtype: {name}")
    return dt


class Definition:
    """Minimal Definition model (definition.py in SOL)."""

    def __init__(self, d: dict):
        self.raw = d
        self.name = d["name"]
        self.axes = d.get("axes", {})
        self.inputs = d.get("inputs", {})
        self.outputs = d.get("outputs", {})
        self.reference = d.get("reference", "")
        self.custom_inputs_entrypoint = d.get("custom_inputs_entrypoint")

    def resolved_axes(self, var_axes: dict) -> dict:
        out = {}
        for name, axis in self.axes.items():
            t = axis.get("type", "var")
            if t == "const":
                out[name] = int(axis["value"])
            elif t == "expr":
                out[name] = resolve_shape_expression(axis["expression"], {**out, **var_axes})
            else:  # var
                out[name] = int(var_axes[name])
        for k, v in var_axes.items():
            out.setdefault(k, int(v))
        return out

    def _shapes(self, specs: dict, axes: dict) -> dict:
        out = {}
        for name, spec in specs.items():
            shape = spec.get("shape")
            out[name] = None if shape is None else tuple(
                resolve_shape_expression(s, axes) for s in shape)
        return out

    def input_shapes(self, axes):
        return self._shapes(self.inputs, axes)

    def output_shapes(self, axes):
        return self._shapes(self.outputs, axes)


class Workload:
    def __init__(self, w: dict):
        self.raw = w
        self.uuid = w.get("uuid") or w.get("id") or "workload"
        self.axes = w.get("axes", {})
        self.inputs = w.get("inputs", {})
        self.tolerance = {**DEFAULT_TOLERANCE, **(w.get("tolerance") or {})}

    def dump(self) -> dict:
        """Trace `workload` field, key-for-key like SOL's Trace.model_dump()."""
        return {
            "axes": self.raw.get("axes", {}),
            "inputs": self.raw.get("inputs", {}),
            "uuid": self.uuid,
            "tolerance": self.tolerance,
        }


# --------------------------------------------------------------------------
# Input generation (ported from sol_execbench.core.bench.io)
# --------------------------------------------------------------------------

def _rand_tensor(shape, dtype, device):
    if dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        return torch.randn(shape, dtype=dtype, device=device)
    fp8 = tuple(t for t in (getattr(torch, "float8_e4m3fn", None),
                            getattr(torch, "float8_e5m2", None)) if t is not None)
    if fp8 and dtype in fp8:
        t = torch.randn(shape, dtype=torch.float32, device=device).clamp_(-2.0, 2.0)
        return t.to(dtype)
    if dtype is torch.bool:
        return torch.randint(0, 2, shape, dtype=torch.bool, device=device)
    if dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        ranges = {torch.int8: (-128, 128), torch.int16: (-1024, 1024),
                  torch.int32: (-1024, 1024), torch.int64: (-1024, 1024)}
        low, high = ranges[dtype]
        return torch.randint(low, high, shape, device=device, dtype=dtype)
    raise ValueError(f"Unsupported random dtype: {dtype}")


def _is_weight_matrix(name: str, shape) -> bool:
    if len(shape) < 2:
        return False
    suffixes = ("_weight", "_weights", "_proj", "_projs", "_proj_weight",
                "_proj_weights", "_weight_matrix")
    if name.endswith(suffixes) or name == "weight":
        return True
    stripped = name.rstrip("0123456789")
    return bool(stripped) and (stripped == "weight" or stripped.endswith(suffixes))


def _is_norm_weight(name: str) -> bool:
    if name == "norm_weight":
        return True
    if name.endswith("_weight"):
        prefix = name[: -len("_weight")]
        if prefix.endswith(("_norm", "_layernorm", "layernorm")):
            return True
        stripped = prefix.rstrip("0123456789")
        return bool(stripped) and stripped.endswith(("norm", "layernorm"))
    return False


def _is_norm_bias(name: str) -> bool:
    if name == "norm_bias":
        return True
    if name.endswith("_bias"):
        prefix = name[: -len("_bias")]
        if prefix.endswith(("_norm", "_layernorm", "layernorm")):
            return True
        stripped = prefix.rstrip("0123456789")
        return bool(stripped) and stripped.endswith(("norm", "layernorm"))
    return False


def _is_causal_attention_mask(name, shape, description) -> bool:
    if len(shape) < 2 or shape[-1] != shape[-2]:
        return False
    if name in ("attention_mask", "causal_mask"):
        return True
    return bool(description and "attention mask" in description.lower()
                and "causal" in description.lower())


def _is_binary_mask(name, description) -> bool:
    if name in ("x_mask", "text_mask", "aspect_ratio_mask", "drop_mask", "attention_mask"):
        return True
    if name.endswith("_mask") and description:
        d = description.lower()
        return any(k in d for k in ("binary", "{0, 1}", "0 or 1",
                                    "1.0 for valid", "0.0 for masked"))
    return False


def _is_rope_cos_sin(name: str) -> bool:
    return name in ("cos", "sin", "cos_cached", "sin_cached", "rope_cos", "rope_sin")


def _is_positive_tensor(name, description) -> bool:
    positives = ("rstd", "std", "variance", "var")
    if name in positives:
        return True
    if name.endswith(("_rstd", "_std", "_variance", "_var")):
        return True
    base = name.rstrip("0123456789")
    return base in positives or base.endswith(("_rstd", "_std", "_var"))


def _is_ssm_decay(name: str) -> bool:
    return name in ("A", "A_log", "A_cumsum", "g")


def _is_softmax_output(name, description) -> bool:
    if name in ("attn_weights", "attention_weights", "routing_weights"):
        return True
    return bool(description and "softmax" in description.lower()
                and "output" in description.lower())


def _heuristic_tensor(name, shape, dtype, device, description):
    """Name-based input distributions identical to SOL's io.py heuristics."""
    if not dtype.is_floating_point:
        return None
    if _is_norm_weight(name):
        return torch.ones(shape, dtype=dtype, device=device)
    if _is_norm_bias(name):
        return torch.zeros(shape, dtype=dtype, device=device)
    if _is_causal_attention_mask(name, shape, description):
        seq = shape[-1]
        mask = torch.zeros(shape, dtype=dtype, device=device)
        causal = torch.triu(torch.ones(seq, seq, device=device), diagonal=1).bool()
        mask[..., causal] = torch.finfo(dtype).min
        return mask
    if _is_binary_mask(name, description):
        return torch.randint(0, 2, shape, device=device).to(dtype)
    if _is_rope_cos_sin(name):
        t = torch.randn(shape, dtype=torch.float32, device=device).clamp_(-math.pi, math.pi)
        return torch.cos(t).to(dtype) if name in ("cos", "cos_cached", "rope_cos") \
            else torch.sin(t).to(dtype)
    if _is_positive_tensor(name, description):
        return torch.randn(shape, dtype=dtype, device=device).abs() + 0.1
    if _is_ssm_decay(name):
        if name == "A_cumsum":
            raw = torch.empty(shape, dtype=dtype, device=device).uniform_(-0.1, 0.0)
            return raw.cumsum(dim=-1)
        if name == "A_log":
            return torch.empty(shape, dtype=dtype, device=device).uniform_(-5.0, -1.0)
        if name == "A":
            return torch.empty(shape, dtype=dtype, device=device).uniform_(-1.0, -0.001)
        return torch.empty(shape, dtype=dtype, device=device).uniform_(-5.0, 0.0)
    if _is_softmax_output(name, description):
        return torch.softmax(torch.randn(shape, dtype=torch.float32, device=device),
                             dim=-1).to(dtype)
    if _is_weight_matrix(name, shape):
        return torch.randn(shape, dtype=dtype, device=device) / math.sqrt(shape[-1])
    return None


def gen_inputs(definition: Definition, workload: Workload, device: str,
               custom_inputs_fn=None):
    """Generate inputs in definition order (gen_inputs in SOL io.py)."""
    shapes = definition.input_shapes(workload.axes)
    dev = torch.device(device)
    out = []
    custom_tensors = None
    if custom_inputs_fn is not None:
        scalars = {k: v["value"] for k, v in workload.inputs.items()
                   if v.get("type") == "scalar"}
        custom_tensors = custom_inputs_fn({**workload.axes, **scalars}, dev)

    for name, spec in definition.inputs.items():
        dt = dtype_of(spec)
        wi = workload.inputs.get(name, {})
        wtype = wi.get("type", "random")
        if wtype == "scalar":
            out.append(wi["value"])
        elif wtype == "custom":
            if custom_tensors is None or name not in custom_tensors:
                raise RuntimeError(
                    f"CustomInput '{name}' requires definition.custom_inputs_entrypoint")
            val = custom_tensors[name]
            out.append(val.to(device=dev, non_blocking=True)
                       if isinstance(val, torch.Tensor) else val)
        elif wtype == "safetensors":
            raise RuntimeError("safetensors inputs are not supported by ix-bench")
        else:  # random
            shape = shapes[name]
            if shape is None:
                out.append(_rand_tensor((), dt, dev).item())
                continue
            desc = spec.get("description")
            value = _heuristic_tensor(name, shape, dt, dev, desc)
            if value is None:
                value = _rand_tensor(list(shape), dt, dev)
            out.append(value)
    return out


def allocate_outputs(definition: Definition, axes: dict, device: str):
    """Zero-filled DPS outputs in definition order (allocate_outputs in SOL)."""
    shapes = definition.output_shapes(axes)
    return [torch.zeros(shapes[n], dtype=dtype_of(s), device=device)
            for n, s in definition.outputs.items()]


def normalize_outputs(out, device, output_names, output_dtypes):
    """Normalize a return-style result to {name: tensor} (SOL io.py)."""
    def to_tensor(name, v):
        if isinstance(v, torch.Tensor):
            return v.to(device) if v.device != device else v
        return torch.tensor(v, dtype=output_dtypes[name], device=device)

    if isinstance(out, dict):
        return {k: to_tensor(k, v) for k, v in out.items() if k in output_dtypes}
    if isinstance(out, torch.Tensor) or isinstance(out, (int, float, bool)):
        if len(output_names) != 1:
            raise RuntimeError("Single value returned but multiple outputs defined")
        return {output_names[0]: to_tensor(output_names[0], out)}
    if isinstance(out, (tuple, list)):
        if len(out) != len(output_names):
            raise RuntimeError(f"Got {len(out)} outputs, expected {len(output_names)}")
        return {n: to_tensor(n, v) for n, v in zip(output_names, out)}
    raise RuntimeError("Unexpected return type from solution")


# --------------------------------------------------------------------------
# Correctness (ported from sol_execbench.core.bench.correctness)
# --------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanity_failure(sol_t, ref_t, allow_neg_inf):
    ref_nf = ~torch.isfinite(ref_t)
    sol_nf = ~torch.isfinite(sol_t)
    if allow_neg_inf:
        both = (ref_t == float("-inf")) & (sol_t == float("-inf"))
        ref_nf &= ~both
        sol_nf &= ~both
    if ref_nf.any().item() or sol_nf.any().item():
        has_nan = torch.isnan(sol_t).any().item() or torch.isnan(ref_t).any().item()
        return {"max_relative_error": 0.0, "max_absolute_error": 0.0,
                "has_nan": bool(has_nan), "has_inf": not has_nan, "extra": None}
    ref_norm = torch.linalg.vector_norm(ref_t.to(torch.float32))
    if ref_norm.item() > 0 and \
            torch.linalg.vector_norm(sol_t.to(torch.float32)).item() == 0:
        e = float(ref_norm.item())
        return {"max_relative_error": e, "max_absolute_error": e,
                "has_nan": False, "has_inf": False, "extra": None}
    return None


def compute_error_stats(output, reference, tol):
    """(correctness_dict, exceeds_tolerance) -- compute_error_stats in SOL."""
    x = output.to(torch.float32)
    y = reference.to(torch.float32)
    allow_neg_inf = tol["allow_negative_inf"]

    sanity = _sanity_failure(x, y, allow_neg_inf)
    if sanity is not None:
        return sanity, True

    if allow_neg_inf:
        both = (x == float("-inf")) & (y == float("-inf"))
        x, y = x[~both], y[~both]

    abs_error = torch.abs(x - y)
    n = abs_error.numel()
    if n == 0:
        return {"max_relative_error": 0.0, "max_absolute_error": 0.0,
                "has_nan": False, "has_inf": False, "extra": None}, False

    max_abs = float(abs_error.max().item())
    bound = tol["max_atol"] + tol["max_rtol"] * torch.abs(y)
    exceeds_mask = (abs_error > bound) | ~torch.isfinite(abs_error)
    matched = max(0.0, min(1.0, 1.0 - float(exceeds_mask.sum().item()) / float(n)))
    exceeds_tol = matched < tol["required_matched_ratio"]
    if tol["max_error_cap"] is not None and max_abs > tol["max_error_cap"]:
        exceeds_tol = True
    rel = abs_error / torch.clamp(torch.abs(y), min=tol["max_atol"])
    return {"max_relative_error": float(rel.max().item()),
            "max_absolute_error": max_abs,
            "has_nan": False, "has_inf": False, "extra": None}, exceeds_tol


# --------------------------------------------------------------------------
# Shifting-pointer memory pool (simplified ShiftingMemoryPoolAllocator, SOL io.py)
# --------------------------------------------------------------------------

class ShiftingPool:
    """Fresh data_ptr per call; source data copied into an advancing offset.

    Same constants as SOL: 256 B alignment, seeded random shift of up to
    2048 B per iteration, outputs zero-filled at each new offset.
    """
    _ALIGN = 256
    _MAX_SHIFT = 2048

    def __init__(self, inputs, outputs, total_iterations, seed=0):
        self._idx = 0
        self._total = total_iterations
        rng = random.Random(seed)
        mult = self._MAX_SHIFT // self._ALIGN
        blocks = [0]
        for _ in range(max(0, total_iterations - 1)):
            blocks.append(blocks[-1] + rng.randint(1, mult))
        self._blocks = blocks
        self._inputs = [self._entry(t) if isinstance(t, torch.Tensor)
                        else {"scalar": t} for t in inputs]
        self._outputs = [self._entry(t) for t in outputs]

    def _entry(self, t):
        # Inputs produced by gen_inputs/allocate_outputs are always contiguous
        # with storage_offset 0; clone defensively so the flat copy below is
        # exact regardless of the caller's layout.
        src = t.detach().contiguous().clone()
        numel = src.numel()
        block = max(1, self._ALIGN // src.element_size())
        pool = torch.empty(numel + self._blocks[-1] * block,
                           dtype=src.dtype, device=src.device)
        return {"pool": pool, "source": src.view(-1), "shape": tuple(src.shape),
                "strides": src.stride(), "numel": numel, "block": block}

    def get_unique_args(self):
        if self._idx >= self._total:
            raise RuntimeError(f"ShiftingPool exhausted at call {self._idx + 1}")
        start = self._blocks[self._idx]
        args = []
        for e in self._inputs:
            if "scalar" in e:
                args.append(e["scalar"])
                continue
            off = start * e["block"]
            e["pool"].narrow(0, off, e["numel"]).copy_(e["source"])
            args.append(e["pool"].as_strided(e["shape"], e["strides"], off))
        for e in self._outputs:
            off = start * e["block"]
            e["pool"].narrow(0, off, e["numel"]).zero_()
            args.append(e["pool"].as_strided(e["shape"], e["strides"], off))
        self._idx += 1
        return args


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------

def l2_cache_bytes(device=0) -> int:
    """L2 size via cudaDeviceGetAttribute(cudaDevAttrL2CacheSize=38).

    torch 2.4.1+corex does not expose props.L2_cache_size, so query the
    CoreX runtime directly; fall back to 128 MB if unavailable.
    """
    try:
        rt = ctypes.CDLL("libcudart.so")
        v = ctypes.c_int(0)
        if rt.cudaDeviceGetAttribute(ctypes.byref(v), 38, device) == 0 and v.value > 0:
            return int(v.value)
    except Exception:
        pass
    return 128 * 1024 * 1024


def time_cuda_events(fn, inputs, outputs, warmup, rep, seed, device="cuda"):
    """Serialized CUDA-event span timing -- the CUPTI-closest methodology.

    Per timed iteration (mirrors the SOL cupti loop structure):
      pool.get_unique_args() -> L2 flush -> synchronize ->
      start.record() -> fn(*args) -> end.record() -> synchronize
    Returns median ms. Residual difference vs CUPTI: the event span starts at
    the start-event (stream empty) instead of the first kernel's GPU start, so
    first-launch dispatch latency (~0.3 us measured on BI-V150) is included;
    inter-kernel gaps are included exactly like the SOL CUPTI span.
    """
    cache = torch.empty(2 * l2_cache_bytes(), dtype=torch.int8, device=device)
    pool = ShiftingPool(inputs, outputs, warmup + rep, seed=seed)
    with torch.cuda.device(device):
        torch.cuda.synchronize()
        for _ in range(warmup):
            args = pool.get_unique_args()
            cache.zero_()
            torch.cuda.synchronize()
            fn(*args)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for i in range(rep):
            args = pool.get_unique_args()
            cache.zero_()
            torch.cuda.synchronize()
            starts[i].record()
            fn(*args)
            ends[i].record()
            torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    del pool, cache
    return statistics.median(times)


def time_do_bench(fn, inputs, outputs, device="cuda"):
    """triton.testing.do_bench, standard Triton methodology (ms, median)."""
    from triton.testing import do_bench
    with torch.cuda.device(device):
        return do_bench(lambda: fn(*inputs, *outputs),
                        warmup=25, rep=100, return_mode="median")


EVENTS_LANGUAGES = {"cuda_cpp", "cutlass", "cudnn", "cublas"}


def timing_for_languages(languages) -> str:
    """Dispatch rule: CUDA C++ family -> cuda_events; triton/gluon -> do_bench;
    anything else (pytorch eager, ...) -> cuda_events (closest to CUPTI span)."""
    langs = {str(x).lower() for x in languages or []}
    if langs & EVENTS_LANGUAGES:
        return "cuda_events"
    if langs and langs <= {"triton", "gluon"}:
        return "do_bench"
    return "cuda_events"


def time_callable(fn, inputs, outputs, method, warmup, rep, seed, device):
    if method == "do_bench":
        return time_do_bench(fn, inputs, outputs, device)
    return time_cuda_events(fn, inputs, outputs, warmup, rep, seed, device)


# --------------------------------------------------------------------------
# Module loading
# --------------------------------------------------------------------------

def _import_from_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference(definition: Definition, staging: Path):
    """Exec definition.reference into a real file (@triton.jit needs source)."""
    ref_file = staging / "_reference.py"
    ref_file.write_text(definition.reference)
    mod = _import_from_file(ref_file, "_reference")
    fn = getattr(mod, "run", None)
    if fn is None:
        raise RuntimeError("Reference code does not define a top-level 'run' function")
    custom = getattr(mod, definition.custom_inputs_entrypoint, None) \
        if definition.custom_inputs_entrypoint else None
    return fn, custom


def load_solution_fn(problem_dir: Path, solution: dict, staging: Path):
    """Resolve spec.entry_point ('kernel.py::run') to a callable.

    Sources with inline 'content' (submission.json style) are materialized
    into the staging dir; path-only sources are read from the problem dir.
    """
    spec = solution.get("spec", {})
    entry = spec.get("entry_point", "kernel.py::run")
    mod_part, _, func_name = entry.rpartition("::")
    if not mod_part:
        mod_part, func_name = entry, "run"

    for src in solution.get("sources", []):
        if "content" in src:  # submission.json style: inline sources
            dest = staging / src["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(src["content"])

    rel = mod_part if mod_part.endswith((".py", ".so")) else mod_part + ".py"
    # Import from the workspace when the file lives there (matches SOL, which
    # evaluates in-place with cwd=problem_dir); fall back to the staging dir
    # holding materialized inline sources.
    src_root = problem_dir if (problem_dir / rel).is_file() else staging
    mod_file = src_root / rel
    if not mod_file.is_file():
        raise RuntimeError(f"entry point module not found: {rel}")

    mod_name = mod_part.removesuffix(".py").replace("/", ".")
    sys.path.insert(0, str(src_root))
    try:
        mod = _import_from_file(mod_file, f"_solution_{mod_name}")
    finally:
        sys.path.pop(0)
    fn = getattr(mod, func_name, None)
    if fn is None:
        raise RuntimeError(f"entry point function '{func_name}' not found in {mod_part}")
    return fn


# --------------------------------------------------------------------------
# Environment snapshot & trace emission
# --------------------------------------------------------------------------

def env_snapshot(device: str) -> dict:
    libs = {"torch": torch.__version__}
    try:
        import triton
        libs["triton"] = getattr(triton, "__version__", "unknown")
    except Exception:
        pass
    if getattr(torch.version, "cuda", None):
        libs["cuda"] = torch.version.cuda
    corex = Path("/usr/local/corex/release-corex.txt")
    try:
        if corex.is_file():
            for line in corex.read_text().splitlines():
                if line.strip():
                    libs["corex"] = line.strip()
                    break
    except Exception:
        pass
    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"hardware": hardware, "libs": libs}


def make_trace(definition_name, workload: Workload, solution_name, status,
               environment, log="", correctness=None, performance=None) -> dict:
    """Trace JSON, field-for-field compatible with SOL's Trace.model_dump()."""
    evaluation = {
        "status": status,
        "environment": environment,
        "timestamp": datetime.datetime.now().isoformat(),
        "log": log,
        "correctness": correctness,
        "performance": performance,
    }
    return {
        "definition": definition_name,
        "workload": workload.dump(),
        "solution": solution_name,
        "evaluation": evaluation,
    }


# --------------------------------------------------------------------------
# Per-workload evaluation (mirrors eval_driver.py main loop)
# --------------------------------------------------------------------------

CORRECTNESS_ROUNDS = 10  # eval_driver.py: 10 rounds with fresh inputs


def evaluate_workload(definition, workload, ref_fn, custom_fn, user_fn, dps,
                      config, environment, device, verbose=False):
    tol = workload.tolerance
    axes = definition.resolved_axes(workload.axes)
    output_names = list(definition.outputs.keys())
    output_dtypes = {k: dtype_of(v) for k, v in definition.outputs.items()}

    def fail(status, msg):
        return make_trace(definition.name, workload, config["solution_name"],
                          status, environment, log=msg)

    def call_and_collect(fn, inputs, is_dps):
        if is_dps:
            outs = allocate_outputs(definition, axes, device)
            fn(*inputs, *outs)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            return outs
        result = fn(*inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        d = normalize_outputs(result, device=torch.device(device),
                              output_names=output_names, output_dtypes=output_dtypes)
        return [d[n] for n in output_names]

    # -- correctness: N rounds with fresh inputs (eval_driver.py) --
    best = {"max_relative_error": 0.0, "max_absolute_error": 0.0,
            "has_nan": False, "has_inf": False, "extra": None}
    inputs = None
    for rnd in range(CORRECTNESS_ROUNDS):
        try:
            inputs = gen_inputs(definition, workload, device, custom_fn)
        except Exception as e:
            return fail("RUNTIME_ERROR", f"gen_inputs failed: {e}")
        try:
            ref_outs = call_and_collect(ref_fn, inputs, False)
        except Exception as e:
            return fail("INVALID_REFERENCE",
                        f"Reference run() failed: {e}\n{traceback.format_exc()}")
        try:
            user_outs = call_and_collect(user_fn, inputs, dps)
        except Exception as e:
            return fail("RUNTIME_ERROR",
                        f"User function failed: {e}\n{traceback.format_exc()}")

        if rnd == 0:
            for r, u in zip(ref_outs, user_outs):
                if r.shape != u.shape:
                    return fail("INCORRECT_SHAPE", "")
                if r.dtype != u.dtype:
                    return fail("INCORRECT_DTYPE", "")

        for r, u in zip(ref_outs, user_outs):
            c, exceeds = compute_error_stats(u, r, tol)
            if c["max_absolute_error"] > best["max_absolute_error"]:
                best = c
            if c["has_nan"]:
                best = c
            elif c["has_inf"] and not best["has_nan"]:
                best = c
            if exceeds:
                return make_trace(definition.name, workload, config["solution_name"],
                                  "INCORRECT_NUMERICAL", environment, correctness=best)
        del ref_outs, user_outs

    # -- timing (same methodology for solution and reference) --
    method = config["timing_method"]
    if method == "auto":
        method = timing_for_languages(config["languages"])
    try:
        timing_outputs = allocate_outputs(definition, axes, device) if dps else []
        sol_ms = time_callable(user_fn, inputs, timing_outputs, method,
                               config["warmup_runs"], config["iterations"],
                               config["seed"], device)
    except Exception as e:
        return fail("RUNTIME_ERROR", f"Timing failed: {e}\n{traceback.format_exc()}")

    ref_ms = 0.0
    if config["benchmark_reference"]:
        try:
            ref_ms = time_callable(ref_fn, inputs, [], method,
                                   config["warmup_runs"], config["iterations"],
                                   config["seed"], device)
        except Exception:
            ref_ms = 0.0
    speedup = ref_ms / sol_ms if sol_ms > 0 else 0.0

    if verbose:
        print(f"  [{workload.uuid}] method={method} sol={sol_ms * 1e3:.2f}us "
              f"ref={ref_ms * 1e3:.2f}us speedup={speedup:.3f}x", file=sys.stderr)
    return make_trace(definition.name, workload, config["solution_name"], "PASSED",
                      environment, correctness=best,
                      performance={"latency_ms": sol_ms,
                                   "reference_latency_ms": ref_ms,
                                   "speedup_factor": speedup})


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="sol-execbench",
        description="ix-bench: SOL-compatible evaluator for Iluvatar CoreX GPUs")
    ap.add_argument("problem_dir", help="Operator workspace (definition.json, ...)")
    ap.add_argument("--solution", default="solution.json")
    ap.add_argument("--config", default=None)
    ap.add_argument("-o", "--output", default=None, help="Traces JSONL output path")
    ap.add_argument("--timeout", type=int, default=1200,
                    help="Total evaluation timeout in seconds")
    ap.add_argument("--json", action="store_true",
                    help="Also print traces JSONL to stdout")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    problem_dir = Path(args.problem_dir).resolve()
    sol_path = Path(args.solution)
    if not sol_path.is_absolute():
        sol_path = problem_dir / sol_path
    if not sol_path.is_file():
        print(f"[ix-bench] solution not found: {sol_path}", file=sys.stderr)
        return 2

    definition = Definition(json.loads((problem_dir / "definition.json").read_text()))
    workloads = []
    wpath = problem_dir / "workload.jsonl"
    for line in wpath.read_text().splitlines():
        if line.strip():
            workloads.append(Workload(json.loads(line)))
    solution = json.loads(sol_path.read_text())

    config = {"seed": 200, "warmup_runs": 10, "iterations": 50,
              "benchmark_reference": False, "timing_method": "auto"}
    cfg_path = Path(args.config) if args.config else problem_dir / "config.json"
    if not Path(cfg_path).is_absolute():
        cfg_path = problem_dir / cfg_path
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text())
        for k in ("seed", "warmup_runs", "iterations", "benchmark_reference"):
            if k in raw:
                config[k] = raw[k]
        tm = raw.get("timing_method", "auto")
        # legacy SOL values: cupti is unavailable on CoreX; cuda_events is the
        # CUPTI-closest method here.
        config["timing_method"] = {"cupti": "cuda_events"}.get(tm, tm)
    config["solution_name"] = solution.get("name", "solution")
    config["languages"] = solution.get("spec", {}).get("languages", [])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = env_snapshot(device)
    dps = bool(solution.get("spec", {}).get("destination_passing_style", False))

    out_path = Path(args.output) if args.output else None
    if out_path and not out_path.is_absolute():
        out_path = problem_dir / out_path

    traces = []

    def emit(trace):
        traces.append(trace)
        line = json.dumps(trace, allow_nan=False)
        if out_path:
            with out_path.open("a") as f:
                f.write(line + "\n")
        if args.json or out_path is None:
            print(line, flush=True)

    if out_path:
        out_path.write_text("")  # truncate

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(max(1, args.timeout))

    staging = Path(tempfile.mkdtemp(prefix="ix-bench-"))
    try:
        try:
            ref_fn, custom_fn = load_reference(definition, staging)
        except Exception as e:
            for wl in workloads:
                emit(make_trace(definition.name, wl, config["solution_name"],
                                "INVALID_REFERENCE", environment,
                                log=f"Failed to exec reference code: {e}"))
            return 0
        try:
            user_fn = load_solution_fn(problem_dir, solution, staging)
        except Exception as e:
            status = "COMPILE_ERROR" if ("ninja" in str(e) or "compil" in str(e).lower()) \
                else "RUNTIME_ERROR"
            for wl in workloads:
                emit(make_trace(definition.name, wl, config["solution_name"],
                                status, environment,
                                log=f"Failed to load solution: {e}\n"
                                    f"{traceback.format_exc()}"))
            return 0

        set_seed(config["seed"])
        for wl in workloads:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                trace = evaluate_workload(definition, wl, ref_fn, custom_fn, user_fn,
                                          dps, config, environment, device,
                                          verbose=args.verbose)
            except _Timeout:
                raise
            except Exception as e:
                trace = make_trace(definition.name, wl, config["solution_name"],
                                   "RUNTIME_ERROR", environment,
                                   log=f"Evaluator error: {e}\n{traceback.format_exc()}")
            emit(trace)
    except _Timeout:
        emitted = {t["workload"]["uuid"] for t in traces}
        for wl in workloads:
            if wl.uuid not in emitted:
                emit(make_trace(definition.name, wl, config["solution_name"],
                                "TIMEOUT", environment,
                                log=f"ix-bench total timeout {args.timeout}s exceeded"))
    finally:
        signal.alarm(0)

    passed = sum(1 for t in traces if t["evaluation"]["status"] == "PASSED")
    print(f"[ix-bench] {passed}/{len(traces)} workloads PASSED "
          f"(timing: {config['timing_method']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
