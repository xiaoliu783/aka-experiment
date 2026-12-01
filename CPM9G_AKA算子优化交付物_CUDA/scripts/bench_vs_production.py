#!/usr/bin/env python3
"""bench_vs_production.py — compiled-mode solutions vs the REAL production
closed-source kernels (ixblas/ixattnbkd/ixte), on the real per-rank dims.

ixbench scores the 4 closed-source ops against the *eager pytorch* reference
(what the definition provides). That answers "does compile beat eager" but NOT
"does compile beat the vendor kernel that training actually runs". Integration
decisions must use this script. Timing mirrors ix_bench time_cuda_events
(serialized, L2-flushed, median).

Usage: python bench_vs_production.py [gpu_id]
"""
import importlib.util
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load_kernel(op):
    spec = importlib.util.spec_from_file_location(f"k_{op}", ROOT / "ops" / op / "kernel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def time_fn(fn, warmup=20, iters=50):
    """Median wall ms, serialized with L2 flush (mirrors ix_bench cuda_events)."""
    l2 = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="cuda")
    for _ in range(warmup):
        l2.zero_(); torch.cuda.synchronize(); fn()
    ts = []
    for _ in range(iters):
        l2.zero_(); torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def bench_attn():
    B, S, H, D = 1, 256, 8, 128
    torch.manual_seed(0)
    dout = torch.randn(B * S, H, D, device="cuda", dtype=torch.bfloat16)
    qkv = [torch.randn(B * S, H, D, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3)]
    from flash_attn import flash_attn_varlen_func
    cu = torch.arange(0, (B + 1) * S, S, device="cuda", dtype=torch.int32)

    def prod_bwd():
        out = flash_attn_varlen_func(qkv[0], qkv[1], qkv[2], cu, cu, S, S, causal=True)
        torch.autograd.backward(out, dout, retain_graph=False)
        for t in qkv:
            t.grad = None

    prod = time_fn(prod_bwd)

    k = load_kernel("cpm9g_flash_attn_bwd")
    d4 = dout.reshape(B, S, H, D)
    qs = [torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3)]

    def sol_bwd():
        k.run(d4, qs[0], qs[1], qs[2])

    sol = time_fn(sol_bwd)
    print(f"flash_attn_bwd (fwd+bwd span): production={prod:.3f}ms  compiled={sol:.3f}ms  "
          f"ratio(prod/comp)={prod / sol:.3f}x")
    return prod, sol


def bench_rmsnorm():
    R, H = 256, 4096
    torch.manual_seed(0)
    x = torch.randn(R, 1, H, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(H, device="cuda", dtype=torch.bfloat16)
    gy = torch.randn(R, 1, H, device="cuda", dtype=torch.bfloat16)
    from transformer_engine.pytorch import ixte_torch
    eps = 1e-5
    # production fwd once to obtain saved state (memory_efficient=True saves output)
    output, invvar = ixte_torch.rms_forward_affine(x, [H], w, eps)

    def prod_bwd():
        ixte_torch.rms_backward_affine(gy, invvar, output, [H], w,
                                       False, None, eps, True)

    prod = time_fn(prod_bwd)

    k = load_kernel("cpm9g_rmsnorm_bwd")
    # compiled solution consumes (gy, xn, rstd, norm_weight); derive from prod state
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps).to(torch.bfloat16)
    xn = (xf * rstd.float()).to(torch.bfloat16)

    def sol_bwd():
        k.run(gy, xn, rstd, w)

    sol = time_fn(sol_bwd)
    print(f"rmsnorm_bwd:                     production={prod:.3f}ms  compiled={sol:.3f}ms  "
          f"ratio(prod/comp)={prod / sol:.3f}x")
    return prod, sol


def bench_swiglu():
    R, F = 256, 3584
    torch.manual_seed(0)
    packed = torch.randn(R, 1, 2 * F, device="cuda", dtype=torch.bfloat16)
    gy = torch.randn(R, 1, F, device="cuda", dtype=torch.bfloat16)
    from transformer_engine.pytorch import ixte_torch

    def prod_bwd():
        ixte_torch.dswiglu(packed, gy)

    prod = time_fn(prod_bwd)

    k = load_kernel("cpm9g_swiglu_bwd")
    gate = packed[..., :F].contiguous()
    up = packed[..., F:].contiguous()

    def sol_bwd():
        k.run(gy, gate, up)

    sol = time_fn(sol_bwd)
    print(f"swiglu_bwd:                      production={prod:.3f}ms  compiled={sol:.3f}ms  "
          f"ratio(prod/comp)={prod / sol:.3f}x")
    return prod, sol


def bench_gemm():
    # one representative shape set (qkv fwd + gateup fwd + lmhead fwd)
    shapes = [("qkv_fwd", 256, 4096, 3072), ("gateup_fwd", 256, 4096, 7168),
              ("lmhead_fwd", 256, 4096, 29925), ("gateup_dw", 7168, 256, 4096)]
    k = load_kernel("cpm9g_gemm")
    torch.manual_seed(0)
    for name, M, K, N in shapes:
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        prod = time_fn(lambda: torch.mm(a, b))
        sol = time_fn(lambda: k.run(a, b))
        print(f"gemm {name:<10} [{M}x{K}x{N}]: production={prod:.3f}ms  compiled={sol:.3f}ms  "
              f"ratio={prod / sol:.3f}x")


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "0"
    torch.cuda.set_device(int(dev))
    print(f"device: {torch.cuda.get_device_name()}")
    bench_gemm()
    bench_attn()
    bench_rmsnorm()
    bench_swiglu()


if __name__ == "__main__":
    main()
