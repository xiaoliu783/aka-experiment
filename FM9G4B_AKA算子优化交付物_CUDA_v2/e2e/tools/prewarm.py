#!/usr/bin/env python3
"""Compile the runtime extension outside the training loop.

The single ``load_inline`` in ``runtime/replace/ext.py`` is built on first import.
Building it inside a torchrun worker would put the build behind every rank at
once, and it would land inside the first measured iteration; the launcher
therefore runs this once, and the workers then find a warm
``TORCH_EXTENSIONS_DIR`` and only ``dlopen`` the cached shared object.

Each entry is also exercised with dummy tensors of the shapes the training run
produces, so this doubles as a load/wiring check: a missing symbol or a bad
signature fails here instead of mid-iteration.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.replace import ext  # noqa: E402

DEV = 'cuda'
S, B = 512, 1
H, F = 2560, 1600


def _flat():
    """Every flat-family dimension the 4B model produces under TP4 x PP2."""
    out = []
    for n in (47006720, 1966080, 1638400, 8192000, 4096000, 2560):
        def add(n=n):
            mg = torch.randn(n, device=DEV, dtype=torch.float32)
            gr = torch.randn(n, device=DEV, dtype=torch.bfloat16)
            ext.add_ip(mg, gr)
            del mg, gr
        out.append(('add_ip', n, add))

        def scale(n=n):
            t = torch.randn(n, device=DEV, dtype=torch.float32)
            ext.scale_ip(t, 1.0)
            del t
        out.append(('scale_ip', n, scale))

        def copy(n=n):
            a = torch.randn(n, device=DEV, dtype=torch.float32)
            b = torch.empty_like(a)
            ext.copy_ip(a, b)
            del a, b
        out.append(('copy_ip', n, copy))

    def fill():
        buf = torch.zeros(539832320, device=DEV, dtype=torch.float32)
        ext.fill_ip(buf, 0.0)
        del buf
    out.append(('fill_ip', 539832320, fill))

    def l2():
        ts = [torch.randn(1966080, device=DEV, dtype=torch.float32),
              torch.randn(1638400, device=DEV, dtype=torch.float32),
              torch.randn(2560, device=DEV, dtype=torch.float32)]
        ext.l2_norm(ts)
        del ts
    out.append(('l2_norm', 3, l2))
    return out


def _rows():
    out = []

    def rms():
        x = torch.randn(S, B, H, device=DEV, dtype=torch.bfloat16)
        w = torch.randn(H, device=DEV, dtype=torch.bfloat16)
        gy = torch.randn_like(x)
        rstd = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        xn = (x * rstd).to(x.dtype)
        y = torch.empty_like(x)
        xn2 = torch.empty_like(x)
        rstd2 = torch.empty(x.shape[:-1] + (1,), dtype=torch.float32, device=DEV)
        ext.rmsnorm_fwd(x, w, 1e-6, y, xn2, rstd2)
        dgrad = torch.empty_like(x)
        wgrad = torch.empty(H, dtype=torch.bfloat16, device=DEV)
        ext.rmsnorm_bwd(gy, xn2, rstd2, w, dgrad, wgrad)
        del x, w, gy, rstd, xn, dgrad, wgrad
    out.append(('rmsnorm_bwd', H, rms))

    for f in (F, 2 * F):
        def sw(f=f):
            packed = torch.randn(S, B, 2 * f, device=DEV, dtype=torch.bfloat16)
            o = torch.empty(S, B, f, device=DEV, dtype=torch.bfloat16)
            ext.swiglu_fwd(packed, o)
            b = torch.empty(S, B, 2 * f, device=DEV, dtype=torch.bfloat16)
            ext.swiglu_bwd(o, packed, b)
            del packed, o, b
        out.append(('swiglu', f, sw))

    def bda():
        x = torch.randn(S * B, H, device=DEV, dtype=torch.bfloat16)
        r = torch.randn_like(x)
        o = torch.empty_like(x)
        ext.bda_add(x, r, 0.1778, o)
        del x, r, o
    out.append(('bda_add', H, bda))

    # RoPE on the real [S, B, NH, D] strided view: q/k are slices of one packed
    # qkv GEMM output, so the sequence stride is (NH_q + 2*NH_kv)*D.
    packed = torch.randn(S, B, 30, 64, device=DEV, dtype=torch.bfloat16)
    assert packed.is_contiguous()
    q_view = packed.narrow(2, 0, 10)
    k_view = packed.narrow(2, 10, 1)
    cos = torch.rand(S, 64, device=DEV, dtype=torch.float32)
    sin = torch.rand(S, 64, device=DEV, dtype=torch.float32)
    for name, view in (('rope_q', q_view), ('rope_k', k_view)):
        def rp(view=view):
            out = torch.empty(view.shape, dtype=view.dtype, device=view.device)
            ext.rope_fwd(view, cos, sin, out)
            ext.rope_bwd(out, cos, sin, view.clone())
            del out
        out.append(('rope_fwd/bwd', name, rp))

    def ms():
        sc = torch.randn(10, S, S, device=DEV, dtype=torch.bfloat16)
        p = torch.empty_like(sc)
        ext.msoftmax_fwd(sc, p)
        ds = torch.empty_like(sc)
        ext.msoftmax_bwd(p, sc, ds)
        del sc, p, ds
    out.append(('msoftmax', S, ms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None,
                    help="substring filter over the entry name")
    args = ap.parse_args()
    torch.cuda.init()
    t0 = time.time()
    entries = _flat() + _rows()
    for name, key, fn in entries:
        if args.only and args.only not in name:
            continue
        ts = time.time()
        fn()
        torch.cuda.synchronize()
        print('%-14s %-12s %6.3fs' % (name, str(key), time.time() - ts), flush=True)
    print('build+run total %.1fs' % (time.time() - t0), flush=True)
    print(ext.notes(), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
