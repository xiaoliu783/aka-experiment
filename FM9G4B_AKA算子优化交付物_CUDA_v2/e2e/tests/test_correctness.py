#!/usr/bin/env python3
"""Correctness gate for the combined-best TP4 x PP2 kernel set.

Every check drives the extension entry the training patches actually call, on the
shapes and layouts the 4B model produces under TP4 x PP2, and compares against
the production eager expression:

  * flat families (add / scale / copy / fill) -- exact equality, the arithmetic is
    identical by construction;
  * L2 over a multi-shard clip list -- against the norm of the concatenation;
  * bda -- exact equality (the two bf16 roundings are reproduced explicitly);
  * rmsnorm backward -- against the declared VJP *and* against autograd through
    the production forward, so a sign or transpose error cannot hide;
  * swiglu fwd/bwd -- tolerance comparison against the eager formula;
  * RoPE fwd/bwd -- on the real strided [S,B,NH,D] view, against the fp32 eager
    chain, plus an autograd check that the gradient reaches the input;
  * causal softmax fwd/bwd -- against masked_fill+softmax(fp32)+to(bf16).

Tolerance: `relerr` floors its denominator at 1% of the reference RMS. bf16 has
~3 decimal digits, so for elements that are small relative to the tensor's own
magnitude the absolute error of one bf16 ulp dominates any per-element relative
measure; an absolute epsilon would reject a bit-identical result.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.replace import ext  # noqa: E402

RESULTS = []
DEV = 'cuda'
S, B, H, D = 512, 1, 2560, 64
NH_Q, NH_KV = 10, 1
FFN = 1600


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print('%-52s %s  %s' % (name, 'PASS' if ok else 'FAIL', detail), flush=True)


def relerr(a, b):
    a, b = a.float(), b.float()
    floor = 0.01 * b.pow(2).mean().sqrt().clamp_min(1e-30)
    return (a - b).abs() / b.abs().clamp_min(float(floor))


def close(a, b, tol=1e-2, frac=0.99):
    return bool((relerr(a, b) <= tol).float().mean().item() >= frac)


# ------------------------------------------------------------------ flat ----
def flat_checks():
    dims = (47006720, 1966080, 1638400, 8192000, 4096000, 2560)
    for n in dims:
        mg = torch.randn(n, device=DEV, dtype=torch.float32)
        gr = torch.randn(n, device=DEV, dtype=torch.bfloat16)
        ref = mg + gr
        got = mg.clone()
        ext.add_ip(got, gr)
        check('add in place N=%d' % n, torch.equal(got, ref))
        del mg, gr, ref, got
        torch.cuda.empty_cache()

    for n in dims:
        t = torch.randn(n, device=DEV, dtype=torch.float32)
        ref = t * 0.375
        got = t.clone()
        ext.scale_ip(got, 0.375)
        check('scale in place N=%d' % n, torch.equal(got, ref))
        del t, ref, got
        torch.cuda.empty_cache()

    a = torch.randn(1966080, device=DEV, dtype=torch.float32)
    b = torch.empty_like(a)
    ext.copy_ip(a, b)
    check('copy in place N=1966080', torch.equal(a, b))
    del a, b
    torch.cuda.empty_cache()

    # The PP2 grad buffer, at the size the real run reported.
    buf = torch.randn(539832320, device=DEV, dtype=torch.float32)
    ext.fill_ip(buf, 0.0)
    check('fill TP4PP2 buffer 539832320', bool((buf == 0).all()))
    del buf
    torch.cuda.empty_cache()

    # L2 over a multi-shard list: the contract is the norm of the concatenation.
    shards = [torch.randn(n, device=DEV, dtype=torch.float32)
              for n in (1966080, 1638400, 8192000, 4096000, 2560)]
    ref = torch.linalg.vector_norm(torch.cat(shards))
    got = ext.l2_norm(shards)[0]
    check('l2 over 5 shards', close(got, ref, 1e-5, 1.0),
          '%.6e vs %.6e' % (got.item(), ref.item()))
    del shards
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ bda -----
def bda_checks():
    n = S * B * H
    x = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    r = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    scale = 0.1778
    ext.bda_add(x, r, scale, out)
    check('bda add (double rounding, exact)', torch.equal(out, r + x * scale))
    # Odd element count takes the scalar path; it must agree too.
    n_odd = n - 1
    xo, ro = x[:n_odd], r[:n_odd]
    oo = torch.empty_like(xo)
    ext.bda_add(xo, ro, scale, oo)
    check('bda add odd tail (scalar path)', torch.equal(oo, ro + xo * scale))


# --------------------------------------------------------------- rmsnorm ----
def rmsnorm_checks():
    x = torch.randn(S, B, H, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(H, device=DEV, dtype=torch.bfloat16)
    eps = 1e-6
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    xn = (x * rstd).to(x.dtype)
    gy = torch.randn_like(x)

    gyf, xnf, rstdf, wf = (t.float() for t in (gy, xn, rstd, w))
    gyw = gyf * wf
    dgrad_ref = (rstdf * (gyw - xnf * (xnf * gyw).mean(-1, keepdim=True))).to(gy.dtype)
    wgrad_ref = (xnf * gyf).sum(dim=(0, 1)).to(gy.dtype)

    # Forward must reproduce the reference bit for bit AND emit the saved xn /
    # rstd the backward.
    y = torch.empty_like(x)
    xn2 = torch.empty_like(x)
    rstd2 = torch.empty(x.shape[:-1] + (1,), dtype=torch.float32, device=DEV)
    ext.rmsnorm_fwd(x, w, eps, y, xn2, rstd2)
    y_ref = (xn * w).to(x.dtype)
    check('rmsnorm fwd vs reference (exact)', torch.equal(y, y_ref))
    check('rmsnorm fwd saved xn', torch.equal(xn2, xn))
    check('rmsnorm fwd saved rstd', close(rstd2, rstd, 1e-6, 1.0))

    dgrad = torch.empty_like(x)
    wgrad = torch.empty(H, dtype=torch.bfloat16, device=DEV)
    ext.rmsnorm_bwd(gy, xn, rstd, w, dgrad, wgrad)
    check('rmsnorm bwd vs declared VJP',
          close(dgrad, dgrad_ref, 2e-2) and close(wgrad, wgrad_ref, 2e-2),
          'dgrad %.3f wgrad %.3f' % (
              (relerr(dgrad, dgrad_ref) <= 2e-2).float().mean().item(),
              (relerr(wgrad, wgrad_ref) <= 2e-2).float().mean().item()))

    xg = x.detach().float().requires_grad_(True)
    wg = w.detach().float().requires_grad_(True)
    rg = torch.rsqrt(xg.square().mean(-1, keepdim=True) + eps)
    yg = ((xg * rg).to(x.dtype) * wg).to(x.dtype)
    yg.backward(gy.float())
    check('rmsnorm bwd vs autograd (production forward)',
          close(dgrad, xg.grad.to(gy.dtype), 3e-2)
          and close(wgrad, wg.grad.to(gy.dtype), 3e-2))


# ---------------------------------------------------------------- swiglu ----
def swiglu_checks():
    for F in (FFN, 2 * FFN):
        # The real call site: the fc1 GEMM writes one packed [.., 2F] tensor.
        packed = torch.randn(S, B, 2 * F, device=DEV, dtype=torch.bfloat16)
        gate, up = packed[..., :F], packed[..., F:]
        g = gate.float()
        ref = (g * torch.sigmoid(g) * up.float()).to(torch.bfloat16)
        out = torch.empty(S, B, F, device=DEV, dtype=torch.bfloat16)
        ext.swiglu_fwd(packed, out)
        check('swiglu fwd F=%d (packed in)' % F, close(out, ref, 1e-2))

        gy = torch.randn_like(out)
        gf, uf, gyf = gate.float(), up.float(), gy.float()
        sg = torch.sigmoid(gf)
        ref_b = torch.cat([gyf * uf * sg * (1 + gf * (1 - sg)),
                           gyf * gf * sg], dim=-1).to(torch.bfloat16)
        bwd = torch.empty(S, B, 2 * F, device=DEV, dtype=torch.bfloat16)
        ext.swiglu_bwd(gy, packed, bwd)
        check('swiglu bwd F=%d (packed out)' % F, close(bwd, ref_b, 2e-2))
        del packed, gate, up, ref, out, gy, bwd
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ rope ----
def rope_checks():
    # The real layout: q/k are slices of one packed qkv GEMM output, so the
    # sequence stride is (NH_q + 2*NH_kv)*D -- not NH*D.
    packed = torch.randn(S, B, NH_Q + 2 * NH_KV, D, device=DEV,
                         dtype=torch.bfloat16)
    q = packed.narrow(2, 0, NH_Q)
    k = packed.narrow(2, NH_KV * 0 + NH_Q, NH_KV)
    cos_tab = torch.rand(S, D, device=DEV, dtype=torch.float32) * 0.9 + 0.1
    sin_tab = torch.rand(S, D, device=DEV, dtype=torch.float32) * 0.9 + 0.1

    def eager(t):
        x = t.float()
        half = D // 2
        rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return (x * cos_tab[:, None, None, :]
                + rot * sin_tab[:, None, None, :]).to(t.dtype)

    for name, view in (('q (NH=10)', q), ('k (NH=1)', k)):
        ref = eager(view)
        out = torch.empty(view.shape, dtype=view.dtype, device=view.device)
        ext.rope_fwd(view, cos_tab, sin_tab, out)
        check('rope fwd %s strided' % name, close(out, ref, 1e-2, 0.9999),
              'exact %.5f' % (out == ref).float().mean().item())

        dt = torch.randn_like(out)
        x = dt.float()
        half = D // 2
        r = x * sin_tab[:, None, None, :]
        rotT = torch.cat([r[..., half:], -r[..., :half]], dim=-1)
        ref_b = (x * cos_tab[:, None, None, :] + rotT).to(dt.dtype)
        bout = torch.empty_like(dt)
        ext.rope_bwd(dt, cos_tab, sin_tab, bout)
        check('rope bwd %s strided' % name, close(bout, ref_b, 1e-2, 0.9999),
              'exact %.5f' % (bout == ref_b).float().mean().item())

        # Autograd: the fused Function must carry a gradient back to the input.
        def chain(fn, t=view):
            v = t.clone().detach().requires_grad_(True)
            y = fn(v)
            y.float().square().sum().backward()
            return v.grad

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, t):
                o = torch.empty(t.shape, dtype=t.dtype, device=t.device)
                ext.rope_fwd(t, cos_tab, sin_tab, o)
                return o

            @staticmethod
            def backward(ctx, g):
                o = torch.empty(g.shape, dtype=g.dtype, device=g.device)
                ext.rope_bwd(g, cos_tab, sin_tab, o)
                return o

        g_eager = chain(eager)
        g_fused = chain(lambda v: _Fn.apply(v))
        check('rope autograd %s' % name, close(g_fused, g_eager, 3e-2),
              'agree %.4f' % (relerr(g_fused, g_eager) <= 3e-2).float().mean().item())
    del packed, q, k
    torch.cuda.empty_cache()


# ------------------------------------------------------------------- softmax
def softmax_checks():
    nh = 2 * NH_Q
    sc = torch.randn(nh, S, S, device=DEV, dtype=torch.bfloat16)
    mask = torch.triu(torch.ones(S, S, device=DEV, dtype=torch.bool), diagonal=1)
    ref = torch.nn.functional.softmax(
        sc.masked_fill(mask, torch.finfo(sc.dtype).min), dim=-1,
        dtype=torch.float32).to(sc.dtype)
    p = torch.empty_like(sc)
    ext.msoftmax_fwd(sc, p)
    check('causal softmax fwd 20x512x512', close(p, ref, 2e-2, 0.999),
          'exact %.5f' % (p == ref).float().mean().item())
    check('causal softmax tail is zero',
          bool((p.triu(diagonal=1) == 0).all()))

    dp = torch.randn_like(sc)
    pf, dpf = p.float(), dp.float()
    ref_b = (pf * (dpf - (dpf * pf).sum(-1, keepdim=True))).to(sc.dtype)
    ds = torch.empty_like(sc)
    ext.msoftmax_bwd(p, dp, ds)
    check('causal softmax bwd 20x512x512', close(ds, ref_b, 2e-2, 0.999),
          'exact %.5f' % (ds == ref_b).float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None,
                    help='flat | rows | softmax')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print('CUDA unavailable')
        return 2
    torch.cuda.init()
    groups = {'flat': flat_checks, 'bda': bda_checks, 'rmsnorm': rmsnorm_checks,
              'swiglu': swiglu_checks, 'rope': rope_checks,
              'softmax': softmax_checks}
    for name, fn in groups.items():
        if args.only and args.only != name:
            continue
        fn()
        torch.cuda.empty_cache()
    bad = [r for r in RESULTS if not r[1]]
    print('\n%d checks, %d passed, %d failed' %
          (len(RESULTS), len(RESULTS) - len(bad), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
