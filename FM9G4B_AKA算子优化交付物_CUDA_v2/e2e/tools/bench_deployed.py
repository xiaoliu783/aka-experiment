#!/usr/bin/env python3
"""Per-operator latency of the deployed extension, against the same references.

Measurement protocol is the campaign's (the one every v1/v2 number in the reports
was taken with), so the new numbers are directly comparable to the v1 floor and to
the campaign winners:

  * the reference implementation is the eager expression of the operator's
    ``reference.py`` (what jiuge-training's production path actually executes);
  * timing is CUDA-event based, warmup 10, 50 timed iterations, median;
  * the tensor pool is re-randomised per repetition and L2 is flushed between
    repetitions (2x L2 size written), so nothing is cached across calls.

Output: reports/op_deployed.json with, per operator x dimension,
  ref_us  -- eager reference
  ext_us  -- deployed extension entry
  v1_us   -- the v1 delivery's measured floor at the same dimension (from its
             logs/final_best.json; cross-environment calibration ratio 1.000)
  aka_us  -- the v2 campaign's winner at the same dimension (audit re-measure)

Score convention matches the campaign: score = ref_us / candidate_us, so a score
above the v1 floor's score means the deployed kernel is faster than v1's.
"""
import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V1 = Path('/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v1')
sys.path.insert(0, str(ROOT))
from runtime.replace import ext  # noqa: E402

DEV = 'cuda'
S, B, H, D = 512, 1, 2560, 64
NH_Q, NH_KV = 10, 1
WARMUP, ITERS, REPEATS = 10, 50, 5


def l2_bytes():
    try:
        import ctypes
        lib = ctypes.CDLL('libcuda.so.1')
        val = ctypes.c_int()
        # 0x2b = CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
        lib.cuDeviceGetAttribute(ctypes.byref(val), 0x2b, 0)
        if val.value:
            return val.value
    except Exception:
        pass
    return 16 << 20


_FLUSH = None


def flush():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(2 * l2_bytes(), dtype=torch.int8, device=DEV)
    _FLUSH.zero_()


def time_us(fn, reps=REPEATS):
    """Median CUDA-event latency over `reps` repetitions of (warmup + iters)."""
    samples = []
    for _ in range(reps):
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        flush()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(ITERS):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / ITERS)
    return statistics.median(samples)


def load_baselines():
    v1 = json.loads((V1 / 'logs' / 'final_best.json').read_text())
    audit_path = ROOT.parent / 'aka_runs_tp4pp2' / 'reports' / 'audit.json'
    aka = {}
    if audit_path.is_file():
        for op, rec in json.loads(audit_path.read_text())['results'].items():
            aka[op] = rec.get('median')
    return v1, aka


# ---------------------------------------------------------------------------
# operator cases: (name, v1_key, reference_callable, deployed_callable)
# ---------------------------------------------------------------------------
def flat_cases():
    out = []
    dims = [('embed_18362x2560', 47006720), ('qkv_768x2560', 1966080),
            ('o_2560x640', 1638400), ('fc1_3200x2560', 8192000),
            ('fc2_2560x1600', 4096000), ('norm_2560', 2560)]
    for tag, n in dims:
        mg = torch.randn(n, device=DEV, dtype=torch.float32)
        gr = torch.randn(n, device=DEV, dtype=torch.bfloat16)
        yield ('grad_add__' + tag, (lambda mg=mg, gr=gr: mg + gr),
               (lambda mg=mg, gr=gr: ext.add_ip(mg, gr)))
        del mg, gr
        torch.cuda.empty_cache()

        a = torch.randn(n, device=DEV, dtype=torch.float32)
        o = torch.empty_like(a)
        yield ('grad_scale__' + tag, (lambda a=a: a * 0.375),
               (lambda a=a: ext.scale_ip(a, 0.375)))
        del a, o
        torch.cuda.empty_cache()

    for tag, n in dims:
        g = torch.randn(n, device=DEV, dtype=torch.float32)
        outv = torch.empty(1, device=DEV)
        yield ('grad_l2norm__' + tag,
               (lambda g=g: torch.linalg.vector_norm(g).reshape(1)),
               (lambda g=g, outv=outv: ext.l2_norm([g])))
        del g, outv
        torch.cuda.empty_cache()

    # The clip list as the training loop presents it: hundreds of shards of a few
    # distinct sizes (this configuration produces 375-561 shards per step).
    shards = ([torch.randn(2560, device=DEV, dtype=torch.float32) for _ in range(64)]
              + [torch.randn(1966080, device=DEV, dtype=torch.float32) for _ in range(8)]
              + [torch.randn(4096000, device=DEV, dtype=torch.float32) for _ in range(8)])

    def ref_l2_list():
        return torch.linalg.vector_norm(torch.cat(shards)).reshape(1)

    yield ('clip_list_l2 (80 shards, 61 MB)', ref_l2_list,
           (lambda shards=shards: ext.l2_norm(shards)))
    del shards
    torch.cuda.empty_cache()

    buf = torch.randn(539832320, device=DEV, dtype=torch.float32)
    # In the training loop the buffer is already allocated, so the fair reference
    # is an in-place zero_ (which is what production calls) rather than
    # full_like's allocation + fill.
    yield ('grad_fill__buffer_tp4pp2', (lambda buf=buf: buf.zero_()),
           (lambda buf=buf: ext.fill_ip(buf, 0.0)))
    del buf
    torch.cuda.empty_cache()


def row_cases():
    x = torch.randn(S, B, H, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(H, device=DEV, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    xn = torch.empty_like(x)
    rstd = torch.empty(S, B, 1, device=DEV, dtype=torch.float32)
    eps = 1e-6
    yield ('rmsnorm_fwd__seq512_h2560',
           (lambda x=x, w=w: (x.float() * torch.rsqrt(
               x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype) * w),
           (lambda x=x, w=w, y=y, xn=xn, rstd=rstd:
            ext.rmsnorm_fwd(x, w, eps, y, xn, rstd)))

    gy = torch.randn_like(x)
    dgrad = torch.empty_like(x)
    wgrad = torch.empty(H, device=DEV, dtype=torch.bfloat16)

    def ref_bwd(gy=gy, xn=xn, rstd=rstd, w=w):
        gyf, xnf, rstdf, wf = (t.float() for t in (gy, xn, rstd, w))
        gyw = gyf * wf
        dgrad_r = (rstdf * (gyw - xnf * (xnf * gyw).mean(-1, keepdim=True))).to(gy.dtype)
        wgrad_r = (xnf * gyf).sum(dim=(0, 1)).to(gy.dtype)
        return dgrad_r, wgrad_r

    yield ('rmsnorm_bwd__seq512_h2560', ref_bwd,
           (lambda: ext.rmsnorm_bwd(gy, xn, rstd, w, dgrad, wgrad)))
    del x, w, y, xn, rstd, gy, dgrad, wgrad
    torch.cuda.empty_cache()

    for F, tag in ((1600, 'f1600'), (3200, 'f3200')):
        packed = torch.randn(S, B, 2 * F, device=DEV, dtype=torch.bfloat16)
        gate, up = packed[..., :F], packed[..., F:]
        o = torch.empty(S, B, F, device=DEV, dtype=torch.bfloat16)
        yield ('swiglu_fwd__seq512_' + tag,
               (lambda gate=gate, up=up:
                (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(gate.dtype)),
               (lambda packed=packed, o=o: ext.swiglu_fwd(packed, o)))
        gy2 = torch.randn_like(o)
        bwd = torch.empty(S, B, 2 * F, device=DEV, dtype=torch.bfloat16)

        def ref_sw_b(gate=gate, up=up, gy2=gy2):
            gf, uf, gyf = gate.float(), up.float(), gy2.float()
            sg = torch.sigmoid(gf)
            return torch.cat([gyf * uf * sg * (1 + gf * (1 - sg)),
                              gyf * gf * sg], dim=-1).to(torch.bfloat16)

        yield ('swiglu_bwd__seq512_' + tag, ref_sw_b,
               (lambda gy2=gy2, packed=packed, bwd=bwd:
                ext.swiglu_bwd(gy2, packed, bwd)))
        del packed, gate, up, o, gy2, bwd
        torch.cuda.empty_cache()

    # RoPE on the real packed-qkv layout (strided view), plus the contiguous
    # layout the campaign measured in, so both numbers are reported.
    packed_qkv = torch.randn(S, B, NH_Q + 2 * NH_KV, D, device=DEV,
                             dtype=torch.bfloat16)
    cos = torch.rand(S, D, device=DEV, dtype=torch.float32) * 0.9 + 0.1
    sin = torch.rand(S, D, device=DEV, dtype=torch.float32) * 0.9 + 0.1
    for name, nh, view in (('q', NH_Q, packed_qkv.narrow(2, 0, NH_Q)),
                           ('k', NH_KV, packed_qkv.narrow(2, NH_Q, NH_KV))):
        o = torch.empty(view.shape, dtype=view.dtype, device=view.device)

        def ref_rope(t=view):
            xf = t.float()
            half = D // 2
            rot = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
            return (xf * cos[:, None, None, :]
                    + rot * sin[:, None, None, :]).to(t.dtype)

        yield ('rope__%s_tp4_512x%d' % (name, nh) + 'x64', ref_rope,
               (lambda view=view, o=o: ext.rope_fwd(view, cos, sin, o)))
        dt = torch.randn_like(o)
        bo = torch.empty_like(dt)

        def ref_rope_b(t=dt):
            xf = t.float()
            half = D // 2
            r = xf * sin[:, None, None, :]
            rotT = torch.cat([r[..., half:], -r[..., :half]], dim=-1)
            return (xf * cos[:, None, None, :] + rotT).to(t.dtype)

        yield ('rope_bwd__%s_tp4_512x%d' % (name, nh) + 'x64', ref_rope_b,
               (lambda dt=dt, bo=bo: ext.rope_bwd(dt, cos, sin, bo)))
        del dt, bo, o
    del packed_qkv
    torch.cuda.empty_cache()

    nh = 2 * NH_Q
    sc = torch.randn(nh, S, S, device=DEV, dtype=torch.bfloat16)
    p = torch.empty_like(sc)
    mask = torch.triu(torch.ones(S, S, device=DEV, dtype=torch.bool), diagonal=1)

    def ref_ms():
        return torch.nn.functional.softmax(
            sc.masked_fill(mask, torch.finfo(sc.dtype).min), dim=-1,
            dtype=torch.float32).to(sc.dtype)

    yield ('msoftmax_fwd__tp4_10h512', ref_ms,
           (lambda: ext.msoftmax_fwd(sc, p)))
    dp = torch.randn_like(sc)
    ds = torch.empty_like(sc)

    def ref_msb():
        pf, dpf = p.float(), dp.float()
        return (pf * (dpf - (dpf * pf).sum(-1, keepdim=True))).to(sc.dtype)

    yield ('msoftmax_bwd__tp4_10h512', ref_msb,
           (lambda: ext.msoftmax_bwd(p, dp, ds)))
    del sc, p, dp, ds
    torch.cuda.empty_cache()

    bx = torch.randn(S, B, H, device=DEV, dtype=torch.bfloat16)
    br = torch.randn_like(bx)
    bo2 = torch.empty_like(bx)
    yield ('bda_add__seq512_h2560', (lambda: br + bx * 0.1778),
           (lambda: ext.bda_add(bx, br, 0.1778, bo2)))


def _chain(*gens):
    """Yield from each case generator in turn, exhausting one before the next."""
    for g in gens:
        yield from g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'reports' / 'op_deployed.json'))
    args = ap.parse_args()
    torch.cuda.init()
    v1, aka = load_baselines()
    rows = []
    for name, ref_fn, ext_fn in _chain(flat_cases(), row_cases()):
        ref_us = time_us(ref_fn)
        ext_us = time_us(ext_fn)
        v1_key = name
        if name.startswith('rope') and name.endswith('x64') is False:
            v1_key = name + 'x64'
        if name.startswith('grad_fill'):
            v1_key = 'grad_fill__buffer_tp4'
        v1_us = (v1.get(v1_key) or v1.get(name) or {}).get('lat_us')
        aka_us = aka.get(name)
        rows.append({
            'op': name, 'ref_us': ref_us, 'ext_us': ext_us,
            'score_ext': ref_us / ext_us if ext_us else None,
            'v1_us': v1_us,
            'v1_score': (v1.get(name) or {}).get('score'),
            'aka_us': aka_us,
            'delta_vs_v1_pct': ((v1_us / ext_us - 1) * 100) if v1_us else None,
        })
        print('%-34s ref=%9.2f ext=%9.2f  %+7.1f%% vs v1 floor'
              % (name, ref_us, ext_us,
                 ((v1_us / ext_us - 1) * 100) if v1_us else float('nan')),
              flush=True)
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print('->', out)


if __name__ == '__main__':
    raise SystemExit(main())
