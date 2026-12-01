#!/usr/bin/env python3
"""Aggregate the measured end-to-end A/B into reports/e2e_measured.{json,md}.

Nothing here measures anything: it reads the per-iteration latencies Megatron
itself logged in each arm's log (``elapsed time per iteration (ms)``), the loss and
grad-norm lines from the same logs, and the patch hit counters the worker prints
on exit.  Iteration 1 is excluded from the steady-state statistic because it
absorbs lazy initialisation the loop does not repeat.

Each pair is taken as (base, aka) in the same window, so the reported speedup is a
paired ratio; the summary reports the mean of the per-pair ratios rather than the
ratio of pooled means.
"""
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'ab' / 'runs'
OUT = ROOT / 'reports'

ITER_RE = re.compile(r'elapsed time per iteration \(ms\): ([0-9.]+)')
LOSS_RE = re.compile(r'lm loss: ([0-9.Ee+-]+)')
GRAD_RE = re.compile(r'grad norm: ([0-9.]+)')
COUNTER_RE = re.compile(r'^  ([a-z0-9_]+)\s+(\d+)$')
TOKENS_PER_ITER = 16 * 512


def read(p):
    return Path(p).read_text(errors='replace')


def iters(text):
    return [float(m.group(1)) for m in ITER_RE.finditer(text)]


def floats(text, rx):
    return [float(m.group(1)) for m in rx.finditer(text)]


def counters(text):
    """Last patch-hit block the worker printed (it prints one per rank)."""
    out = {}
    for line in text.splitlines():
        m = COUNTER_RE.match(line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def analyse_pair(root, pair):
    base_dir = root / ('p%d-base' % pair)
    aka_dir = root / ('p%d-aka' % pair)
    if not (base_dir / 'arm_base.log').is_file() or not (aka_dir / 'arm_aka.log').is_file():
        return None
    bt = read(base_dir / 'arm_base.log')
    at = read(aka_dir / 'arm_aka.log')
    b, a = iters(bt), iters(at)
    if len(b) < 3 or len(a) < 3:
        return None
    bs, as_ = b[1:], a[1:]
    n = min(len(bs), len(as_))
    bs, as_ = bs[:n], as_[:n]
    lb, la = floats(bt, LOSS_RE), floats(at, LOSS_RE)
    gb, ga = floats(bt, GRAD_RE), floats(at, GRAD_RE)
    m = min(len(lb), len(la))
    gm = min(len(gb), len(ga))
    return {
        'pair': pair,
        'base_iters': b, 'aka_iters': a,
        'base_mean_ms': statistics.mean(bs), 'aka_mean_ms': statistics.mean(as_),
        'base_median_ms': statistics.median(bs), 'aka_median_ms': statistics.median(as_),
        'speedup_mean': statistics.mean(bs) / statistics.mean(as_),
        'speedup_median': statistics.median(bs) / statistics.median(as_),
        'base_tokens_per_s': TOKENS_PER_ITER / (statistics.mean(bs) / 1000.0),
        'aka_tokens_per_s': TOKENS_PER_ITER / (statistics.mean(as_) / 1000.0),
        'steady_iters': n,
        'loss_max_abs_diff': max(abs(x - y) for x, y in zip(lb[:m], la[:m])) if m else None,
        'loss_mean_abs_diff': statistics.mean(abs(x - y) for x, y in zip(lb[:m], la[:m])) if m else None,
        'loss_iters': m,
        'grad_norm_rel_pct': [abs(gb[i] - ga[i]) / gb[i] * 100 for i in range(gm)],
        'counters': counters(at),
    }


def main():
    tags = [p.name for p in sorted(RUNS.iterdir()) if p.is_dir()]
    results = []
    for tag in tags:
        root = RUNS / tag
        summary = root / 'summary.json'
        if not summary.is_file():
            continue
        pairs = json.loads(summary.read_text())['pairs']
        for rec in pairs:
            row = analyse_pair(root, rec['pair'])
            if row:
                row['tag'] = tag
                results.append(row)
    if not results:
        print('no completed pairs')
        return 1
    # Prefer the newest tag whose pairs all completed (final3 is the definitive run).
    # Prefer the run with the most completed pairs at the full 15-iteration
    # window; ties break on the tag name so a rerun supersedes the previous one.
    def rank(tag):
        rs = [r for r in results if r['tag'] == tag]
        return (len(rs), max(r['steady_iters'] for r in rs), tag)
    tag = max({r['tag'] for r in results}, key=rank)
    final = [r for r in results if r['tag'] == tag]
    out = {
        'all_pairs': results,
        'reported': final,
        'reported_tag': final[0]['tag'],
        'speedup_mean': statistics.mean(r['speedup_mean'] for r in final),
        'speedup_median': statistics.mean(r['speedup_median'] for r in final),
        'base_mean_ms': statistics.mean(r['base_mean_ms'] for r in final),
        'aka_mean_ms': statistics.mean(r['aka_mean_ms'] for r in final),
        'base_tokens_per_s': statistics.mean(r['base_tokens_per_s'] for r in final),
        'aka_tokens_per_s': statistics.mean(r['aka_tokens_per_s'] for r in final),
        'loss_max_abs_diff': max(r['loss_max_abs_diff'] or 0 for r in final),
        'loss_mean_abs_diff': statistics.mean(
            r['loss_mean_abs_diff'] or 0 for r in final),
        'grad_norm_rel_pct_max': max(max(r['grad_norm_rel_pct'] or [0]) for r in final),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'e2e_measured.json').write_text(json.dumps(out, indent=1))

    md = ['| 配对 | baseline mean / median (ms) | combined-best mean / median (ms) '
          '| 加速比 mean | median | 稳态 iter |',
          '|---|---|---|---|---|---|']
    for r in final:
        md.append('| %s | %.1f / %.1f | %.1f / %.1f | **%.3fx** | %.3fx | %d |' % (
            r['pair'], r['base_mean_ms'], r['base_median_ms'], r['aka_mean_ms'],
            r['aka_median_ms'], r['speedup_mean'], r['speedup_median'],
            r['steady_iters']))
    md.append('| **平均** | | | **%.3fx** | **%.3fx** | |' % (
        out['speedup_mean'], out['speedup_median']))
    (OUT / 'e2e_measured.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('\nloss max |Δ| %.2e / mean %.2e over %d iters' % (
        out['loss_max_abs_diff'], out['loss_mean_abs_diff'],
        sum(r['loss_iters'] for r in final)))
    print('grad-norm max relative difference %.2f%%' % out['grad_norm_rel_pct_max'])
    print('throughput %.0f -> %.0f tokens/s (4B CPT, 8 cards, GBS16)'
          % (out['base_tokens_per_s'], out['aka_tokens_per_s']))
    print('->', OUT / 'e2e_measured.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
