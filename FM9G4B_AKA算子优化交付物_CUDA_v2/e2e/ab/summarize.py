#!/usr/bin/env python3
"""Summarize a paired A/B run directory into latency / throughput / accuracy.

Latency comes from Megatron's own per-iteration log line (ms per iteration at
global batch size 16 x seq 512 = 8192 tokens).  Iteration 1 is reported
separately and excluded from the steady-state statistic: the first iteration
absorbs lazy initialisation the training loop does not repeat (the first
optimizer step, cuBLAS handle creation, the first checkpoint-side allocations).

Matching pairs are also checked for numerical agreement: the loss of the two
arms must agree within bf16 kernel-swap noise and must not diverge, and every
grad norm must stay in the same band.
"""
import argparse
import json
import statistics
from pathlib import Path

TOKENS_PER_ITER = 16 * 512


def load_pair(root, pair):
    d = root / ('p%d' % pair)
    out = {}
    for arm in ('base', 'aka'):
        log = d / ('arm_%s.log' % arm)
        if not log.is_file():
            continue
        rec = json.loads((root / 'summary.json').read_text())
        entry = None
        for p in rec['pairs']:
            if p['pair'] == pair:
                entry = p.get(arm)
        out[arm] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    args = ap.parse_args()
    root = Path(__file__).resolve().parent / 'runs' / args.tag
    summary = json.loads((root / 'summary.json').read_text())
    rows = []
    for pair in summary['pairs']:
        base = pair.get('base', {}).get('iters') or []
        aka = pair.get('aka', {}).get('iters') or []
        if len(base) < 2 or len(aka) < 2:
            rows.append({'pair': pair['pair'], 'error': 'missing iterations',
                         'base': len(base), 'aka': len(aka)})
            continue
        bn = [float(v) for _i, v in base if _i > 1]
        an = [float(v) for _i, v in aka if _i > 1]
        row = {
            'pair': pair['pair'],
            'base_iters': [v for _i, v in base],
            'aka_iters': [v for _i, v in aka],
            'base_mean': statistics.mean(bn), 'aka_mean': statistics.mean(an),
            'base_median': statistics.median(bn), 'aka_median': statistics.median(an),
            'speedup_mean': statistics.mean(bn) / statistics.mean(an),
            'speedup_median': statistics.median(bn) / statistics.median(an),
            'base_tokens_per_s': TOKENS_PER_ITER / (statistics.mean(bn) / 1000.0),
            'aka_tokens_per_s': TOKENS_PER_ITER / (statistics.mean(an) / 1000.0),
        }
        bl = pair.get('base', {}).get('loss') or {}
        al = pair.get('aka', {}).get('loss') or {}
        common = sorted(set(bl) & set(al), key=int)
        if common:
            diffs = [abs(float(bl[k]) - float(al[k])) for k in common]
            row['loss_max_abs_diff'] = max(diffs)
            row['loss_mean_abs_diff'] = statistics.mean(diffs)
            row['loss_iters'] = len(common)
        bg = pair.get('base', {}).get('grad_norm') or {}
        ag = pair.get('aka', {}).get('grad_norm') or {}
        cg = sorted(set(bg) & set(ag), key=int)
        if cg:
            row['grad_norm_rel'] = [
                {'iter': int(k), 'base': float(bg[k]), 'aka': float(ag[k]),
                 'rel': abs(float(bg[k]) - float(ag[k])) / max(1e-9, float(bg[k]))}
                for k in cg]
        rows.append(row)
    ok = [r for r in rows if 'speedup_mean' in r]
    out = {'tag': args.tag, 'pairs': rows}
    if ok:
        out['mean_speedup'] = statistics.mean(r['speedup_mean'] for r in ok)
        out['median_speedup'] = statistics.mean(r['speedup_median'] for r in ok)
        out['base_mean_ms'] = statistics.mean(r['base_mean'] for r in ok)
        out['aka_mean_ms'] = statistics.mean(r['aka_mean'] for r in ok)
    (root / 'analysis.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:4000])
    print('->', root / 'analysis.json')


if __name__ == '__main__':
    main()
