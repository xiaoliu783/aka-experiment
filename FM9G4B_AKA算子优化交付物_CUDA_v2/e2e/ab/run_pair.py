#!/usr/bin/env python3
"""Paired A/B driver: base arm then aka arm, same window, same flags.

Each arm is launched through the repository CLI (``jiuge_training.cli``) so that
validation, config materialisation, data-manifest verification, checkpoint
directory preparation and the torchrun command are identical; the only difference
is the worker module (``--arm base`` keeps ``jiuge_training.train``, ``--arm aka``
swaps in ``fm9g4b_aka.train_aka`` which applies the replacement registry).

Per-iteration latencies come from Megatron's own log line ("iteration N/ M |
number of ... elapsed time per iteration (ms): X"), so the measurement is the
training loop's own report -- no separate timer inside the model.

Usage:
  run_pair.py --model 4b --parallel tp4-pp2 --task cpt --iters 15 [--pairs 1]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRATCH = Path('/tmp/aka_ckpt')
ROOT = HERE.parent
JIUGE = Path('/private/gzh/jiuge-training')
PY = sys.executable
ITER_RE = re.compile(r'iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\):\s*([0-9.]+)')
LOSS_RE = re.compile(r'iteration\s+(\d+)/\s*(\d+).*?lm loss:\s*([0-9.eE+-]+)')
GRAD_RE = re.compile(r'iteration\s+(\d+)/\s*(\d+).*?grad norm:\s*([0-9.eE+-]+)')


def env_for(arm_root):
    e = os.environ.copy()
    e['LD_LIBRARY_PATH'] = os.pathsep.join([
        '/usr/local/openmpi/lib', '/usr/local/corex/lib64',
        '/usr/local/iluvatar/lib64', '/private/gzh/AKA/corex-rt/lib64',
        e.get('LD_LIBRARY_PATH', '')])
    # runtime/megatron_shim supplies the top-level `megatron/__init__.py` the
    # pinned checkout lacks (it is a namespace package upstream), which would
    # otherwise let the vendor wheel in site-packages win and break pretrain().
    e['PYTHONPATH'] = os.pathsep.join([
        str(ROOT / 'runtime'), str(ROOT / 'runtime' / 'megatron_shim'),
        str(JIUGE / 'src'), str(JIUGE / '.deps'),
        '/share/jiuge7b-corex-validation-20261025-01/megatron-native-5be9626',
        e.get('PYTHONPATH', '')])
    # whereis ixsmi points at /usr/local/iluvatar, which has no nvvm/libdevice,
    # so triton's iluvatar backend would fail on libdevice.compute_bi.10.bc.
    # Pinning CUDA_HOME at the real CoreX root fixes the lookup (and matches what
    # the vendored load_inline modules already do internally).
    e.setdefault('CUDA_HOME', '/usr/local/corex')
    e['USE_TF'] = '0'
    e['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    e['TORCH_EXTENSIONS_DIR'] = str(ROOT / '.torch_ext')
    e['PYTHONUNBUFFERED'] = '1'
    for key in ('AKA_DEBUG_SHAPES', 'AKA_DEBUG_LOG', 'AKA_DISABLE_ALL',
                'AKA_SITES', 'AKA_FAULT_AFTER'):
        if key in os.environ and key not in e:
            e[key] = os.environ[key]
    return e


def run_arm(arm, args, run_dir, port, pair):
    cmd = [PY, str(ROOT / 'runtime' / 'run_ab.py'), '--arm', arm, '--', 'train',
           '--model', args.model, '--task', args.task, '--parallel', args.parallel,
           '--backend', args.backend,
           '--megatron-root', args.megatron,
           '--run-dir', str(run_dir),
           '--master-port', str(port),
           '--set', 'task.train_iters=%d' % args.iters,
           '--set', 'task.data_path=%s' % json.dumps(args.data),
           '--set', 'task.save_interval=%d' % (args.iters + 1000),
           # The end-of-run checkpoint of a 4B model under TP4xPP2 is ~57 GB per
           # arm.  Writing it to the shared /private quota fills the volume after
           # a handful of A/B runs, and the A/B needs no checkpoint at all, so the
           # save path goes to local scratch and is removed once the arm exits.
           '--set', 'task.save=%s' % json.dumps(str(SCRATCH / ('ckpt-%s-%s-%d'
                                                             % (args.tag, arm, pair)))),
           '--set', 'task.eval_interval=%d' % (args.iters + 1000),
           '--set', 'task.eval_iters=0']
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / ('arm_%s.log' % arm)
    started = time.time()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with log.open('w') as fh:
        p = subprocess.run(cmd, env=env_for(ROOT), stdout=fh,
                           stderr=subprocess.STDOUT)
    ckpt = SCRATCH / ('ckpt-%s-%s-%d' % (args.tag, arm, pair))
    if ckpt.exists():
        shutil.rmtree(ckpt, ignore_errors=True)
    return {'arm': arm, 'rc': p.returncode, 'log': str(log),
            'wall_seconds': time.time() - started}


def parse(log):
    txt = Path(log).read_text(errors='replace')
    iters = [(int(m.group(1)), float(m.group(3))) for m in ITER_RE.finditer(txt)]
    loss = {int(m.group(1)): float(m.group(3)) for m in LOSS_RE.finditer(txt)}
    grad = {int(m.group(1)): float(m.group(3)) for m in GRAD_RE.finditer(txt)}
    return {'iters': iters, 'loss': loss, 'grad_norm': grad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='4b')
    ap.add_argument('--task', default='cpt')
    ap.add_argument('--parallel', default='tp4-pp2')
    ap.add_argument('--backend', default='reference')
    ap.add_argument('--megatron',
                    default='/share/jiuge7b-corex-validation-20261025-01/megatron-native-5be9626')
    ap.add_argument('--data', default=str(JIUGE / 'runs' / 'cpt-4b' / 'data'))
    ap.add_argument('--iters', type=int, default=15)
    ap.add_argument('--pairs', type=int, default=1)
    ap.add_argument('--tag', default=time.strftime('%m%d-%H%M%S'))
    ap.add_argument('--arms', default='base,aka')
    args = ap.parse_args()

    out_root = ROOT / 'ab' / 'runs' / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {'tag': args.tag, 'args': vars(args), 'pairs': []}
    port = 29531
    for pair in range(1, args.pairs + 1):
        rec = {'pair': pair}
        for arm in args.arms.split(','):
            run_dir = out_root / ('p%d-%s' % (pair, arm))
            port += 1
            meta = run_arm(arm, args, run_dir, port, pair)
            meta.update(parse(meta['log']))
            rec[arm] = meta
            print('[pair %d] %-5s rc=%d wall=%.0fs iters=%d'
                  % (pair, arm, meta['rc'], meta['wall_seconds'],
                     len(meta['iters'])), flush=True)
        summary['pairs'].append(rec)
        (out_root / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('->', out_root / 'summary.json')


if __name__ == '__main__':
    main()
