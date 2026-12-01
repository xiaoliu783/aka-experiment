#!/usr/bin/env python3
"""Experiment arm launcher: run jiuge-training's own CLI command with the
worker module swapped for the AKA worker.

Both arms go through the repository CLI -- the same validation, config
materialisation, data-manifest check, checkpoint setup and torchrun command --
so the only difference is the ``-m`` module the workers launch (and, for the
aka arm, the registry applied inside it).

    run_ab.py --arm aka  -- <jiuge cli args>
    run_ab.py --arm base -- <jiuge cli args>

``base`` launches the repository worker unchanged; ``aka`` launches
``fm9g4b_aka.train_aka``.  A ``--no-aka`` third mode (AKA_DISABLE_ALL) is
available for the loss-ablation control: identical worker, all sites disabled.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def patch_cli(arm):
    from jiuge_training import cli
    from jiuge_training.config import command as orig_command

    state = {'cmd': None}

    def command(cfg, config_path, **kwargs):
        cmd = orig_command(cfg, config_path, **kwargs)
        state['cmd'] = cmd
        return cmd

    cli.command = command
    if arm in ('aka', 'no-aka'):
        target = 'fm9g4b_aka.train_aka'
    else:
        target = 'jiuge_training.train'

    def swap(cmd):
        out = list(cmd)
        if '-m' in out:
            i = out.index('-m')
            if out[i + 1] == 'jiuge_training.train':
                out[i + 1] = target
        return out

    orig_call = subprocess.call

    def call(cmd, env=None, **kwargs):
        if isinstance(cmd, list):
            cmd = swap(cmd)
            if cmd and cmd[0] == 'torchrun' and shutil.which('torchrun') is None:
                cmd = [sys.executable, '-m', 'torch.distributed.run'] + cmd[1:]
            e = dict(os.environ if env is None else env)
            e['PYTHONPATH'] = os.pathsep.join(
                [str(HERE)] + [p for p in e.get('PYTHONPATH', '').split(os.pathsep) if p])
            if arm == 'no-aka':
                e['AKA_DISABLE_ALL'] = '1'
            env = e
        return orig_call(cmd, env=env, **kwargs)

    subprocess.call = call
    return cli, orig_call


def main(argv):
    if '--' not in argv:
        print('usage: run_ab.py --arm aka|base|no-aka -- <jiuge args>', file=sys.stderr)
        return 2
    idx = argv.index('--')
    head, rest = argv[:idx], argv[idx + 1:]
    arm = 'aka'
    if '--arm' in head:
        arm = head[head.index('--arm') + 1]
    cli, orig_call = patch_cli(arm)
    try:
        return cli.main(rest)
    finally:
        subprocess.call = orig_call


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
