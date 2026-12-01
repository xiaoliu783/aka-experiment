"""torchrun worker for the AKA arm.

Identical to ``jiuge_training.train`` except that the replacement registry is
applied before Megatron's pretrain loop starts and the patch hit counters are
printed when it finishes.  The training code itself is the repo's own -- this
module only calls into it.

AKA_DISABLE_ALL=1 applies the same registry with every site disabled, which is
how the baseline arm is produced with a byte-identical worker/launcher (the
patched call sites then run the production implementations unchanged).
"""
import faulthandler
import os
import sys

import torch


def main():
    from jiuge_training.train import main as train_main
    from jiuge_training.config import validate
    import json
    from pathlib import Path

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--jiuge-config', required=True)
    ours, _rest = parser.parse_known_args()
    cfg = validate(json.loads(Path(ours.jiuge_config).read_text()))

    from replace import registry
    from replace.base import ENABLE

    # A wall-clock stack dump, so a hang can be attributed instead of guessed.
    _dump_after = os.environ.get('AKA_FAULT_AFTER')
    if _dump_after:
        faulthandler.dump_traceback_later(int(_dump_after), repeat=True)

    sites = None
    _only = os.environ.get('AKA_SITES')
    if _only:
        wanted = {x.strip() for x in _only.split(',') if x.strip()}
        sites = {k: (k in wanted) for k in ENABLE}
    if os.environ.get('AKA_DISABLE_ALL', '0') in ('1', 'true', 'yes'):
        sites = {k: False for k in ENABLE}
    registry.apply(verbose=True, sites=sites)
    try:
        train_main()
    finally:
        print(registry.report(), flush=True)
        sys.stdout.flush()


if __name__ == '__main__':
    main()
