"""OpPatch framework: targets, orig capture, counters, fallback.

Ported from CPM9G_AKA算子优化交付物_CUDA_v2/scripts/replace/base.py, extended
with an ``optional`` target flag: the pinned Megatron symbol surface differs from
the one AKA targeted, so a missing optional binding is recorded as skipped
instead of failing apply().
"""
import importlib

from .ext import Fallback  # single class object shared with the dispatch layer

COUNTERS = {}
ENABLE = {
    'add': True, 'fill': True, 'scale': True, 'l2': True,
    'rmsnorm': True, 'swiglu': True, 'bda': True, 'rope': True, 'attn': True,
}
_ORIG = {}          # (module_path, qualname) -> (owner, attr, orig_value)
_APPLIED = False
SKIPPED = []


def bump(key, n=1):
    COUNTERS[key] = COUNTERS.get(key, 0) + n


class OpPatch:
    name = ""
    enable_key = None       # None = always enabled
    targets = []            # [(module_path, qualname[, optional_bool]), ...]

    def wrap(self, orig, target):
        raise NotImplementedError

    def on_apply(self):
        """Optional post-apply hook (warmup)."""


def resolve_target(module_path, qualname):
    """('a.b.c', 'Class.meth') -> (owner_obj, attr_name, orig_value)"""
    mod = importlib.import_module(module_path)
    parts = qualname.split('.')
    owner = mod
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return owner, parts[-1], getattr(owner, parts[-1])
