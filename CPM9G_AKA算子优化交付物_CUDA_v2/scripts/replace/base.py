"""OpPatch 基类与共享状态（v2：按维度分配最优 kernel）。

每个待替换算子一个文件（ops/<op>.py），声明：
    class Patch(OpPatch):
        name = "grad_add"                      # 算子名（报告用）
        enable_key = "add"                     # ENABLE 开关
        targets = [("megatron...distributed_data_parallel",
                    "DistributedDataParallel._make_backward_post_hook")]
        def wrap(self, orig, target): ...      # 返回替换函数
registry.apply() 只做一件事：对每个算子的每个 target
    orig = getattr(resolve(target)); save; setattr(resolve, op.wrap(orig))

v2 与 exp2 的区别在 kernel 侧：ext.py 每个 dispatch 函数内部按运行时输入维度 N
（或 R×H）switch 到该维度离线扫描+择优出的最优模板实例；未识别维度回退 generic。
wrap 层只做"接管/回退"判断与维度无关的逻辑。
"""
import importlib

# ---- 全局共享状态（所有算子文件从这里取）----
COUNTERS = {}
ENABLE = {'add': True, 'sgd': True, 'scale': True, 'copy': True, 'l2': True,
          'fill': True, 'rmsnorm': True, 'swiglu': True, 'ssb': True,
          'resid_rmsnorm': True}
_ORIG = {}          # (module_path, qualname) -> 原函数
_APPLIED = False


def bump(key, n=1):
    COUNTERS[key] = COUNTERS.get(key, 0) + n


class Fallback(Exception):
    """wrap 内 raise -> 走原生产实现。"""
    pass


class OpPatch:
    name = ""
    enable_key = None       # None = 总是启用
    targets = []            # [(module_path, qualname), ...]

    def wrap(self, orig, target):
        raise NotImplementedError

    def on_apply(self):
        """可选：apply 后的收尾（如 warmup）。"""


def resolve_target(module_path, qualname):
    """('a.b.c', 'Class.meth') -> (owner_obj, attr_name, orig_value)"""
    mod = importlib.import_module(module_path)
    parts = qualname.split('.')
    owner = mod
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return owner, parts[-1], getattr(owner, parts[-1])
