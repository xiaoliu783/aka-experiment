"""AKA-optimized CUDA kernels, monkeypatched into the CPM-9G Megatron stack.

Experiment 2 (target code CUDA)。本文件只是兼容 shim —— 实现已拆到 replace/ 包：

  scripts/replace/
  ├── base.py            # OpPatch 接口 + 共享状态 (COUNTERS/ENABLE/_ORIG)
  ├── ext.py             # CUDA C++ kernel（load_inline，7 算子共用）
  ├── registry.py        # apply()/unapply()/report() 统一循环
  └── ops/               # 每个待替换算子一个文件：targets 声明 + wrap()
      ├── grad_add.py        #2  DDP._make_backward_post_hook  (main_grad.add_)
      ├── sgd_update.py      #3  apex FusedSGD.step (momentum=0/wd=0 快路径)
      ├── grad_fill.py       #4  _ParamAndGradBuffer.reset (grad_data.zero_)
      ├── grad_scale_copy.py #5/#6 clip_grads+optimizer.multi_tensor_scale_impl
      ├── grad_l2norm.py     #7  clip_grads+optimizer.l2_norm_impl
      └── rmsnorm_bwd.py     #9  TE FusedRMSNormAffineFunction.forward/backward

未集成（诚实的负结果，见 logs/bench_vs_prod_v2.log）：
  #1 gemm            compile-mode == 生产路径（同 ixblas; 0.999-1.011x）
  #8 flash_attn_bwd  compiled 0.210ms vs ixattnbkd 0.105ms -> 慢 2x
  #10 swiglu_bwd     compiled 0.034ms vs ixte dswiglu 0.034ms -> 持平

用法不变:
    import aka_opt_kernels_cuda
    aka_opt_kernels_cuda.apply()       # pretrain() 前
    ...train...
    print(aka_opt_kernels_cuda.report())
"""
from replace.base import COUNTERS, ENABLE, _ORIG as _REG_ORIG  # noqa: F401
from replace.ext import mod as _mod  # noqa: F401  测试直接调底层 kernel（A._mod.add_ip 等）
from replace.registry import apply, unapply, report  # noqa: F401

# 旧 API 兼容：测试与运维脚本用字符串键访问原始函数（test_integration.py）。
_LEGACY_KEYS = {
    'l2_norm_impl_cg': ("megatron.core.optimizer.clip_grads", "l2_norm_impl"),
    'l2_norm_impl_opt': ("megatron.core.optimizer.optimizer", "l2_norm_impl"),
    'scale_impl_cg': ("megatron.core.optimizer.clip_grads", "multi_tensor_scale_impl"),
    'scale_impl_opt': ("megatron.core.optimizer.optimizer", "multi_tensor_scale_impl"),
    'fused_sgd_step': ("apex.optimizers.fused_sgd", "FusedSGD.step"),
    'buffer_reset': ("megatron.core.distributed.param_and_grad_buffer",
                     "_ParamAndGradBuffer.reset"),
    'ddp_hook_method': ("megatron.core.distributed.distributed_data_parallel",
                        "DistributedDataParallel._make_backward_post_hook"),
    'rms_fwd': ("transformer_engine.pytorch.cpp_extensions.fused_rms_norm",
                "FusedRMSNormAffineFunction.forward"),
    'rms_bwd': ("transformer_engine.pytorch.cpp_extensions.fused_rms_norm",
                "FusedRMSNormAffineFunction.backward"),
}


class _OrigView:
    """以旧字符串键读取注册表里保存的原始函数。"""

    def __getitem__(self, key):
        return _REG_ORIG[_LEGACY_KEYS[key]][2]

    def __contains__(self, key):
        return key in _LEGACY_KEYS and _LEGACY_KEYS[key] in _REG_ORIG


_ORIG = _OrigView()

# 旧 API 兼容：测试直接调用 patch 函数本体（import 时绑定，此时目标尚未被替换）
from replace.base import resolve_target as _resolve  # noqa: E402
from replace.ops.grad_fill import Patch as _GradFill  # noqa: E402

_gf_target = _GradFill.targets[0]
_gf_orig = _resolve(*_gf_target)[2]
_patched_buffer_reset = _GradFill().wrap(_gf_orig, _gf_target)
