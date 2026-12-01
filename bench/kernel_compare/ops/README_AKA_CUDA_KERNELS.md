# AKA 优化产物：5 个 CUDA kernel（V100 / sm_70）

每个子目录 = 一个算子：

- `kernel.py` — AKA 优化后的最终 CUDA kernel（自写 kernel，NVRTC 运行时编译，CUDA driver API 启动；torch/cuda-python 仅做 plumbing）
- `reference.py` — 配套的 PyTorch 参考实现（speedup 的分母）

## 最终成绩（V100，vs PyTorch 参考实现）

| 算子 | 优化轮次 | V0 基线 | 最终 speedup | 最优延迟 |
|---|---|---|---|---|
| swiglu | 10 | 0.91x | **2.56x** | 24.6µs |
| residual_add_rmsnorm | 10 | 0.86x | **6.6x**（峰值 7.0x） | 10.2µs |
| moe_grouped_gemm | 5 | 0.95x | **37.8x** | 60.4µs |
| dense_fused_attention | 5 | 0.91x | **1.48x** | 69.6µs |
| vocab_parallel_cross_entropy | 5 | 0.94x | **4.11x** | 18.4µs |

所有版本均通过 SOL-ExecBench 不可变评测器的正确性 + 性能验证（max_rel_err 均在容差内）。

## 运行依赖

- torch（CUDA 版）+ cuda-python（cuda-bindings）
- CUDA 工具链（NVRTC/libcuda，运行时编译，无需离线 nvcc）
- 性能数字为 V100 特化；换硬件可正确运行但 speedup 会变（详见 ~/AKA/report.md）

完整过程材料（逐轮成绩 memory/、ncu profile、submission.json）在
`~/AKA/atrex-kernel-agent/kernel_opt_<算子>_cuda_v100_production/`。
