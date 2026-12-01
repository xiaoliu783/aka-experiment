# 临时实验报告：Residual Add + RMSNorm 融合

日期：2025-10-16。状态：**已完成**（单机基准 + 真实训练 4 卡 A/B 均完成）。

## 1. 实验目的

CPM9G 每个 TransformerLayer 有 2 处 "residual add → 下一个子层的 RMSNorm" 模式
（self-attn bda 之后接 pre_mlp_layernorm；mlp bda 之后接下一层 input_layernorm）。
当前是两个独立 kernel：elementwise add（bias=None、dropout=0 时 bda 退化为纯加）
+ ixte `rms_forward_affine`。尝试用 ixte 已发货但未接入的融合 kernel
`rms_pre_norm_residual_forward/backward` 把两者并成一个，测速。

- 配置：32 层 × 2 处 = 64 个融合点/iter
- 真实维度：hidden=4096，seq=256，micro-batch=1，bf16，形状 [256, 4096]

## 2. 融合 kernel 来源

ixte（transformer_engine/pytorch/cpp_extensions/fused_rms_norm.py）自带
`FusedRMSNormResidualFunction` / `RMSNormResidualOrNotFunction`，底层：

```python
output, invvar, sum_res = ixte_torch.rms_pre_norm_residual_forward(x, residual, [H], w, eps)
grad_input, grad_weight = ixte_torch.rms_pre_norm_residual_backward(
    grad_output, grad_res, invvar, input_or_output, [H], w, gaf, main_grad, eps, memory_efficient)
```

语义：`sum = x + residual`；`output = rmsnorm(sum) * w`；bwd 同时消费
dL/d(output) 和 dL/d(sum_res)（残差流下游梯度），一次返回 dinput + dweight。
支持 gradient_accumulation_fusion（wgrad 直接累加进 main_grad），与 exp 验证过的
gaf 路径天然兼容。

**坑（已解决）**：`memory_efficient=True` 时 backward 第 4 个参数要喂归一化后的
**output**（不是 sum_res）——源码 fused_rms_norm.py:60-66 存的是 output。
喂错会得到垃圾梯度（第一次跑 din 误差 1425，就是这个原因）。

## 3. 正确性（vs fp32 autograd 参考，[256,4096] bf16）

| 项 | 误差 | 口径 |
|---|---|---|
| fwd output | max\|Δ\| = 0.0625 | bf16 舍入级（1 ulp @ 该量级）|
| fwd sum | max\|Δ\| = 0.0156 | fp32 加法，纯舍入 |
| bwd din | **L2 相对误差 1.66e-3** | 与 exp2 rmsnorm_bwd 集成容差（2e-2 元素级）同量级 |
| bwd dw | **L2 相对误差 2.98e-3** | dw 是 256 行求和，bf16 累加噪声正常 |
| bwd 两种模式 | memory_efficient True/False 互差 max 0.031 | 自洽 |

## 4. 单机基准（L2 flush、median、100 iters，方法同 ixbench）

| 项目 | 不融合（add + rmsnorm 两 kernel） | 融合（1 kernel） | 加速比 |
|---|---|---|---|
| fwd | 39.6 µs | 29.6 µs | **1.34x** |
| bwd | 59.7 µs | 52.4 µs | **1.14x** |
| 单点 fwd+bwd 节省 | — | 17.2 µs | — |

**单 iter 估算节省：64 点 × 17.2 µs ≈ 1.1 ms/iter**（当前 ~1025 ms/iter 基线的 ~0.1%）。

## 5. 真实训练 A/B（4×BI-V150，顺序跑不并发，15 iters，稳态 = 去掉 iter1）

接入方式：monkeypatch `TransformerBlock.forward`（deferred-stream 循环，把 bda 的加法
推迟并进下一个 LayerNormLinear 内部 RMSNorm 的 `rms_pre_norm_residual` 调用）+
patch `te LayerNormLinear.forward`（`_aka_normed_override` 有值时跳过内部 norm，
直接走 `Linear.forward`）。入口 `$RUN/train_tp4_flash_residfuse.py`，
脚本 `scripts/run_ab_base_residfuse.sh`（port 29888）。开关 `AKA_RESID_RMSNORM_FUSE=0`。

| 臂 | steady mean (ms/iter) | median | stdev | loss iter1 | loss iter2 | loss iter3 | loss iter15 |
|---|---|---|---|---|---|---|---|
| base（无融合） | 1096.2 | 1079.5 | 57.8 | 2.936948 | 2.863342 | 2.906088 | 2.929700 |
| fused（resid+norm 融合） | **1042.6** | 1037.7 | 54.2 | 2.936948 | 2.863342 | 2.905726 | 2.929371 |

- **Δ = −53.7 ms/iter，1.0515x**。两臂 stdev ≈ 55ms，Δ ≈ 1σ，**落在噪声带内**；
  且 53.7ms 远大于 kernel 级可解释上限（~1.1ms/iter，§4），多出的部分是
  run-to-run 漂移（该机同一脚本复跑 σ≈40-55ms，历史多次复现），不能归因于融合。
- **正确性**：loss iter1/iter2 与 base **逐位一致**，iter3 起出现 ~4e-4 漂移
  （融合 kernel bf16 数值路径不同，属预期，量级正常）。
- **融合生效**：atexit 计数器 `{'fused': 3840, 'fallback': 0}`（4 rank 相同；
  3840 = 64 点/前向 × 4 微批/iter（gbs4/mbs1/DP1）× 15 iter；fallback=0，
  全部走了融合路径，无一回退）。
- 集成过程修掉两个接入 bug：①`context_mask` 是 TransformerLayer 参数不是
  Attention 参数，透传需剔除；②patch 的 `TransformerBlock.forward` 必须只返回
  tensor 不能返回 `(hidden, context)` 元组（下游 `output_layer` 直接 matmul）。
  另有一次操作失误：两臂并发上同一组 4 卡导致 fused 臂 OOM，改为顺序跑后正常。

## 6. 结论（最终）

- 融合 kernel 正确（单机 L2 rel ≤ 3e-3，真实训练 loss 前两步逐位一致）、稳定
  （fallback=0）。
- 端到端收益：观测 1.05x 在噪声内，kernel 级真实贡献 ~1.1ms/iter（~0.1%）。
  结论与初判一致：**正确可用但端到端不可感知，建议不集成生产**（与 attn/swiglu 同理）。
  patch 与脚本保留（`scripts/aka_resid_rmsnorm_fuse.py`、
  `$RUN/train_tp4_flash_residfuse.py`、`scripts/run_ab_base_residfuse.sh`），
  默认关闭，需要时 `AKA_RESID_RMSNORM_FUSE=1` 启用。

## 附：基准脚本

`/tmp/bench_resid_rmsnorm.py`（正确性 + 计时一体，可复跑）
