# A/B 训练延迟 · 五轮合并统计（pretrain() 顶层 API，4×BI-V150，TP4，5×15 iters）

两侧使用**同一生产 checkpoint（ckpt_dist iter 1 加载）、同一参数集、同一 seed、同一 flags**；唯一差异是 AKA 侧入口脚本的 patch block（import + apply() + gc.freeze + atexit report）。AKA 侧替换 7 个生产点位：6 个 CUDA C++ kernel（add/sgd/fill/scale/copy_cast/l2norm）+ TE rmsnorm 反向（torch.compile VJP）。gemm/attn/swiglu 的 compile 候选实测不快于生产闭源 kernel，**未**替换（bench_vs_prod_v2.log）。

五轮时间线：run1/run2 为首版入口；发现 AKA 臂存在 ~3 iter 周期的 +100~466ms CPU 停顿尖峰（两轮均在 iter 7/10/13，仅 AKA 侧，无 allocator/重编译日志）→ 判定为 torch.compile 大对象集上的周期性 gen-2 GC 扫描 → run3 起入口加 `gc.collect(); gc.freeze()`（标准 torch.compile 实践，循环 GC 仍开启）→ **尖峰消失**。run3/4/5 为最终配置。

## 稳态合并（iters 2–14，最终配置 run3+4+5，n=39）

| 指标 | 值 |
|---|---|
| baseline 均值 | 1058.21 ms/iter |
| AKA v5 均值 | **1025.17 ms/iter** |
| Δ(AKA−base) 均值 | **−33.04 ms** |
| Δ 中位数 | −32.70 ms |
| Δ 标准差 / SEM | 43.13 / 6.91 ms |
| t 统计量 | **−4.78**（显著） |
| AKA 更快的迭代占比 | **32/39** |
| >100ms 尖峰 | **0** |
| **稳态加速比** | **1.0322x** |

端到端累计（窗口 iters 2–15，n=42）：三轮稳态总墙钟 **44.26s → 42.96s，累计省 1.30s（−2.94%，每步 ~31ms）**；分轮 14.50→14.31 / 14.89→14.24 / 14.87→14.41s。外推 1000 步约省 31s。

含 iter15 的变体（n=42）：Δ mean −31.02ms、median −34.30、t −4.49、34/42 更快、1.0303x——结论不变（本实验 iter15 无 exp1 的收尾异常）。

分轮（Δ mean 2–14 / median / 更快占比）：run3 −13.52 / −23.25 / 11-14；run4 −46.16 / −56.45 / 12-14；run5 −33.38 / −31.25 / 11-14。三轮方向一致。

## 首版入口 run1+run2（无 gc.freeze，如实保留）

| 指标 | 值 |
|---|---|
| Δ 均值（n=26） | +4.21 ms（t=+0.16，不显著） |
| Δ 中位数 | −34.50 ms |
| AKA 更快占比 | 15/26 |
| >100ms 尖峰（仅 AKA 侧） | 5 个（+111.6 ~ +465.9ms，两轮均在 iter 7/10/13） |
| 剔除尖峰后（n=21） | Δ mean **−47.13ms**、median −53.60、t=−3.23、1.0464x |

尖峰把 ~4% 的真实收益在均值里完全抹平——中位数（−34.5ms）与剔尖峰均值（−47ms）都指向与 run3–5 一致的收益。GC 归因证据：尖峰仅出现在带 torch.compile 的 AKA 臂、~3 iter 规律周期、两轮同位置、无 OOM/allocator/重编译日志、gc.freeze 后归零。

## 正确性（loss / grad norm / 计数器）

- **loss 完全可复现**：baseline 五轮 15/15 iter loss 逐位相同，AKA 五轮亦逐位相同（同 seed 同数据，无随机漂移）。
- **AKA vs baseline loss**：iter 1–3 **逐位一致**；iter 4 起出现相对偏差，最大 3.25e-4（iter10），末 iter 2.49e-5。偏差方向中性（AKA 有时低有时高），无发散趋势。grad norm 同量级偏差（iter15：2277.174 vs 2278.515，rel 5.9e-4）。
  - 根因（如实说明）：① l2norm 的 fp32 归约次序与 apex 不同（对主机 fp64 真值 rel 3.9e-8 vs apex 1.1e-7）→ clip 系数差 ~1e-7 → 缩放后 fp32 梯度偶发 1ulp 差 → bf16 cast 偶发翻转；② rmsnorm wgrad 由 compile 图以 fp32 计算后 cast bf16，与闭源 kernel 的累积次序不同（单测 wgrad rel 2.0e-3 内）。前 3 iter 逐位一致说明单步参数更新差异起初低于 bf16 分辨率，累积数步后显现。两处都远小于 ixbench 容差（1e-2），训练稳定。
- **计数器**（5 轮 × 4 rank 全部一致，见 run*_aka_counters.txt）：grad_add 11700（=195 张量×4 微批×15 步）、grad_fill 15 次 / 32,873,533,440 元素、l2_calls 15（每次 130 张量，共 1950）、scale 15 次 / 2925 张量、sgd_fastpath 15 / 2925 张量、**rmsnorm_calls 3840**（=32 层×2 norm×4 微批×15 步，TE 全覆盖命中）；**全程 0 fallback**。

## 一次性成本

iter1 AKA 8017–12693ms（五轮：12693/9611/9559/8017/9559）vs base 3902–4341ms：torch.compile(rmsnorm VJP) 前向图在 apply() warmup 已预编译，剩余为首个 backward 的编译反向图实例化 + CUDA 扩展加载，仅首个 iter 支付；长训练摊销为 0。

## 文件

- `run1/ … run5/`：各轮 ab_summary.{md,json} + iterations.csv
- `logs/train_ab_{base,aka}_cuda_run{1..5}.log`：原始训练日志
- `run{1..5}_aka_counters.txt`：AKA 侧 4 rank patch 命中计数
- `ab_pooled_stats.json`：合并统计原始数值
