# CPM-9G AKA 算子优化交付物（实验二：CUDA 目标代码，Top-10 全算子）

对 CPM-9G 8B 四卡训练（4× Iluvatar BI-V150，TP4/PP1/DP1）ixsys trace **Top-10 算子全部 10 个**（合计 96.4% 非通信设备时间）完成 AKA 流程优化：**真实训练维度**构造 ixbench 工作区、**5 轮优化（v1–v5）**、目标代码 **CUDA**——6 个可提取源码算子手写 CUDA C++ kernel（load_inline，ivcore11），4 个厂商闭源算子（gemm/flash-attn-bwd/RMSNorm-bwd/SwiGLU-bwd）按任务要求用 **torch.compile 模式 PyTorch** 代替。优化 kernel 以 monkeypatch 替换生产代码（仅替换实测快过生产 kernel 的 7 个点位），并用 Megatron **`pretrain()` 顶层 API 做 A/B 训练延迟对比**。

## 两份报告

- **[实验数据报告.md](实验数据报告.md)** —— 全部量化结果：十算子六轮得分总表、v5 逐 workload 延迟/加速比、**对生产闭源 kernel 的直接对比与集成决策**、55 项集成单测、A/B 训练延迟与 loss。
- **[实验过程报告.md](实验过程报告.md)** —— 过程：代码位置、算子选取、工作区构造、五轮逐轮记录、ivcore11 平台性能规律（探针实测）、集成方法、踩坑与修复记录。

## 最终成绩速览

| 算子（设备时间占比） | 目标代码 | v0 | **最优轮** | 对生产 kernel | 是否替换生产代码 |
|---|---|---|---|---|---|
| gemm（37.2%） | compile | 1.001 | **v5 1.000** | 1.00x（autotune 选回 ixblas） | 否 |
| grad_add（26.7%） | CUDA C++ | 1.000 | **v3 1.142** | 同源 aten，收益即得分 | **是** |
| sgd_update（10.3%） | CUDA C++ | 0.999 | **v1 1.005** | 3 遍访存带宽天花板 | **是** |
| grad_l2norm（6.7%） | CUDA C++ | 0.998 | **v5 1.572** | 生产 194 张量全表 wall 1.64x | **是** |
| grad_scale（5.8%） | CUDA C++ | 0.988 | **v5 1.010** | 带宽天花板 | **是** |
| param_copy_cast（3.9%） | CUDA C++ | 0.998 | **v5 1.041** | 同源 aten | **是** |
| grad_fill（2.5%） | CUDA C++ | 1.000 | **v3 1.008** | 写带宽天花板 | **是** |
| flash_attn_bwd（1.6%） | compile | 1.019 | **v4 2.039**（vs eager） | **0.500x 比生产慢** | 否（如实报告） |
| rmsnorm_bwd（1.5%） | compile | 1.001 | **v4 7.114**（vs eager） | **1.199x 比生产快** | **是** |
| swiglu_bwd（0.5%） | compile | 0.976 | **v5 7.840**（vs eager） | 0.988x 持平 | 否 |

60 个「算子×轮次」评测全部 correctness PASS；逐元素 CUDA kernel 与生产参考逐位一致（sgd ≤2ULP，FMA 收缩）；集成单测 **55/55 PASS**。

**端到端 A/B**（monkeypatch 7 个点位，pretrain() 顶层 API，5 轮 × 15 iters 配对）：最终配置（run3–5，`gc.freeze()` 修复周期性 GC 尖峰后）稳态步延迟 **1058.21 → 1025.17 ms（1.0322x，Δ −33.04ms，t=−4.78，32/39 迭代更快，0 尖峰）**；端到端累计墙钟（iters 2–15 × 3 轮）**44.26s → 42.96s，省 1.30s（每步 ~31ms，外推 1000 步省 31s）**。loss：iter1–3 逐位一致，其后相对偏差 ≤3.3e-4（l2norm 归约次序 ~1e-7 + rmsnorm wgrad fp32 计算所致，方向中性、无发散）；计数器 5 轮 × 4 rank 全一致（rmsnorm 3840 次/轮，0 fallback）。详见 training_ab/ab_pooled.md。

## 目录结构

```
├── README.md                        ← 本文件
├── 实验数据报告.md                   ← 报告一：全部量化结果
├── 实验过程报告.md                   ← 报告二：过程、方法、发现、踩坑
├── ops/                             ← 10 个 ixbench 工作区（每算子一个）
│   └── cpm9g_<op>/
│       ├── definition.json          ← 算子定义 + eager 参考实现（闭源算子含生产 kernel 说明）
│       ├── workload.jsonl           ← 真实训练维度 workload（gemm 15 个形状）
│       ├── config.json              ← seed 200 / warmup 10 / iters 50
│       ├── solution.json            ← 当前版本（v5）
│       ├── kernel.py                ← 当前最优实现（CUDA C++ 或 torch.compile）
│       ├── test_kernel.py           ← 不可变评测 harness（sol-execbench）
│       ├── memory/v{0..5}.json      ← 每轮得分/延迟/优化动作记录
│       ├── versions/v{0..5}_*       ← 每轮 kernel+solution 快照
│       ├── logs/v*.log              ← 每轮评测原始日志（RESULT_JSON）
│       └── traces.jsonl             ← 最新一轮逐 workload trace（含 ref 延迟）
├── scripts/
│   ├── aka_opt_kernels_cuda.py      ← 生产替换兼容 shim（API 不变：apply/unapply/report）
│   ├── replace/                     ← 算子替换包（声明式接口：每算子一个文件）
│   │   ├── base.py                  ← OpPatch 接口 + 共享状态
│   │   ├── ext.py                   ← CUDA C++ kernel（7 算子共用，load_inline）
│   │   ├── registry.py              ← apply/unapply/report 统一注册循环
│   │   └── ops/<op>.py              ← 每算子：targets（生产符号声明）+ wrap()
│   ├── test_integration.py          ← 55 项集成单元测试（含 TE rmsnorm 组）
│   ├── train_tp4_flash_aka_cuda.py  ← AKA 训练入口（生产脚本 + patch block + gc.freeze）
│   ├── run_ab_{base,aka}_cuda.sh    ← A/B 训练驱动（同参数同 checkpoint，独立端口/日志）
│   ├── run_ab_pairs_cuda.sh         ← 双轮交替配对驱动
│   ├── extract_ab_cuda.py           ← A/B 日志 → training_ab/ 汇总
│   └── bump_solution.py / run_version.sh / run_chain.sh / record_round.py ← AKA 轮次工具
├── training_ab/                     ← A/B 结果（逐轮 run1..N/ + logs/ + 计数器 + 合并统计）
├── integration/                     ← 集成测试日志归档
├── logs/                            ← 轮次链、bench_vs_production、A/B 驱动日志
└── tune_logs/                       ← 调优原始日志
```

## 复现

```bash
# 单算子评测（例：grad_l2norm v5，GPU 0）
bash scripts/run_version.sh cpm9g_grad_l2norm v5 0
# 或一轮多算子链（GPU 分工见过程报告 §4）
bash scripts/run_chain.sh 3 v5 cpm9g_gemm cpm9g_flash_attn_bwd cpm9g_rmsnorm_bwd cpm9g_swiglu_bwd

# 集成单元测试（55 项，独占一张卡，~10GB 显存）
CUDA_VISIBLE_DEVICES=0 python3 scripts/test_integration.py

# A/B 训练延迟（4 卡，base→aka 交替配对；每轮日志另存后 extract）
bash scripts/run_ab_pairs_cuda.sh        # 两轮
python3 scripts/extract_ab_cuda.py _runN # 单轮汇总
```
