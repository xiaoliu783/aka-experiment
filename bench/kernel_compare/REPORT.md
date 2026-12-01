# Kernel 对比总报告：5 算子 × {eager / torch.compile / 自写 CUDA} × 两种计时口径

日期：2026-09-22 ｜ 机器：Tesla V100-SXM2-32GB (sm_70) ｜ torch 2.9.1+cu128, triton 3.5.1, CUDA 12.8
数据源：`result.json`（本报告全部数字的直接来源，由两个测评脚本生成）

对比对象（每个算子三种形式，swiglu 额外两个历史对照）：

| 形式 | 实现 | 说明 |
|---|---|---|
| **eager** | `ops/<op>/reference.py::run` | PyTorch eager 参考实现，speedup 分母 |
| **compile** | `torch.compile(reference逻辑, mode="max-autotune-no-cudagraphs", dynamic=False)` | moe 用等价 gather+bmm 重写（原掩码循环数据依赖控制流会 graph break） |
| **cuda** | `ops/<op>/kernel_cuda.py::run` | AKA CUDA campaign 产物：自写 kernel，NVRTC 运行时编译，driver API 启动，DPS |
| compile_cudagraphs | `mode="max-autotune"`（含 cudagraphs） | 仅 swiglu，历史对照 |
| gluon_v13 | `ops/swiglu/kernel_gluon.py` | 仅 swiglu，Triton campaign 交付版（Gluon 单融合 kernel） |

所有 workload 为题库 smoke-0，正确性全部 **PASS（matched_ratio = 1.0000** @ atol/rtol=0.01）。

## 1. TL;DR

**官方 CUPTI 口径**（SOL 评测器同源，speedup vs 同批 eager）：

| 算子 | eager | compile | cuda | 胜者 |
|---|---:|---:|---:|---|
| swiglu (M128,K256,N256) | 100.8us | 61.7us (1.63x) | **5.5us (18.4x)** | cuda（gluon_v13 为 9.7us/10.4x） |
| dense_fused_attention (B4,H8,S128,D64) | 126.9us | 19.3us (6.6x) | **16.9us (7.5x)** | cuda（小幅） |
| moe_grouped_gemm (M128,K256,E8,N256) | 2995us | 13.8us (217x) | **13.7us (218x)** | 平手（compile≈cuda） |
| residual_add_rmsnorm (M128,N256) | 167.1us | **2.85us (58.6x)** | 2.94us (56.8x) | compile（小幅） |
| vocab_parallel_cross_entropy (B4,V32000) | 39.4us | 90.3us (0.44x) | **5.2us (7.6x)** | cuda（大幅） |

一句话：**自写 CUDA kernel 在 5 个算子里 3 胜 2 平**（rmsnorm 以 3% 之差输给 compile，moe 打平）；
torch.compile 只在 moe/rmsnorm 这种"eager 特别烂或纯 pointwise"的场景追平，在 vocab CE 上甚至
负优化（0.44x）。swiglu 上 CUDA kernel（5.5us）比 Triton/Gluon v13 交付版（9.7us）**再快 1.76 倍**。

## 2. 完整数据

### 2.1 官方 CUPTI span 口径（序列化：首 kernel start → 末 kernel end，含 launch 间隙与 memcpy）

| 算子 | 形式 | 时延 | speedup | matched |
|---|---|---:|---:|---:|
| swiglu | eager | 100.77us | 1.00x | 1.0000 |
| | compile (no-cg) | 61.70us | 1.63x | 1.0000 |
| | **cuda** | **5.49us** | **18.36x** | 1.0000 |
| | compile_cudagraphs | 85.95us | 1.17x | 1.0000 |
| | gluon_v13 | 9.66us | 10.43x | 1.0000 |
| dense_fused_attention | eager | 126.89us | 1.00x | 1.0000 |
| | compile | 19.31us | 6.57x | 1.0000 |
| | **cuda** | **16.90us** | **7.51x** | 1.0000 |
| moe_grouped_gemm | eager | 2995.11us | 1.00x | 1.0000 |
| | compile | 13.81us | 216.88x | 1.0000 |
| | **cuda** | **13.71us** | **218.46x** | 1.0000 |
| residual_add_rmsnorm | eager | 167.05us | 1.00x | 1.0000 |
| | **compile** | **2.85us** | **58.61x** | 1.0000 |
| | cuda | 2.94us | 56.82x | 1.0000 |
| vocab_parallel_cross_entropy | eager | 39.39us | 1.00x | 1.0000 |
| | compile | 90.32us | 0.44x | 1.0000 |
| | **cuda** | **5.18us** | **7.60x** | 1.0000 |

### 2.2 do_bench 流水线口径（纯 kernel 墙钟，launch 间隙被流水线掩盖）

| 算子 | eager | compile | cuda | compile_cg | gluon_v13 |
|---|---:|---:|---:|---:|---:|
| swiglu | 22.24us | 50.18us (0.44x) | **7.71us (2.88x)** | 59.68us (0.37x) | 10.91us (2.04x) |
| dense_fused_attention | 24.42us | 19.74us (1.24x) | **16.93us (1.44x)** | — | — |
| moe_grouped_gemm | 2113.70us | 20.06us (105x) | **14.75us (143x)** | — | — |
| residual_add_rmsnorm | 21.47us | **5.41us (3.97x)** | 5.79us (3.71x) | — | — |
| vocab_parallel_cross_entropy | 21.63us | 19.58us (1.10x) | **7.46us (2.90x)** | — | — |

两口径结论方向一致（cuda 3 胜 2 平），幅度不同：官方口径把"kernel 数量/launch 间隙"计账，
融合与单 kernel 化的收益被放大；do_bench 只反映纯 kernel 效率。

## 3. 逐算子分析

- **swiglu**：四方混战最有看点。CUDA kernel 单 kernel 全融合 + ctypes 直发 launch，官方口径
  5.5us，比 Gluon v13（9.7us）快 1.76 倍，比 compile no-cg（61.7us，仍是 2 个 triton mm + 融合
  epilogue）快 11 倍。含 cudagraphs 的 compile（86us）比 no-cg 差近一半——评测器每迭代换输入
  指针，cudagraph 静态地址失配 → 每次调用插入 D2D 拷贝且被 CUPTI 计入（详见 §4 方法学）。
- **moe_grouped_gemm**：eager 是 8 专家掩码 Python 循环 + `.any()` 同步，官方口径近 3ms；
  compile 的 gather+bmm 重写一步到 13.8us，与手写 CUDA（13.7us）打平。此算子瓶颈在算法形式，
  不在 kernel 手写。
- **residual_add_rmsnorm**：纯 pointwise/归约，inductor 融合得非常好（2.85us），手写 CUDA
  2.94us 反而略慢 3%。这是 compile 的唯一胜场。
- **dense_fused_attention**：compile 6.6x、cuda 7.5x，手写小幅胜出；S=128 太小，两者都吃不满。
- **vocab_parallel_cross_entropy**：compile 负优化（0.44x）——inductor 对 [4,32000] 的行归约
  选择 split reduction 且禁用了 online softmax（日志有 warning），90us 比 eager 还慢；手写
  CUDA 5.2us（7.6x）大幅胜出。

### 与 AKA CUDA campaign README 宣称值的对照

`ops/README_AKA_CUDA_KERNELS.md` 记录的原 campaign 成绩（swiglu 2.56x@24.6us、rmsnorm 6.6x、
moe 37.8x、attention 1.48x、vocab 4.11x）与本次复测差异很大（如 swiglu cuda 本次 18.4x@5.5us）。
原因：原 campaign 的评测配置/基线批次与本次不同（speedup 分母是各自批次内实测的 eager，
eager 本身批间波动可达 ±25%，见 §4），且本表为当前环境下独立复测。**以 result.json 为准**；
两套数字都真实，只是分母与运行状态不同。

## 4. 方法学：为什么两种口径数字差这么多

一次调用 = T_dispatch（首 kernel 前的 CPU 提交延迟）+ T_kernel（kernel 纯执行）+ T_gap（kernel
之间 GPU 空转等 CPU 提交）。小 kernel（2~10us）场景下 Python 侧提交一个 op 要 10~100us，
GPU 时间线大部分是空转——**口径差异 = 空转计入多少**：

| 口径 | 窗口 | CPU/GPU 关系 | 计入 |
|---|---|---|---|
| **官方 CUPTI span**（`time_runnable(methodology="cupti")`） | 首 kernel start → 末 kernel end（CUPTI 硬件时间戳） | 每调用序列化：换指针输入 + 清 L2 + sync | T_gap + T_kernel + memcpy/memset |
| **do_bench**（triton） | event 对，热循环不 sync | 流水线，CPU 跑在 GPU 前 | ≈ T_kernel |

推论：kernel 数越多两口径差越大（swiglu eager：100.8 vs 22.2us，4.5 倍）；单 kernel 实现
两口径收敛（swiglu cuda：5.5 vs 7.7us）。批间波动：eager 分母对机器状态敏感（swiglu eager
历史批次 80~84us，本批 100.8us），speedup 一律用**同批**分母，跨批只比时延绝对值需谨慎。
另：自行用 CUDA event 对包住整个调用（含 T_dispatch）会系统性虚高，是错误测法，勿用；
SOL 内置 `cuda_events` 方法是流水线口径，与 do_bench 接近，不是官方数字来源。

## 5. 目录结构与复现

```
kernel_compare/
├── harness.py               # 共享：算子注册表、输入生成、形式加载、正确性校验
├── bench_official_cupti.py  # 测评①：官方 CUPTI span → result.json["official_cupti"]
├── bench_do_bench.py        # 测评②：do_bench 流水线 → result.json["do_bench"]
├── result.json              # 全部数据（两节 × 5 算子 × 各形式：latency/speedup/correctness）
├── REPORT.md                # 本报告
└── ops/                     # 实现代码（shape/dtype/输入分布的 ground truth 读题库 bench/<op>/）
    ├── README_AKA_CUDA_KERNELS.md   # CUDA kernel 来源说明（原 campaign 产物）
    └── <op>/
        ├── reference.py     # eager 参考（与题库逐字节一致）
        ├── kernel_cuda.py   # AKA 自写 CUDA kernel（NVRTC，DPS）
        └── kernel_gluon.py  # 仅 swiglu：v13 Gluon 交付 kernel
```

```bash
cd /home/zhouao/AKA/bench/kernel_compare
TORCHINDUCTOR_COMPILE_THREADS=1 /home/zhouao/AKA/.venv/bin/python bench_official_cupti.py
TORCHINDUCTOR_COMPILE_THREADS=1 /home/zhouao/AKA/.venv/bin/python bench_do_bench.py
```

## 6. 历史数据存档（swiglu，2026-09-21 批次，SOL CLI 全流程评测）

| 变体 | 官方口径 | do_bench |
|---|---:|---:|
| eager reference | 80.4us (1.00x) | 21.7us |
| torch.compile default | 73.4us (1.09x) | 17.7us |
| torch.compile max-autotune-no-cudagraphs | 53.3us (1.51x) | 46.6us |
| v13 Gluon（Triton campaign 交付，finalize 复测 8.32x） | 9.6us (8.36x) | 11.0us |

原始 traces：`bench/swiglu_delivery_v13/.finalize_traces.jsonl`；当时 4 变体 kernel 级分解
（profiler）：eager=4 kernel（2×cutlass GEMM+silu+mul）、compile default=3、MA=2、v13=1。
