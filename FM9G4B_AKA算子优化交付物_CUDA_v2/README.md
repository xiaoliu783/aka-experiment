# FM9G4B_AKA算子优化交付物_CUDA_v2(进行中)

**目标**:用真正的 AKA(atrex-kernel-agent)agent 循环——顶层 API
`orchestrator/optimize.py` + claude 编码代理 + ix_bench 评测 + ABBA 对照 +
policy review——对 v1 交付物的 45 个「算子×维度」工作区重做 5 轮
(`--max-iters 5`)优化;若相对 v1 脚本扫描地板提升明显,把冠军内核烘焙进
运行时,重测 jiuge-training 4B 端到端 A/B,产出完整 v2 交付物。

**与 v1 的本质区别**:v1 的"5 轮 AKA 优化"实为 `rounds.py` 确定性网格扫描
(模板内核 × vec/block 配置);v2 每轮由 LLM agent 自主提出结构/算法级改动,
经 supervisor 的 ABBA 独立对照与 fail-closed policy review 晋升。

---

## TP4/PP2 8 卡支线（`aka_runs_tp4pp2/`）

原 `aka_runs/`（4 卡 TP4）之外新增一条 **8 卡 TP4×PP2** 支线，用同一套 AKA 顶层
API 重跑 5 轮，并与 v1 地板做**同输入维度**延迟对照。

- 工作区：**38 个**（`scripts/make_workspaces_tp4pp2.py` 生成，见下）
- 驱动：`scripts/launch_all_tp4pp2.sh` → `scripts/queue_lane_tp4pp2.sh`
  （8 lane × gateway `:8100-:8107`；lane0/1 用 opus agent，lane2-7 用 sonnet）
- 报告：`python3 scripts/make_report_tp4pp2.py` → `aka_runs_tp4pp2/reports/report.md`
- 对照表：`python3 scripts/compare_tp4pp2_vs_v1.py`

**PP 重算口径**：PP2 只切层数（62 → 31+31），TP 仍为 4，因此**每个算子的单次
调用形状与 v1 的 4 卡 TP4 完全相同**（这正是可以直接对齐比较的原因）。唯一被
PP 改变的维度是每卡梯度缓冲元素数：

| 布局 | 梯度缓冲元素 | v1 对应工作区 |
|---|---:|---|
| TP4（4 卡） | 1032660480 | `grad_fill__buffer_tp4` |
| TP2（4 卡） | 2065320960 | `grad_fill__buffer_tp2` |
| **TP4×PP2（8 卡）** | **539834880** | 无 → 新建 `grad_fill__buffer_tp4pp2` |

（31 层 × 15897600 + 一份 tied embedding 47006720；首尾 stage 各持一份 tied emb，
故两 stage 同尺寸。该 N < 1e9，这也是第一个能走官方 harness 正确性对比的
grad_fill 维度——v1 的两个 buffer 维度在评测器正确性阶段会 OOM。）


## 目录结构

```
FM9G4B_AKA算子优化交付物_CUDA_v2/
├── README.md            # 本文件(状态持续更新)
├── aka_runs/            # AKA campaign 全记录(--workspace 直接输出于此)
│   ├── ops_src/         #   45 区官方 SOL 输入(definition/reference/workload/config)
│   ├── notes/           #   每区注入 agent 的 --notes(含 v1 地板数据)
│   ├── logs/            #   campaign_*.log / gateway_*.log
│   └── kernel_opt_<op>_cuda_bi_v150_production/   # 每区 campaign 工作区
│       ├── memory/vN.json    # canonical 测量历史(v0=wrapper 基线,v1=CUDA 框架基线,v2..=episode 晋升)
│       ├── versions/         # 每版内核快照
│       ├── plans/ profiles/  # agent 计划与 ixkn/ixsys profiling 产物
│       ├── submission.json   # 最终可提交解
│       └── .git              # git 隔离全程(V0 播种→每次晋升一个 squash commit)
├── harvest/             # [阶段C] 冠军收割:v1地板 vs AKA最优对照表、烘焙脚本
├── scripts/             # [阶段C/D] 队列驱动 + v2 运行时(从 v1 演化)+ 端到端 A/B
└── reports/             # [阶段E] v2 四报告(迁移说明/实验过程/实验数据/端到端提升)
```

## 执行阶段与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| A 试点 | 4 区 × 4 卡并行:`bda_dxscale`(v1 唯一未达 parity,0.970x)、`grad_scale__norm_2560`(1.044x)、`msoftmax_fwd__tp2`(5.213x)、`rmsnorm_bwd`(6.988x) | 🟢 运行中(工作区暂在 `/private/gzh/AKA/aka_pilot/runs/`,收割时并入本目录) |
| B 全量 | 其余 39 区(45 − 4 试点 − 2 grad_fill)排队,4 卡各一条 lane 顺序跑 | ⏸ 待阶段 A 判定"提升明显"后启动(`scripts/launch_all45.sh` 一键) |
| C 烘焙 | 收割 45 区冠军(agent 自由形态 CUDA 内核,非 v1 配置参数),移植进单扩展 ext_v2.py 按维度分发 | ⏳ |
| D 端到端 | jiuge-training 4B TP4 A/B(3 对同窗口配对 ×15 iter,复用 v1 `run_ab.sh` 方法学) | ⏳ |
| E 报告 | v2 四报告 + 代码目录 | ⏳ |

### 阶段 A→B 判定标准("提升明显")

- **主指标 = 原始 latency**(score 因每次评测重测 reference 有基线噪声,
  ILUVATAR_CHANGES §6 已记载 agent 也应以 latency 决策);对照 v1
  `final_best.json` 同区 lat_us。
- 判定:4 试点中 **≥2 个**最终 latency 低于 v1 地板 ≥5%,或 sub-parity 区
  (bda_dxscale)达到 ≥1.0x,视为提升明显 → 启动阶段 B。边界情形报用户裁定。

### grad_fill×2 不进 AKA 的原因

v1 已记载:harness 正确性对比在 N>1e9 时 OOM(输入+参考+输出+差值 >27GB/32GB),
v1 用同口径直测绕过;AKA 的 test_kernel.py 是不可变官方 harness,无法绕过,
故 `grad_fill__buffer_tp2/tp4` 沿用 v1 冠军,报告中说明。

## 试点早期数据(启动后 ~45 分钟)

| 区 | V0 wrapper | V1 CUDA 基线 | episode 晋升 | v1 地板(lat) |
|---|---|---|---|---|
| grad_scale__norm_2560 | 0.769x / 5.21us | 0.975x / 3.93us | **v2 = 1.058x / 3.77us**(episode 1,ABBA 严格胜出) | 3.72us |
| bda_dxscale | 0.491x / 40.3us | 0.870x / 20.8us | episode 进行中 | 18.5–19.4us |
| msoftmax_fwd_tp2 | 0.884x / 392us | 进行中 | — | 72.2us |
| rmsnorm_bwd | 0.938x / 299.6us | 进行中(agent 已发 GPU Wiki 查询) | — | 40.1us |

## 事故记录

### 2026-11-10:GPU2 驱动层挂死(不可恢复,已改道)

- 现象:msoftmax_fwd__tp2 试点首跑 exit=241 崩溃(policy reviewer 拒绝未声明
  numpy 依赖的 V1 基线)后,**GPU2 进入驱动层挂死**:任何 CUDA init 无限卡死
  (独立 torch 测试 >120s 无响应,GPU0/1/3 为 0.0s),`fuser /dev/iluvatar2`
  无进程持有 → KMD 级 wedge,疑为崩溃时 agent 试验内核挂死未被回收。
- 连带损失:msoftmax retry2 与 lane2 前两区(grad_add__embed_36724x2560、
  grad_add__fc2_2560x3200)的 V0 评测 600s 超时无 RESULT_JSON 而失败
  (工作区留档 `failed_gpu2_*` / `failed_v0_gpu2_*`)。
- 无法本机恢复:ixsmi 因 KMD/SDK ABI 错配(缺 `ixmlDeviceGetComputeAllProcesses_v2`)
  完全无法启动,无 vendor reset 工具;需宿主机重启/厂商工具(待用户侧处理)。
- 处置:lane2 的 10 区 + msoftmax 试点改道为 lane2a/2b/2c 三条子队列,
  共享 GPU0/1/3 的 gateway(:8000/:8001/:8003,单 worker FIFO 串行保证
  评测独占);最终负载 GPU0=13 区、GPU1=13 区、GPU3=14 区,预计 ~2.2 天。

## 运行配方(与 ILUVATAR_CHANGES §7 已验证版本一致)

- 每卡一个 gateway(`local_gateway.py serve --gpu-alias BI-V150`,端口 8000+gpu)
- campaign:`optimize.py --platform BI-V150 --sandbox-hardware local
  --sandbox-url http://127.0.0.1:<port> --framework Cuda --agent-cli claude
  --optimization-mode production --max-iters 5 --convert-after 0`
- 环境:LD_PRELOAD iluvatar 4 库(KMD/SDK ABI 修复)、PATH 前置
  sol-execbench shim + /usr/local/corex/bin、TORCH_EXTENSIONS_DIR 按卡隔离
- 监控:`tail -f aka_runs/logs/campaign_*.log`;进度看各区 `memory/vN.json`
