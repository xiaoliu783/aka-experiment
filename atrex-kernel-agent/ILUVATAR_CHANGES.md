# 天数智芯 (Iluvatar CoreX / BI-V150) 接入改动说明

本文件记录为在**天数智芯 Iluvatar BI-V150**（CoreX 4.3.0）上运行 AKA
(atrex-kernel-agent) 所做的全部改动：新建的 bench、profile 工具、wiki 知识，
以及对 orchestrator / sandbox / 文档的修改。

配套文件：
- **`bench/ixbench/RATIONALE.md`** — bench 的代码依据（接口来源、输出格式、计时方法学）。
- 本文件 — **改了什么、为什么改**。

改动范围（`git diff --stat`）：11 个已有文件修改（+163/−6 行），外加新增文件
（bench 评测器、profile 包装脚本、1 条 hardware spec-sheet、3 条 kernel_wiki doc）。

---

## 0. 背景：为什么需要这些改动

BI-V150 是 **CUDA 源码兼容**但**非 NVIDIA 硅片**的加速卡：

- nvcc 实为 clang `-x ivcore`；`torch.version.cuda == "10.2"`；torch 2.4.1+corex、
  triton 3.1.0+corex。
- 运行时**借用** `sm_71`（Volta 级 compute capability 7.1）上报，仅凭 arch 无法与
  真 NVIDIA Volta 区分——必须靠平台名识别。
- **WarpSize = 64**（不是 32）、**MaxThreadsPerBlock = 4096**（不是 1024）、
  L2 = 16 MB、16 个 SM、32 GB 显存。
- **没有 CUPTI activity API**、没有 Gluon、没有 TileLang；`cudaCtxResetPersistingL2Cache`
  等 NVIDIA 专有入口缺失。
- 自带 profiler：`ixkn-cli`（对标 ncu）、`ixsys`（对标 nsys）、`ixsmi`（对标 nvidia-smi），
  行为与 NVIDIA 工具有诸多差异（见 §3）。

因此需要：(a) 一个不依赖 CUPTI 的 SOL 兼容评测器；(b) 把 iluvatar 接成 AKA 的
一个 vendor；(c) 把天数工具/硬件知识写进 wiki 与文档。

---

## 1. 新增：bench 评测器（`bench/ixbench/`）

| 文件 | 说明 |
|---|---|
| `bench/ixbench/ix_bench.py` | SOL-ExecBench 兼容评测器（~950 行）。CUDA event 串行计时（贴近 CUPTI）+ Triton `do_bench`；10 轮正确性；产出 SOL 格式 `traces.jsonl`。 |
| `bench/ixbench/sol-execbench` | shim 可执行文件，安装到 `.venv-ix/bin/`，使 `shutil.which("sol-execbench")` 解析到 ix_bench，**test_kernel.py 无需改动**。 |
| `bench/ixbench/RATIONALE.md` | 代码依据（接口来源、输出格式、计时方法学、与 SOL 的偏差）。 |
| `bench/swiglu/config.json` | swiglu 工作区评测配置：`seed=200, warmup_runs=10, iterations=50, benchmark_reference=true`。 |

**要点**：ix-bench 逐字段对齐 SOL 数据模型（Trace/Evaluation/Correctness/
Performance/Workload/ToleranceSpec/EvaluationStatus），因此 gateway / optimize.py /
test_kernel.py 把天数卡当作"又一个 SOL 后端"即可，无需任何改动。计时方法学的
完整依据见 `RATIONALE.md` §3。

---

## 2. Orchestrator：把 iluvatar 接成一个 vendor

### 2.1 `orchestrator/constants.py`
新增 `ILUVATAR_FRAMEWORKS = ("Triton", "Cuda")`。
- 依据：triton 3.1.0+corex（无 Gluon）与 CUDA C++（经 `load_inline`）在 BI-V150
  上已验证；TileLang / CuteDSL 未安装在 CoreX 栈，故不列入。

### 2.2 `orchestrator/hardware.py`
- `hardware_vendor()`：在 arch 匹配**之前**加入
  `if re.match(r"^(?:BIV\d|ILUVATAR|COREX)", token): return "iluvatar"`。
  - 原因：BI-V150 借用 `sm_71` 上报，arch 无法把它与真 Volta 区分；平台名是唯一
    可靠信号。这与 PPU（借用 `sm_89`）的处理方式一致——名字检查必须先于 arch。
- `supported_frameworks()`：vendor 为 iluvatar 时返回 `ILUVATAR_FRAMEWORKS`。
- 已验证：`hardware_vendor("BI-V150") → "iluvatar"`、
  `hardware_vendor("BI-V150", "sm_71") → "iluvatar"`、
  `supported_frameworks(...) → ("Triton", "Cuda")`。

### 2.3 `orchestrator/numerical_policy.py`
- `numerical_violations()`：当工作区是 SOL 算子（`is_sol_op`）且缺少
  `input.py`/`reference.py`/`shapes.json` 时，直接返回 `[]`（跳过该 gate）。
  - 原因：numerical gate 依赖可信算子契约文件（input.py/reference.py/shapes.json）
    来生成数值套件；而 SOL-ExecBench 工作区把输入声明在 `workload.jsonl` 里，
    **从不**提供 input.py/shapes.json，该 gate 在 SOL 工作区上天然不可用。
    结构性、依赖性、策略性、reviewer gate 对 SOL 候选仍然生效。

### 2.4 `orchestrator/agent_runtime/process.py`
- host-guard 的 profiler-wrapper 集合加入 `"profile_iluvatar.sh"`，使 agent 不能
  在 host 上直接执行该包装脚本（必须经 sandbox），与 nvidia/amd 包装脚本同等待遇。

---

## 3. 新增：profile 包装脚本（`tools/profile_iluvatar.sh`）

封装 `ixkn-cli` + `ixsys`，先 source CoreX 环境再运行。已在 BI-V150 上**实际执行
验证**（不只是写文档）。

- 选项：`--tool ixkn|ixsys|both`、`--output-dir`、`--kernel-name`、`--launch-count`、
  `--launch-skip`、`--set`、`--section`、`--print-source`、`--python`。
- 产物：`ixkn_details.txt`（ixkn-cli details 页）、`ixsys_kernels.txt`（每 kernel GPU
  时间 + top CUDA API 调用）、原始 `.sqlite` / `.ixsys` 报告。

**脚本内编码的天数工具怪癖（均经实测发现）**：

| 怪癖 | 处理 |
|---|---|
| `ixkn-cli --launch-skip 0` 被拒（"argument ('0') ... is invalid"） | 仅当 `LAUNCH_SKIP>0` 才传 `-s` |
| `ixkn-cli` 写完有效报告后**退出时段错误**（core dumped） | `|| true` 吞掉，改以"报告文件存在"判定成功 |
| `ixsys -f` 不是 force 而是 `filter_ftrace_syscalls`（微秒，须 ∈[0,1000000]） | 移除 `-f`；输出本就会被覆盖 |
| `ixsys` 的 `cu_kernel`/`gpu_slice` 表为空 | 数据在天数专有表 `cuda_kernel_data`/`cuda_api_data`/`function_name_map`，内置 sqlite3 汇总器查这些表 |
| `ixsmi` 需要 lib64 在 `LD_LIBRARY_PATH` | 脚本 source CoreX 环境时设置 |
| `ixkn-cli` 对 SpeedOfLight/LaunchStatistics/Occupancy 段有 re-import 报错 | Memory Access + Instruction Statistics 段仍正常渲染，可用 |

---

## 4. Sandbox：识别天数 profile 工具（`tools/sandbox.py`）

6 处改动，使 `profile_iluvatar.sh` 享受与 nvidia/amd 包装脚本相同的 sandbox 待遇：

1. 新增 `ILUVATAR_PROFILE_TOOL_INPUT_PATHS = frozenset({"tools/profile_iluvatar.sh"})`。
2. candidate basename 集合加入 `"profile_iluvatar.sh"`。
3. 选择钩子：`if "profile_iluvatar.sh" in basenames: selected.update(ILUVATAR_PROFILE_TOOL_INPUT_PATHS)`。
4. `_is_profile_command` 的 wrappers 集合加入该脚本。
5. `_mentions_evaluator_target` 正则加入 `|profile_iluvatar\.sh`。
6. `_sandbox_telemetry_category` 把该脚本归类为 `profile`。

**另一处独立改动**：`EVALUATION_INPUT_PATHS` 加入 `"config.json"`，使 swiglu 工作区
的 `config.json`（含 `benchmark_reference:true`）作为评测输入同步进 sandbox。

已验证：`_is_profile_command → True`、`_is_unsafe_target_command → False`、
telemetry 分类 → `profile`。

---

## 5. GPU-Wiki：天数硬件与内核知识

### 5.1 Schema 枚举（`gpu-wiki/schema/kernel/schema.json`）
- vendor enum 加入 `"iluvatar"`；
- `scope.arch` 与 `generality.arch` 两处 enum 加入 `"biv150"`。

### 5.2 硬件身份（`gpu-wiki/tools/hardware_identity.py`）
- `HARDWARE_IDENTITIES` 加入
  `"biv150": {"vendor": "iluvatar", "arch": "biv150", "recorded": True}`；
- `_PREFIXES` 加入 `"iluvatar", "corex"`。
- 已验证：`normalize_product_name("Iluvatar BI-V150") → "biv150"`。
- 注释说明：BI-V150 借用 sm_71 但非 NVIDIA 硅（warp=64、max-threads=4096、无
  NVIDIA ISA），给独立 vendor/arch 可防止 Volta/Turing 的 NVIDIA spec-sheet 被
  误当作本卡数据 serve。

### 5.3 硬件 spec-sheet（新增）
`gpu-wiki/hardware_wiki/records/spec-sheet/iluvatar/biv150/biv150.json`
- id `iluvatar.biv150.spec-sheet.biv150`；identity `sm_arch="sm_71"`、
  `compute_capability="7.1"`。
- facts（全部 **实测**，evidence_class=architecture-analysis）：
  memory{capacity_gb:32, l2_cache_mb:16, bus_width_bits:2048, memory_clock_ghz:1.6,
  bandwidth_tb_s:0.819}、compute_units{sm_count:16, sm_clock_ghz:1.5, **warp_size:64**,
  **max_threads_per_block:4096**, max_shared_memory_per_block_kb:128}。
- peak_compute 留空并注 unavailable；usage_notes 警告 warp=64 / max-threads=4096。
- 验证：`check_hardware_wiki.py` **6/6 gates PASS**；`query_hardware.py` 正确返回
  biv150 及 provenance。hardware index 已重建（31 条）。

### 5.4 kernel_wiki doc 记录（新增 3 条，clean-1.3 schema）
均位于 `gpu-wiki/kernel_wiki/records/doc/iluvatar/biv150/`，confidence="measured"：

1. **`any/any/...corex-profiling-tools.json`** — ixkn-cli/ixsys/ixsmi/包装脚本用法
   与怪癖（对应 §3）。
2. **`cuda/any/...corex-cuda-porting.json`** — CUDA C++ 移植要点：`load_inline`
   须用 `c10::cuda::getCurrentCUDAStream()`（含 `#include <c10/cuda/CUDAStream.h>`）；
   ctypes 查 L2（attr 38）；warp=64/max-threads=4096 执行模型差异；缺
   `cudaCtxResetPersistingL2Cache`。
3. **`triton/any/...corex-triton-notes.json`** — Triton on CoreX：**无 Gluon**
   （`triton.experimental.gluon` 缺失 → AKA 的 convert_after 升级路径必然失败，
   须 `--convert-after 0`）；`@triton.jit` 须写入 .py 文件（`python -c` 会因
   inspect.getsource 失败）；`do_bench` 可用且为 Triton 计时标准；warp=64 改变
   num_warps/block 推理；**2 个 campaign 实测的 `tl.dot` 误编译缺陷**（fp16 累加
   误编译；pointer 级 `tl.where` 喂给 `tl.dot` 误编译，均产生错误结果而非精度损失，
   须绕行）——由 SwiGLU campaign episode 4 刻画，详见 §7。

- 验证：`reindex_kernel_wiki.py` → 854 条（+3）；`check_kernel_wiki.py` →
  **0/9 gates failed**；`query_wiki.py --vendor iluvatar --arch biv150 --strict-arch`
  → 精确返回这 3 条。

---

## 6. 文档与 prompt

| 文件 | 改动 |
|---|---|
| `reference/profile_guide.md` | 新增完整章节 "## Iluvatar CoreX: ixkn-cli + ixsys (BI-V150)"：工具对照表、环境激活、`profile_iluvatar.sh` 用法、ixkn-cli/ixsys 直接用法、SQLite 表说明、已知问题表。 |
| `reference/README.md` | 工具清单加入一行：`profile_iluvatar.sh` 用于 Iluvatar CoreX (BI-V150) ixkn-cli/ixsys 证据。 |
| `skills/gpu-kernel-episode-loop/SKILL.md` | 加入 Iluvatar dev-kind profiling 代码块（无 typed profile 后端，走 dev kind）。 |
| `orchestrator/prompts/sandbox_full_workflow.md` | 加入 Iluvatar bullet：`python tools/sandbox.py --kind dev --sync profiles/v<N> -- bash tools/profile_iluvatar.sh ...`，并说明 `--tool`/`--kernel-name`/`--launch-count` 与产物。 |

---

## 7. 环境准备与已验证的启动配方

- CoreX 环境激活：`export COREX_VERSION=4.3.0; source /usr/local/corex/enable`
  （设置 PATH/LD_LIBRARY_PATH/PYTHONPATH）。
- 评测/编排须用 `.venv-ix` 的 python（torch 2.4.1+corex / triton 3.1.0+corex）。
- `sol-execbench` shim 安装到 `.venv-ix/bin/`，使 test_kernel.py 能找到它。

**关键 PATH 要求（实测发现）**：gateway 的 dev-runner（`__atrex_runner.sh`）用
**裸 `python`** 调用收集器，且 test_kernel.py 用 `shutil.which("sol-execbench")`
解析评测器。gateway 作业环境继承启动 gateway 时的 `PATH`，并且 sandbox.py 会把
客户端 `PATH` 作为 env_var 转发给 gateway（一旦转发，gateway 就**不再**自动前置
`sys.executable` 所在目录）。因此**必须**把 `.venv-ix/bin` 放在 PATH 最前，否则
作业里 `python` 与 `sol-execbench` 都找不到：

```bash
export COREX_VERSION=4.3.0; source /usr/local/corex/enable
export PATH="/home/zhouao/AKA/.venv-ix/bin:$PATH"   # 裸 python + sol-execbench 可解析
```

**已验证的启动配方**（单卡本地 gateway）：

```bash
# 终端 A：gateway（必须带上面的 PATH 与 CoreX 环境）
.venv-ix/bin/python tools/local_gateway.py serve \
  --host 127.0.0.1 --port 8000 --state-dir /tmp/ix_gateway_state --gpu-alias BI-V150

# 终端 B：campaign（同一 PATH/CoreX 环境）
.venv-ix/bin/python orchestrator/optimize.py \
  --op-dir /home/zhouao/AKA/bench/swiglu --platform BI-V150 \
  --sandbox-hardware local --sandbox-url http://127.0.0.1:8000 \
  --framework Triton --agent-cli claude --optimization-mode production \
  --max-iters 10 --convert-after 0 --workspace /home/zhouao/AKA/runs_biv150
```

`--convert-after 0` 是**必需**的：BI-V150 无 Gluon，默认的 `convert_after=3`
会在连续 stall 后永久锁定 Triton→Gluon 升级，而该升级在 CoreX 上必然失败、耗尽
stall 预算（见 kernel_wiki `corex-triton-notes`）。

**已实测验证的链路**（不含 agent 会话）：
1. 本地 `test_kernel.py → sol-execbench(ix_bench) → traces.jsonl → memory/v0.json
   → submission.json`：V0 swiglu 在 BI-V150 PASSED，speedup 0.874x，误差 0。
2. gateway 健康 + 正确探测 BI-V150（sm_71、16 SM、torch 2.4.1、runtime 10.2）。
3. **gateway 路由的评测传输**（campaign 校验所用的同一条路径）：
   `sandbox.py --kind run --url → gateway → test_kernel.py → ix_bench`：
   V0 swiglu PASSED，speedup 0.878x，RESULT_JSON 正常、submission.json 产出。

**完整 campaign 实测验证（agent-in-the-loop，10 轮迭代）**：

按上述配方实际跑完了 SwiGLU 的 production campaign（`--max-iters 10
--convert-after 0`），全链路 `optimize.py → claude agent → sandbox.py →
local_gateway → test_kernel.py → ix_bench(do_bench) → ABBA 验证 → policy
review → 晋升` 在 BI-V150 上端到端工作。最终结果：

| 版本 | speedup | latency | 性质 |
|---|---|---|---|
| V0 | 0.895x | 38.33us | pytorch DPS 基线 |
| V1 | 1.098x | 23.88us | 自写 Triton 融合双 GEMM+SiLU 框架基线 |
| V2 | 3.075x | 10.48us | episode 1 晋升（shape 特化 + BLOCK_K=256/stages=1） |
| **V3** | **3.333x** | **9.46us** | **episode 2 晋升（num_warps 8→16）= 最终最优** |
| V4–V10 | — | — | episodes 3–9 全部 pivot（确认 V3 为地板） |

- 收尾日志：`[long-horizon] STOP budget: max-iters; episodes=9 accepted=2
  rejected=0 pivoted=7 blocked=0 protocol_failures=0 tokens=23303451`，
  `[sol_finalize]` 产出自包含 `submission.json`。**0 失败 / 0 阻塞 / 0 协议错误**。
- agent 从 episode 3 起用 **ixkn profiling** 取得 BI-V150 硬件计数器（BFU 76.8%、
  0.9 active warps/scheduler、8 CTA/16 SM、L2 hit 89.9%、64.9% memory-dependency
  stalls、17792 BFU + 12928 shared-mem + 13440 int-ALU vs 4096 matrix 指令），据此
  系统证伪了 geometry / pipelining / split-K / cache policy / addressing /
  epilogue / staging-fusion 全部 lever 类别，判定 ~9.45us 为 Triton 在本卡、
  M=128/K=256/N=256 上的实际地板（剩余 headroom 为 sub-noise <5%）。
- agent 识别出 do_bench 的 speedup *score* 在同一 latency 下因**参考基线噪声**在
  2.80–3.37 间跳动，遂改用原始 latency 作决策指标——说明计时链路的噪声特性被正确
  处理，未把噪声当提升晋升。
- campaign 中发现并刻画了 **2 个 CoreX triton 3.1.0 编译器缺陷**（fp16 `tl.dot`
  累加误编译；pointer 级 `tl.where` 喂给 `tl.dot` 误编译），已按 agent 建议写入
  kernel_wiki `corex-triton-notes` 记录（见 §5.4），供后续 campaign 避坑。

---

## 8. 改动文件清单（速查）

**新增**
- `bench/ixbench/ix_bench.py`、`bench/ixbench/sol-execbench`、`bench/ixbench/RATIONALE.md`
- `bench/swiglu/config.json`
- `tools/profile_iluvatar.sh`
- `gpu-wiki/hardware_wiki/records/spec-sheet/iluvatar/biv150/biv150.json`
- `gpu-wiki/kernel_wiki/records/doc/iluvatar/biv150/{any/any,cuda/any,triton/any}/*.json`（3 条）

**修改**
- `orchestrator/constants.py`、`orchestrator/hardware.py`、`orchestrator/numerical_policy.py`、
  `orchestrator/agent_runtime/process.py`、`orchestrator/prompts/sandbox_full_workflow.md`
- `tools/sandbox.py`
- `gpu-wiki/schema/kernel/schema.json`、`gpu-wiki/tools/hardware_identity.py`
- `gpu-wiki/hardware_wiki/records/index.json`、`gpu-wiki/kernel_wiki/records/index.json`（reindex 产物）
- `reference/profile_guide.md`、`reference/README.md`、`skills/gpu-kernel-episode-loop/SKILL.md`
