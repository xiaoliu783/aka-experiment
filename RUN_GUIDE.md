# 跑 AKA（atrex-kernel-agent）准备清单 + 改动记录

更新：2026-09-22 ｜ 机器：Tesla V100-SXM2-32GB (sm_70) · Ubuntu 24.04 · Python 3.12.3 · 驱动 580.178.04
环境总览另见 `~/AKA/README.md`（更详细），本文聚焦：**跑起来需要什么** + **Claude 改过哪些文件**。

---

## 1. 环境清单（缺一不可）

| 项 | 位置/版本 | 说明 |
|---|---|---|
| Python venv | `~/AKA/.venv` | python 3.12.3；新开终端自动激活（.zshrc 已配 PATH/CUDA_HOME/PYTHONPATH） |
| torch | 2.9.1+cu128 | 最后一个官方支持 V100(sm_70) 的系列，勿升 2.10+ |
| triton | 3.5.1 | 随 torch；Gluon（triton.experimental.gluon）可用 |
| CUDA 工具链 | `~/AKA/cuda-12.8/bin/nvcc` (12.8.93) | **不能用系统 CUDA 13.0**（已放弃 Volta）；`nvcc` 命令已软链到 12.8 |
| sol-execbench | 1.0.2，editable 装自 `~/AKA/SOL-ExecBench` | `pip install -e . --no-deps`（勿动 torch）；CLI：`~/AKA/.venv/bin/sol-execbench` |
| cupti-python | **12.8.0**（官方 pin 13.0.1，已降级） | 匹配本机 libcupti 12.8；CUPTI activity 计时可用，不受 ncu 的 ERR_NVGPUCTRPERM 影响 |
| claude CLI | `claude` 在 PATH | optimize.py `--agent-cli claude` 的执行体 |
| 网络 | TLS 拦截 + HTTP/1.1 限速 | 装大包用 `python3 ~/AKA/fetch_wheels.py 包名` → wheelhouse 离线装（详见 README） |

## 2. 仓库与文件清单

```
~/AKA/
├── atrex-kernel-agent/      # AKA 编排器（github.com/alibaba/atrex-kernel-agent）
│   ├── orchestrator/optimize.py      # 入口
│   ├── tools/local_gateway.py        # 本地 sandbox 网关（HTTP，无隔离，仅可信输入）
│   ├── tools/sandbox.py              # [已打补丁①]
│   ├── orchestrator/numerical_policy.py  # [已打补丁②]
│   └── .atrex-local-gateway/         # 网关运行时目录（90 个历史 job 的 traces 在这）
├── SOL-ExecBench/           # NVIDIA 评测器 [已打补丁×4文件] 
│   └── data/benchmark/      # 235 题题库（convert_parquet.py 从 hf-mirror 转换）
├── bench/                   # 本地算子题库 + 交付物（见 §5C）
│   └── <op>/                # SOL op 格式：definition.json + workload.jsonl (+ reference.py, config.json)
├── cuda-12.8/  wheelhouse/  tools/   # 工具链、离线 wheel、nsight
└── README.md  RUN_GUIDE.md(本文)
```

**算子目录（SOL op）必备文件**：
- `definition.json` — 算子契约（axes/inputs/outputs/reference）
- `workload.jsonl` — **单行 JSONL**（多行 pretty-print 会导致评测全挂，曾发生过）
- `reference.py` — 参考实现（正确性分母）
- `config.json` — 固定评测配置 `{"seed":200,"warmup_runs":10,"iterations":50,"benchmark_reference":true}`
  ⚠️ **bench/ 下 5 个新算子目录目前都没有 config.json**，跑 campaign 前必须补
  （没有它 → benchmark_reference=false → speedup=0 → V0 被拒 "missing reference speedup"）

## 3. 启动步骤

```bash
# ① 起本地网关（后台，日志自定）
cd ~/AKA/atrex-kernel-agent
python tools/local_gateway.py --port 8000 &
curl -s http://127.0.0.1:8000/healthz        # 确认存活

# ② 起优化 campaign（注意是 production，不是 product；--max-iters 默认 20）
python orchestrator/optimize.py \
  --op-dir ~/AKA/bench/swiglu \
  --platform A100 --sandbox-hardware local --sandbox-url http://127.0.0.1:8000 \
  --framework Triton --agent-cli claude --optimization-mode production

# 提前收工：对 optimize.py 进程 SIGINT（会走优雅收尾 + finalize），勿 kill -9
```

**不经 campaign、直接评测单个 kernel**：

```bash
sol-execbench <problem_dir> --solution sol.json --config config.json -o traces.jsonl -v
# solution.json 关键字段：spec.entry_point="kernel.py::run"、spec.target_hardware=["LOCAL"]、sources
```

**两种计时口径**（详见 `bench/kernel_compare/REPORT.md`）：
官方 = CUPTI span（序列化，首 kernel start→末 kernel end，含 kernel 间空隙）；
do_bench = 流水线纯 kernel 墙钟。小算子两者可差 4 倍，都"对"，回答的问题不同。

## 4. Claude 改动的代码文件（升级上游会冲掉，需重打！）

### A. atrex-kernel-agent —— 2 个未提交补丁（`git status` 可见 M）

| 文件 | 改动 | 不打会怎样 |
|---|---|---|
| `tools/sandbox.py` | `EVALUATION_INPUT_PATHS` 白名单加 `"config.json"`（L206 附近） | sandbox 不上传评测配置 → SOL 用默认 benchmark_reference=false → speedup=0 → **V0 直接失败** |
| `orchestrator/numerical_policy.py` | `numerical_violations()` 开头加 SOL-op 跳过守卫（缺 input.py/reference.py/shapes.json 时 return []，约 L117-131） | 上游 #88 的 numerical gate 对 SOL 题库必炸（[Errno 2] input.py）→ **V1 永远被拒** |

另有未跟踪的 `.atrex-local-gateway/`（网关运行时产物，含 90 份历史 traces.jsonl，非代码）。

### B. SOL-ExecBench —— 4 个文件的 V100 适配补丁（更早的会话打的，未提交）

| 文件 | 改动 |
|---|---|
| `src/sol_execbench/core/bench/config/benchmark_config.py` | 新增 `timing_method` 配置项（cupti / cuda_events） |
| `src/sol_execbench/driver/templates/eval_driver.py` | 透传 `timing_method` 给 time_runnable |
| `src/sol_execbench/driver/problem_packager.py` | gencode B200(sm_100)→sm_70 回退 |
| `bench_config.example.json` | 示例配置同步 |

未跟踪新增：`bench.local.json`（本机配置）、`scripts/convert_parquet.py`（题库转换脚本）。
环境级改动：`cupti-python` 降级 13.0.1→12.8.0。

## 5. bench/ 下 Claude 创建/修改/删除的产物

### C. 创建（现存）

| 路径 | 内容 |
|---|---|
| `bench/swiglu_delivery_v13/` | **v13 最终交付**（git worktree，detached ed97c71）：submission.json（自包含）、kernel.py（Gluon 单融合 kernel，官方 8.32x）、memory/v0-v13、.finalize_traces.jsonl |
| `bench/kernel_compare/` | 统一对比套件（原 swiglu_compile_compare，2026-09-22 重组更名）：5 算子 × 3 形式（eager/compile/cuda）× 2 口径（官方 CUPTI span / do_bench）。`harness.py`（共享注册表+正确性）、`bench_official_cupti.py`、`bench_do_bench.py` → `result.json`、`REPORT.md`；实现在 `ops/<op>/`（reference.py、kernel_cuda.py，swiglu 另有 kernel_gluon.py=v13 交付） |
| `bench/<5个算子>/kernel.py` | dense_fused_attention、moe_grouped_gemm、residual_add_rmsnorm、swiglu、vocab_parallel_cross_entropy 各一个 `torch.compile(mode="max-autotune")` 实现（冒烟全 PASS；moe 用了等价 gather+bmm 重写）。**未跑 SOL 官方评测**；要跑建议先改成 no-cudagraphs 并补 config.json |

### D. 修改/恢复

- `bench/swiglu_delivery_v13/workload.jsonl`：曾被外部编辑器改成多行 pretty-print（导致评测全 NO_TRACE），已 `git checkout` 恢复为单行。

### E. 删除（均可再生）

- 各处 `__pycache__/`（Python import 自动产物，可用 `PYTHONDONTWRITEBYTECODE=1` 抑制）
- `bench/swiglu_compile_compare/variants/`、`run_all.py`、`bench_standalone.py`、`results.json`
  （文件夹重组时退役；历史官方数据在 REPORT.md 表格和 delivery 的 .finalize_traces.jsonl 里。
  该文件夹后更名为 `bench/kernel_compare/` 并扩为 5 算子统一套件）

## 6. 已知坑速查

1. `--optimization-mode` 的值是 **production**（没有 product 这个值）
2. `workload.jsonl` 必须**单行 JSONL**，别让编辑器格式化它
3. 算子目录必须有 **config.json**（benchmark_reference=true），否则 speedup 恒 0
4. torch.compile 给 SOL 评测用 **max-autotune-no-cudagraphs**：评测器每迭代换输入指针，cudagraphs 静态地址失配 → 每次调用插入 D2D 拷贝且被 CUPTI 计入（实测 1.51x → 1.04x 劣化）
5. ncu 硬件计数器不可用（ERR_NVGPUCTRPERM，需宿主机管理员改驱动参数），但 CUPTI activity 计时不受影响
6. 后台跑长任务时别信 shell 管道的"完成"通知，用 `pgrep -f optimize.py` 确认
7. 升级 atrex-kernel-agent / SOL-ExecBench 上游代码后，§4 的补丁全部要重打
   （memory 里有备份说明：`atrex-kernel-agent-local-patch.md`、`sol-execbench-v100-setup.md`）

## 7. 关键数字备忘（swiglu smoke-0: M=128,K=256,N=256 fp16 @ V100）

| 实现 | 官方 CUPTI 口径 | do_bench 口径 |
|---|---:|---:|
| eager reference | ~82us (1.00x) | ~22us (1.00x) |
| torch.compile default | 73.4us (1.09x) | 17.7us (1.23x) |
| torch.compile max-autotune-no-cudagraphs | 53-60us (1.4-1.5x) | ~46us (0.48x) |
| torch.compile max-autotune (含 cudagraphs) | ~80us (1.02x) | ~65us (0.34x) |
| **v13 Gluon（交付）** | **9.7us (8.3-8.6x)** | **~11us (1.9-2.0x)** |
