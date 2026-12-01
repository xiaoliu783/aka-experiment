# Atrex-Bench 对「Megatron 框架跑九格大模型继续预训练」算子抓取能力的评估报告

**日期**: 2026-10-03
**评估对象**: [alibaba/atrex-bench](https://github.com/alibaba/atrex-bench)(已获取至 `AKA/atrex-bench/`)
**目标任务**: 用 Megatron 框架跑九格大模型(CPM-9G)继续预训练,抓取真实算子代码和时间占比

---

## 一、结论(TL;DR)

**Atrex-Bench 不能直接用于该任务**,原因有三层:

1. **定位不符**:Atrex-Bench 是 **GPU 算子生成基准**(operator generation benchmark),评估的是「Agent + 模型」把 PyTorch 参考实现转化为 DSL kernel(Triton/Gluon/FlyDSL/CuteDSL)后的编译、正确性、以及逼近 roofline SOL 的程度。它**不是训练任务 profiler**。
2. **来源不符**:其 30 个算子全部来自**推理框架生产 trace**(vLLM / SGLang / AITER / rtp-llm),`operator_importance.json` 的 phase 全部是 `prefill/decode`,**没有任何训练场景**(无 backward、无 optimizer、无通信算子)。
3. **框架不符**:九格大模型(CPM-9G)官方训练栈是 **BMTrain**(OpenBMB),不是 Megatron。要用 Megatron 跑九格继续预训练,本身就需要先做一次模型结构 + 权重的移植。

**可借鉴的部分**:Atrex-Bench 的「生产 trace → 提取算子 + shape → importance_score 加权」的**方法论**,以及 `torch.profiler` 驱动的评测 harness(`src/atrex_bench/eval/performance.py`),可以迁移到训练场景。

**正确做法**:直接用 Megatron-LM 内置的 `--use-pytorch-profiler` / `--profile-step-start/end` / NVTX + Nsight Systems,在真实继续预训练任务上采集算子级时间占比。

---

## 二、Atrex-Bench 能力拆解

### 2.1 仓库结构(已核实)

```
atrex-bench/
├── data/                        # 30 个算子,每个自包含 5 文件
│   ├── <operator>/
│   │   ├── reference.py         # class Model(nn.Module),纯算法
│   │   ├── input.py             # _make_inputs(**kwargs) -> dict[str, Tensor]
│   │   ├── shapes.json          # 每个 shape 的 init_kwargs + input_kwargs
│   │   ├── metadata.json        # origin(vllm/sglang/...)+ importance_score
│   │   └── roofline.json        # 理论 W/Q + B_peak + SOL_time_ms
│   └── operator_importance.json # 30 个算子的加权重要性(来自 1303 条 profile)
├── src/atrex_bench/eval/        # 三段评测:compile → correctness → performance
├── configs/hardware/            # 硬件 roofline 配置(XPU-A / H20)
└── docker/                      # ROCm / CUDA 预置镜像
```

### 2.2 评测流程与计时方式

- **三段评测**:compile → numerical correctness → performance vs roofline SOL
- **计时实现**(`src/atrex_bench/eval/performance.py`):
  - 主路径:`torch.profiler.profile(ProfilerActivity)` + `record_function`,配合 `do_bench` 多次重复取均值;
  - 兜底:`time.perf_counter()` 端到端计时;
  - 反作弊:`reward_hack.py` 检测 `torch.cuda.Event.elapsed_time` 是否被 monkey-patch。
- **输出**:`generated_kernel.py` + `generation.json` + trace sidecar。

**关键点**:它计时的是**单个候选 kernel 的孤立运行**,而非训练任务中的真实算子占比。它不知道 optimizer step、梯度通信(AllReduce/ReduceScatter)、activation checkpointing、数据加载等训练特有开销。

### 2.3 算子来源分析(决定性证据)

`data/operator_importance.json` 元数据:

```json
"metadata": { "num_profiles": 1303, "frameworks": ["all"] }
```

Top 算子及其 phase(均为推理阶段):

| 算子 | importance_score | phase | 来源 |
|---|---|---|---|
| unified_attention | 0.395 | prefill/decode | vLLM/SGLang |
| fused_moe | 0.114 | prefill/decode | 推理 MoE |
| block_scaled_mm | 0.093 | prefill/decode | FP8 推理 GEMM |
| fp8_blockscale_fused_moe | 0.051 | prefill/decode | FP8 推理 |
| paged_attention_decode | 0.044 | decode | vLLM PagedAttention |
| reshape_and_cache | 0.044 | prefill/decode | KV cache 写入 |
| ... | ... | ... | ... |

以 `rms_norm/metadata.json` 为例,`origin.framework` 全部是 `vllm` / `sglang` / `rtp-llm`,shape 描述是 `(vLLM), RMSNorm, tokens=... hidden=...`,并标注 `production_performance.XPU-A.framework = aiter`(AMD ROCm 推理库)。

**训练场景必需的算子,Atrex-Bench 一个都没有**:
- backward 相关(对应前向算子的 grad kernel)
- optimizer(AdamW 的 fused kernel)
- 分布式通信(NCCL AllReduce / AllGather / ReduceScatter / P2P)
- Megatron 特有的 sequence parallel / context parallel / pipeline parallel 通信
- 数据预处理 / tokenization / 数据加载

---

## 三、九格大模型(CPM-9G)与 Megatron 的适配分析

### 3.1 九格官方训练栈 ≠ Megatron

根据已获取的 `quick_start_clean/readmes/README_ENV.md` 和 `README_ALL.md`:

- **训练框架**:**BMTrain 0.2.3.post2**(OpenBMB),入口 `9G-Train/apps/cpm9g/pretrain_cpm9g.py`
- **依赖**:PyTorch 1.13.1 + CUDA 11.6 + flash-attn 2.0.8
- **推理**:`libcpm`(CPM-Live 生态)
- **并行方式**:BMTrain 自己的 ZeRO / offload(`--offload` 参数)

**因此「用 Megatron 跑九格继续预训练」本身是一个二次开发任务**,需要:

1. 将九格的 `config.json`(8B,FP16)+ `vocab.txt` + `cpm_live_8b-1500-float16.pt`(已下载,17.5 GB)映射到 Megatron 的 GPTModel 配置;
2. 处理九格特有的结构(如 `<用户>...<AI>` 对话格式、可能的 ALiBi / 特殊 position encoding,需进一步核对 `config.json`);
3. 写权重转换脚本(BMTrain checkpoint → Megatron checkpoint,含 TP/PP 切分)。

### 3.2 Megatron-LM 自带的训练 profiling 能力(已核实)

本地 `AKA/Megatron-LM` (commit `5be962670`, Megatron Core v0.19.1) `megatron/training/training.py` 已内置完整 profiling:

```python
# megatron/training/training.py:3680
prof = torch.profiler.profile(
    schedule=torch.profiler.schedule(
        wait=max(args.profile_step_start - 1, 0),
        warmup=1,
        active=args.profile_step_end - args.profile_step_start,
        repeat=1,
    ),
    on_trace_ready=trace_handler,          # 导出 chrome trace 到 torch_profile/
    record_shapes=args.pytorch_profiler_collect_shapes,
    with_stack=args.pytorch_profiler_collect_callstack,
    execution_trace_observer=et,           # 可选 Chakra execution trace
)
```

对应命令行参数(在 `arguments.py`):

| 参数 | 作用 |
|---|---|
| `--use-pytorch-profiler` | 开启 torch.profiler |
| `--profile-step-start` / `--profile-step-end` | 采集步数区间 |
| `--profile-ranks` | 指定采集哪些 rank |
| `--pytorch-profiler-collect-shapes` | 记录 tensor shape |
| `--pytorch-profiler-collect-callstack` | 记录 Python 调用栈 |
| `--pytorch-profiler-collect-chakra` | 导出 Chakra execution trace |
| `--nvtx-ranges` | NVTX 区间标注(配合 Nsight Systems) |
| `--timing-log-level` / `--timing-log-option` | 内置 iteration 级计时 |

这套能力**正是抓取训练真实算子代码和时间占比的正确工具**。

---

## 四、推荐方案

### 方案 A(直接可行):Megatron 内置 profiler 抓训练算子

在 Megatron 化九格之后,启动训练时加:

```bash
torchrun --nproc_per_node=8 pretrain_gpt.py \
    ...九格移植后的参数... \
    --use-pytorch-profiler \
    --profile-step-start 20 --profile-step-end 25 \
    --pytorch-profiler-collect-shapes \
    --tensorboard-dir ${TB_DIR}
```

产物:
- `torch_profile/rank-*.json.gz` → 用 Chrome tracing / `torch.profiler` 的 `key_averages()` 聚合,得到**每个 CUDA kernel / aten 算子的时间占比**;
- 配 `--nvtx-ranges` + `nsys profile` 可区分 forward / backward / optimizer / 通信阶段。

### 方案 B(借鉴 Atrex 方法论):训练 trace → 自定义算子库

若目标是「把训练中的热点算子沉淀成可优化的 DSL kernel 库」:

1. 用方案 A 拿到训练 trace(`key_averages` + `record_shapes`);
2. 按 `self_device_time_total` 降序,取 Top-N 算子及其真实 shape;
3. 仿照 Atrex-Bench 的 `data/<operator>/` 五文件格式,为这些训练算子(如 fused GEMM+gelu、flash attention forward+backward、layer norm backward、AdamW fused)写 `reference.py` / `input.py` / `shapes.json`;
4. 用 Atrex-Bench 的 evaluator(`run_eval` CLI)评估 DSL kernel 对这些训练 shape 的 SOL 效率。

这样就把 Atrex-Bench 的**评测框架**用到了它原本没覆盖的**训练算子**上。

### 方案 C(最快但最粗):Nsight Systems 一把抓

```bash
nsys profile -t cuda,nvtx,nccl --capture-range=cudaProfilerApi \
    torchrun ... pretrain_gpt.py --profile-step-start 20 --profile-step-end 25
nsys stats -r cuda_gpu_kern_sum report.nsys-rep   # kernel 时间占比
nsys stats -r cuda_gpu_trace report.nsys-rep      # 逐 kernel 时间线
```

优势:不需要改任何代码,且能看到 NCCL 通信与计算的重叠;缺点:没有 Python 层算子名与 shape,需要 NVTX 辅助映射。

---

## 五、风险与备注

| 项 | 说明 |
|---|---|
| 九格 → Megatron 移植工作量 | 需核对 `sft_8b_v2/config.json` 的 hidden size / 层数 / position encoding 类型,以及 vocab 特殊 token;BMTrain 与 Megatron 的 TP/PP 切分格式不同 |
| 硬件 | 本机为 IXCore(corex-4.3.0)环境;Atrex-Bench 的 roofline 目前只内置 XPU-A / H20,九格官方推荐 A100;若在非 NVIDIA 硬件上跑,Megatron 的 flash-attn / TE 需要对应适配 |
| 版本 | Megatron-LM 本地在 `5be962670`(v0.19.1);`torch.profiler` 行为在 PyTorch 2.x 与九格官方 1.13.1 之间有差异,训练 profiling 建议用与 Megatron 匹配的 PyTorch ≥ 2.1 |
| 权重文件 | `sft_8b_v2.zip` 已完整下载(13,523,728,940 字节,`unzip -t` 校验通过,含 `cpm_live_8b-1500-float16.pt` / `config.json` / `vocab.txt`),正在解压至 `AKA/sft_8b_v2/` |

---

## 六、最终判断

> **Atrex-Bench 无法直接抓取 Megatron 跑九格继续预训练的真实算子代码和时间占比。**
>
> 它是一个面向**推理**算子、以 **kernel 生成质量**为目标的基准;而你的需求是面向**训练**任务的**性能剖析**。两者的算子集合、时间构成、工具链都不同。
>
> 正确路径:**九格权重/结构 Megatron 化 → Megatron `--use-pytorch-profiler`(或 Nsight Systems)采训练 trace → 如需再把热点训练算子按 Atrex 的五文件格式沉淀成可评测的 kernel 库。**
