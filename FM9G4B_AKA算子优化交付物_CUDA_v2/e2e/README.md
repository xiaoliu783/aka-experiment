# e2e — 真实端到端 A/B（TP4 × PP2 / 8 卡）

把 v1 与 v2 两条路线里**每一个算子最快的实现**合成一套，接进 `jiuge-training` 的 FM9G-4B
训练，在 **真实权重 + 真实 Alpaca 中文语料 + TP4 × PP2 / 8 卡**上做同窗口配对 A/B。

仓库（`/private/gzh/jiuge-training`）与钉死 Megatron 源码 **零改动**，全部改动经运行时
monkeypatch 注入，`unapply()` 可完整还原。

## 1. 最终架构：一个扩展 + C++ 维度分发（= v1 的载体，v2 的 kernel）

```
e2e/
├── runtime/
│   ├── replace/
│   │   ├── ext.py            # 单一 load_inline 扩展：13 个 C++ host 入口 + 20 个 __global__
│   │   ├── base.py           # OpPatch 框架（targets / ENABLE / 计数器 / Fallback）
│   │   ├── registry.py       # apply / unapply / report
│   │   └── ops/              # 10 个 patch 模块
│   ├── fm9g4b_aka/train_aka.py   # torchrun worker（apply 后委托仓库 train.main）
│   ├── megatron_shim/            # 钉死 checkout 缺顶层 __init__.py 的命名空间补齐
│   └── run_ab.py                 # 实验臂 CLI 拦截器（--arm base|aka|no-aka）
├── ab/{run_pair.py, summarize.py, runs/<tag>/}
├── tests/test_correctness.py     # 35 项数值门禁
└── tools/{prewarm.py, bench_deployed.py, measure_dispatch.py, make_e2e_report.py}
```

### 为什么不是「33 个冠军模块逐字 vendored」

第一版确实那样做了（比赛口径下每个工作区一份自包含模块），端到端跑出来**慢 2.4%**。
剖开看是**载体**问题，不是 kernel 问题：

| 实现 | 每次调用 CPU | wall（fp32 += bf16, N=1.97M） |
|---|---:|---:|
| AKA 冠军模块（NVRTC + ctypes DPS） | **18.0 µs** | 41.5 µs |
| aten `main_grad.add_(grad)` | **5.2 µs** | 21.9 µs |
| 同一 kernel 走 `load_inline` | **5.4 µs** | — |

`grad_add` 每 iteration 约 2500 次调用，13 µs 的 ctypes 参数打包 × 2500 ≈ +33 ms/iter，
而 kernel 侧那 2.7% 的带宽优势在小维度上完全被吃掉。另外 3 个走 `load_inline`
的冠军区，8 个 rank 同时进扩展构建锁会让训练直接挂死。

所以最终版本保留 v1 的**载体**（单扩展 + C++ 分发 + 一次 pybind 调用），
kernel 侧的数值契约与发射几何取自 v2 冠军，并把它们在训练真实形状上重新实现。

### v2 冠军在训练里触发不了的三处，本次补齐

| 算子 | v2 冠军的要求 | 训练实际给的是 | 本次做法 |
|---|---|---|---|
| `rope` | contiguous bf16 `[NH,S,D]` | packed qkv GEMM 的 `[S,B,NH,D]` **strided 视图**（seq stride = 30·D 而非 10·D） | kernel 显式接收输入/输出 stride，零拷贝 |
| `attention` (softmax) | contiguous bf16 q/k/v | 同上（strided） | 融合 causal softmax 只看 `[B·NH,S,S]`，无 stride 依赖；causal mask 按 broadcast 形状校验 |
| `swiglu` | 两个独立 contiguous gate/up | fc1 输出一张 packed `[..,2F]` | kernel 按行 stride 取 gate/up，免 chunk 物化 |
| `l2_norm` | 单张量维度特化 | clip list 375–561 个 shard | 整表一次网格扫描 + device 指针表 |

第一版计数器证据：`rope_fallback=7936`、`attn_fallback=3968`、`swiglu_fallback=5952`
（一个 15-iteration 进程）——全部 0 收益。修复后：`rope_fused=19840`、
`attn_fused=9920`、`swiglu_fused=9920`，`mask_verified=1`。

## 2. 接线表（10 个 patch → 生产符号）

| patch | 目标符号 | 接管内容 |
|---|---|---|
| `provider` | `jiuge_training.model.model_provider` | 剥离 `FP32RotarySelfAttention` 的 q/k fp32 cast（rope/attn 的前置条件） |
| `grad_add` | `...DistributedDataParallel._make_backward_post_hook` | `main_grad.add_(grad)` → `add_ip`（packed bf16 读） |
| `grad_fill` | `_ParamAndGradBuffer.reset` | `grad_data.zero_()` → `fill_ip`，保留 `extra_main_grads` |
| `grad_l2norm` | `clip_grads.l2_norm_impl` | 整个 clip list 两次 launch 出范数 |
| `grad_scale` | `clip_grads` + `optimizer` 两处 `multi_tensor_scale_impl` | `*= coeff` / fp32→bf16 copy |
| `rmsnorm` | `jiuge_ops.rms_norm.rms_norm` | fwd 单 launch（同时产出 saved xn/rstd）、bwd 单 launch |
| `swiglu` | `megatron...mlp.MLP.forward` | eager `chunk+silu+mul` → packed 输入单 kernel |
| `bda` | `jiuge_training.model.scaled_bias_dropout_add` | 双舍入一致的单 kernel |
| `rope` | `megatron...transformer.attention.apply_rotary_pos_emb` | stride-aware 融合 fwd/bwd |
| `attention` | `jiuge_training.model.HFCompatibleAttention.forward` | `masked_fill+softmax(fp32)+to(bf16)` → 单 causal-softmax kernel |

## 3. 实测结果（TP4×PP2 / 8 卡）

| 配对 | baseline mean / median (ms) | 综合最优 mean / median (ms) | 加速比 |
|---|---|---|---|
| 1 | 3960.8 / 3913.2 | 3232.0 / 3180.7 | 1.225x |
| 2 | 4137.9 / 3953.8 | 3238.7 / 3205.8 | 1.278x |
| 3 | 3972.9 / 3915.0 | 3241.8 / 3200.6 | 1.226x |
| **平均** | | | **1.243x**（median 1.229x） |

- 每 iteration 4.02 s → **3.24 s**（省 0.79 s）；吞吐 2037 → **2530 tokens/s**（8 卡），
  每卡 254.6 → **316.3 tokens/s**
- loss 逐 iter 最大 |Δ| 2.9e-3（均值 1.1e-3），grad norm 最大相对差 2.2%
- 覆盖率计数器满配零回退（`attn_fused` 14880、`rope_fused` 29760、`swiglu_fused` 14880、
  `bda_fused` 29760、`rmsnorm_bwd_fused` 30000、`grad_add` 45120、`grad_fill` 15、
  `grad_l2norm` 1860–2805、`cast_stripped` 31、`mask_verified` 1）
- 逐算子：32 个有 v1 对照的维度里 24 个（75%）超过 v1 地板、20 个 ≥5%，中位 +25.1%

## 4. 跑法

```bash
cd /private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2/e2e
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/corex/lib64:/usr/local/iluvatar/lib64:/private/gzh/AKA/corex-rt/lib64
export CUDA_HOME=/usr/local/corex TORCH_EXTENSIONS_DIR=$PWD/.torch_ext

python3 tools/prewarm.py          # 构建扩展（约 40 s）+ 每个入口跑一遍
python3 tests/test_correctness.py # 35 项数值门禁
python3 ab/run_pair.py --iters 15 --pairs 3 --tag final
python3 ab/summarize.py final
python3 tools/bench_deployed.py   # 逐算子延迟 vs v1 地板
python3 tools/make_e2e_report.py  # → reports/e2e_measured.{json,md}
```

## 5. 环境要点（与 v1 不同的三处）

1. `CUDA_HOME=/usr/local/corex`：`whereis ixsmi` 指向 `/usr/local/iluvatar`，该前缀下没有
   `nvvm/libdevice/libdevice.compute_bi.10.bc`，triton 的 iluvatar backend 直接
   `FileNotFoundError`。
2. `PYTHONPATH` 需带 `runtime/megatron_shim`：钉死 checkout 缺顶层 `megatron/__init__.py`，
   否则 site-packages 的 vendor wheel 抢先，`pretrain()` 报
   `multiple values for argument 'model_provider'`。
3. 无 `LD_PRELOAD`：本机 `libixthunk.so` 不存在，预加载让 python core-dump；只需
   `LD_LIBRARY_PATH`（含 `/usr/local/openmpi/lib`，`libmpi.so.40` 只在那里）。

另外：4B 在 TP4×PP2 下每臂结束的 checkpoint 约 57 GB，写到共享配额会在几轮 A/B 后打满
（实测触发 `Disk quota exceeded`）。`run_pair.py` 把 `task.save` 指到本地 scratch 并在每臂
结束后删除。
