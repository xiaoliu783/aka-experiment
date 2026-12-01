# AKA 工作环境

Tesla V100-SXM2-32GB (sm_70) · Ubuntu 24.04 · Python 3.12.3 · 驱动 580.178.04 (CUDA 13.0)

## 目录结构

| 路径 | 说明 |
|---|---|
| `atrex-kernel-agent/` | 克隆的 AKA 仓库 (github.com/alibaba/atrex-kernel-agent) |
| `SOL-ExecBench/` | NVIDIA SOL-ExecBench 内核评测框架 + 235 题题库 (见"SOL-ExecBench"一节) |
| `.venv/` | Python 虚拟环境 (torch 2.9.1+cu128, triton 3.5.1, numpy 2.5.3) |
| `cuda-12.8/` | 合并构建的 CUDA 12.8 工具链 (nvcc/ptxas/nvlink/compute-sanitizer, 支持 sm_70) |
| `tools/nsight-compute-2025.1.1/` | Nsight Compute 2025.1.1 (最后一个支持 gv100/V100 的版本) |
| `wheelhouse/` | 全部离线 wheel 包 (可重复安装) |
| `downloads/` | 原始 .deb 安装包 |
| `fetch_wheels.py` | 高速 wheel 批量下载脚本 (见"网络注意事项") |
| `build_cuda_home.sh` | cuda-12.8 目录树构建脚本 |
| `test_*.py / test_kernel.cu` | 环境自检脚本 |

## ⚠️ 为什么不是系统自带的 CUDA 13.0

**CUDA 13.0 已放弃 Volta 架构 (V100 = sm_70)**：
- `/usr/local/cuda-13.0/bin/nvcc` 最低只支持 compute_75，无法为 V100 编译内核
- CUDA 13 自带的 ncu (2025.3.1) 芯片列表无 gv100，无法 profile V100
- PyTorch 从 2.10 起的官方 wheel 不再包含 sm_70 二进制

因此本环境使用：
- **nvcc 12.8.93** (`~/AKA/cuda-12.8/bin/nvcc`，经 venv/bin 软链，`nvcc` 默认即此)
- **ncu 2025.1.1** (`~/AKA/.venv/bin/ncu` 软链，支持 gv100)
- **torch 2.9.1+cu128** (最后一个官方支持 V100 的版本系列)
- CUDA 13 的 cuda-gdb 等其他工具仍在 PATH 中可用

## 使用方法

新开终端自动生效（.zshrc 已配置 PATH/CUDA_HOME/PYTHONPATH/venv）：

```bash
cd ~/AKA/atrex-kernel-agent
python orchestrator/optimize.py --help   # AKA 入口
nvcc --version                            # 12.8.93 (支持 sm_70)
ncu --version                             # 2025.1.1 (支持 V100)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

当前会话手动激活：`source ~/.zshrc`

## 网络注意事项（重要）

1. **TLS 拦截**：网络出口有 "Scholar Verify" 过滤器对部分站点 (github.com 等) 做 TLS 解密。
   根证书已存至 `~/.certs/`，`~/.gitconfig` 与 `~/.config/pip/pip.conf` 已配置信任合并 CA 包
   (`~/.certs/ca-bundle.pem`)。pypi.org / aliyun 镜像未被拦截。
2. **HTTP/1.1 限速**：该代理把 HTTP/1.1 连接限速到 ~150KB/s，HTTP/2 不限速 (10-25MB/s)。
   pip/urllib3 只支持 HTTP/1.1 → 直接 pip install 大包会非常慢或超时。
   **解决办法**：`python3 ~/AKA/fetch_wheels.py 包名 [包名==版本 ...]` 用 curl(HTTP/2) 从阿里云镜像下载到
   `wheelhouse/`，然后 `pip install --no-index --find-links ~/AKA/wheelhouse 包名` 离线安装。
   pip 镜像已设为 `https://mirrors.aliyun.com/pypi/simple/`（小包直装可接受）。
3. **PyTorch wheel 镜像**：阿里云 `https://mirrors.aliyun.com/pytorch-wheels/cu128/` 有
   torch x.x.x+cu128 全系 wheel（download.pytorch.org 直连仅 ~300KB/s）。

## ncu 硬件计数器权限（待管理员处理）

ncu 已可启动并连接 V100，但采集硬件计数器报 `ERR_NVGPUCTRPERM`：
驱动参数 `RmProfilingAdminOnly=1` 且本容器无 CAP_SYS_ADMIN，容器内 sudo 也无法解决。
需要宿主机管理员执行以下之一：

```bash
# 宿主机上 (需重载 nvidia 模块或重启):
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
# 或者给容器授予 CAP_SYS_ADMIN
```

不受影响：compute-sanitizer（memcheck 等）可正常使用；ncu 的 LaunchStats 等
非计数器 section 也可用。**SOL-ExecBench 的 CUPTI activity 计时也不受此限制影响**（实测可用）。

## SOL-ExecBench（NVIDIA 内核评测框架）

`~/AKA/SOL-ExecBench`，已装进 `.venv`（`pip install -e . --no-deps`，未动 torch）。
官方依赖是 CUDA 13.1 + B200 的组合，本机做了以下 V100 适配（均为本地补丁）：

1. **依赖降级**：`cupti-python==12.8.0`（官方 pin 13.0.1；12.8.0 匹配本机 libcupti 12.8，
   API 面齐全）。`cuda-bindings` 用已有的 12.9.4。CUDA-13/B200-only 的包（cuda-tile、
   cutlass-dsl、cupy-cuda13x 等）**未安装**——评测 PyTorch/Triton/CUDA-C++ 内核不需要它们，
   只有被评的 solution 本身是那些 DSL 写的才需要。
2. **`timing_method` 配置项**（新增）：`cupti`（默认，本机可用）或 `cuda_events`
   （后备，CUPTI 被权限限制时用）。改动了 `benchmark_config.py` 和 `eval_driver.py`。
3. **gencode 回退**：solution 声明 `target_hardware: [B200]` 时官方会注入 `sm_100a`，
   nvcc 12.8 直接报错；补丁改为本机非 Blackwell 时回退到 sm_70（`problem_packager.py`）。
4. **题库**：`data/benchmark/` 共 235 题（L1:94, L2:82, Quant:33, FlashInfer-Bench:26）。
   由 `data/parquet/` 下 4 个 parquet（共 0.9MB，从 hf-mirror 用 curl 拉的）经
   `scripts/convert_parquet.py` 转换而来，**没用**官方 download_data.sh（它要的
   datasets 依赖链没装）。flashinfer-trace 数据集没下（FlashInfer 需 sm_80+，V100 跑不了）。

用法：

```bash
cd ~/AKA/SOL-ExecBench
# 单题评测（自带 solution）
sol-execbench examples/triton/rmsnorm --solution examples/triton/rmsnorm/solution_triton.json --json
# CUDA C++ 题要给足编译时间（默认 120s 不够）
sol-execbench examples/cuda_cpp/rmsnorm --solution examples/cuda_cpp/rmsnorm/solution_cuda.json --compile-timeout 900
# 跑题库（reference 实现作为 solution 冒烟；或 --solution-name solution.py 评自己的内核）
python scripts/run_dataset.py data/benchmark --category L1 --limit 5 -o out/l1
python scripts/run_dataset.py data/benchmark/L1/010_attention_value_projection_with_transpose
```

V100 上的预期：**L1/L2 大部分可跑**；**Quant 子集**含 fp8/fp4 题（sm_70 不支持，
会失败属正常）；**FlashInfer-Bench 子集跑不了**。SOL-Score 按 B200 理论 roofline 算分，
是纯解析计算，在 V100 上能出分但数值仅代表"相对 B200 上限的比例"。

## 已验证

- [x] torch 2.9.1+cu128 · CUDA available · V100 matmul
- [x] triton 3.5.1 内核编译+运行+benchmark (596 GB/s)
- [x] nvcc 12.8.93 编译 sm_70 内核并运行
- [x] torch.utils.cpp_extension.load_inline 在线编译 CUDA 扩展 (端到端)
- [x] compute-sanitizer memcheck (0 errors)
- [x] ncu 2025.1.1 连接并 profile V100 进程 (硬件计数器待上述授权)
- [x] ncu_report python 模块可导入 (AKA profile 解析依赖)
- [x] SOL-ExecBench: Triton/CUDA-C++/PyTorch example 全 PASSED; CUPTI 与 cuda_events 计时均可用
- [x] SOL-ExecBench 题库 235 题转换完成; L1 真实题端到端评测通过 (16/16 workloads)
