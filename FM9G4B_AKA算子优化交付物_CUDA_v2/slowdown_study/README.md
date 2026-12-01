# slowdown_study — 为什么有些 AKA 内核比 v1 慢

针对 `aka_runs_tp4pp2` 中**比 v1 地板慢**的 5 个维度做的根因分析。结论与全部数据见
[`分析报告.md`](分析报告.md)。

## 一句话结论

5 个维度里**没有一个是设备代码真的更慢**：3 个的差距（−0.5% ~ −1.1%）小于本机测量分辨率，
2 个（N=2560 的 −8.4% / −5.8%）是 v1 在 CoreX 4.4 旧机上留下的地板在本机不可达。
唯一真实且量级显著的差异是**宿主侧发射路径**：NVRTC+ctypes 每次 20–29 us CPU vs
load_inline+pybind11 的 5.4–5.7 us——它不进 CUDA-event 计时窗口，但限制了内核脱离评测框架复用。

## 文件

| 文件 | 内容 |
|---|---|
| `分析报告.md` | 完整分析（结论 / 4 类效应 / 方法学 / 建议） |
| `bench_lib.py` | 逐字复刻 ix_bench 的 CUDA-event 计时（seed200/warmup10/rep50/2×L2 flush/median），支持窗口内注入宿主忙等 |
| `launch_paths.py` | 两条发射路径（NVRTC+ctypes / load_inline+pybind11），body 可替换 |
| `exp1_launch_path.py` | 发射路径成本 + 宿主时间是否在计时窗口内 |
| `exp2_winners.py` | 冠军 kernel **原文件** vs v1 配置重建 |
| `exp3_body_4m.py` | 4 M 维度只换 body 写法 |
| `exp4_regimes.py` | out-of-place（评测口径）vs in-place（生产口径） |
| `exp5_n2560.py` | N=2560 五臂配对统计（250 样本/臂）+ 旧地板可达性 |
| `exp6_codegen.py` | 同源码换编译器 / 优化级 |
| `exp7_address.py` | 缓冲区基址平移 0–32 KiB |
| `exp8_processes.py` | 跨进程复现性（单臂单进程） |
| `exp9_layout.py` | 三缓冲相对偏移 0–16 MiB（L2 别名假设，证伪） |
| `exp10_rest.py` | `o_2560x1280` / `fc1_3200x2560` 两维同机对照 |
| `exp*.json` | 每个实验的原始数据（含全部 per-rep 样本） |
| `exp5_n2560.session1.json` | exp5 第一个会话，用于展示会话间复现性 |

## 复现

```bash
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/corex/lib64:/usr/local/iluvatar/lib64:/private/gzh/AKA/corex-rt/lib64
export PATH=/usr/local/corex/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_VISIBLE_DEVICES=0
cd "/private/gzh/AKA/FM9G4B_AKA算子优化交付物_CUDA_v2/slowdown_study"
for f in exp1_launch_path exp2_winners exp3_body_4m exp4_regimes exp5_n2560 \
         exp6_codegen exp7_address exp9_layout exp10_rest; do
  /usr/local/bin/python3 "$f.py"
done
```

单个臂的跨进程检查：`for i in 1 2 3; do python3 exp8_processes.py aka_grstride 2; done`

## 重要前提

v1 交付物的源码在归档里**是空的**（`scripts/runtime/`、`ops/*/versions/`、`.torch_ext/`、
`logs/*` 全为 0 字节，`kgen.py`/`rounds.py` 全盘不存在），所以本研究的 "v1 侧" 是**重建**：
用 `final_best.json` 的逐维冠军配置 + 同族模板（存活于
`CPM9G_AKA算子优化交付物_CUDA_v2/scripts/replace/ext.py`）+ v1 的 `load_inline` 发射路径。
该重建对 v1 有利，详见报告 §5.1。
