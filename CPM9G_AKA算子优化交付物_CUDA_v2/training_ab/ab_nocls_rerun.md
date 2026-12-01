# 复测：关闭闭源算子替换的端到端 A/B + 波动归因（2026-10-19 08:30–08:44 UTC）

## 目的

1. 验证闭源算子替换（rmsnorm_bwd / swiglu_bwd / resid_rmsnorm）对端到端的实际贡献；
2. 复现并定位 v2 首轮 A/B（10-17）±5–10% 波动的来源。

## 方法

- 新臂 `scripts/train_tp4_flash_aka_v2_nocls.py`：`apply(sites={'rmsnorm':False,'swiglu':False,'resid_rmsnorm':False})`，
  只保留开源算子 patch（add/sgd/fill/scale/copy/l2/ssb）。
- 3 对同窗口配对：base（生产原样）→ nocls 交替背靠背，参数与 v2 原 A/B 完全一致。
- 全程干扰监控：`scripts/monitor_interference.sh`（2s 采样 ixsmi + loadavg，288 样本）。
- 日志：`$RUN/logs/train_ab_{base2,nocls}_p{1,2,3}.log`，监控 `/tmp/interference_monitor.tsv`。

## 结果（稳态 iters 2–15，ms）

| 配对 | base mean/med | nocls mean/med | 加速比 mean/med |
|---|---|---|---|
| pair1 | 1088.5 / 1097.8 | 990.8 / 989.5 | 1.0986x / 1.1094x |
| pair2 | 1101.7 / 1092.7 | 991.9 / 991.2 | 1.1107x / 1.1024x |
| pair3 | 1068.0 / 1066.7 | 986.8 / 989.6 | 1.0823x / 1.0779x |
| **平均** | | | **1.0972x / 1.0966x** |

配对差值 n=42：Δmean **−96.2ms**，t=−12.93，nocls 更快 41/42。

计数器验证（每轮）：`rmsnorm_fallback=3840`（全部回退生产 ixte）、无 swiglu/resid 计数；
开源链全生效（grad_add=11700、ssb_fused=15/15、l2=15、fill=15）。

## 结论 1：闭源算子替换的端到端贡献在噪声量级内

- 仅开源算子链即达 **~1.097x**；原 v2 全量臂（10-17）干净对 pair1/pair3 为 1.094x/1.089x，
  与本复测重合；报告的 1.152x 主要被 pair2 的 1.271x（base 窗口受干扰，1207ms）抬高。
- 闭源替换理论量级：resid_rmsnorm 256 次/iter × ~10µs + rmsnorm_bwd 60 次 × ~5µs + swiglu 持平
  ≈ 3ms/iter（~0.3%），确实淹没在噪声里。

## 结论 2：波动归因

| 证据 | 说明 |
|---|---|
| 今天安静窗口 6 run：std 22–44ms（2–4%）、零尖峰 | 训练循环本身稳定 |
| 10-17 base 三臂互差 6%（1137/1207/1175）、尖峰 1601ms（+45%） | 噪声随时间窗变化 |
| 10-17 aka_pair2 std=25ms 干净，相邻窗口 base 臂尖峰频发 | 同一代码不同时段表现迥异 |
| 尖峰位置随机（iter 4/8/9/12/13）、两臂都出现 | 非周期性 GC/dataloader（区别于实验二固定在 iter 7/10/13 的 GC 尖峰） |
| 机器共享：4 用户在线、vscode-server/pylance 常驻、loadavg 4–27 | 外部干扰源存在 |
| **CPU governor = powersave** | CPU 频率随负载波动，host 侧工作（launch/optimizer/通信）延迟不稳 |
| **NCCL_P2P_DISABLE=1 → TP4 allreduce 走 host SHM** | 每 iter 64 次 allreduce 经主内存，对宿主 DRAM/CPU 争用敏感——把共享机噪声放大成 ±10% 步延迟的结构原因 |
| ixsmi 全程：时钟恒定 1500MHz、40–42C、无其他 GPU 进程 | GPU 侧因素排除 |

建议：干净数据需独占窗口 + performance governor + 同窗口配对 + 多对平均。
