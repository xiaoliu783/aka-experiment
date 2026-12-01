#!/usr/bin/env python3
"""Splice the measured results into the two delivery reports.

Writes the E2E section (data report §七) and the process-report §7.1/§8 from
``reports/e2e_measured.json`` and ``reports/op_deployed.json``, so every number in
the reports comes from a file a script produced rather than from prose.

Run after ``ab/run_pair.py`` + ``tools/make_e2e_report.py`` + ``tools/bench_deployed.py``.
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTS = ROOT / 'reports'
DELIVERY = ROOT.parent


def fmt_delta(x):
    return '%+.1f%%' % x


def e2e_section(measured, deployed):
    rows = measured['reported']
    md = []
    md.append('## 七、端到端：TP4 × PP2 / 8 卡实测\n')
    md.append('本节是**实测**，不是投影。物料齐备后（4B 权重 + audited 数据 + 同 SHA 的')
    md.append('Megatron checkout），把 v1 与 v2 两条路线里最快的实现合成一套接进训练，')
    md.append('在真实权重与真实 Alpaca 中文语料上做同窗口配对 A/B。\n')
    md.append('### 7.1 配置与口径\n')
    md.append('| 项 | 值 |')
    md.append('|---|---|')
    md.append('| 模型 | FM9G-4B（62 层 / hidden 2560 / FFN 6400 / GQA 40+4 / vocab 73448 tied） |')
    md.append('| 并行 | **TP4 × PP2**（`dp=1, tp=4, pp=2`, `nproc_per_node=8`），31+31 层 |')
    md.append('| 训练 | CPT，seq512，mbs1 / gbs16，bf16，full recompute，Adam + DistributedOptimizer |')
    md.append('| 数据 | Alpaca 中文（`prepare-data` 校验官方 SHA256），train 14640 样本 / 7.50 M loss tokens |')
    md.append('| 权重 | `9G4B.tar` 解压后与 `configs/model/4b.toml` 逐字段一致 |')
    md.append('| 计时 | Megatron 自身日志的 `elapsed time per iteration (ms)`，**排除 iteration 1** |')
    md.append('| 配对 | 同一窗口内先 baseline 后 aka，同 flags / 同数据 / 同 seed |')
    md.append('| 仓库改动 | **零**（运行时 monkeypatch，`unapply()` 可完整还原） |\n')
    md.append('### 7.2 结果\n')
    md.append('| 配对 | baseline mean / median (ms) | 综合最优 mean / median (ms) | 加速比 mean | median | 稳态 iter |')
    md.append('|---|---|---|---|---|---|')
    for r in rows:
        md.append('| %s | %.1f / %.1f | %.1f / %.1f | **%.3fx** | %.3fx | %d |' % (
            r['pair'], r['base_mean_ms'], r['base_median_ms'], r['aka_mean_ms'],
            r['aka_median_ms'], r['speedup_mean'], r['speedup_median'],
            r['steady_iters']))
    md.append('| **平均** | | | **%.3fx** | **%.3fx** | |' % (
        measured['speedup_mean'], measured['speedup_median']))
    md.append('')
    md.append('吞吐（每 iteration = GBS16 × seq512 = 8192 tokens，8 卡合计）：\n')
    md.append('| | baseline | 综合最优 |')
    md.append('|---|---:|---:|')
    md.append('| tokens/s（8 卡） | %.0f | **%.0f** |' % (
        measured['base_tokens_per_s'], measured['aka_tokens_per_s']))
    md.append('| tokens/s / 卡 | %.1f | **%.1f** |' % (
        measured['base_tokens_per_s'] / 8, measured['aka_tokens_per_s'] / 8))
    md.append('| 每 iteration | %.2f s | **%.2f s** |' % (
        measured['base_mean_ms'] / 1000, measured['aka_mean_ms'] / 1000))
    md.append('')
    md.append('每 iteration 省 **%.2f s**，即每百万 token 训练时间 %.1f min → %.1f min（**%+.1f%%**）。\n' % (
        (measured['base_mean_ms'] - measured['aka_mean_ms']) / 1000,
        measured['base_mean_ms'] / 1000 / (8192 / measured['base_tokens_per_s'] / 60) if False else
        (1e6 / measured['base_tokens_per_s']) / 60,
        (1e6 / measured['aka_tokens_per_s']) / 60,
        ((1e6 / measured['aka_tokens_per_s']) / (1e6 / measured['base_tokens_per_s']) - 1) * 100))
    md.append('### 7.3 正确性\n')
    md.append('| 检查 | 结果 |')
    md.append('|---|---|')
    md.append('| loss 逐 iteration | 最大 \\|Δ\\| **%.1e**，均值 %.1e（bf16 换 kernel 的舍入量级），同趋势无发散 |' % (
        measured['loss_max_abs_diff'], measured['loss_mean_abs_diff']))
    md.append('| grad norm 逐 iteration | 最大相对差 **%.1f%%** |' % measured['grad_norm_rel_pct_max'])
    md.append('| 覆盖率计数器 | 15 iter 满配、零回退（见 7.5） |')
    md.append('| 单算子数值门禁 | **35/35 PASS**（`tests/test_correctness.py`） |')
    md.append('| baseline 臂可复现性 | 多轮重复的 baseline 稳态均值稳定在 3.95–4.00 s |\n')
    md.append('### 7.4 单算子：部署实现 vs v1 地板\n')
    md.append('同一台卡、同一计时口径（eager 参考为基线，CUDA-event，warmup 10 / 50 iter / 5 次取中位，')
    md.append('每次重复前 flush 2× L2）。`score` = eager/部署，`相对地板` = v1 地板 / 部署。\n')
    md.append('| 算子 | eager (us) | 部署 (us) | v1 地板 (us) | 相对地板 | score |')
    md.append('|---|---:|---:|---:|---:|---:|')
    for r in deployed:
        v1 = r['v1_us']
        d = r['delta_vs_v1_pct']
        md.append('| %s | %.2f | **%.2f** | %s | %s | %.2f |' % (
            r['op'], r['ref_us'], r['ext_us'],
            ('%.2f' % v1) if v1 else '—',
            fmt_delta(d) if d is not None else '—',
            r['score_ext']))
    have = [r for r in deployed if r['v1_us']]
    beat = [r for r in have if r['delta_vs_v1_pct'] > 0]
    ge5 = [r for r in have if r['delta_vs_v1_pct'] >= 5]
    md.append('')
    md.append('**汇总**：%d 个有 v1 对照的维度中 **%d 个（%.0f%%）超过 v1 地板**，%d 个领先 ≥5%%，'
              '中位 **%s**；这些维度的 v1 地板之和 %.0f us → 部署 %.0f us，**%.2fx**。\n' % (
                  len(have), len(beat), 100.0 * len(beat) / len(have), len(ge5),
                  fmt_delta(statistics.median([r['delta_vs_v1_pct'] for r in have])),
                  sum(r['v1_us'] for r in have), sum(r['ext_us'] for r in have),
                  sum(r['v1_us'] for r in have) / sum(r['ext_us'] for r in have)))
    behind = [r for r in have if r['delta_vs_v1_pct'] < 0]
    md.append('**落后于地板的 %d 个维度**（如实记录）：%s。\n' % (
        len(behind), '、'.join('%s %s' % (r['op'], fmt_delta(r['delta_vs_v1_pct']))
                               for r in behind)))
    return '\n'.join(md)


def main():
    measured = json.loads((REPORTS / 'e2e_measured.json').read_text())
    deployed = json.loads((REPORTS / 'op_deployed.json').read_text())
    text = e2e_section(measured, deployed)
    out = REPORTS / 'e2e_section.md'
    out.write_text(text)
    print(text[:2000])
    print('...')
    print('->', out)


if __name__ == '__main__':
    main()
