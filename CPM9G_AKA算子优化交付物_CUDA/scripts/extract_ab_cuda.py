#!/usr/bin/env python3
"""extract_ab.py — parse the A/B training logs (baseline vs AKA-patched) and
write training_ab/ab_summary.{md,json} + per-iteration CSVs.

Megatron log line format:
  iteration  N/ 15 | consumed samples: ... | elapsed time per iteration (ms): X |
  ... | lm loss: Y.YYYYYYE+ZZ | ...
"""
import json
import re
import sys
from pathlib import Path

RUN = Path("/home/zhouao/AKA/cpm9g_ixsys_run/logs")
OUT = Path(__file__).resolve().parent.parent / "training_ab"

ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+)\s*\|.*?elapsed time per iteration \(ms\):\s*([\d.]+)"
)
LOSS_RE = re.compile(r"lm loss:\s*([\d.Ee+-]+)")
GRAD_RE = re.compile(r"grad norm:\s*([\d.Ee+-]+)")


def parse(log_path):
    rows = []
    for line in open(log_path, errors="replace"):
        m = ITER_RE.search(line)
        if not m:
            continue
        it, total, ms = int(m.group(1)), int(m.group(2)), float(m.group(3))
        lm = LOSS_RE.search(line)
        gn = GRAD_RE.search(line)
        rows.append(dict(iteration=it, ms=ms,
                         loss=float(lm.group(1)) if lm else None,
                         grad_norm=float(gn.group(1)) if gn else None))
    return rows


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def summarize(name, rows):
    # iter 1 includes one-time torch.compile (rmsnorm VJP) on the AKA side; steady state
    # = iters 2..15. Report mean AND median (robust to single-iter outliers).
    all_ms = [r["ms"] for r in rows]
    steady = [r["ms"] for r in rows if r["iteration"] >= 2]
    return dict(
        name=name, iters=len(rows),
        ms_all_mean=sum(all_ms) / len(all_ms),
        ms_steady_mean=sum(steady) / len(steady) if steady else None,
        ms_steady_median=_median(steady) if steady else None,
        ms_min=min(all_ms), ms_max=max(all_ms),
        first_loss=rows[0]["loss"], last_loss=rows[-1]["loss"],
        losses=[r["loss"] for r in rows],
        ms_by_iter=all_ms,
    )


def main():
    import statistics
    # optional arg: log suffix, e.g. "_run2" -> train_ab_base_run2.log,
    # outputs go to training_ab/<suffix>/
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    global OUT
    if suffix:
        OUT = OUT / suffix.lstrip("_")
    base = parse(RUN / f"train_ab_base_cuda{suffix}.log")
    aka = parse(RUN / f"train_ab_aka_cuda{suffix}.log")
    if not base or not aka:
        print(f"missing iterations: base={len(base)} aka={len(aka)}", file=sys.stderr)
        sys.exit(1)
    sb, sa = summarize("baseline", base), summarize("aka_cuda_v5", aka)
    OUT.mkdir(exist_ok=True)

    # steady = iters 2..N (iter 1 carries the one-time triton JIT on the AKA side)
    pairs = [(rb, ra) for rb, ra in zip(base, aka) if rb["iteration"] >= 2]
    deltas = [ra["ms"] - rb["ms"] for rb, ra in pairs]
    extra = dict(
        delta_mean_ms=statistics.mean(deltas),
        delta_median_ms=statistics.median(deltas),
        delta_stdev_ms=statistics.stdev(deltas),
        iters_aka_faster=sum(1 for d in deltas if d < 0),
        n_steady=len(deltas),
        loss_identical=all(rb["loss"] == ra["loss"] for rb, ra in zip(base, aka)),
    )

    speedup_mean = sb["ms_steady_mean"] / sa["ms_steady_mean"]
    speedup_median = sb["ms_steady_median"] / sa["ms_steady_median"]

    summary = dict(baseline=sb, aka_cuda_v5=sa, steady=dict(
        speedup_mean=speedup_mean, speedup_median=speedup_median, **extra))
    (OUT / "ab_summary.json").write_text(json.dumps(summary, indent=2))

    with open(OUT / "iterations.csv", "w") as f:
        f.write("iteration,baseline_ms,aka_ms,aka_delta_ms,baseline_loss,aka_loss\n")
        for rb, ra in zip(base, aka):
            f.write(f"{rb['iteration']},{rb['ms']:.2f},{ra['ms']:.2f},"
                    f"{ra['ms']-rb['ms']:+.2f},{rb['loss']:.6e},{ra['loss']:.6e}\n")

    lines = ["# A/B 训练延迟对比（pretrain() 顶层 API，4×BI-V150，TP4，15 iters）", ""]
    lines.append("| 指标 | baseline (原生 aten/apex) | AKA v5 (CUDA C++/torch.compile 替换) |")
    lines.append("|---|---|---|")
    lines.append(f"| 稳态均值 (iter>=2) | {sb['ms_steady_mean']:.2f} ms | {sa['ms_steady_mean']:.2f} ms |")
    lines.append(f"| 稳态中位数 (iter>=2) | {sb['ms_steady_median']:.2f} ms | {sa['ms_steady_median']:.2f} ms |")
    lines.append(f"| 全部 15 iter 均值 | {sb['ms_all_mean']:.2f} ms | {sa['ms_all_mean']:.2f} ms |")
    lines.append(f"| 最快 / 最慢 iter | {sb['ms_min']:.2f} / {sb['ms_max']:.2f} ms | {sa['ms_min']:.2f} / {sa['ms_max']:.2f} ms |")
    lines.append(f"| 首末 loss | {sb['first_loss']:.6e} -> {sb['last_loss']:.6e} | {sa['first_loss']:.6e} -> {sa['last_loss']:.6e} |")
    lines.append("")
    lines.append(f"- 稳态加速比：均值 {speedup_mean:.4f}x · 中位数 {speedup_median:.4f}x")
    lines.append(f"- 逐 iter Δ(AKA−base)：均值 {extra['delta_mean_ms']:+.2f} ms · 中位数 "
                 f"{extra['delta_median_ms']:+.2f} ms · σ {extra['delta_stdev_ms']:.2f} ms · "
                 f"AKA 更快 {extra['iters_aka_faster']}/{extra['n_steady']} iters")
    lines.append(f"- 15/15 iter lm loss 逐位一致：{extra['loss_identical']}")
    lines.append(f"- iter 1 AKA 含一次性 torch.compile 编译（{sa['ms_by_iter'][0]:.0f} ms vs "
                 f"{sb['ms_by_iter'][0]:.0f} ms），仅首个 iter 支付")
    lines.append("")
    lines.append("| iter | baseline ms | AKA ms | Δ ms | baseline loss | AKA loss |")
    lines.append("|---|---|---|---|---|---|")
    for rb, ra in zip(base, aka):
        lines.append(f"| {rb['iteration']} | {rb['ms']:.2f} | {ra['ms']:.2f} | "
                     f"{ra['ms']-rb['ms']:+.2f} | {rb['loss']:.6e} | {ra['loss']:.6e} |")
    (OUT / "ab_summary.md").write_text("\n".join(lines) + "\n")
    print(f"steady mean: base {sb['ms_steady_mean']:.2f} aka {sa['ms_steady_mean']:.2f} "
          f"({speedup_mean:.4f}x) | median: {sb['ms_steady_median']:.2f} vs "
          f"{sa['ms_steady_median']:.2f} ({speedup_median:.4f}x)")
    print(f"delta mean {extra['delta_mean_ms']:+.2f}ms median {extra['delta_median_ms']:+.2f}ms "
          f"sigma {extra['delta_stdev_ms']:.2f} | aka faster {extra['iters_aka_faster']}/{extra['n_steady']} "
          f"| loss identical: {extra['loss_identical']}")
    print(f"wrote {OUT}/ab_summary.{{md,json}} + iterations.csv")


if __name__ == "__main__":
    main()
