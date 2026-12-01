#!/usr/bin/env python3
"""测评①：SOL-ExecBench 官方口径（CUPTI 序列化 span）。

直接调用评测器同源的 time_runnable(methodology="cupti")：每迭代换新指针输入副本
(ShiftingMemoryPoolAllocator) → 清 L2 → sync → 调一次 → sync，取 CUPTI 活动记录中
首 kernel start → 末 kernel end 的跨度（kernel 间 launch 间隙计入，首 kernel 前的
CPU dispatch 不计入；MEMCPY/MEMSET 计入）。median of 50, warmup 10, seed 200。

遍历 harness 注册的全部算子 × 全部形式，结果写入 result.json["official_cupti"]。

用法：
  TORCHINDUCTOR_COMPILE_THREADS=1 /home/zhouao/AKA/.venv/bin/python bench_official_cupti.py
"""
import datetime

from sol_execbench.core.bench.timing import time_runnable

import harness as H

WARMUP, REP = 10, 50


def main():
    results = {}
    for op in H.OP_ORDER:
        spec = H.load_op(op)
        forms = H.build_forms(spec)
        corr = H.check_correctness(forms, spec.inputs)
        results[op] = {}
        for label, form in forms.items():
            t_ms = time_runnable(
                fn=form.fn,
                inputs=spec.inputs,
                outputs=form.outputs,
                device="cuda",
                warmup=WARMUP,
                rep=REP,
                return_mode="median",
                methodology="cupti",
                seed=H.SEED,
            )
            results[op][label] = {
                "latency_us": round(t_ms * 1e3, 2),
                "correctness": corr[label],
            }
        ref_us = results[op]["eager"]["latency_us"]
        for r in results[op].values():
            r["speedup_vs_eager"] = round(ref_us / r["latency_us"], 3)

        print(f"\n== {op} (axes={spec.axes}) ==", flush=True)
        for label, r in results[op].items():
            c = r["correctness"]
            print(f"  {label:<20}{r['latency_us']:>10.2f}us{r['speedup_vs_eager']:>8.2f}x"
                  f"  matched={c['matched_ratio']:.4f} {'PASS' if c['passed'] else 'FAIL'}",
                  flush=True)

    data = H.load_result()
    data["official_cupti"] = {
        "method": "SOL-ExecBench time_runnable(methodology='cupti'): serialized per-call, "
                  "first-kernel-start to last-kernel-end span (incl. inter-kernel gaps & memcpy)",
        "params": {"warmup": WARMUP, "iterations": REP, "seed": H.SEED,
                   "atol": H.ATOL, "rtol": H.RTOL,
                   "compile_mode": H.COMPILE_MODE},
        "environment": H.environment(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "results": results,
    }
    H.save_result(data)
    print(f"\nwritten -> {H.RESULT} [official_cupti]")


if __name__ == "__main__":
    main()
