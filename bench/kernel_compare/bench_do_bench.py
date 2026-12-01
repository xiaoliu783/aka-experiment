#!/usr/bin/env python3
"""测评②：triton do_bench 流水线口径（纯 kernel 墙钟）。

triton.testing.do_bench：热循环内不 sync、背靠背异步提交，CPU launch 与 GPU 执行
流水线重叠，kernel 间空隙被掩盖，测得 ≈ 纯 kernel 忙时（median）。
同一算子在官方口径下可能大数倍（小 kernel 的 launch 间隙是否计入），两口径
回答的问题不同，见 REPORT.md 方法学一节。

遍历 harness 注册的全部算子 × 全部形式，结果写入 result.json["do_bench"]。

用法：
  TORCHINDUCTOR_COMPILE_THREADS=1 /home/zhouao/AKA/.venv/bin/python bench_do_bench.py
"""
import datetime

from triton.testing import do_bench

import harness as H

WARMUP_MS, REP_MS = 25, 100


def main():
    results = {}
    for op in H.OP_ORDER:
        spec = H.load_op(op)
        forms = H.build_forms(spec)
        corr = H.check_correctness(forms, spec.inputs)
        results[op] = {}
        for label, form in forms.items():
            t_ms = do_bench(
                lambda f=form: f.fn(*spec.inputs, *f.outputs),
                warmup=WARMUP_MS,
                rep=REP_MS,
                return_mode="median",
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
    data["do_bench"] = {
        "method": "triton.testing.do_bench (pipelined, no per-call sync, median)",
        "params": {"warmup_ms": WARMUP_MS, "rep_ms": REP_MS, "seed": H.SEED,
                   "atol": H.ATOL, "rtol": H.RTOL,
                   "compile_mode": H.COMPILE_MODE},
        "environment": H.environment(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "results": results,
    }
    H.save_result(data)
    print(f"\nwritten -> {H.RESULT} [do_bench]")


if __name__ == "__main__":
    main()
