#!/usr/bin/env python3
"""5 轮 AKA 重跑主控（40 个非闭源工作区，v0 种子 + v1..v5 五轮优化）。

子命令：
  plan                      生成轮次计划 rounds_plan.json + 全部内核源码池
  precompile                并行预编译全部唯一内核源码（torch_extensions 缓存）
  sweep  <gpu>              v3 邻域复扫（直接 CUDA-event 计时，4 卡并行各跑 1/4）
  run    <ver>              跑一轮评测（内部按 4 GPU 分发队列），含 record/snapshot
  freeze                    按 v0..v4 得分选每区最优 -> 生成 v5 内核
  finalize                  汇总 final_best.json + 每区轮次表
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/zhouao/AKA/CPM9G_AKA算子优化交付物_CUDA_v2")
OPS = ROOT / "ops"
STAGE = ROOT / "scripts" / "r5_staging"          # 待编译/扫描的内核池
PLAN = ROOT / "scripts" / "r5_rounds_plan.json"
VENV_PY = "/home/zhouao/AKA/.venv-ix/bin/python"

FLAT_FAMS = ["grad_add", "grad_scale", "param_copy_cast", "sgd_update", "grad_fill", "scale_sgd_bf16"]
EXCLUDED = {"rmsnorm_bwd__bwd_256x4096", "swiglu_bwd__bwd_256x3584", "resid_rmsnorm__seq256_h4096"}

CU_HEAD = """
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
"""

# ---- 家族签名（与 v2_kernel_writer.py 完全一致，保证语义不变）----
BODY = {
    "grad_add": ("const float* __restrict__ a, const c10::BFloat16* __restrict__ b,"
                 " float* __restrict__ o, long n", "o[i] = a[i] + float(b[i]);"),
    "grad_scale": ("const float* __restrict__ g, float s, float* __restrict__ o, long n",
                   "o[i] = g[i] * s;"),
    "param_copy_cast": ("const float* __restrict__ p, c10::BFloat16* __restrict__ o, long n",
                        "o[i] = c10::BFloat16(p[i]);"),
    "sgd_update": ("const float* __restrict__ p, const float* __restrict__ g, float lr,"
                   " float* __restrict__ o, long n", "o[i] = p[i] - lr * g[i];"),
    "grad_fill": ("float* __restrict__ o, float v, long n", "o[i] = v;"),
    "scale_sgd_bf16": ("const float* __restrict__ p, const float* __restrict__ g,"
                       " float ls, float* __restrict__ mo, c10::BFloat16* __restrict__ bo, long n",
                       "float m = p[i] - ls * g[i]; mo[i] = m; bo[i] = c10::BFloat16(m);"),
}
HOST_ARGS = {
    "grad_add": "main_grad.data_ptr<float>(), (const c10::BFloat16*)grad.data_ptr(), out.data_ptr<float>()",
    "grad_scale": "grad.data_ptr<float>(), (float)scale, out.data_ptr<float>()",
    "param_copy_cast": "param_fp32.data_ptr<float>(), (c10::BFloat16*)out.data_ptr()",
    "sgd_update": "param.data_ptr<float>(), grad.data_ptr<float>(), (float)lr, out.data_ptr<float>()",
    "grad_fill": "buffer.data_ptr<float>(), (float)value",
    "scale_sgd_bf16": ("param.data_ptr<float>(), grad.data_ptr<float>(), (float)(lr*scale),"
                       " master_out.data_ptr<float>(), (c10::BFloat16*)model_out.data_ptr()"),
}
HOST_PARAMS = {
    "grad_add": "const torch::Tensor& main_grad, const torch::Tensor& grad, torch::Tensor& out",
    "grad_scale": "const torch::Tensor& grad, double scale, torch::Tensor& out",
    "param_copy_cast": "const torch::Tensor& param_fp32, torch::Tensor& out",
    "sgd_update": "const torch::Tensor& param, const torch::Tensor& grad, double lr, torch::Tensor& out",
    "grad_fill": "const torch::Tensor& buffer, double value, torch::Tensor& out",
    "scale_sgd_bf16": ("const torch::Tensor& param, const torch::Tensor& grad, double lr, double scale,"
                       " torch::Tensor& master_out, torch::Tensor& model_out"),
}
PY_DECL = {
    "grad_add": "void kfun(const torch::Tensor& main_grad, const torch::Tensor& grad, torch::Tensor& out);",
    "grad_scale": "void kfun(const torch::Tensor& grad, double scale, torch::Tensor& out);",
    "param_copy_cast": "void kfun(const torch::Tensor& param_fp32, torch::Tensor& out);",
    "sgd_update": "void kfun(const torch::Tensor& param, const torch::Tensor& grad, double lr, torch::Tensor& out);",
    "grad_fill": "void kfun(const torch::Tensor& buffer, double value, torch::Tensor& out);",
    "scale_sgd_bf16": ("void kfun(const torch::Tensor& param, const torch::Tensor& grad, double lr,"
                       " double scale, torch::Tensor& master_out, torch::Tensor& model_out);"),
}
N_SRC = {f: "out.numel()" for f in FLAT_FAMS}
N_SRC["scale_sgd_bf16"] = "master_out.numel()"


def flat_kernel_src(family, vec, block, variant):
    """variant: stride=grid-stride+maxgrid(原模板) | exact=精确 grid 直接索引(无循环)"""
    decl, body = BODY[family]
    if variant == "stride":
        kern = f"""
__global__ void kfun_k({decl}) {{
    const long stride = (long)gridDim.x * {block} * {vec};
    for (long base = ((long)blockIdx.x * {block}) * {vec} + threadIdx.x;
         base < n; base += stride) {{
        #pragma unroll
        for (int k = 0; k < {vec}; ++k) {{
            const long i = base + (long)k * {block};
            if (i < n) {{ {body} }}
        }}
    }}
}}
"""
        grid_code = f"""long grid = (n + chunk - 1) / chunk;
    const long maxgrid = 65535L * 16;
    if (grid > maxgrid) grid = maxgrid;"""
    else:  # exact
        kern = f"""
__global__ void kfun_k({decl}) {{
    const long base0 = ((long)blockIdx.x * {block}) * {vec} + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < {vec}; ++k) {{
        const long i = base0 + (long)k * {block};
        if (i < n) {{ {body} }}
    }}
}}
"""
        grid_code = "long grid = (n + chunk - 1) / chunk;"
    host = f"""
void kfun({HOST_PARAMS[family]}) {{
    const long n = {N_SRC[family]};
    const long chunk = {block} * {vec};
    {grid_code}
    kfun_k<<<grid, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>({HOST_ARGS[family]}, n);
}}
"""
    return CU_HEAD + kern + host, PY_DECL[family]


def l2_kernel_src(block, nb, vec, variant):
    """variant: std=原两段式 | ilp2=stage1 双累加器 ILP"""
    if variant == "std":
        acc_init = "float acc = 0.f;"
        acc_loop = f"""#pragma unroll
        for (int k = 0; k < {vec}; ++k) {{
            const long i = base + (long)k * {block};
            if (i < n) {{ float v = x[i]; acc += v * v; }}
        }}"""
        acc_fin = ""
    else:  # ilp2: 偶/奇双累加器削弱依赖链
        acc_init = "float acc0 = 0.f, acc1 = 0.f;"
        acc_loop = f"""#pragma unroll
        for (int k = 0; k < {vec}; k += 2) {{
            const long i = base + (long)k * {block};
            if (i < n) {{ float v = x[i]; acc0 += v * v; }}
            if (k + 1 < {vec}) {{
                const long j = i + {block};
                if (j < n) {{ float v = x[j]; acc1 += v * v; }}
            }}
        }}"""
        acc_fin = "acc0 += acc1;"
        vec = vec if vec % 2 == 0 else vec + 1
    cu = CU_HEAD + f"""
template <int BLOCK>
__device__ __forceinline__ float bred(float acc) {{
    __shared__ float sm[BLOCK];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {{
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }}
    return sm[0];
}}

__global__ void l2_p1(const float* __restrict__ x, float* __restrict__ parts, long n) {{
    {acc_init}
    const long stride = (long){nb} * {block} * {vec};
    for (long base = ((long)blockIdx.x * {block}) * {vec} + threadIdx.x;
         base < n; base += stride) {{
        {acc_loop}
    }}
    {acc_fin}
    float acc = bred<{block}>({'acc0' if variant == 'ilp2' else 'acc'});
    if (threadIdx.x == 0) parts[blockIdx.x] = acc;
}}

__global__ void l2_p2(const float* __restrict__ parts, float* __restrict__ out, int np) {{
    float acc = 0.f;
    for (int i = threadIdx.x; i < np; i += {block}) acc += parts[i];
    acc = bred<{block}>(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(acc);
}}

void l2_run(const torch::Tensor& grad_flat, torch::Tensor& out) {{
    const long n = grad_flat.numel();
    auto st = c10::cuda::getCurrentCUDAStream();
    static torch::Tensor parts;
    if (!parts.defined() || parts.numel() < {nb})
        parts = torch::empty({{{nb}}}, grad_flat.options());
    l2_p1<<<{nb}, {block}, 0, st>>>(grad_flat.data_ptr<float>(), parts.data_ptr<float>(), n);
    l2_p2<<<1, {block}, 0, st>>>(parts.data_ptr<float>(), out.data_ptr<float>(), {nb});
}}
"""
    return cu, "void l2_run(const torch::Tensor& grad_flat, torch::Tensor& out);"


def wrap_py(cu, decl, tag, run_fn="kfun"):
    py = f'''"""AKA 5-round rerun kernel: {tag}"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = {decl!r}

_CU = {cu!r}

_mod = load_inline(name="{tag}", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["{run_fn}"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.{run_fn}
'''
    return py


def ext_name(cu):
    return "r5_" + hashlib.md5(cu.encode()).hexdigest()[:14]


# ---------------- 轮次计划 ----------------
def load_ws():
    """40 个非闭源工作区: ws -> (family, N)"""
    out = {}
    for d in sorted(OPS.iterdir()):
        if not d.is_dir() or d.name in EXCLUDED or "__" not in d.name:
            continue
        fam = d.name.split("__")[0]
        wl = json.loads((d / "workload.jsonl").read_text().strip())
        n = wl["axes"]["N"]
        out[d.name] = (fam, n)
    return out


def v3_candidates(fam, n, v1cfg):
    """v3 邻域候选配置集"""
    cands = set()
    if fam == "grad_l2norm":
        b, nb = v1cfg["block"], v1cfg["nb"]
        for bb in {256, 512, 1024, b}:
            for nn in {max(nb // 2, 1), nb, min(nb * 2, 8192), 1024}:
                cands.add((min(bb, 1024), nn, 1))
    else:
        v, b = v1cfg["vec"], v1cfg["block"]
        for vv in {1, 2, 4, 8, v, min(v * 2, 8), max(v // 2, 1)}:
            for bb in {256, 512, 1024, b, min(b * 2, 1024), max(b // 2, 64)}:
                cands.add((vv, bb))
    return sorted(cands)


def build_plan():
    ws = load_ws()
    best = json.loads((ROOT / "scripts/dispatch/best_configs.json").read_text())
    plan = {}
    for name, (fam, n) in ws.items():
        v1c = best[fam][str(n)]
        rounds = {}
        if fam == "grad_l2norm":
            b0, nb0, vec0 = v1c["block"], v1c["nb"], v1c["vec"]
            rounds["v0"] = dict(kind="l2", block=256, nb=512, vec=1, variant="std",
                                cat="seed", desc="v0 种子：两段式归约朴素移植 (block256 nb512)")
            rounds["v1"] = dict(kind="l2", block=b0, nb=nb0, vec=vec0, variant="std",
                                cat="config_bake",
                                desc=f"v1 固化离线扫描最优 (block{b0} nb{nb0} vec{vec0})")
            rounds["v2"] = dict(kind="l2", block=b0, nb=nb0, vec=4, variant="std",
                                cat="vectorize",
                                desc=f"v2 stage1 向量化 vec4 (block{b0} nb{nb0})")
            rounds["v3"] = dict(kind="l2_sweep",  # 由 sweep 子命令回填
                                cat="local_sweep",
                                desc="v3 邻域复扫 (block/nb 网格, 200rep median)")
            rounds["v4"] = dict(kind="l2", block=b0, nb=nb0, vec=2, variant="ilp2",
                                cat="ilp",
                                desc=f"v4 stage1 双累加器 ILP2 (block{b0} nb{nb0})")
        else:
            v, b = v1c["vec"], v1c["block"]
            rounds["v0"] = dict(kind="flat", vec=1, block=256, variant="stride",
                                cat="seed", desc="v0 种子：naive 1T/elem 移植 (vec1 block256)")
            rounds["v1"] = dict(kind="flat", vec=v, block=b, variant="stride",
                                cat="config_bake",
                                desc=f"v1 固化离线扫描最优 (vec{v} block{b})")
            rounds["v2"] = dict(kind="flat", vec=v, block=b, variant="exact",
                                cat="launch",
                                desc=f"v2 精确 grid 直接索引、去 grid-stride 循环 (vec{v} block{b})")
            rounds["v3"] = dict(kind="flat_sweep",
                                cat="local_sweep",
                                desc="v3 邻域复扫 (vec/block 网格, 200rep median)")
            # v4 结构变体：读主导用 launch 占用变体，写/混合主导上更宽 vec
            v4cfg = {"grad_add": (1, 1024), "grad_scale": (1, 1024), "sgd_update": (1, 1024),
                     "param_copy_cast": (8, 1024), "grad_fill": (8, 1024),
                     "scale_sgd_bf16": (4, 512)}[fam]
            rounds["v4"] = dict(kind="flat", vec=v4cfg[0], block=v4cfg[1], variant="exact",
                                cat="structural",
                                desc=f"v4 结构变体+精确grid (vec{v4cfg[0]} block{v4cfg[1]})")
        plan[name] = dict(family=fam, n=n, rounds=rounds)
    PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    print(f"plan: {len(plan)} workspaces -> {PLAN}")
    return plan


def kernel_for(fam, rd):
    """-> (py_text, cu_src) 按轮次配置生成内核"""
    if rd["kind"].startswith("l2"):
        cu, decl = l2_kernel_src(rd["block"], rd["nb"], rd["vec"], rd["variant"])
        return wrap_py(cu, decl, ext_name(cu), "l2_run"), cu
    cu, decl = flat_kernel_src(fam, rd["vec"], rd["block"], rd["variant"])
    return wrap_py(cu, decl, ext_name(cu)), cu


def cmd_plan():
    plan = build_plan()
    # 生成全部唯一内核到 staging（v3 候选也全生成，供扫描/预编译）
    STAGE.mkdir(parents=True, exist_ok=True)
    best = json.loads((ROOT / "scripts/dispatch/best_configs.json").read_text())
    seen = {}
    for name, spec in plan.items():
        fam, n = spec["family"], spec["n"]
        for ver, rd in spec["rounds"].items():
            if rd["kind"] in ("flat_sweep", "l2_sweep"):
                for c in v3_candidates(fam, n, best[fam][str(n)]):
                    if fam == "grad_l2norm":
                        rd2 = dict(kind="l2", block=c[0], nb=c[1], vec=c[2], variant="std")
                    else:
                        rd2 = dict(kind="flat", vec=c[0], block=c[1], variant="stride")
                    py, cu = kernel_for(fam, rd2)
                    seen[ext_name(cu)] = py
            else:
                py, cu = kernel_for(fam, rd)
                seen[ext_name(cu)] = py
    for tag, py in seen.items():
        (STAGE / f"{tag}.py").write_text(py)
    print(f"staging: {len(seen)} unique kernels -> {STAGE}")


def cmd_precompile():
    files = sorted(STAGE.glob("r5_*.py"))
    print(f"precompiling {len(files)} unique kernels (12 workers)...")

    def build(p):
        r = subprocess.run(
            [VENV_PY, "-c", f"import importlib.util as u; "
                            f"s=u.spec_from_file_location('m', r'{p}'); "
                            f"m=u.module_from_spec(s); s.loader.exec_module(m); print('ok')"],
            capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        return p.name, r.returncode, (r.stdout + r.stderr)[-300:]
    fails = 0
    with ThreadPoolExecutor(12) as ex:
        for name, rc, tail in ex.map(build, files):
            if rc != 0:
                fails += 1
                print(f"FAIL {name}: {tail}")
    print(f"precompile done, {fails} failures / {len(files)}")


def _time_module(py_path, fam, n, gpu, reps=200):
    """在子进程里对一个内核直接计时（median us）。返回 median_us 或 None。"""
    code = f'''
import importlib.util as u, torch, statistics as st
s = u.spec_from_file_location("m", r"{py_path}"); m = u.module_from_spec(s)
s.loader.exec_module(m)
dev = "cuda"
fam = "{fam}"; n = {n}
if fam == "grad_l2norm":
    x = torch.randn(n, device=dev); out = torch.zeros(1, device=dev)
    args = (x, out)
elif fam == "grad_add":
    a = torch.randn(n, device=dev); b = torch.randn(n, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(a); args = (a, b, out)
elif fam == "grad_scale":
    g = torch.randn(n, device=dev); out = torch.empty_like(g); args = (g, 0.5, out)
elif fam == "param_copy_cast":
    p = torch.randn(n, device=dev); out = torch.empty(n, device=dev, dtype=torch.bfloat16)
    args = (p, out)
elif fam == "sgd_update":
    p = torch.randn(n, device=dev); g = torch.randn(n, device=dev); out = torch.empty_like(p)
    args = (p, g, 1e-3, out)
elif fam == "grad_fill":
    out = torch.empty(n, device=dev); args = (out, 0.0)
else:
    p = torch.randn(n, device=dev); g = torch.randn(n, device=dev)
    mo = torch.empty_like(p); bo = torch.empty(n, device=dev, dtype=torch.bfloat16)
    args = (p, g, 1e-3, 0.5, mo, bo)
for _ in range(20): m.run(*args)
torch.cuda.synchronize()
ts = []
for _ in range({reps}):
    s0 = torch.cuda.Event(True); s1 = torch.cuda.Event(True)
    s0.record(); m.run(*args); s1.record(); torch.cuda.synchronize()
    ts.append(s0.elapsed_time(s1) * 1000)
print("LAT", st.median(ts))
'''
    r = subprocess.run([VENV_PY, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, timeout=600)
    mch = re.search(r"LAT ([0-9.]+)", r.stdout)
    return float(mch.group(1)) if mch else None


def cmd_sweep(gpu):
    """v3 邻域扫描：对分给我的工作区，逐候选直接计时，回填 plan 的 v3 配置。"""
    plan = json.loads(PLAN.read_text())
    best = json.loads((ROOT / "scripts/dispatch/best_configs.json").read_text())
    names = sorted(plan.keys())
    mine = [nm for i, nm in enumerate(names) if i % 4 == int(gpu)]
    out = {}
    for nm in mine:
        spec = plan[nm]
        fam, n = spec["family"], spec["n"]
        v1c = best[fam][str(n)]
        rows = []
        for c in v3_candidates(fam, n, v1c):
            if fam == "grad_l2norm":
                rd = dict(kind="l2", block=c[0], nb=c[1], vec=c[2], variant="std")
            else:
                rd = dict(kind="flat", vec=c[0], block=c[1], variant="stride")
            py, cu = kernel_for(fam, rd)
            lat = _time_module(STAGE / f"{ext_name(cu)}.py", fam, n, gpu)
            rows.append((lat if lat else 1e18, c))
        rows.sort()
        lat, cfg = rows[0]
        if fam == "grad_l2norm":
            v3 = dict(kind="l2", block=cfg[0], nb=cfg[1], vec=cfg[2],
                      variant="std", cat="local_sweep",
                      desc=f"v3 邻域复扫最优 (block{cfg[0]} nb{cfg[1]} vec{cfg[2]},"
                           f" {lat:.2f}us, {len(rows)} 候选)")
        else:
            v3 = dict(kind="flat", vec=cfg[0], block=cfg[1], variant="stride",
                      cat="local_sweep",
                      desc=f"v3 邻域复扫最优 (vec{cfg[0]} block{cfg[1]},"
                           f" {lat:.2f}us, {len(rows)} 候选)")
        out[nm] = dict(v3=v3, lat=lat, n_cands=len(rows))
        print(f"[sweep gpu{gpu}] {nm}: best={cfg} {lat:.2f}us / {len(rows)} cands", flush=True)
    res = ROOT / f"scripts/r5_sweep_gpu{gpu}.json"
    res.write_text(json.dumps(out, default=str))
    print(f"[sweep gpu{gpu}] done -> {res}")


def cmd_merge_sweep():
    plan = json.loads(PLAN.read_text())
    for g in range(4):
        p = ROOT / f"scripts/r5_sweep_gpu{g}.json"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        for nm, rec in json.loads(p.read_text()).items():
            plan[nm]["rounds"]["v3"] = rec["v3"]
    PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    print("merge_sweep: v3 configs merged into plan")


def _eval_one(gpu, ws, ver):
    d = OPS / ws
    (d / "logs").mkdir(exist_ok=True)
    logp = d / "logs" / f"{ver}.log"
    env = dict(os.environ)
    env["PATH"] = "/home/zhouao/AKA/.venv-ix/bin:" + env.get("PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["SOL_EVAL_TIMEOUT"] = "7200"
    env["CUDA_HOME"] = "/usr/local/corex"
    with open(logp, "w") as lf:
        rc = subprocess.run([VENV_PY, "test_kernel.py", "--version", ver],
                            cwd=d, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    txt = logp.read_text()
    m = re.search(r"RESULT_JSON=(\{.*\})", txt)
    score, status = None, "FAIL"
    if m:
        r = json.loads(m.group(1))
        score = r.get("performance_score")
        status = "PASS" if r.get("all_pass") else "FAIL"
    return ws, ver, rc, status, score


def cmd_run(ver):
    plan = json.loads(PLAN.read_text())
    names = sorted(plan.keys())
    # 写内核 + bump solution 描述
    for nm in names:
        spec = plan[nm]
        rd = spec["rounds"][ver]
        py, _ = kernel_for(spec["family"], rd)
        d = OPS / nm
        (d / "kernel.py").write_text(py)
        sol = json.loads((d / "solution.json").read_text())
        sol["name"] = f"{nm}_{ver}"
        sol["description"] = rd["desc"]
        (d / "solution.json").write_text(json.dumps(sol, ensure_ascii=False, indent=2))
    # 4 GPU 队列并行评测
    queues = [[nm for i, nm in enumerate(names) if i % 4 == g] for g in range(4)]
    with ThreadPoolExecutor(4) as ex:
        futs = []
        for g in range(4):
            def runq(g=g):
                res = []
                for nm in queues[g]:
                    res.append(_eval_one(g, nm, ver))
                    print(f"[{ver} gpu{g}] {nm}: {res[-1][3]} score={res[-1][4]}", flush=True)
                return res
            futs.append(ex.submit(runq))
        results = [r for f in futs for r in f.result()]
    # record: action 字段 + versions 快照
    fails = 0
    for nm in names:
        d = OPS / nm
        mem = d / "memory" / f"{ver}.json"
        rd = plan[nm]["rounds"][ver]
        if mem.exists():
            mj = json.loads(mem.read_text())
        else:
            mj = {"version": ver}
            fails += 1
        mj["optimization"] = {"action_category": rd["cat"], "action_description": rd["desc"]}
        mem.write_text(json.dumps(mj, ensure_ascii=False, indent=2) + "\n")
        (d / "versions").mkdir(exist_ok=True)
        (d / "versions" / f"{ver}_kernel.py").write_text((d / "kernel.py").read_text())
        (d / "versions" / f"{ver}_solution.json").write_text((d / "solution.json").read_text())
    ok = sum(1 for r in results if r[3] == "PASS")
    print(f"== {ver}: {ok}/{len(results)} PASS, {fails} missing memory ==")


def cmd_freeze():
    """v5 = v0..v4 中 harness 得分最优版本的内核（复刻，复用编译缓存）。"""
    plan = json.loads(PLAN.read_text())
    for nm, spec in plan.items():
        d = OPS / nm
        best_ver, best_score = None, -1.0
        for ver in ("v0", "v1", "v2", "v3", "v4"):
            mem = d / "memory" / f"{ver}.json"
            if not mem.exists():
                continue
            s = (json.loads(mem.read_text()).get("performance") or {}).get("performance_score")
            if s is not None and s > best_score:
                best_ver, best_score = ver, s
        assert best_ver, nm
        src = (d / "versions" / f"{best_ver}_kernel.py").read_text()
        (d / "kernel.py").write_text(src)
        sol = json.loads((d / "solution.json").read_text())
        sol["name"] = f"{nm}_v5"
        sol["description"] = f"v5 冻结复测：取 v0-v4 最优 {best_ver} ({best_score:.4f})"
        (d / "solution.json").write_text(json.dumps(sol, ensure_ascii=False, indent=2))
        spec["rounds"]["v5"] = dict(kind="freeze", src=best_ver, cat="freeze",
                                    desc=sol["description"])
        print(f"{nm}: best={best_ver} {best_score:.4f}")
    PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=1))


def cmd_finalize():
    plan = json.loads(PLAN.read_text())
    fb_path = ROOT / "logs" / "final_best.json"
    fb = json.loads(fb_path.read_text())
    table = []
    for nm, spec in sorted(plan.items()):
        d = OPS / nm
        row = {"ws": nm}
        for ver in ("v0", "v1", "v2", "v3", "v4", "v5"):
            mem = d / "memory" / f"{ver}.json"
            s = None
            if mem.exists():
                s = (json.loads(mem.read_text()).get("performance") or {}).get("performance_score")
            row[ver] = s
        # 最终版本 = v5（冻结最优）；final_best 记录
        best_ver, best_score = None, -1
        for ver in ("v0", "v1", "v2", "v3", "v4", "v5"):
            if row[ver] is not None and row[ver] > best_score:
                best_ver, best_score = ver, row[ver]
        lat = None
        mem = d / "memory" / f"{best_ver}.json"
        if mem.exists():
            lat = (json.loads(mem.read_text()).get("performance") or {}).get("latency_us")
        fb[nm] = {"version": best_ver, "score": best_score, "lat_us": lat}
        table.append(row)
    fb_path.write_text(json.dumps(fb, ensure_ascii=False, indent=1))
    (ROOT / "logs" / "r5_rounds_table.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))
    import statistics as st
    scores = [fb[nm]["score"] for nm in plan]
    print(f"finalize: {len(table)} ws, final_best updated; mean best score {st.mean(scores):.4f}")
    for r in table:
        print(r["ws"], " ".join(f"{r[v]:.4f}" if r[v] else "  -  " for v in ("v0", "v1", "v2", "v3", "v4", "v5")))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"plan": cmd_plan, "precompile": cmd_precompile,
     "sweep": lambda: cmd_sweep(sys.argv[2]), "merge_sweep": cmd_merge_sweep,
     "run": lambda: cmd_run(sys.argv[2]),
     "freeze": cmd_freeze, "finalize": cmd_finalize}[cmd]()
