#!/usr/bin/env python3
"""v2 offline config sweep for FLAT elementwise op families.

Benchmarks parameterized CUDA template variants directly on one real shape
(much faster than the full ixbench harness), prints a ranked table, and can
write the winning config into a workspace's kernel.py.

Families: grad_add, grad_scale, param_copy_cast, sgd_update, grad_fill,
scale_sgd_bf16 (fused). All share the same elementwise structure: read 1-2
streams (+write 1-2), N flattened elements.

Usage:
  v2_sweep_flat.py --family grad_add --n 122572800 --gpu 0
  v2_sweep_flat.py --family grad_add --n 4096 --gpu 0 --write /path/to/ws/kernel.py --best-only
"""
import argparse
import os
import time

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402

# ---------------------------------------------------------------- template --
_CPP_TMPL = "void k{tag}({params});"

CU_COMMON = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

template <int VEC>
__device__ __forceinline__ long vbase(long block, long nthr) {
    return block * nthr * VEC;
}
"""

# Each variant: (tag, vec_width, block, iters_per_thread_style)
# kernel bodies generated per family below.

def gen_flat_family(family, vec, block):
    """Return CUDA source for one (family, vec, block) variant."""
    tag = f"{family}_v{vec}_b{block}"
    if family == "grad_add":
        decl = ("const float* __restrict__ a, const c10::BFloat16* __restrict__ b,"
                " float* __restrict__ o, long n")
        body = "o[i] = a[i] + float(b[i]);"
    elif family == "grad_scale":
        decl = "float* __restrict__ g, float s, long n"
        body = "g[i] *= s;"
    elif family == "param_copy_cast":
        decl = "const float* __restrict__ p, c10::BFloat16* __restrict__ o, long n"
        body = "o[i] = c10::BFloat16(p[i]);"
    elif family == "sgd_update":
        decl = ("float* __restrict__ p, const float* __restrict__ g,"
                " float lr, long n")
        body = "p[i] -= lr * g[i];"
    elif family == "grad_fill":
        decl = "float* __restrict__ o, float v, long n"
        body = "o[i] = v;"
    elif family == "scale_sgd_bf16":
        decl = ("const float* __restrict__ p, const float* __restrict__ g,"
                " float ls, float* __restrict__ mo, c10::BFloat16* __restrict__ bo,"
                " long n")
        body = ("float m = p[i] - ls * g[i]; mo[i] = m;"
                " bo[i] = c10::BFloat16(m);")
    else:
        raise ValueError(family)

    kernel = f"""
__global__ void {tag}_k({decl}) {{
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

void {tag}(const torch::Tensor& A, const torch::Tensor& B,
           double s1, double s2,
           torch::Tensor& O1, torch::Tensor& O2) {{
    const long n = O1.numel();
    const long need = (n + {(block)} * {vec} - 1) / ({block} * {vec});
    const long grid = need < 65535L * 16 ? need : 65535L * 16;
    auto stream = c10::cuda::getCurrentCUDAStream();
    {tag}_k<<<grid, {block}, 0, stream>>>({call_args}, n);
}}
"""
    return tag, kernel


CALL_ARGS = {
    "grad_add": "A.data_ptr<float>(), (const c10::BFloat16*)B.data_ptr(), O1.data_ptr<float>()",
    "grad_scale": "O1.data_ptr<float>(), (float)s1",
    "param_copy_cast": "A.data_ptr<float>(), (c10::BFloat16*)O1.data_ptr()",
    "sgd_update": "O1.data_ptr<float>(), GARG, (float)s1",
    "grad_fill": "O1.data_ptr<float>(), (float)s1",
    "scale_sgd_bf16": ("A.data_ptr<float>(), B.data_ptr<float>(), (float)(s1*s2),"
                       " O1.data_ptr<float>(), (c10::BFloat16*)O2.data_ptr()"),
}


def gen_family_cu(family, variants):
    """Full CU source with all variants."""
    src = CU_COMMON
    for vec, block in variants:
        tag = f"{family}_v{vec}_b{block}"
        if family == "grad_add":
            decl = ("const float* __restrict__ a, const c10::BFloat16* __restrict__ b,"
                    " float* __restrict__ o, long n")
            body = "o[i] = a[i] + float(b[i]);"
        elif family == "grad_scale":
            decl = "float* __restrict__ g, float s, long n"
            body = "g[i] *= s;"
        elif family == "param_copy_cast":
            decl = "const float* __restrict__ p, c10::BFloat16* __restrict__ o, long n"
            body = "o[i] = c10::BFloat16(p[i]);"
        elif family == "sgd_update":
            decl = ("float* __restrict__ p, const float* __restrict__ g,"
                    " float lr, long n")
            body = "p[i] -= lr * g[i];"
        elif family == "grad_fill":
            decl = "float* __restrict__ o, float v, long n"
            body = "o[i] = v;"
        elif family == "scale_sgd_bf16":
            decl = ("const float* __restrict__ p, const float* __restrict__ g,"
                    " float ls, float* __restrict__ mo,"
                    " c10::BFloat16* __restrict__ bo, long n")
            body = ("float m = p[i] - ls * g[i]; mo[i] = m;"
                    " bo[i] = c10::BFloat16(m);")
        src += f"""
__global__ void {tag}_k({decl}) {{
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
    return src


def gen_family_cpp(family, variants, n_launch):
    """Host wrappers: uniform signature (A, B, s1, s2, O1, O2) -> None."""
    decls, defs = [], []
    for vec, block in variants:
        tag = f"{family}_v{vec}_b{block}"
        decls.append(f"void {tag}(const torch::Tensor& A, const torch::Tensor& B,"
                     " double s1, double s2, torch::Tensor& O1, torch::Tensor& O2);")
        args = {
            "grad_add": "A.data_ptr<float>(), (const c10::BFloat16*)B.data_ptr(), O1.data_ptr<float>()",
            "grad_scale": "O1.data_ptr<float>(), (float)s1",
            "param_copy_cast": "A.data_ptr<float>(), (c10::BFloat16*)O1.data_ptr()",
            "sgd_update": "O1.data_ptr<float>(), B.data_ptr<float>(), (float)s1",
            "grad_fill": "O1.data_ptr<float>(), (float)s1",
            "scale_sgd_bf16": ("A.data_ptr<float>(), B.data_ptr<float>(),"
                               " (float)(s1*s2), O1.data_ptr<float>(),"
                               " (c10::BFloat16*)O2.data_ptr()"),
        }[family]
        defs.append(f"""
void {tag}(const torch::Tensor& A, const torch::Tensor& B,
           double s1, double s2, torch::Tensor& O1, torch::Tensor& O2) {{
    const long n = O1.numel();
    const long chunk = {block} * {vec};
    long grid = (n + chunk - 1) / chunk;
    const long maxgrid = 65535L * 16;
    if (grid > maxgrid) grid = maxgrid;
    {tag}_k<<<grid, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>({args}, n);
}}
""")
    return "\n".join(decls), "\n".join(defs)


def make_inputs(family, n, device):
    """Return (A, B, s1, s2, O1, O2) tensors for the family."""
    if family == "grad_add":
        A = torch.randn(n, dtype=torch.float32, device=device)
        B = torch.randn(n, dtype=torch.bfloat16, device=device)
        O1 = torch.empty_like(A)
        return A, B, 0.0, 0.0, O1, O1
    if family == "grad_scale":
        O1 = torch.randn(n, dtype=torch.float32, device=device)
        return O1, O1, 0.5, 0.0, O1, O1
    if family == "param_copy_cast":
        A = torch.randn(n, dtype=torch.float32, device=device)
        O1 = torch.empty(n, dtype=torch.bfloat16, device=device)
        return A, A, 0.0, 0.0, O1, O1
    if family == "sgd_update":
        O1 = torch.randn(n, dtype=torch.float32, device=device)
        B = torch.randn(n, dtype=torch.float32, device=device)
        return O1, B, 1e-5, 0.0, O1, O1
    if family == "grad_fill":
        O1 = torch.empty(n, dtype=torch.float32, device=device)
        return O1, O1, 0.0, 0.0, O1, O1
    if family == "scale_sgd_bf16":
        A = torch.randn(n, dtype=torch.float32, device=device)
        B = torch.randn(n, dtype=torch.float32, device=device)
        O1 = torch.empty_like(A)
        O2 = torch.empty(n, dtype=torch.bfloat16, device=device)
        return A, B, 0.1, 0.5, O1, O2
    raise ValueError(family)


def bench(fn, args, warmup=10, iters=50):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--vecs", default="1,2,4,8")
    ap.add_argument("--blocks", default="256,512,1024")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    variants = [(int(v), int(b))
                for v in args.vecs.split(",")
                for b in args.blocks.split(",")]
    decls, defs = gen_family_cpp(args.family, variants, args.n)
    cu = gen_family_cu(args.family, variants)
    cu += defs
    names = [f"{args.family}_v{v}_b{b}" for v, b in variants]
    mod = load_inline(name=f"v2_sweep_{args.family}_{args.n}",
                      cpp_sources=decls, cuda_sources=cu,
                      functions=names, extra_cuda_cflags=["-O3"], verbose=False)

    targs = make_inputs(args.family, args.n, "cuda")
    rows = []
    for (v, b), name in zip(variants, names):
        fn = getattr(mod, name)
        us = bench(fn, targs)
        rows.append((us, v, b))
    rows.sort()
    print(f"family={args.family} N={args.n}  (us per call, sorted)")
    for us, v, b in rows:
        print(f"  vec={v} block={b:5d}  {us:9.2f} us")
    print(f"BEST: vec={rows[0][1]} block={rows[0][2]} {rows[0][0]:.2f} us")


if __name__ == "__main__":
    main()
