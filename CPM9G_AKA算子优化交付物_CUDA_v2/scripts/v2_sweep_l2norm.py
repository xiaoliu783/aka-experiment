#!/usr/bin/env python3
"""v2 offline config sweep for grad_l2norm (two-stage sum-of-squares reduction).

Structure (matches exp2 kernel): NB blocks each reduce a chunk to a partial,
then a second launch reduces partials -> scalar; output = sqrt(total).
Per-shape specialization space: BLOCK threads x NB blocks x VEC elems/thread.
Small-n path: single block single launch.

Usage: v2_sweep_l2norm.py --n 122572800 --gpu 0
"""
import argparse
import os
import time

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402

CU_HEAD = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

template <int BLOCK>
__device__ __forceinline__ float bred(float acc) {
    __shared__ float sm[BLOCK];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    return sm[0];
}
"""


def gen_l2(variants):
    src = CU_HEAD
    for block, nb, vec in variants:
        tag = f"l2_b{block}_nb{nb}_v{vec}"
        src += f"""
__global__ void {tag}_p1(const float* __restrict__ x,
                         float* __restrict__ parts, long n) {{
    float acc = 0.f;
    const long stride = (long){nb} * {block} * {vec};
    for (long base = ((long)blockIdx.x * {block}) * {vec} + threadIdx.x;
         base < n; base += stride) {{
        #pragma unroll
        for (int k = 0; k < {vec}; ++k) {{
            const long i = base + (long)k * {block};
            if (i < n) {{ float v = x[i]; acc += v * v; }}
        }}
    }}
    acc = bred<{block}>(acc);
    if (threadIdx.x == 0) parts[blockIdx.x] = acc;
}}

__global__ void {tag}_p2(const float* __restrict__ parts,
                         float* __restrict__ out, int np) {{
    float acc = 0.f;
    for (int i = threadIdx.x; i < np; i += {block}) acc += parts[i];
    acc = bred<{block}>(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(acc);
}}

void {tag}(const torch::Tensor& x, torch::Tensor& parts, torch::Tensor& out) {{
    const long n = x.numel();
    auto st = c10::cuda::getCurrentCUDAStream();
    {tag}_p1<<<{nb}, {block}, 0, st>>>(x.data_ptr<float>(), parts.data_ptr<float>(), n);
    {tag}_p2<<<1, {block}, 0, st>>>(parts.data_ptr<float>(), out.data_ptr<float>(), {nb});
}}
"""
    return src


def bench(fn, args, warmup=10, iters=50):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    n = args.n

    if n <= 262144:
        # small path: single block, vary BLOCK only
        variants = [(b, 1, max(1, (n + b - 1) // b)) for b in (128, 256, 512, 1024)]
    else:
        variants = []
        for b in (256, 512, 1024):
            for nb in (512, 1024, 2048, 4096, 8192):
                for v in (1, 4):
                    variants.append((b, nb, v))
    cu = gen_l2(variants)
    names = [f"l2_b{b}_nb{nb}_v{v}" for b, nb, v in variants]
    decls = "\n".join(f"void {t}(const torch::Tensor& x, torch::Tensor& parts,"
                      " torch::Tensor& out);" for t in names)
    mod = load_inline(name=f"v2_sweep_l2_{n}", cpp_sources=decls, cuda_sources=cu,
                      functions=names, extra_cuda_cflags=["-O3"], verbose=False)
    x = torch.randn(n, dtype=torch.float32, device="cuda")
    maxnb = max(nb for _, nb, _ in variants)
    parts = torch.empty(maxnb, dtype=torch.float32, device="cuda")
    out = torch.empty(1, dtype=torch.float32, device="cuda")
    ref = x.norm()
    rows = []
    for (b, nb, v), name in zip(variants, names):
        fn = getattr(mod, name)
        us = bench(fn, (x, parts, out))
        err = abs(out.item() - ref.item())
        rows.append((us, b, nb, v, err))
    rows.sort()
    print(f"l2norm N={n}  (us per call, sorted)")
    for us, b, nb, v, err in rows[:8]:
        print(f"  block={b:5d} nb={nb:5d} vec={v}  {us:9.2f} us  err={err:.2e}")
    print(f"BEST: block={rows[0][1]} nb={rows[0][2]} vec={rows[0][3]} {rows[0][0]:.2f} us")


if __name__ == "__main__":
    main()
