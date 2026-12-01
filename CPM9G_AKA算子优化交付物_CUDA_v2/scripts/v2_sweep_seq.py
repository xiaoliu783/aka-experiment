#!/usr/bin/env python3
"""v2 offline config sweep for SEQ (row-based) op families:
rmsnorm_bwd, swiglu_bwd, resid_rmsnorm.

Variant space per family:
  - rows_per_block / block size (row-parallelism granularity)
  - bf16 vector width for loads/stores (scalar bf16 vs __nv_bfloat162)

Usage: v2_sweep_seq.py --family resid_rmsnorm --r 256 --h 4096 --gpu 0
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
#include <c10/util/BFloat16.h>
#include <cuda_bf16.h>
"""


def gen_resid_rmsnorm(variants):
    """block-per-row fused add+rmsnorm; vary BLOCK and CHUNK loop unroll."""
    src = CU_HEAD
    for block in variants:
        tag = f"rr_b{block}"
        src += f"""
__global__ void {tag}_k(const __nv_bfloat16* __restrict__ x,
                        const __nv_bfloat16* __restrict__ r,
                        const __nv_bfloat16* __restrict__ w,
                        float eps, __nv_bfloat16* __restrict__ normed,
                        __nv_bfloat16* __restrict__ sum_out, int H) {{
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[{block}];
    float acc = 0.f;
    // pass 1: sum-of-squares
    for (int i = tid; i < H; i += {block}) {{
        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);
        acc += s * s;
    }}
    red[tid] = acc;
    __syncthreads();
    for (int off = {block} / 2; off > 0; off >>= 1) {{
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }}
    const float inv = rsqrtf(red[0] / (float)H + eps);
    // pass 2: write (recompute add; saves a register buffer)
    for (int i = tid; i < H; i += {block}) {{
        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);
        sum_out[base + i] = __float2bfloat16(s);
        normed[base + i] = __float2bfloat16(s * inv * __bfloat162float(w[i]));
    }}
}}
"""
    return src


def gen_resid_rmsnorm_cpp(variants):
    decls = []
    defs = []
    for block in variants:
        tag = f"rr_b{block}"
        decls.append(f"void {tag}(const torch::Tensor& x, const torch::Tensor& r,"
                     " const torch::Tensor& w, double eps,"
                     " torch::Tensor& normed, torch::Tensor& sum_out);")
        defs.append(f"""
void {tag}(const torch::Tensor& x, const torch::Tensor& r,
           const torch::Tensor& w, double eps,
           torch::Tensor& normed, torch::Tensor& sum_out) {{
    const int H = x.size(-1);
    const long rows = x.numel() / H;
    {tag}_k<<<rows, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)r.data_ptr(),
        (const __nv_bfloat16*)w.data_ptr(), (float)eps,
        (__nv_bfloat16*)normed.data_ptr(), (__nv_bfloat16*)sum_out.data_ptr(), H);
}}
""")
    return "\n".join(decls), "\n".join(defs)


def gen_swiglu_bwd(variants):
    """thread-per-element over packed out; vary block + vec (elems per thread)."""
    src = CU_HEAD
    for vec, block in variants:
        tag = f"sw_v{vec}_b{block}"
        src += f"""
__global__ void {tag}_k(const __nv_bfloat16* __restrict__ gy,
                        const __nv_bfloat16* __restrict__ gate,
                        const __nv_bfloat16* __restrict__ up,
                        __nv_bfloat16* __restrict__ out, int R, int F) {{
    const long total = (long)R * F;
    for (long base = ((long)blockIdx.x * {block}) * {vec} + threadIdx.x;
         base < total; base += (long)gridDim.x * {block} * {vec}) {{
        #pragma unroll
        for (int k = 0; k < {vec}; ++k) {{
            const long idx = base + (long)k * {block};
            if (idx >= total) break;
            const int row = (int)(idx / F);
            const int f = (int)(idx % F);
            const float gyv = __bfloat162float(gy[idx]);
            const float g = __bfloat162float(gate[idx]);
            const float u = __bfloat162float(up[idx]);
            const float sig = 1.f / (1.f + expf(-g));
            const long oo = (long)row * 2 * F + f;
            out[oo] = __float2bfloat16(gyv * u * sig * (1.f + g * (1.f - sig)));
            out[oo + F] = __float2bfloat16(gyv * g * sig);
        }}
    }}
}}
"""
    return src


def gen_swiglu_bwd_cpp(variants):
    decls, defs = [], []
    for vec, block in variants:
        tag = f"sw_v{vec}_b{block}"
        decls.append(f"void {tag}(const torch::Tensor& gy, const torch::Tensor& gate,"
                     " const torch::Tensor& up, torch::Tensor& out);")
        defs.append(f"""
void {tag}(const torch::Tensor& gy, const torch::Tensor& gate,
           const torch::Tensor& up, torch::Tensor& out) {{
    const int F = gy.size(-1);
    const long R = gy.numel() / F;
    const long total = R * F;
    const long chunk = {block} * {vec};
    long grid = (total + chunk - 1) / chunk;
    const long maxgrid = 65535L * 16;
    if (grid > maxgrid) grid = maxgrid;
    {tag}_k<<<grid, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)gate.data_ptr(),
        (const __nv_bfloat16*)up.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        (int)R, F);
}}
""")
    return "\n".join(decls), "\n".join(defs)


def gen_rmsnorm_bwd(variants):
    """block-per-row; vary block; wgrad via atomicAdd fp32."""
    src = CU_HEAD
    for block in variants:
        tag = f"rmb_b{block}"
        src += f"""
__global__ void {tag}_k(const __nv_bfloat16* __restrict__ gy,
                        const __nv_bfloat16* __restrict__ xn,
                        const __nv_bfloat16* __restrict__ rstd,
                        const __nv_bfloat16* __restrict__ w,
                        __nv_bfloat16* __restrict__ dgrad,
                        float* __restrict__ wgrad_f32, int H) {{
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[{block}];
    float acc = 0.f;
    for (int i = tid; i < H; i += {block}) {{
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(xn[base + i]);
        acc += xv * gyw;
    }}
    red[tid] = acc;
    __syncthreads();
    for (int off = {block} / 2; off > 0; off >>= 1) {{
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }}
    const float mean = red[0] / (float)H;
    const float rs = __bfloat162float(rstd[row]);
    for (int i = tid; i < H; i += {block}) {{
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(xn[base + i]);
        dgrad[base + i] = __float2bfloat16(rs * (gyw - xv * mean));
        atomicAdd(&wgrad_f32[i], xv * __bfloat162float(gy[base + i]));
    }}
}}
"""
    return src


def gen_rmsnorm_bwd_cpp(variants):
    decls, defs = [], []
    for block in variants:
        tag = f"rmb_b{block}"
        decls.append(f"void {tag}(const torch::Tensor& gy, const torch::Tensor& xn,"
                     " const torch::Tensor& rstd, const torch::Tensor& w,"
                     " torch::Tensor& dgrad, torch::Tensor& wgrad_f32);")
        defs.append(f"""
void {tag}(const torch::Tensor& gy, const torch::Tensor& xn,
           const torch::Tensor& rstd, const torch::Tensor& w,
           torch::Tensor& dgrad, torch::Tensor& wgrad_f32) {{
    const int H = gy.size(-1);
    const long rows = gy.numel() / H;
    {tag}_k<<<rows, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)xn.data_ptr(),
        (const __nv_bfloat16*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
        (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);
}}
""")
    return "\n".join(decls), "\n".join(defs)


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
    ap.add_argument("--family", required=True,
                    choices=["rmsnorm_bwd", "swiglu_bwd", "resid_rmsnorm"])
    ap.add_argument("--r", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--blocks", default="128,256,512,1024")
    ap.add_argument("--vecs", default="1,2,4")  # swiglu only
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    R, H = args.r, args.h
    dev = "cuda"
    if args.family == "resid_rmsnorm":
        variants = [int(b) for b in args.blocks.split(",")]
        cu = gen_resid_rmsnorm(variants)
        decls, defs = gen_resid_rmsnorm_cpp(variants)
        names = [f"rr_b{b}" for b in variants]
        cu += defs
        mod = load_inline(name=f"v2_sweep_rr_{R}x{H}", cpp_sources=decls,
                          cuda_sources=cu, functions=names,
                          extra_cuda_cflags=["-O3"], verbose=False)
        x = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        r = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        w = torch.randn(H, dtype=torch.bfloat16, device=dev)
        normed = torch.empty_like(x)
        sum_out = torch.empty_like(x)
        rows = []
        for name in names:
            us = bench(getattr(mod, name), (x, r, w, 1e-5, normed, sum_out))
            rows.append((us, name))
    elif args.family == "swiglu_bwd":
        variants = [(int(v), int(b)) for v in args.vecs.split(",")
                    for b in args.blocks.split(",")]
        cu = gen_swiglu_bwd(variants)
        decls, defs = gen_swiglu_bwd_cpp(variants)
        names = [f"sw_v{v}_b{b}" for v, b in variants]
        cu += defs
        mod = load_inline(name=f"v2_sweep_sw_{R}x{H}", cpp_sources=decls,
                          cuda_sources=cu, functions=names,
                          extra_cuda_cflags=["-O3"], verbose=False)
        gy = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        gate = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        up = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        out = torch.empty(R, 1, 2 * H, dtype=torch.bfloat16, device=dev)
        rows = []
        for name in names:
            us = bench(getattr(mod, name), (gy, gate, up, out))
            rows.append((us, name))
    else:  # rmsnorm_bwd
        variants = [int(b) for b in args.blocks.split(",")]
        cu = gen_rmsnorm_bwd(variants)
        decls, defs = gen_rmsnorm_bwd_cpp(variants)
        names = [f"rmb_b{b}" for b in variants]
        cu += defs
        mod = load_inline(name=f"v2_sweep_rmb_{R}x{H}", cpp_sources=decls,
                          cuda_sources=cu, functions=names,
                          extra_cuda_cflags=["-O3"], verbose=False)
        gy = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        xn = torch.randn(R, 1, H, dtype=torch.bfloat16, device=dev)
        rstd = torch.rand(R, 1, 1, dtype=torch.bfloat16, device=dev) + 0.5
        w = torch.randn(H, dtype=torch.bfloat16, device=dev)
        dgrad = torch.empty_like(gy)
        wgrad_f32 = torch.empty(H, dtype=torch.float32, device=dev)
        rows = []
        for name in names:
            us = bench(getattr(mod, name), (gy, xn, rstd, w, dgrad, wgrad_f32))
            rows.append((us, name))

    rows.sort()
    print(f"family={args.family} R={R} H={H}  (us per call, sorted)")
    for us, name in rows:
        print(f"  {name:16s} {us:9.2f} us")
    print(f"BEST: {rows[0][1]} {rows[0][0]:.2f} us")


if __name__ == "__main__":
    main()
