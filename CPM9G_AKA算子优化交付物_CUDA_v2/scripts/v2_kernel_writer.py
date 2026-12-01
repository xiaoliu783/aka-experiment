#!/usr/bin/env python3
"""v2 kernel writer: bake a (vec, block) config into a single-shape kernel.py.

Templates mirror the sweep variants exactly so a recorded config produces the
identical kernel that won the offline sweep. run() signature is
destination-passing (matches solution.json destination_passing_style:true).

Usage:
  v2_kernel_writer.py --family grad_add --vec 1 --block 1024 --name cpm9g_grad_add_embed_v1 \
      --out /path/to/ops/grad_add__embed_29925x4096/kernel.py
"""
import argparse

CU_HEAD = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
"""

BODY = {
    "grad_add": ("const float* __restrict__ a, const c10::BFloat16* __restrict__ b,"
                 " float* __restrict__ o, long n",
                 "o[i] = a[i] + float(b[i]);"),
    "grad_scale": ("const float* __restrict__ g, float s, float* __restrict__ o, long n",
                   "o[i] = g[i] * s;"),
    "param_copy_cast": ("const float* __restrict__ p, c10::BFloat16* __restrict__ o, long n",
                        "o[i] = c10::BFloat16(p[i]);"),
    "sgd_update": ("const float* __restrict__ p, const float* __restrict__ g, float lr,"
                   " float* __restrict__ o, long n",
                   "o[i] = p[i] - lr * g[i];"),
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
    "scale_sgd_bf16": ("param.data_ptr<float>(), grad.data_ptr<float>(),"
                       " (float)(lr*scale), master_out.data_ptr<float>(),"
                       " (c10::BFloat16*)model_out.data_ptr()"),
}

PY_SIG = {
    "grad_add": ("void kfun(const torch::Tensor& main_grad, const torch::Tensor& grad,"
                 " torch::Tensor& out);", "run = _mod.kfun"),
    "grad_scale": ("void kfun(const torch::Tensor& grad, double scale, torch::Tensor& out);",
                   "run = _mod.kfun"),
    "param_copy_cast": ("void kfun(const torch::Tensor& param_fp32, torch::Tensor& out);",
                        "run = _mod.kfun"),
    "sgd_update": ("void kfun(const torch::Tensor& param, const torch::Tensor& grad,"
                   " double lr, torch::Tensor& out);", "run = _mod.kfun"),
    "grad_fill": ("void kfun(const torch::Tensor& buffer, double value, torch::Tensor& out);",
                  "run = _mod.kfun"),
    "scale_sgd_bf16": ("void kfun(const torch::Tensor& param, const torch::Tensor& grad,"
                       " double lr, double scale, torch::Tensor& master_out,"
                       " torch::Tensor& model_out);", "run = _mod.kfun"),
}

HOST_PARAMS = {
    "grad_add": "const torch::Tensor& main_grad, const torch::Tensor& grad, torch::Tensor& out",
    "grad_scale": "const torch::Tensor& grad, double scale, torch::Tensor& out",
    "param_copy_cast": "const torch::Tensor& param_fp32, torch::Tensor& out",
    "sgd_update": "const torch::Tensor& param, const torch::Tensor& grad, double lr, torch::Tensor& out",
    "grad_fill": "const torch::Tensor& buffer, double value, torch::Tensor& out",
    "scale_sgd_bf16": ("const torch::Tensor& param, const torch::Tensor& grad,"
                       " double lr, double scale, torch::Tensor& master_out,"
                       " torch::Tensor& model_out"),
}


def write_flat(family, vec, block, name):
    decl, body = BODY[family]
    kernel = f"""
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
    host_params = HOST_PARAMS[family]
    call_args = HOST_ARGS[family]
    host = f"""
void kfun({host_params}) {{
    const long n = out_numel;
    const long chunk = {block} * {vec};
    long grid = (n + chunk - 1) / chunk;
    const long maxgrid = 65535L * 16;
    if (grid > maxgrid) grid = maxgrid;
    kfun_k<<<grid, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>({call_args}, n);
}}
"""
    # out_numel differs per family: which tensor defines n
    n_src = {"grad_add": "out.numel()", "grad_scale": "out.numel()",
             "param_copy_cast": "out.numel()", "sgd_update": "out.numel()",
             "grad_fill": "out.numel()", "scale_sgd_bf16": "master_out.numel()"}[family]
    host = host.replace("out_numel", n_src)
    py_decl, py_run = PY_SIG[family]
    cu = CU_HEAD + kernel + host
    py = f'''"""{name}: {family} vec={vec} block={block} (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = {py_decl!r}

_CU = {cu!r}

_mod = load_inline(name="{name}", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["kfun"], extra_cuda_cflags=["-O3"], verbose=False)

{py_run}
'''
    return py


def write_l2norm(block, nb, vec, name):
    """Two-stage sum-of-squares reduction; small-n single-block when nb==1."""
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

__global__ void l2_p1(const float* __restrict__ x,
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

__global__ void l2_p2(const float* __restrict__ parts,
                      float* __restrict__ out, int np) {{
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
    l2_p1<<<{nb}, {block}, 0, st>>>(grad_flat.data_ptr<float>(),
                                    parts.data_ptr<float>(), n);
    l2_p2<<<1, {block}, 0, st>>>(parts.data_ptr<float>(),
                                 out.data_ptr<float>(), {nb});
}}
"""
    py = f'''"""{name}: grad_l2norm block={block} nb={nb} vec={vec} (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = "void l2_run(const torch::Tensor& grad_flat, torch::Tensor& out);"

_CU = {cu!r}

_mod = load_inline(name="{name}", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["l2_run"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.l2_run
'''
    return py


def write_seq(family, block, vec, name):
    """seq families: resid_rmsnorm / rmsnorm_bwd (block only), swiglu_bwd (vec+block)."""
    if family == "resid_rmsnorm":
        cu = CU_HEAD + r"""
#include <cuda_bf16.h>
""" + f"""
__global__ void rr_k(const __nv_bfloat16* __restrict__ x,
                     const __nv_bfloat16* __restrict__ r,
                     const __nv_bfloat16* __restrict__ w,
                     float eps, __nv_bfloat16* __restrict__ normed,
                     __nv_bfloat16* __restrict__ sum_out, int H) {{
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[{block}];
    float acc = 0.f;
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
    for (int i = tid; i < H; i += {block}) {{
        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);
        sum_out[base + i] = __float2bfloat16(s);
        normed[base + i] = __float2bfloat16(s * inv * __bfloat162float(w[i]));
    }}
}}

void rr_run(const torch::Tensor& x, const torch::Tensor& r,
            const torch::Tensor& w, double eps,
            torch::Tensor& normed, torch::Tensor& sum_out) {{
    const int H = x.size(-1);
    const long rows = x.numel() / H;
    rr_k<<<rows, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)r.data_ptr(),
        (const __nv_bfloat16*)w.data_ptr(), (float)eps,
        (__nv_bfloat16*)normed.data_ptr(), (__nv_bfloat16*)sum_out.data_ptr(), H);
}}
"""
        py_decl = ("void rr_run(const torch::Tensor& x, const torch::Tensor& r,"
                   " const torch::Tensor& w, double eps, torch::Tensor& normed,"
                   " torch::Tensor& sum_out);")
        fn = "rr_run"
    elif family == "rmsnorm_bwd":
        cu = CU_HEAD + r"""
#include <cuda_bf16.h>
""" + f"""
__global__ void rmb_k(const __nv_bfloat16* __restrict__ gy,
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

void rmb_run(const torch::Tensor& gy, const torch::Tensor& xn,
             const torch::Tensor& rstd, const torch::Tensor& w,
             torch::Tensor& dgrad, torch::Tensor& wgrad_f32) {{
    const int H = gy.size(-1);
    const long rows = gy.numel() / H;
    rmb_k<<<rows, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)xn.data_ptr(),
        (const __nv_bfloat16*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
        (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);
}}
"""
        py_decl = ("void rmb_run(const torch::Tensor& gy, const torch::Tensor& xn,"
                   " const torch::Tensor& rstd, const torch::Tensor& w,"
                   " torch::Tensor& dgrad, torch::Tensor& wgrad_f32);")
        fn = "rmb_run"
    elif family == "swiglu_bwd":
        cu = CU_HEAD + r"""
#include <cuda_bf16.h>
""" + f"""
__global__ void sw_k(const __nv_bfloat16* __restrict__ gy,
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

void sw_run(const torch::Tensor& gy, const torch::Tensor& gate,
            const torch::Tensor& up, torch::Tensor& out) {{
    const int F = gy.size(-1);
    const long R = gy.numel() / F;
    const long total = R * F;
    const long chunk = {block} * {vec};
    long grid = (total + chunk - 1) / chunk;
    const long maxgrid = 65535L * 16;
    if (grid > maxgrid) grid = maxgrid;
    sw_k<<<grid, {block}, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)gate.data_ptr(),
        (const __nv_bfloat16*)up.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        (int)R, F);
}}
"""
        py_decl = ("void sw_run(const torch::Tensor& gy, const torch::Tensor& gate,"
                   " const torch::Tensor& up, torch::Tensor& out);")
        fn = "sw_run"
    else:
        raise ValueError(family)

    tail = ""
    if family == "rmsnorm_bwd":
        tail = '''
_SCRATCH = {}


def run(gy, xn, rstd, norm_weight, dgrad, wgrad):
    """destination-passing: evaluator pre-allocates dgrad [R,1,H] and wgrad [H]."""
    H = gy.size(-1)
    key = (H, gy.device.index)
    wgrad_f32 = _SCRATCH.get(key)
    if wgrad_f32 is None:
        wgrad_f32 = torch.empty(H, dtype=torch.float32, device=gy.device)
        _SCRATCH[key] = wgrad_f32
    wgrad_f32.zero_()
    _mod.FN(gy, xn, rstd, norm_weight, dgrad, wgrad_f32)
    wgrad.copy_(wgrad_f32)
    return dgrad, wgrad
'''.replace("FN", fn)
    else:
        tail = f"\nrun = _mod.{fn}\n"

    py = f'''"""{name}: {family} block={block}{' vec='+str(vec) if vec else ''} (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = {py_decl!r}

_CU = {cu!r}

_mod = load_inline(name="{name}", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["{fn}"], extra_cuda_cflags=["-O3"], verbose=False)
''' + tail
    return py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True,
                    choices=list(BODY.keys()) +
                            ["grad_l2norm", "resid_rmsnorm", "rmsnorm_bwd", "swiglu_bwd"])
    ap.add_argument("--vec", type=int, default=1)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--nb", type=int, default=0)   # grad_l2norm only
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.family == "grad_l2norm":
        src = write_l2norm(args.block, args.nb, args.vec, args.name)
    elif args.family in ("resid_rmsnorm", "rmsnorm_bwd", "swiglu_bwd"):
        src = write_seq(args.family, args.block, args.vec, args.name)
    else:
        src = write_flat(args.family, args.vec, args.block, args.name)
    open(args.out, "w").write(src)
    print(f"wrote {args.out}  ({args.family} vec={args.vec} block={args.block} nb={args.nb})")


if __name__ == "__main__":
    main()
