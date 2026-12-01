"""v2_resid_rmsnorm_seq256_h4096_v1: resid_rmsnorm block=512 vec=1 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void rr_run(const torch::Tensor& x, const torch::Tensor& r, const torch::Tensor& w, double eps, torch::Tensor& normed, torch::Tensor& sum_out);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\n#include <cuda_bf16.h>\n\n__global__ void rr_k(const __nv_bfloat16* __restrict__ x,\n                     const __nv_bfloat16* __restrict__ r,\n                     const __nv_bfloat16* __restrict__ w,\n                     float eps, __nv_bfloat16* __restrict__ normed,\n                     __nv_bfloat16* __restrict__ sum_out, int H) {\n    const int row = blockIdx.x;\n    const long base = (long)row * H;\n    const int tid = threadIdx.x;\n    __shared__ float red[512];\n    float acc = 0.f;\n    for (int i = tid; i < H; i += 512) {\n        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);\n        acc += s * s;\n    }\n    red[tid] = acc;\n    __syncthreads();\n    for (int off = 512 / 2; off > 0; off >>= 1) {\n        if (tid < off) red[tid] += red[tid + off];\n        __syncthreads();\n    }\n    const float inv = rsqrtf(red[0] / (float)H + eps);\n    for (int i = tid; i < H; i += 512) {\n        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);\n        sum_out[base + i] = __float2bfloat16(s);\n        normed[base + i] = __float2bfloat16(s * inv * __bfloat162float(w[i]));\n    }\n}\n\nvoid rr_run(const torch::Tensor& x, const torch::Tensor& r,\n            const torch::Tensor& w, double eps,\n            torch::Tensor& normed, torch::Tensor& sum_out) {\n    const int H = x.size(-1);\n    const long rows = x.numel() / H;\n    rr_k<<<rows, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(\n        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)r.data_ptr(),\n        (const __nv_bfloat16*)w.data_ptr(), (float)eps,\n        (__nv_bfloat16*)normed.data_ptr(), (__nv_bfloat16*)sum_out.data_ptr(), H);\n}\n'

_mod = load_inline(name="v2_resid_rmsnorm_seq256_h4096_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["rr_run"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.rr_run
