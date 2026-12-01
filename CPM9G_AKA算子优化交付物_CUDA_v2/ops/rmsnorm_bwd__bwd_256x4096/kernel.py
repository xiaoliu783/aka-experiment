"""v2_rmsnorm_bwd_bwd_256_4096_v1: rmsnorm_bwd block=512 vec=1 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void rmb_run(const torch::Tensor& gy, const torch::Tensor& xn, const torch::Tensor& rstd, const torch::Tensor& w, torch::Tensor& dgrad, torch::Tensor& wgrad_f32);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\n#include <cuda_bf16.h>\n\n__global__ void rmb_k(const __nv_bfloat16* __restrict__ gy,\n                      const __nv_bfloat16* __restrict__ xn,\n                      const __nv_bfloat16* __restrict__ rstd,\n                      const __nv_bfloat16* __restrict__ w,\n                      __nv_bfloat16* __restrict__ dgrad,\n                      float* __restrict__ wgrad_f32, int H) {\n    const int row = blockIdx.x;\n    const long base = (long)row * H;\n    const int tid = threadIdx.x;\n    __shared__ float red[512];\n    float acc = 0.f;\n    for (int i = tid; i < H; i += 512) {\n        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);\n        float xv = __bfloat162float(xn[base + i]);\n        acc += xv * gyw;\n    }\n    red[tid] = acc;\n    __syncthreads();\n    for (int off = 512 / 2; off > 0; off >>= 1) {\n        if (tid < off) red[tid] += red[tid + off];\n        __syncthreads();\n    }\n    const float mean = red[0] / (float)H;\n    const float rs = __bfloat162float(rstd[row]);\n    for (int i = tid; i < H; i += 512) {\n        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);\n        float xv = __bfloat162float(xn[base + i]);\n        dgrad[base + i] = __float2bfloat16(rs * (gyw - xv * mean));\n        atomicAdd(&wgrad_f32[i], xv * __bfloat162float(gy[base + i]));\n    }\n}\n\nvoid rmb_run(const torch::Tensor& gy, const torch::Tensor& xn,\n             const torch::Tensor& rstd, const torch::Tensor& w,\n             torch::Tensor& dgrad, torch::Tensor& wgrad_f32) {\n    const int H = gy.size(-1);\n    const long rows = gy.numel() / H;\n    rmb_k<<<rows, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(\n        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)xn.data_ptr(),\n        (const __nv_bfloat16*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),\n        (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);\n}\n'

_mod = load_inline(name="v2_rmsnorm_bwd_bwd_256_4096_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["rmb_run"], extra_cuda_cflags=["-O3"], verbose=False)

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
    _mod.rmb_run(gy, xn, rstd, norm_weight, dgrad, wgrad_f32)
    wgrad.copy_(wgrad_f32)
    return dgrad, wgrad
