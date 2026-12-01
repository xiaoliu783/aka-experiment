"""v2: restore v0 winner — scalar block=256 fused scale+sgd+bf16 kernel.
v1 grid-stride template regressed slightly (1.802 vs 1.843). dps style.
"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = ("void fused_ssb(const torch::Tensor& param, const torch::Tensor& grad,"
        " double lr, double scale, torch::Tensor& master_out,"
        " torch::Tensor& model_out);")

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

__global__ void ssb_k(const float* __restrict__ p,
                      const float* __restrict__ g,
                      float lr_s, float* __restrict__ mo,
                      c10::BFloat16* __restrict__ bo, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float m = p[i] - lr_s * g[i];
        mo[i] = m;
        bo[i] = c10::BFloat16(m);
    }
}

void fused_ssb(const torch::Tensor& param, const torch::Tensor& grad,
               double lr, double scale, torch::Tensor& master_out,
               torch::Tensor& model_out) {
    const long n = param.numel();
    ssb_k<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const float*>(param.data_ptr()),
        static_cast<const float*>(grad.data_ptr()),
        static_cast<float>(lr * scale),
        static_cast<float*>(master_out.data_ptr()),
        static_cast<c10::BFloat16*>(model_out.data_ptr()), n);
}
"""

_mod = load_inline(name="cpm9g_scale_sgd_bf16_v0", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["fused_ssb"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.fused_ssb
