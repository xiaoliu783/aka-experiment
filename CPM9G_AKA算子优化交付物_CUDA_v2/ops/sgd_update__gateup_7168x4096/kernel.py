"""v3: revert to v1 scalar kernel (2R+1W read-dominated: probe showed scalar
beats ILP/vector for add, same structure), keep v2 zero-overhead call path."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = ("void sgd_out(const torch::Tensor& param, const torch::Tensor& grad,"
        " double lr, torch::Tensor& out);")

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void sgd_k(const float* __restrict__ p, const float* __restrict__ g,
                      float lr, float* __restrict__ o, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = p[i] - lr * g[i];
}

void sgd_out(const torch::Tensor& param, const torch::Tensor& grad, double lr,
             torch::Tensor& out) {
    const long n = out.numel();
    sgd_k<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const float*>(param.data_ptr()),
        static_cast<const float*>(grad.data_ptr()), (float)lr,
        static_cast<float*>(out.data_ptr()), n);
}
"""

_mod = load_inline(name="cpm9g_sgd_update_v3", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["sgd_out"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.sgd_out
