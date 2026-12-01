"""v3: revert to v1 scalar kernel (probe: scalar 595 GB/s > ILP4 582 > aten
579 for 1R+1W), keep v2 zero-overhead call path."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = ("void scale_out(const torch::Tensor& grad, double scale,"
        " torch::Tensor& out);")

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void scale_k(const float* __restrict__ g, float s,
                        float* __restrict__ o, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = g[i] * s;
}

void scale_out(const torch::Tensor& grad, double scale, torch::Tensor& out) {
    const long n = out.numel();
    scale_k<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const float*>(grad.data_ptr()), (float)scale,
        static_cast<float*>(out.data_ptr()), n);
}
"""

_mod = load_inline(name="cpm9g_grad_scale_v3", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["scale_out"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.scale_out
