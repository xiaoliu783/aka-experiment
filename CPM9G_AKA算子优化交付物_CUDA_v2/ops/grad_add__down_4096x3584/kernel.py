"""v3: revert to v1 scalar kernel (best measured; probes: scalar 685 GB/s >
ILP4 668 > ILP8 658 > float4 597 > bf16x8 356 > aten 667 for 2R+1W), keep
the v2 zero-overhead call path (run = pybind alias)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = ("void add_out(const torch::Tensor& main_grad, const torch::Tensor& grad,"
        " torch::Tensor& out);")

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

__global__ void add_k(const float* __restrict__ a,
                      const c10::BFloat16* __restrict__ b,
                      float* __restrict__ o, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] + float(b[i]);
}

void add_out(const torch::Tensor& main_grad, const torch::Tensor& grad,
             torch::Tensor& out) {
    const long n = out.numel();
    add_k<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const float*>(main_grad.data_ptr()),
        static_cast<const c10::BFloat16*>(grad.data_ptr()),
        static_cast<float*>(out.data_ptr()), n);
}
"""

_mod = load_inline(name="cpm9g_grad_add_v3", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["add_out"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.add_out
