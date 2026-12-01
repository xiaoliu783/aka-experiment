"""v3: ILP4 fill — 4 scalar stores per thread (block 256, n covered in
chunks of 1024). Write-only streams behave differently from read-dominated
ones on ivcore11: scalar-1T 315 GB/s, float4 662, ILP4 674 (aten fill_ 664).
Streaming-store intrinsics (__stcs/__stwt) do not exist for float on this
target. int64 index keeps the 2.19B-elem production flat buffer usable."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = "void fill_out(const torch::Tensor& buffer, double value, torch::Tensor& out);"

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void fill_k(float* __restrict__ o, float value, long n) {
    const long base = ((long)blockIdx.x * blockDim.x) * 4 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const long i = base + (long)k * blockDim.x;
        if (i < n) o[i] = value;
    }
}

void fill_out(const torch::Tensor& buffer, double value, torch::Tensor& out) {
    const long n = out.numel();
    fill_k<<<(n + 1023) / 1024, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<float*>(out.data_ptr()), (float)value, n);
}
"""

_mod = load_inline(name="cpm9g_grad_fill_v3", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["fill_out"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.fill_out
