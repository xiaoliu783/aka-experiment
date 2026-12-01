"""v3: ILP4 cast-copy — 4 scalar fp32->bf16 conversions per thread. Probe on
ivcore11 (122M elems): scalar-1T 978 GB/s, ILP4 1179 (aten copy_ 1176);
write-heavy path needs ILP, plain float4/vec intrinsics don't help here."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = "void copy_out(const torch::Tensor& src_fp32, torch::Tensor& dst_bf16);"

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

__global__ void copy_k(const float* __restrict__ s,
                       c10::BFloat16* __restrict__ d, long n) {
    const long base = ((long)blockIdx.x * blockDim.x) * 4 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const long i = base + (long)k * blockDim.x;
        if (i < n) d[i] = c10::BFloat16(s[i]);
    }
}

void copy_out(const torch::Tensor& src_fp32, torch::Tensor& dst_bf16) {
    const long n = dst_bf16.numel();
    copy_k<<<(n + 1023) / 1024, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const float*>(src_fp32.data_ptr()),
        static_cast<c10::BFloat16*>(dst_bf16.data_ptr()), n);
}
"""

_mod = load_inline(name="cpm9g_param_copy_cast_v3", cpp_sources=_CPP,
                   cuda_sources=_CU, functions=["copy_out"],
                   extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.copy_out
