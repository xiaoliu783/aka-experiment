"""v2: restore v0 winner — 2D-grid (blockIdx.y=row) thread-per-element CUDA kernel.
v1 grid-stride template regressed (43.3us vs v0 35.8us harness). dps style.
"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = ("void swiglu_bwd(const torch::Tensor& gy, const torch::Tensor& gate,"
        " const torch::Tensor& up, torch::Tensor& out);")

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

__global__ void swiglu_bwd_k(const c10::BFloat16* __restrict__ gy,
                             const c10::BFloat16* __restrict__ gate,
                             const c10::BFloat16* __restrict__ up,
                             c10::BFloat16* __restrict__ out, int F) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (f >= F) return;
    const long in_off = (long)row * F + f;
    const long out_off = (long)row * 2 * F + f;
    const float gyv = float(gy[in_off]);
    const float g = float(gate[in_off]);
    const float u = float(up[in_off]);
    const float sig = 1.f / (1.f + expf(-g));
    out[out_off] = c10::BFloat16(gyv * u * sig * (1.f + g * (1.f - sig)));
    out[out_off + F] = c10::BFloat16(gyv * g * sig);
}

void swiglu_bwd(const torch::Tensor& gy, const torch::Tensor& gate,
                const torch::Tensor& up, torch::Tensor& out) {
    const int F = gy.size(-1);
    const long rows = gy.numel() / F;
    dim3 grid((F + 255) / 256, rows);
    swiglu_bwd_k<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const c10::BFloat16*>(gy.data_ptr()),
        static_cast<const c10::BFloat16*>(gate.data_ptr()),
        static_cast<const c10::BFloat16*>(up.data_ptr()),
        static_cast<c10::BFloat16*>(out.data_ptr()), F);
}
"""

_mod = load_inline(name="cpm9g_swiglu_bwd_v0", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["swiglu_bwd"], extra_cuda_cflags=["-O3"], verbose=False)

# destination-passing style: run(gy, gate, up, out)
run = _mod.swiglu_bwd
