"""v4: v3 + small-n path widened to 1024 threads (norm_4096: 256 threads x
16 iters -> 1024 x 4; single launch unchanged). v3 base: size-adaptive grid.

v2 (1.477x) fixed v1's two problems (2 launches for tiny n; unbounded
n/256 blocks + O(blocks) final loop for large n) with fixed 4096 blocks.
Block-count probe on ivcore11 (two-kernel total, vs aten vector_norm):
  n=4.19M  : b1024 30us  b2048 33  b4096 41  b8192 59  | aten 49us
  n=29.4M  : b1024 203us b2048 203 b4096 198 b8192 202 | aten 369us
  n=122.6M : b1024 762us b2048 771 b4096 765 b8192 752 | aten 1389us
=> blocks = clamp(n/8192, 1024, 8192) wins at every size. Small-n path
unchanged: n <= 262144 -> single block, single launch.
"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = "void l2_out(const torch::Tensor& grad_flat, torch::Tensor& out);"

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float acc) {
    __shared__ float sm[BLOCK];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    return sm[0];
}

__global__ void l2_small_k(const float* __restrict__ x,
                           float* __restrict__ out, long n) {
    float acc = 0.f;
    for (long i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        acc += v * v;
    }
    float total = block_reduce_sum<1024>(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(total);
}

__global__ void sqsum_gs_k(const float* __restrict__ x,
                           float* __restrict__ part, long n) {
    float acc = 0.f;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        float v = x[i];
        acc += v * v;
    }
    float total = block_reduce_sum<256>(acc);
    if (threadIdx.x == 0) part[blockIdx.x] = total;
}

__global__ void final_k(const float* __restrict__ part,
                        float* __restrict__ out, long npart) {
    float acc = 0.f;
    for (long i = threadIdx.x; i < npart; i += blockDim.x) acc += part[i];
    float total = block_reduce_sum<256>(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(total);
}

void l2_out(const torch::Tensor& grad_flat, torch::Tensor& out) {
    const long n = grad_flat.numel();
    const float* xp = static_cast<const float*>(grad_flat.data_ptr());
    float* op = static_cast<float*>(out.data_ptr());
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (n <= 262144) {
        l2_small_k<<<1, 1024, 0, stream>>>(xp, op, n);
        return;
    }
    long blocks = n / 8192;
    if (blocks < 1024) blocks = 1024;
    if (blocks > 8192) blocks = 8192;
    static torch::Tensor part;
    if (!part.defined()) part = torch::empty({8192}, grad_flat.options());
    sqsum_gs_k<<<blocks, 256, 0, stream>>>(xp, part.data_ptr<float>(), n);
    final_k<<<1, 256, 0, stream>>>(part.data_ptr<float>(), op, blocks);
}
"""

_mod = load_inline(name="cpm9g_grad_l2norm_v4", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["l2_out"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.l2_out
