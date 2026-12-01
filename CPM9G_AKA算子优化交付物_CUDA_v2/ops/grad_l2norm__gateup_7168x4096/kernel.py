"""v2_grad_l2norm_gateup_7168_4096_v1: grad_l2norm block=1024 nb=1024 vec=1 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = "void l2_run(const torch::Tensor& grad_flat, torch::Tensor& out);"

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\ntemplate <int BLOCK>\n__device__ __forceinline__ float bred(float acc) {\n    __shared__ float sm[BLOCK];\n    sm[threadIdx.x] = acc;\n    __syncthreads();\n    for (int s = BLOCK / 2; s > 0; s >>= 1) {\n        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];\n        __syncthreads();\n    }\n    return sm[0];\n}\n\n__global__ void l2_p1(const float* __restrict__ x,\n                      float* __restrict__ parts, long n) {\n    float acc = 0.f;\n    const long stride = (long)1024 * 1024 * 1;\n    for (long base = ((long)blockIdx.x * 1024) * 1 + threadIdx.x;\n         base < n; base += stride) {\n        #pragma unroll\n        for (int k = 0; k < 1; ++k) {\n            const long i = base + (long)k * 1024;\n            if (i < n) { float v = x[i]; acc += v * v; }\n        }\n    }\n    acc = bred<1024>(acc);\n    if (threadIdx.x == 0) parts[blockIdx.x] = acc;\n}\n\n__global__ void l2_p2(const float* __restrict__ parts,\n                      float* __restrict__ out, int np) {\n    float acc = 0.f;\n    for (int i = threadIdx.x; i < np; i += 1024) acc += parts[i];\n    acc = bred<1024>(acc);\n    if (threadIdx.x == 0) out[0] = sqrtf(acc);\n}\n\nvoid l2_run(const torch::Tensor& grad_flat, torch::Tensor& out) {\n    const long n = grad_flat.numel();\n    auto st = c10::cuda::getCurrentCUDAStream();\n    static torch::Tensor parts;\n    if (!parts.defined() || parts.numel() < 1024)\n        parts = torch::empty({1024}, grad_flat.options());\n    l2_p1<<<1024, 1024, 0, st>>>(grad_flat.data_ptr<float>(),\n                                    parts.data_ptr<float>(), n);\n    l2_p2<<<1, 1024, 0, st>>>(parts.data_ptr<float>(),\n                                 out.data_ptr<float>(), 1024);\n}\n'

_mod = load_inline(name="v2_grad_l2norm_gateup_7168_4096_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["l2_run"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.l2_run
