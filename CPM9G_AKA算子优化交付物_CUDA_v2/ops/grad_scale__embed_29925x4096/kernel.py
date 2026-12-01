"""v2_grad_scale_embed_29925_4096_v1: grad_scale vec=1 block=256 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void kfun(const torch::Tensor& grad, double scale, torch::Tensor& out);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\n__global__ void kfun_k(const float* __restrict__ g, float s, float* __restrict__ o, long n) {\n    const long stride = (long)gridDim.x * 256 * 1;\n    for (long base = ((long)blockIdx.x * 256) * 1 + threadIdx.x;\n         base < n; base += stride) {\n        #pragma unroll\n        for (int k = 0; k < 1; ++k) {\n            const long i = base + (long)k * 256;\n            if (i < n) { o[i] = g[i] * s; }\n        }\n    }\n}\n\nvoid kfun(const torch::Tensor& grad, double scale, torch::Tensor& out) {\n    const long n = out.numel();\n    const long chunk = 256 * 1;\n    long grid = (n + chunk - 1) / chunk;\n    const long maxgrid = 65535L * 16;\n    if (grid > maxgrid) grid = maxgrid;\n    kfun_k<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(grad.data_ptr<float>(), (float)scale, out.data_ptr<float>(), n);\n}\n'

_mod = load_inline(name="v2_grad_scale_embed_29925_4096_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["kfun"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.kfun
