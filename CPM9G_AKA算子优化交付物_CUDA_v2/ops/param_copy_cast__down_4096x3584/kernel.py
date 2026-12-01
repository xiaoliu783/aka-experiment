"""v2_param_copy_cast_down_4096_3584_v1: param_copy_cast vec=2 block=1024 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void kfun(const torch::Tensor& param_fp32, torch::Tensor& out);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\n__global__ void kfun_k(const float* __restrict__ p, c10::BFloat16* __restrict__ o, long n) {\n    const long stride = (long)gridDim.x * 1024 * 2;\n    for (long base = ((long)blockIdx.x * 1024) * 2 + threadIdx.x;\n         base < n; base += stride) {\n        #pragma unroll\n        for (int k = 0; k < 2; ++k) {\n            const long i = base + (long)k * 1024;\n            if (i < n) { o[i] = c10::BFloat16(p[i]); }\n        }\n    }\n}\n\nvoid kfun(const torch::Tensor& param_fp32, torch::Tensor& out) {\n    const long n = out.numel();\n    const long chunk = 1024 * 2;\n    long grid = (n + chunk - 1) / chunk;\n    const long maxgrid = 65535L * 16;\n    if (grid > maxgrid) grid = maxgrid;\n    kfun_k<<<grid, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(param_fp32.data_ptr<float>(), (c10::BFloat16*)out.data_ptr(), n);\n}\n'

_mod = load_inline(name="v2_param_copy_cast_down_4096_3584_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["kfun"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.kfun
