"""v2_scale_sgd_bf16_embed_29925_4096_v1: scale_sgd_bf16 vec=1 block=1024 (v2 shape-specialized CUDA)."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void kfun(const torch::Tensor& param, const torch::Tensor& grad, double lr, double scale, torch::Tensor& master_out, torch::Tensor& model_out);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n\n__global__ void kfun_k(const float* __restrict__ p, const float* __restrict__ g, float ls, float* __restrict__ mo, c10::BFloat16* __restrict__ bo, long n) {\n    const long stride = (long)gridDim.x * 1024 * 1;\n    for (long base = ((long)blockIdx.x * 1024) * 1 + threadIdx.x;\n         base < n; base += stride) {\n        #pragma unroll\n        for (int k = 0; k < 1; ++k) {\n            const long i = base + (long)k * 1024;\n            if (i < n) { float m = p[i] - ls * g[i]; mo[i] = m; bo[i] = c10::BFloat16(m); }\n        }\n    }\n}\n\nvoid kfun(const torch::Tensor& param, const torch::Tensor& grad, double lr, double scale, torch::Tensor& master_out, torch::Tensor& model_out) {\n    const long n = master_out.numel();\n    const long chunk = 1024 * 1;\n    long grid = (n + chunk - 1) / chunk;\n    const long maxgrid = 65535L * 16;\n    if (grid > maxgrid) grid = maxgrid;\n    kfun_k<<<grid, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(param.data_ptr<float>(), grad.data_ptr<float>(), (float)(lr*scale), master_out.data_ptr<float>(), (c10::BFloat16*)model_out.data_ptr(), n);\n}\n'

_mod = load_inline(name="v2_scale_sgd_bf16_embed_29925_4096_v1", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["kfun"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.kfun
