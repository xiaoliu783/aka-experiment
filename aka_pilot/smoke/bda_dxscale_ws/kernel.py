"""FM9G-4B phase-2 kernel (bda_dxscale): generated seed/candidate."""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
import torch.utils.cpp_extension as _ce  # noqa: E402

# COREX_HOME 钉死（LD_PRELOAD 运行时 dladdr 会解析到 iluvatar，工具链错位）
_COREX = "/usr/local/corex"
if os.path.exists(os.path.join(_COREX, "bin", "clang++")):
    _ce.COREX_HOME = _COREX
    if getattr(_ce, "IS_COREX_EXTENSION", False):
        _ce.CUDA_HOME = _COREX

from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = 'void kfun(const torch::Tensor& grad, double scale, torch::Tensor& out);'

_CU = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/util/BFloat16.h>\n#include <cuda_bf16.h>\n\n__global__ void kfun_k(const __nv_bfloat16* __restrict__ g, float s, __nv_bfloat16* __restrict__ o, long n) {\n    const long base0 = ((long)blockIdx.x * 1024) * 1 + threadIdx.x;\n    #pragma unroll\n    for (int k = 0; k < 1; ++k) {\n        const long i = base0 + (long)k * 1024;\n        if (i < n) { o[i] = __float2bfloat16(__bfloat162float(g[i]) * s); }\n    }\n}\n\nvoid kfun(const torch::Tensor& grad, double scale, torch::Tensor& out) {\n    const long n = out.numel();\n    const long chunk = 1024 * 1;\n    long grid = (n + chunk - 1) / chunk;\n    kfun_k<<<grid, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)grad.data_ptr(), (float)scale, (__nv_bfloat16*)out.data_ptr(), n);\n}\n'

_mod = load_inline(name="f4b_b91837b8df3c0f", cpp_sources=_CPP, cuda_sources=_CU,
                   functions=["kfun"], extra_cuda_cflags=["-O3"], verbose=False)

run = _mod.kfun
