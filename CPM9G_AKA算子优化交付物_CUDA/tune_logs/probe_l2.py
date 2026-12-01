import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__device__ __forceinline__ float block_reduce_sum(float acc) {
    __shared__ float sm[256];
    sm[threadIdx.x] = acc; __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x+s]; __syncthreads(); }
    return sm[0];
}
__global__ void sqsum_gs(const float* __restrict__ x, float* __restrict__ part, long n) {
    float acc = 0.f;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += stride) { float v = x[i]; acc += v*v; }
    float total = block_reduce_sum(acc);
    if (threadIdx.x == 0) part[blockIdx.x] = total;
}
__global__ void final_k(const float* __restrict__ part, float* __restrict__ out, long npart) {
    float acc = 0.f;
    for (long i = threadIdx.x; i < npart; i += blockDim.x) acc += part[i];
    float total = block_reduce_sum(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(total);
}
void l2(torch::Tensor x, torch::Tensor part, torch::Tensor out, long blocks) {
    long n = x.numel();
    auto st = c10::cuda::getCurrentCUDAStream();
    sqsum_gs<<<blocks, 256, 0, st>>>(x.data_ptr<float>(), part.data_ptr<float>(), n);
    final_k<<<1, 256, 0, st>>>(part.data_ptr<float>(), out.data_ptr<float>(), blocks);
}
"""
m = load_inline(name="probe_l2_v1", cpp_sources="void l2(torch::Tensor,torch::Tensor,torch::Tensor,long);",
                cuda_sources=_CU, functions=["l2"], extra_cuda_cflags=["-O3"], verbose=False)
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e6
for n in [122572800, 29360128, 4194304]:
    x = torch.randn(n, device="cuda"); part = torch.empty(16384, device="cuda"); out = torch.zeros(1, device="cuda")
    ref = torch.linalg.vector_norm(x).item()
    row = f"n={n/1e6:.0f}M: aten {bench(lambda: torch.linalg.vector_norm(x)):.0f}us"
    for blocks in [1024, 2048, 4096, 8192]:
        us = bench(lambda: m.l2(x, part, out, blocks))
        got = out.item()
        assert abs(got-ref)/ref < 1e-5, (blocks, got, ref)
        row += f"  b{blocks} {us:.0f}us"
    print(row)
