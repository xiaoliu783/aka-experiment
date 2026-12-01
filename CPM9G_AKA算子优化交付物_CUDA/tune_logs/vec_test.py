import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

struct alignas(16) bf16x8 { c10::BFloat16 v[8]; };

template<int BLOCK>
__global__ void add_vec(const float4* __restrict__ a4, const bf16x8* __restrict__ b8,
                        float4* __restrict__ o4, long nvec8) {
    long i = (long)blockIdx.x * BLOCK + threadIdx.x;
    if (i < nvec8) {
        bf16x8 b = b8[i];
        float4 a0 = a4[2*i], a1 = a4[2*i+1];
        float4 r0, r1;
        r0.x = a0.x + float(b.v[0]); r0.y = a0.y + float(b.v[1]);
        r0.z = a0.z + float(b.v[2]); r0.w = a0.w + float(b.v[3]);
        r1.x = a1.x + float(b.v[4]); r1.y = a1.y + float(b.v[5]);
        r1.z = a1.z + float(b.v[6]); r1.w = a1.w + float(b.v[7]);
        o4[2*i] = r0; o4[2*i+1] = r1;
    }
}

__global__ void fill_cs(float4* __restrict__ o, float v, long nvec) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) { float4 r = {v,v,v,v}; o[i] = r; }
}

__global__ void l2_gs(const float4* __restrict__ x4, float* __restrict__ part, long nvec4, long n) {
    float acc = 0.f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < nvec4; i += (long)gridDim.x * blockDim.x) {
        float4 r = x4[i];
        acc += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
    }
    // tail scalar
    long tail_start = nvec4 * 4;
    const float* xs = reinterpret_cast<const float*>(x4);
    for (long j = tail_start + (long)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += (long)gridDim.x * blockDim.x) {
        acc += xs[j]*xs[j];
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = acc; __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x+s]; __syncthreads(); }
    if (threadIdx.x == 0) part[blockIdx.x] = sm[0];
}

void test_add(torch::Tensor a, torch::Tensor b, torch::Tensor o) {
    long n = o.numel(); long nvec8 = n / 8;
    add_vec<256><<<(nvec8+255)/256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(a.data_ptr<float>()),
        reinterpret_cast<const bf16x8*>(b.data_ptr()),
        reinterpret_cast<float4*>(o.data_ptr<float>()), nvec8);
}
void test_fill(torch::Tensor o, double v) {
    long n = o.numel(); long nvec = n / 4;
    fill_cs<<<(nvec+255)/256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<float4*>(o.data_ptr<float>()), (float)v, nvec);
}
void test_l2(torch::Tensor x, torch::Tensor part) {
    long n = x.numel();
    l2_gs<<<part.numel(), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()), part.data_ptr<float>(), n/4, n);
}
"""
m = load_inline(name="vec_test_v2", cpp_sources="void test_add(torch::Tensor,torch::Tensor,torch::Tensor);void test_fill(torch::Tensor,double);void test_l2(torch::Tensor,torch::Tensor);",
                cuda_sources=_CU, functions=["test_add","test_fill","test_l2"], extra_cuda_cflags=["-O3"], verbose=False)
print("compiled OK")
n = 122572800
a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
o = torch.empty(n, device="cuda")
m.test_add(a, b, o)
print("add vec bit-exact:", torch.equal(o, a + b))
m.test_fill(o, 0.0); print("fill cs ok:", bool((o==0).all()))
x = torch.randn(n, device="cuda"); part = torch.zeros(1024, device="cuda")
m.test_l2(x, part)
ref = torch.linalg.vector_norm(x).item()
got = part.sum().sqrt().item()
print("l2 gs rel err:", abs(got-ref)/ref)
# rough bandwidth check
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e3
t = bench(lambda: m.test_add(a,b,o))
print(f"add vec: {t:.3f}ms -> {3*n*4/t*1e3/1e9:.0f} GB/s")
t2 = bench(lambda: torch.add(a, b, out=o))
print(f"aten add: {t2:.3f}ms -> {3*n*4/t2*1e3/1e9:.0f} GB/s")
