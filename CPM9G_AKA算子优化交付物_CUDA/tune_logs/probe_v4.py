import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

// ---- fill variants ----
template<int ILP, int BLOCK>
__global__ void fill_ilp(float* __restrict__ o, float v, long n) {
    const long base = ((long)blockIdx.x * BLOCK) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) { long i = base + (long)k*BLOCK; if (i < n) o[i] = v; }
}
// ---- l2 small single-launch ----
__device__ __forceinline__ float block_reduce_sum(float acc) {
    __shared__ float sm[256];
    sm[threadIdx.x] = acc; __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x+s]; __syncthreads(); }
    return sm[0];
}
__global__ void l2_small(const float* __restrict__ x, float* __restrict__ out, long n) {
    float acc = 0.f;
    for (long i = threadIdx.x; i < n; i += blockDim.x) { float v = x[i]; acc += v*v; }
    float t = block_reduce_sum(acc);
    if (threadIdx.x == 0) out[0] = sqrtf(t);
}
// ---- l2 fused single-launch (ticket pattern) ----
__device__ unsigned g_ticket = 0;
__global__ void l2_fused(const float* __restrict__ x, float* __restrict__ out, long n) {
    float acc = 0.f;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += stride) { float v = x[i]; acc += v*v; }
    float t = block_reduce_sum(acc);
    __shared__ unsigned ticket;
    if (threadIdx.x == 0) {
        static unsigned* part;  // device-global below instead
        ticket = atomicAdd(&g_ticket, 1u);
    }
    __syncthreads();
    extern __shared__ float dummy[];
    // write partial to global scratch indexed by blockIdx
    if (threadIdx.x == 0) {
        // scratch passed via out+1
        out[1 + blockIdx.x] = t;
        __threadfence();
    }
    __syncthreads();
    if (ticket == gridDim.x - 1) {  // last block
        float s = 0.f;
        for (long i = threadIdx.x; i < gridDim.x; i += blockDim.x) s += out[1 + i];
        float tot = block_reduce_sum(s);
        if (threadIdx.x == 0) { out[0] = sqrtf(tot); g_ticket = 0; }
    }
}
void fill4(torch::Tensor t, double v) { long n=t.numel();
    fill_ilp<4,256><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void fill8(torch::Tensor t, double v) { long n=t.numel();
    fill_ilp<8,256><<<(n+2047)/2048,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void fill4_512(torch::Tensor t, double v) { long n=t.numel();
    fill_ilp<4,512><<<(n+2047)/2048,512,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void l2s(torch::Tensor x, torch::Tensor out) { long n=x.numel();
    l2_small<<<1,256,0,c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),out.data_ptr<float>(),n); }
void l2f(torch::Tensor x, torch::Tensor out, long blocks) { long n=x.numel();
    l2_fused<<<blocks,256,(blocks+1)*sizeof(float),c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),out.data_ptr<float>(),n); }
"""
m = load_inline(name="probe_v4_a", cpp_sources="void fill4(torch::Tensor,double);void fill8(torch::Tensor,double);void fill4_512(torch::Tensor,double);void l2s(torch::Tensor,torch::Tensor);void l2f(torch::Tensor,torch::Tensor,long);",
                cuda_sources=_CU, functions=["fill4","fill8","fill4_512","l2s","l2f"], extra_cuda_cflags=["-O3"], verbose=False)
print("compiled OK (atomicAdd/threadfence exist)")
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e6
n = 122572800
t = torch.empty(n, device="cuda")
print(f"fill embed: aten {bench(lambda: t.fill_(0.5)):.0f}us  ilp4 {bench(lambda: m.fill4(t,0.5)):.0f}  ilp8 {bench(lambda: m.fill8(t,0.5)):.0f}  ilp4b512 {bench(lambda: m.fill4_512(t,0.5)):.0f}")
# l2: small single vs two-kernel-ish; fused correctness over repeated calls
for nn in [4096, 65536, 262144]:
    x = torch.randn(nn, device="cuda"); out = torch.zeros(1, device="cuda")
    ref = torch.linalg.vector_norm(x).item()
    m.l2s(x, out); got = out.item()
    print(f"l2_small n={nn}: {bench(lambda: m.l2s(x,out)):.1f}us  relerr {abs(got-ref)/ref:.2e}")
x = torch.randn(n, device="cuda")
ref = torch.linalg.vector_norm(x).item()
outbuf = torch.zeros(8193, device="cuda")
ok = True
for _ in range(20):
    m.l2f(x, outbuf, 1024)
    torch.cuda.synchronize()
    if abs(outbuf[0].item()-ref)/ref > 1e-5: ok = False
print(f"l2_fused n=123M b1024: {bench(lambda: m.l2f(x,outbuf,1024)):.0f}us repeat-correct={ok}")
for b in [2048, 4096, 8192]:
    print(f"l2_fused b{b}: {bench(lambda: m.l2f(x,outbuf,b)):.0f}us")
x2 = torch.randn(29360128, device="cuda"); ref2 = torch.linalg.vector_norm(x2).item()
ob2 = torch.zeros(8193, device="cuda")
m.l2f(x2, ob2, 1024); torch.cuda.synchronize()
print(f"l2_fused n=29M b1024: {bench(lambda: m.l2f(x2,ob2,1024)):.0f}us relerr {abs(ob2[0].item()-ref2)/ref2:.1e}")
x3 = torch.randn(4194304, device="cuda"); ref3 = torch.linalg.vector_norm(x3).item()
ob3 = torch.zeros(8193, device="cuda")
m.l2f(x3, ob3, 1024); torch.cuda.synchronize()
print(f"l2_fused n=4M b1024: {bench(lambda: m.l2f(x3,ob3,1024)):.0f}us relerr {abs(ob3[0].item()-ref3)/ref3:.1e}")
