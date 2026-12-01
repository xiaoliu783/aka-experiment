import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void fill_plain(float* __restrict__ o, float v, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = v;
}
__global__ void fill_v4(float4* __restrict__ o, float v, long nvec, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) { float4 r = {v,v,v,v}; o[i] = r; }
    long t = nvec*4 + i;
    if (t < n) reinterpret_cast<float*>(o)[t] = v;
}
__global__ void fill_ilp4(float* __restrict__ o, float v, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * 4 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; k++) { long i = base + (long)k * blockDim.x; if (i < n) o[i] = v; }
}
void plain(torch::Tensor t, double v) { long n=t.numel();
    fill_plain<<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void v4(torch::Tensor t, double v) { long n=t.numel(); long nv=n/4;
    fill_v4<<<(nv+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<float4*>(t.data_ptr<float>()),(float)v,nv,n); }
void ilp4(torch::Tensor t, double v) { long n=t.numel();
    fill_ilp4<<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
"""
m = load_inline(name="probe_fill_v2", cpp_sources="void plain(torch::Tensor,double);void v4(torch::Tensor,double);void ilp4(torch::Tensor,double);",
                cuda_sources=_CU, functions=["plain","v4","ilp4"], extra_cuda_cflags=["-O3"], verbose=False)
print("compiled OK")
n = 122572800
t = torch.empty(n, device="cuda")
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e3
gb = n*4/1e9
for name, f in [("aten fill_", lambda: t.fill_(0.5)), ("aten zero_", lambda: t.zero_()),
                ("plain", lambda: m.plain(t,0.5)), ("v4", lambda: m.v4(t,0.5)), ("ilp4", lambda: m.ilp4(t,0.5))]:
    ms = bench(f); ok = bool((t==0.5).all())
    print(f"{name:12s} {ms:7.3f}ms {gb/ms*1e3:6.0f} GB/s ok={ok}")
