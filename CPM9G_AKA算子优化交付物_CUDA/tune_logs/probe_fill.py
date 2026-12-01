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
__global__ void fill_stcs(float* __restrict__ o, float v, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) __stcs(o + i, v);
}
__global__ void fill_stwt(float* __restrict__ o, float v, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) __stwt(o + i, v);
}
void plain(torch::Tensor t, double v) { long n=t.numel();
    fill_plain<<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void stcs(torch::Tensor t, double v) { long n=t.numel();
    fill_stcs<<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
void stwt(torch::Tensor t, double v) { long n=t.numel();
    fill_stwt<<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(),(float)v,n); }
"""
m = load_inline(name="probe_fill_v1", cpp_sources="void plain(torch::Tensor,double);void stcs(torch::Tensor,double);void stwt(torch::Tensor,double);",
                cuda_sources=_CU, functions=["plain","stcs","stwt"], extra_cuda_cflags=["-O3"], verbose=False)
print("compiled OK (scalar __stcs/__stwt exist)")
n = 122572800
t = torch.empty(n, device="cuda")
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e3
gb = n*4/1e9
for name, f in [("aten zero_", lambda: t.zero_()), ("aten fill_", lambda: t.fill_(0.0)),
                ("plain", lambda: m.plain(t,0.0)), ("stcs", lambda: m.stcs(t,0.0)), ("stwt", lambda: m.stwt(t,0.0))]:
    ms = bench(f); print(f"{name:12s} {ms:7.3f}ms {gb/ms*1e3:6.0f} GB/s")
