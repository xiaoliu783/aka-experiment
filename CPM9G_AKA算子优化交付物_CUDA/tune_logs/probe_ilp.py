import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

template<int ILP>
__global__ void add_ilp(const float* __restrict__ a, const c10::BFloat16* __restrict__ b,
                        float* __restrict__ o, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) {
        long i = base + (long)k * blockDim.x;
        if (i < n) o[i] = a[i] + float(b[i]);
    }
}
template<int ILP>
__global__ void scale_ilp(const float* __restrict__ g, float s, float* __restrict__ o, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) {
        long i = base + (long)k * blockDim.x;
        if (i < n) o[i] = g[i] * s;
    }
}
template<int ILP>
__global__ void copy_ilp(const float* __restrict__ s_, c10::BFloat16* __restrict__ d, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) {
        long i = base + (long)k * blockDim.x;
        if (i < n) d[i] = c10::BFloat16(s_[i]);
    }
}
void add1(torch::Tensor a, torch::Tensor b, torch::Tensor o) { long n=o.numel();
    add_ilp<1><<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(a.data_ptr<float>(),reinterpret_cast<const c10::BFloat16*>(b.data_ptr()),o.data_ptr<float>(),n); }
void add4(torch::Tensor a, torch::Tensor b, torch::Tensor o) { long n=o.numel();
    add_ilp<4><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(a.data_ptr<float>(),reinterpret_cast<const c10::BFloat16*>(b.data_ptr()),o.data_ptr<float>(),n); }
void add8(torch::Tensor a, torch::Tensor b, torch::Tensor o) { long n=o.numel();
    add_ilp<8><<<(n+2047)/2048,256,0,c10::cuda::getCurrentCUDAStream()>>>(a.data_ptr<float>(),reinterpret_cast<const c10::BFloat16*>(b.data_ptr()),o.data_ptr<float>(),n); }
void sc1(torch::Tensor g, double s, torch::Tensor o) { long n=o.numel();
    scale_ilp<1><<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),(float)s,o.data_ptr<float>(),n); }
void sc4(torch::Tensor g, double s, torch::Tensor o) { long n=o.numel();
    scale_ilp<4><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),(float)s,o.data_ptr<float>(),n); }
void cp1(torch::Tensor s_, torch::Tensor d) { long n=d.numel();
    copy_ilp<1><<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(s_.data_ptr<float>(),reinterpret_cast<c10::BFloat16*>(d.data_ptr()),n); }
void cp4(torch::Tensor s_, torch::Tensor d) { long n=d.numel();
    copy_ilp<4><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(s_.data_ptr<float>(),reinterpret_cast<c10::BFloat16*>(d.data_ptr()),n); }
"""
m = load_inline(name="probe_ilp_v1", cpp_sources="""
void add1(torch::Tensor,torch::Tensor,torch::Tensor);void add4(torch::Tensor,torch::Tensor,torch::Tensor);void add8(torch::Tensor,torch::Tensor,torch::Tensor);
void sc1(torch::Tensor,double,torch::Tensor);void sc4(torch::Tensor,double,torch::Tensor);
void cp1(torch::Tensor,torch::Tensor);void cp4(torch::Tensor,torch::Tensor);""",
                cuda_sources=_CU, functions=["add1","add4","add8","sc1","sc4","cp1","cp4"], extra_cuda_cflags=["-O3"], verbose=False)
print("compiled OK")
n = 122572800
a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
o = torch.empty(n, device="cuda")
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e3
def rep(name, f, bytes_, ref=None):
    ms = bench(f); s = f"{name:10s} {ms:7.3f}ms {bytes_/ms/1e6:6.0f} GB/s"
    if ref is not None: s += f"  exact={torch.equal(o if ref is o else None, ref) if False else ''}"
    print(s)
ref_add = a + b
rep("aten_add", lambda: torch.add(a,b,out=o), 3*n*4); e1=torch.equal(o,ref_add)
rep("add1", lambda: m.add1(a,b,o), 3*n*4); e2=torch.equal(o,ref_add)
rep("add4", lambda: m.add4(a,b,o), 3*n*4); e3=torch.equal(o,ref_add)
rep("add8", lambda: m.add8(a,b,o), 3*n*4); e4=torch.equal(o,ref_add)
print("add exact:", e1,e2,e3,e4)
ref_sc = a * 2.0
rep("aten_sc", lambda: torch.mul(a,2.0,out=o), 2*n*4); f1=torch.equal(o,ref_sc)
rep("sc1", lambda: m.sc1(a,2.0,o), 2*n*4); f2=torch.equal(o,ref_sc)
rep("sc4", lambda: m.sc4(a,2.0,o), 2*n*4); f3=torch.equal(o,ref_sc)
print("scale exact:", f1,f2,f3)
d = torch.empty(n, device="cuda", dtype=torch.bfloat16)
ref_cp = a.to(torch.bfloat16)
rep("aten_cp", lambda: d.copy_(a), 3*n*4)
rep("cp1", lambda: m.cp1(a,d), 3*n*4); g1=torch.equal(d,ref_cp)
rep("cp4", lambda: m.cp4(a,d), 3*n*4); g2=torch.equal(d,ref_cp)
print("copy exact:", g1, g2)
