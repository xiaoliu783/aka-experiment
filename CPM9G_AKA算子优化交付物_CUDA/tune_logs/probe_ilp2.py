import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
template<int ILP>
__global__ void sgd_k(const float* __restrict__ p, const float* __restrict__ g, float lr, float* __restrict__ o, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) { long i = base + (long)k*blockDim.x; if (i < n) o[i] = p[i] - lr*g[i]; }
}
template<int ILP>
__global__ void sc_k(const float* __restrict__ g, float s, float* __restrict__ o, long n) {
    long base = ((long)blockIdx.x * blockDim.x) * ILP + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < ILP; k++) { long i = base + (long)k*blockDim.x; if (i < n) o[i] = g[i]*s; }
}
void sgd1(torch::Tensor p, torch::Tensor g, double lr, torch::Tensor o){long n=o.numel();
    sgd_k<1><<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(p.data_ptr<float>(),g.data_ptr<float>(),(float)lr,o.data_ptr<float>(),n);}
void sgd2(torch::Tensor p, torch::Tensor g, double lr, torch::Tensor o){long n=o.numel();
    sgd_k<2><<<(n+511)/512,256,0,c10::cuda::getCurrentCUDAStream()>>>(p.data_ptr<float>(),g.data_ptr<float>(),(float)lr,o.data_ptr<float>(),n);}
void sgd4(torch::Tensor p, torch::Tensor g, double lr, torch::Tensor o){long n=o.numel();
    sgd_k<4><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(p.data_ptr<float>(),g.data_ptr<float>(),(float)lr,o.data_ptr<float>(),n);}
void sc1(torch::Tensor g, double s, torch::Tensor o){long n=o.numel();
    sc_k<1><<<(n+255)/256,256,0,c10::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),(float)s,o.data_ptr<float>(),n);}
void sc2(torch::Tensor g, double s, torch::Tensor o){long n=o.numel();
    sc_k<2><<<(n+511)/512,256,0,c10::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),(float)s,o.data_ptr<float>(),n);}
void sc4(torch::Tensor g, double s, torch::Tensor o){long n=o.numel();
    sc_k<4><<<(n+1023)/1024,256,0,c10::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),(float)s,o.data_ptr<float>(),n);}
"""
m = load_inline(name="probe_ilp2_v1", cpp_sources="""
void sgd1(torch::Tensor,torch::Tensor,double,torch::Tensor);void sgd2(torch::Tensor,torch::Tensor,double,torch::Tensor);void sgd4(torch::Tensor,torch::Tensor,double,torch::Tensor);
void sc1(torch::Tensor,double,torch::Tensor);void sc2(torch::Tensor,double,torch::Tensor);void sc4(torch::Tensor,double,torch::Tensor);""",
                cuda_sources=_CU, functions=["sgd1","sgd2","sgd4","sc1","sc2","sc4"], extra_cuda_cflags=["-O3"], verbose=False)
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e6
n = 122572800
p = torch.randn(n, device="cuda"); g = torch.randn(n, device="cuda"); o = torch.empty(n, device="cuda")
ref = p - 0.1*g
r = []
for name, f in [("aten", lambda: torch.sub(p,g,alpha=0.1,out=o)), ("sgd1", lambda: m.sgd1(p,g,0.1,o)), ("sgd2", lambda: m.sgd2(p,g,0.1,o)), ("sgd4", lambda: m.sgd4(p,g,0.1,o))]:
    us = bench(f); r.append(f"{name} {us:.0f}us exact={torch.equal(o,ref) if name!='aten' else '-'}")
print("sgd:", "  ".join(r))
r=[]
refs = p*0.5
for name, f in [("aten", lambda: torch.mul(p,0.5,out=o)), ("sc1", lambda: m.sc1(p,0.5,o)), ("sc2", lambda: m.sc2(p,0.5,o)), ("sc4", lambda: m.sc4(p,0.5,o))]:
    us = bench(f); r.append(f"{name} {us:.0f}us exact={torch.equal(o,refs) if name!='aten' else '-'}")
print("scale:", "  ".join(r))
