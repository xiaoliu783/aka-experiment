import os, time, torch
os.environ.setdefault("CUDA_HOME", "/usr/local/corex")
from torch.utils.cpp_extension import load_inline
_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

struct alignas(16) bf16x8 { c10::BFloat16 v[8]; };
struct alignas(16) f2x4 { float2 v[4]; };

__global__ void add_scalar(const float* __restrict__ a, const c10::BFloat16* __restrict__ b,
                           float* __restrict__ o, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] + float(b[i]);
}

// 1 thread per 4 elems: float in vec, bf16x4 in
__global__ void add_v4(const float4* __restrict__ a4, const uint2* __restrict__ b4,
                       float4* __restrict__ o4, long nvec) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        float4 a = a4[i];
        uint2 bb = b4[i];
        __nv_bfloat162 h0 = *reinterpret_cast<__nv_bfloat162*>(&bb.x);
        __nv_bfloat162 h1 = *reinterpret_cast<__nv_bfloat162*>(&bb.y);
        float4 r;
        r.x = a.x + __bfloat162float(__low2bfloat16(h0));
        r.y = a.y + __bfloat162float(__high2bfloat16(h0));
        r.z = a.z + __bfloat162float(__low2bfloat16(h1));
        r.w = a.w + __bfloat162float(__high2bfloat16(h1));
        o4[i] = r;
    }
}

// 1 thread per 8 elems, grid-stride friendly
__global__ void add_v8(const float4* __restrict__ a4, const bf16x8* __restrict__ b8,
                       float4* __restrict__ o4, long nvec8) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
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

void scalar(torch::Tensor a, torch::Tensor b, torch::Tensor o, long block) {
    long n = o.numel();
    add_scalar<<<(n+block-1)/block, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), reinterpret_cast<const c10::BFloat16*>(b.data_ptr()), o.data_ptr<float>(), n);
}
void v4(torch::Tensor a, torch::Tensor b, torch::Tensor o, long block) {
    long nvec = o.numel()/4;
    add_v4<<<(nvec+block-1)/block, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(a.data_ptr<float>()),
        reinterpret_cast<const uint2*>(b.data_ptr()),
        reinterpret_cast<float4*>(o.data_ptr<float>()), nvec);
}
void v8(torch::Tensor a, torch::Tensor b, torch::Tensor o, long block) {
    long nvec = o.numel()/8;
    add_v8<<<(nvec+block-1)/block, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(a.data_ptr<float>()),
        reinterpret_cast<const bf16x8*>(b.data_ptr()),
        reinterpret_cast<float4*>(o.data_ptr<float>()), nvec);
}
"""
m = load_inline(name="add_tune_v1", cpp_sources="void scalar(torch::Tensor,torch::Tensor,torch::Tensor,long);void v4(torch::Tensor,torch::Tensor,torch::Tensor,long);void v8(torch::Tensor,torch::Tensor,torch::Tensor,long);",
                cuda_sources=_CU, functions=["scalar","v4","v8"], extra_cuda_cflags=["-O3"], verbose=False)
n = 122572800
a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
o = torch.empty(n, device="cuda")
ref = a + b
def bench(f, iters=30):
    for _ in range(5): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e3
gb = 3*n*4/1e9
for name, fn in [("aten", lambda: torch.add(a,b,out=o)),
                 ("scalar256", lambda: m.scalar(a,b,o,256)), ("scalar512", lambda: m.scalar(a,b,o,512)),
                 ("v4_128", lambda: m.v4(a,b,o,128)), ("v4_256", lambda: m.v4(a,b,o,256)), ("v4_512", lambda: m.v4(a,b,o,512)),
                 ("v8_128", lambda: m.v8(a,b,o,128)), ("v8_256", lambda: m.v8(a,b,o,256)), ("v8_512", lambda: m.v8(a,b,o,512))]:
    t = bench(fn)
    ok = "OK" if torch.equal(o, ref) else ("tol" if torch.allclose(o, ref, atol=1e-2, rtol=1e-2) else "BAD")
    print(f"{name:12s} {t:7.3f}ms {gb/t*1e3:6.0f} GB/s {ok}")
# small-size overhead comparison (bench-like size)
for ns in [5760, 256]:
    a2 = torch.randn(ns, device="cuda"); b2 = torch.randn(ns, device="cuda", dtype=torch.bfloat16); o2 = torch.empty(ns, device="cuda")
    def bench2(f, iters=200):
        for _ in range(20): f()
        torch.cuda.synchronize()
        ts=[]
        for _ in range(iters):
            t0=time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
        ts.sort(); return ts[len(ts)//2]*1e6
    print(f"n={ns}: aten {bench2(lambda: torch.add(a2,b2,out=o2)):.2f}us  scalar256 {bench2(lambda: m.scalar(a2,b2,o2,256)):.2f}us  v4 {bench2(lambda: m.v4(a2,b2,o2,256)):.2f}us")
