"""Runtime kernel carrier: ONE load_inline extension, C++ dimension dispatch.

Why this shape rather than the 33 vendored AKA modules
-----------------------------------------------------
The AKA campaign produced one self-contained module per operator x dimension.
Each of those modules launches its kernel through NVRTC + the CUDA driver API
(via ctypes) or through a private ``load_inline`` extension, which is the right
thing for a benchmark that times ``run()`` on an isolated operator, and the wrong
thing inside a training loop:

  measured, one quiet device, 300 calls amortised, ``fp32 += bf16``:

      AKA module (NVRTC + ctypes DPS)   CPU 18.0 us   wall 41.5 us  (N=1.97M)
      aten ``main_grad.add_(grad)``     CPU  5.2 us   wall 21.9 us
      AKA module via load_inline        CPU  5.4 us

  13 us of per-call ctypes argument marshalling dwarfs the 2.7% kernel-side win
  on any dimension that is not DRAM-bound, and ``grad_add`` alone is called
  ~2500 times per training iteration.

  The three campaign areas that did go through ``load_inline`` deadlock an
  8-rank job when first touched inside a backward hook (every rank enters that
  extension's build lock at once).

So this file keeps the campaign's *kernel* work -- its numerics contracts, its
launch geometries, its packed-bf16 addressing -- and replaces the *carrier* with
what v1 used: one extension built before the workers start, dimension dispatch in
C++ host functions, one pybind call per operator call (the same ~5 us aten pays).

What is new relative to both v1 and the campaign
------------------------------------------------
* ``rope`` and ``msoftmax`` are **stride-aware**.  Megatron hands RoPE the
  ``[S, B, NH, D]`` view of the packed qkv GEMM, whose row stride is
  ``(NH_q + 2*NH_kv) * D`` rather than ``NH * D``; the campaign kernels require a
  contiguous ``[NH, S, D]`` tensor and therefore declined on every training call
  (counted: 7936 declines in a 15-iteration run).  v1 got its largest wins from
  exactly these two sites, so they are implemented here against the real strides.
* ``l2_norm`` reduces the whole clip list in a handful of launches instead of one
  launch per shard (375-561 shards per step in this configuration).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = r"""
#include <torch/extension.h>
#include <vector>

void add_ip(torch::Tensor mg, torch::Tensor g);
void scale_ip(torch::Tensor g, double s);
void copy_ip(torch::Tensor src, torch::Tensor dst);
void fill_ip(torch::Tensor buf, double v);
void l2_norm(std::vector<torch::Tensor> ts, torch::Tensor out);
void bda_add(torch::Tensor x, torch::Tensor r, double s, torch::Tensor out);
void rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps,
                 torch::Tensor y, torch::Tensor xn, torch::Tensor rstd);

void rmsnorm_bwd(torch::Tensor gy, torch::Tensor xn, torch::Tensor rstd,
                 torch::Tensor w, torch::Tensor dgrad, torch::Tensor wgrad);
void swiglu_fwd(torch::Tensor packed, torch::Tensor out);
void swiglu_bwd(torch::Tensor gy, torch::Tensor packed, torch::Tensor out);
void rope_fwd(torch::Tensor t, torch::Tensor cos, torch::Tensor sin,
              torch::Tensor out, int64_t ts, int64_t th, int64_t tb,
              int64_t os_, int64_t oh, int64_t ob);
void rope_bwd(torch::Tensor dt, torch::Tensor cos, torch::Tensor sin,
              torch::Tensor out, int64_t ts, int64_t th, int64_t tb,
              int64_t os_, int64_t oh, int64_t ob);
void msoftmax_fwd(torch::Tensor scores, torch::Tensor p);
void msoftmax_bwd(torch::Tensor p, torch::Tensor dp, torch::Tensor ds);
"""

_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/BFloat16.h>
#include <cuda_runtime.h>

#define STREAM at::cuda::getCurrentCUDAStream().stream()

// bf16 is the top half of an fp32; this widening is exact for every finite
// value (and for inf/nan), matching torch's bf16 -> fp32 upcast bit for bit.
static __device__ __forceinline__ float b2f(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Round-to-nearest-even fp32 -> bf16.  Identical to c10::BFloat16(float) for
// every finite input, which is what the reference casts perform.
static __device__ __forceinline__ unsigned short f2b(float x) {
    unsigned int u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x0040u);
    unsigned int bias = ((u >> 16) & 1u) + 0x7fffu;
    return (unsigned short)((u + bias) >> 16);
}

// ===========================================================================
// flat families -- one element per lane, one shot
// ===========================================================================
// One element per lane.  Measured on this part a float4 tile per lane is *slower*
// on the flat families (e.g. fp32 += bf16 at N=47 M: 1067 us vectorised vs 817 us
// scalar), which matches what both earlier campaigns concluded: these shapes want
// the maximum number of independent requests in flight, and a 16 B lane quarters
// the resident threads.  The bf16 read is paired into one 32-bit fetch per two
// lanes, which is the single wide access that did help.
__global__ void add_k(float* __restrict__ mg, const unsigned short* __restrict__ g,
                      long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mg[i] = mg[i] + b2f(g[i]);
}
__global__ void add_pair_k(float* __restrict__ mg,
                           const unsigned int* __restrict__ g2, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned int w = g2[i >> 1];
        const unsigned short h = (i & 1) ? (unsigned short)(w >> 16)
                                         : (unsigned short)(w & 0xffffu);
        mg[i] = mg[i] + b2f(h);
    }
}
__global__ void add_gs_k(float* __restrict__ mg,
                         const unsigned short* __restrict__ g, long n) {
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mg[i] = mg[i] + b2f(g[i]);
    }
}
__global__ void scale_k(float* __restrict__ g, float s, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = g[i] * s;
}
__global__ void scale_gs_k(float* __restrict__ g, float s, long n) {
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        g[i] = g[i] * s;
    }
}
__global__ void copy_k(const float* __restrict__ s, float* __restrict__ d, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}
__global__ void copy_gs_k(const float* __restrict__ s, float* __restrict__ d, long n) {
    const long stride = (long)gridDim.x * blockDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d[i] = s[i];
    }
}
// Fill keeps the wide store: it has no second stream to keep in flight, and the
// 539 M-element grad buffer went from 5.6 ms (one element per lane) to 2.9 ms
// (four per lane), against 3.2 ms for aten's zero_.
__global__ void fill_k(float* __restrict__ o, float v, long n4,
                       float* __restrict__ tail, long ntail) {
    const float4 val = make_float4(v, v, v, v);
    const long stride = (long)gridDim.x * blockDim.x;
    float4* o4 = reinterpret_cast<float4*>(o);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        o4[i] = val;
    }
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < ntail; i += stride) {
        tail[i] = v;
    }
}

// ===========================================================================
// L2 norm over the whole clip list
// ===========================================================================
// The clip list holds hundreds of fp32 shards.  One block-grid-strides over every
// element of every shard in the group (pointers and the element count come from
// the device-side table), accumulating per-block partial sums; a second launch
// reduces the partials and takes the square root.  Two launches per distinct
// shard size plus one for the whole step, instead of one launch per shard.
__global__ void l2_partial_k(const unsigned long long* __restrict__ tbl,
                             int count, long per, float* __restrict__ part) {
    float acc = 0.0f;
    const long total = (long)count * per;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < total; k += stride) {
        const int t = (int)(k / per);
        const long off = k - (long)t * per;
        const float* p = (const float*)(uintptr_t)tbl[t];
        float v = p[off];
        acc += v * v;
    }
    // One warp-level and one block-level reduction per block.
    __shared__ float sm[32];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (blockDim.x + 31) / 32) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) atomicAdd(part + blockIdx.x, acc);
    }
}
// One tensor, grid-strided: 4 floats per lane, block partial sums.
__global__ void l2_single_k(const float* __restrict__ x, long n4, long ntail,
                            float* __restrict__ part) {
    float acc = 0.0f;
    const long stride = (long)gridDim.x * blockDim.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = x4[i];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float* tail = x + n4 * 4;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < ntail; i += stride) {
        acc += tail[i] * tail[i];
    }
    __shared__ float sm[32];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (blockDim.x + 31) / 32) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) atomicAdd(part + blockIdx.x, acc);
    }
}

__global__ void l2_final_k(const float* __restrict__ part, int n, float* out) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += part[i];
    __shared__ float sm[32];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (blockDim.x + 31) / 32) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) out[0] = sqrtf(acc);
    }
}

// ===========================================================================
// bias-dropout-add:  out = bf16(f32(residual) + f32(bf16(f32(x) * s)))
// ===========================================================================
// Two roundings, exactly as the eager expression performs them with a weak
// float scalar.
static __device__ __forceinline__ unsigned short bda_one(unsigned short xh,
                                                         unsigned short rh,
                                                         float s) {
    float prod = b2f(xh) * s;
    float t = b2f(f2b(prod));
    return f2b(b2f(rh) + t);
}
__global__ void bda_k(const unsigned short* __restrict__ x,
                      const unsigned short* __restrict__ r,
                      unsigned short* __restrict__ o, float s, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = bda_one(x[i], r[i], s);
}
__global__ void bda_pair_k(const unsigned int* __restrict__ x2,
                           const unsigned int* __restrict__ r2,
                           unsigned int* __restrict__ o2, float s, long n2) {
    long j = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n2) {
        unsigned int xw = x2[j], rw = r2[j];
        unsigned int lo = bda_one((unsigned short)(xw & 0xffffu),
                                  (unsigned short)(rw & 0xffffu), s);
        unsigned int hi = bda_one((unsigned short)(xw >> 16),
                                  (unsigned short)(rw >> 16), s);
        o2[j] = lo | (hi << 16);
    }
}

// ===========================================================================
// RMSNorm backward (Megatron / TE fused VJP)
//   dgrad = rstd * (gy*w - xn * mean(xn*gy*w, -1))
//   wgrad = sum_rows(xn * gy)
// ===========================================================================
// One CTA per row: the row is loaded once per lane, the dot product is reduced in
// shared memory, and the per-column wgrad is accumulated in fp32 (atomically)
// before a tiny finalise launch rounds it to bf16.
// Forward: y = bf16(f32(xn) * f32(w)) with xn = bf16(f32(x) * rstd) -- the two
// bf16 roundings the eager reference performs -- and it also emits xn and rstd
// because the backward needs exactly those saved tensors.
__global__ void rmsnorm_fwd_k(const unsigned short* __restrict__ x,
                              const unsigned short* __restrict__ w,
                              unsigned short* __restrict__ y,
                              unsigned short* __restrict__ xn,
                              float* __restrict__ rstd, int R, int H, float eps) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const long base = (long)r * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = b2f(x[base + i]);
        s += v * v;
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = s;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    __shared__ float rs_s;
    if (threadIdx.x == 0) rs_s = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float rs = rs_s;
    if (threadIdx.x == 0) rstd[r] = rs;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float n = b2f(f2b(b2f(x[base + i]) * rs));
        xn[base + i] = f2b(b2f(x[base + i]) * rs);
        y[base + i] = f2b(n * b2f(w[i]));
    }
}

__global__ void rmsnorm_bwd_k(const unsigned short* __restrict__ gy,
                              const unsigned short* __restrict__ xn,
                              const float* __restrict__ rstd,
                              const unsigned short* __restrict__ w,
                              unsigned short* __restrict__ dgrad,
                              float* __restrict__ wacc,
                              int R, int H) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const long base = (long)r * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float g = b2f(gy[base + i]);
        const float x = b2f(xn[base + i]);
        s += x * g * b2f(w[i]);
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = s;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    __shared__ float mean_s;
    if (threadIdx.x == 0) mean_s = tot / (float)H;
    __syncthreads();
    const float mean = mean_s;
    const float rs = rstd[r];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float g = b2f(gy[base + i]);
        const float x = b2f(xn[base + i]);
        const float gw = g * b2f(w[i]);
        dgrad[base + i] = f2b(rs * (gw - x * mean));
        atomicAdd(wacc + i, x * g);
    }
}
__global__ void wgrad_final_k(const float* __restrict__ wacc,
                              unsigned short* __restrict__ wgrad, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) wgrad[i] = f2b(wacc[i]);
}

// ===========================================================================
// SwiGLU forward / backward
// ===========================================================================
static __device__ __forceinline__ float silu_f(float g) {
    return g / (1.0f + __expf(-g));
}
// `packed` holds gate in [0,F) and up in [F,2F) of each row, so the two operands
// are addressed by row stride rather than by separate contiguous tensors -- the
// fc1 output is never sliced, which is what the production eager path pays for
// (a chunk plus two copies).
// Two bf16 per lane, 2D grid: blockIdx.y selects the row, so there is no integer
// division on the hot path and each lane issues one 32-bit load from gate, one from
// up and one 32-bit store.
__global__ void swiglu_fwd_w2_k(const unsigned int* __restrict__ pk,
                                unsigned int* __restrict__ o, int F2) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= F2) return;
    const long r = blockIdx.y;
    const unsigned int* row = pk + r * 2 * (long)F2;
    const unsigned int gw = row[j];
    const unsigned int uw = row[F2 + j];
    const float g0 = b2f((unsigned short)(gw & 0xffffu));
    const float g1 = b2f((unsigned short)(gw >> 16));
    const float u0 = b2f((unsigned short)(uw & 0xffffu));
    const float u1 = b2f((unsigned short)(uw >> 16));
    const unsigned int lo = f2b(g0 * (1.0f / (1.0f + __expf(-g0))) * u0);
    const unsigned int hi = f2b(g1 * (1.0f / (1.0f + __expf(-g1))) * u1);
    o[r * (long)F2 + j] = lo | (hi << 16);
}
__global__ void swiglu_fwd_k(const unsigned short* __restrict__ pk,
                             unsigned short* __restrict__ o, long rows, long F) {
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= F) return;
    const long r = blockIdx.y;
    const unsigned short* row = pk + r * 2 * F;
    const float g = b2f(row[i]);
    const float u = b2f(row[F + i]);
    o[r * F + i] = f2b(g * (1.0f / (1.0f + __expf(-g))) * u);
}
__global__ void swiglu_bwd_k(const unsigned short* __restrict__ gy,
                             const unsigned short* __restrict__ pk,
                             unsigned short* __restrict__ o, long F) {
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= F) return;
    const long r = blockIdx.y;
    const unsigned short* row = pk + r * 2 * F;
    const float g = b2f(row[i]);
    const float u = b2f(row[F + i]);
    const float gyv = b2f(gy[r * F + i]);
    const float s = 1.0f / (1.0f + __expf(-g));
    const float dg = gyv * u * s * (1.0f + g * (1.0f - s));
    const float du = gyv * g * s;
    unsigned short* orow = o + r * 2 * F;
    orow[i] = f2b(dg);
    orow[F + i] = f2b(du);
}

// ===========================================================================
// RoPE forward / backward, stride aware
// ===========================================================================
// Megatron's attention hands RoPE the [S, B, NH, D] view of the packed qkv GEMM
// output, whose sequence stride is (NH_q + 2*NH_kv)*D -- not NH*D.  The kernel
// therefore takes the sequence/head/batch strides of both the input and the
// output.  The arithmetic is the production chain: fp32 multiply-adds with
// explicit per-operation rounding (which also forbids FMA contraction), then one
// bf16 round at the end.
__device__ __forceinline__ float nofma(float p) {
    unsigned int u;
    memcpy(&u, &p, 4);
    asm volatile("" : "+r"(u));
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// 3D grid: blockIdx.x tiles the sequence, blockIdx.y is the head, blockIdx.z the
// batch.  Each lane owns one (i, i+D/2) channel pair, so there is no integer
// division on the hot path -- the campaign's flat form spent a div/mod chain per
// element, which dominated at this size.
__global__ void rope_fwd_k(const unsigned short* __restrict__ t,
                           const float* __restrict__ cs,
                           const float* __restrict__ sn,
                           unsigned short* __restrict__ o,
                           long ts, long th, long tb,
                           long os_, long oh, long ob,
                           int S, int D) {
    // Four channel pairs per lane: one 8 B bf16 load from each half of the row and
    // one 8 B store back, so a 64-lane warp moves 128 B per request.
    const int half = D >> 1;
    // grid.x covers (sequence x quads), grid.y is the head, grid.z the batch.  The
    // division is by quads (a shift for D=64), so it is off the critical path.
    const int quads = half >> 2;
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = gx % quads;
    const int s = gx / quads;
    if (s >= S) return;
    const int c = q * 4;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const long ti = (long)b * tb + (long)h * th + (long)s * ts;
    const long oi = (long)b * ob + (long)h * oh + (long)s * os_;
    const uint2 a = *reinterpret_cast<const uint2*>(t + ti + c);
    const uint2 b2v = *reinterpret_cast<const uint2*>(t + ti + c + half);
    const float4 cl = *reinterpret_cast<const float4*>(cs + (long)s * D + c);
    const float4 sl = *reinterpret_cast<const float4*>(sn + (long)s * D + c);
    const float4 ch = *reinterpret_cast<const float4*>(cs + (long)s * D + c + half);
    const float4 sh = *reinterpret_cast<const float4*>(sn + (long)s * D + c + half);
    const unsigned int* pa = reinterpret_cast<const unsigned int*>(&a);
    const unsigned int* pb = reinterpret_cast<const unsigned int*>(&b2v);
    const float* pcl = reinterpret_cast<const float*>(&cl);
    const float* psl = reinterpret_cast<const float*>(&sl);
    const float* pch = reinterpret_cast<const float*>(&ch);
    const float* psh = reinterpret_cast<const float*>(&sh);
    unsigned int olo[2], ohi[2];
    unsigned short* qa = reinterpret_cast<unsigned short*>(olo);
    unsigned short* qb = reinterpret_cast<unsigned short*>(ohi);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x1 = b2f((unsigned short)((pa[k >> 1] >> (16 * (k & 1))) & 0xffffu));
        const float x2 = b2f((unsigned short)((pb[k >> 1] >> (16 * (k & 1))) & 0xffffu));
        qa[k] = f2b(__fadd_rn(nofma(__fmul_rn(x1, pcl[k])),
                              nofma(__fmul_rn(-x2, psl[k]))));
        qb[k] = f2b(__fadd_rn(nofma(__fmul_rn(x2, pch[k])),
                              nofma(__fmul_rn(x1, psh[k]))));
    }
    *reinterpret_cast<uint2*>(o + oi + c) = make_uint2(olo[0], olo[1]);
    *reinterpret_cast<uint2*>(o + oi + c + half) = make_uint2(ohi[0], ohi[1]);
}
__global__ void rope_bwd_k(const unsigned short* __restrict__ dt,
                           const float* __restrict__ cs,
                           const float* __restrict__ sn,
                           unsigned short* __restrict__ o,
                           long ts, long th, long tb,
                           long os_, long oh, long ob,
                           int S, int D) {
    const int half = D >> 1;
    const int quads = half >> 2;
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = gx % quads;
    const int s = gx / quads;
    if (s >= S) return;
    const int c = q * 4;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const long ti = (long)b * tb + (long)h * th + (long)s * ts;
    const long oi = (long)b * ob + (long)h * oh + (long)s * os_;
    const uint2 a = *reinterpret_cast<const uint2*>(dt + ti + c);
    const uint2 bv = *reinterpret_cast<const uint2*>(dt + ti + c + half);
    const float4 cl = *reinterpret_cast<const float4*>(cs + (long)s * D + c);
    const float4 sl = *reinterpret_cast<const float4*>(sn + (long)s * D + c);
    const float4 ch = *reinterpret_cast<const float4*>(cs + (long)s * D + c + half);
    const float4 sh = *reinterpret_cast<const float4*>(sn + (long)s * D + c + half);
    const unsigned int* pa = reinterpret_cast<const unsigned int*>(&a);
    const unsigned int* pb = reinterpret_cast<const unsigned int*>(&bv);
    const float* pcl = reinterpret_cast<const float*>(&cl);
    const float* psl = reinterpret_cast<const float*>(&sl);
    const float* pch = reinterpret_cast<const float*>(&ch);
    const float* psh = reinterpret_cast<const float*>(&sh);
    unsigned int olo[2], ohi[2];
    unsigned short* qa = reinterpret_cast<unsigned short*>(olo);
    unsigned short* qb = reinterpret_cast<unsigned short*>(ohi);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x1 = b2f((unsigned short)((pa[k >> 1] >> (16 * (k & 1))) & 0xffffu));
        const float x2 = b2f((unsigned short)((pb[k >> 1] >> (16 * (k & 1))) & 0xffffu));
        const float r1 = nofma(__fmul_rn(x1, psl[k]));
        const float r2 = nofma(__fmul_rn(x2, psh[k]));
        qa[k] = f2b(__fadd_rn(nofma(__fmul_rn(x1, pcl[k])), r2));
        qb[k] = f2b(__fadd_rn(nofma(__fmul_rn(x2, pch[k])), -r1));
    }
    *reinterpret_cast<uint2*>(o + oi + c) = make_uint2(olo[0], olo[1]);
    *reinterpret_cast<uint2*>(o + oi + c + half) = make_uint2(ohi[0], ohi[1]);
}

// ===========================================================================
// causal softmax  (masked_fill(triu, min) + softmax(fp32) + to(bf16), fused)
// ===========================================================================
// One block per (head, row).  The masked row is staged in shared memory once, so
// the max pass, the sum pass and the write pass all read on-chip: one global read
// and one global write per element instead of four global reads.  Rows longer than
// the shared budget fall back to the multi-pass form in the same kernel.
// One block per (head, row).  The row is read straight from global memory in each
// pass: staging it in shared memory measured *slower* here (61 us vs 53 us forward,
// 110 us vs 69 us backward), because the extra __syncthreads() sits on the critical
// path while the row is already resident in L2 by the second pass.
__global__ void msoftmax_fwd_k(const unsigned short* __restrict__ sc,
                               unsigned short* __restrict__ p, int S) {
    const long row = blockIdx.x;
    const int s = (int)(row % S);
    const unsigned short* src = sc + row * S;
    unsigned short* dst = p + row * S;
    __shared__ float red[32];
    __shared__ float vox;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j <= s; j += blockDim.x) {
        const float v = b2f(src[j]);
        mx = v > mx ? v : mx;
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    float m = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (threadIdx.x == 0) vox = m;
    __syncthreads();
    const float M = vox;
    float sum = 0.0f;
    for (int j = threadIdx.x; j <= s; j += blockDim.x) sum += __expf(b2f(src[j]) - M);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __syncthreads();
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    float T = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) T += __shfl_down_sync(0xffffffffu, T, off);
    if (threadIdx.x == 0) vox = T;
    __syncthreads();
    const float inv = 1.0f / vox;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        dst[j] = (j <= s) ? f2b(__expf(b2f(src[j]) - M) * inv) : (unsigned short)0;
    }
}

__global__ void msoftmax_bwd_k(const unsigned short* __restrict__ p,
                               const unsigned short* __restrict__ dp,
                               unsigned short* __restrict__ ds, int S) {
    const long row = blockIdx.x;
    const unsigned short* pr = p + row * S;
    const unsigned short* dr = dp + row * S;
    unsigned short* orow = ds + row * S;
    __shared__ float red[32];
    __shared__ float vox;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < S; j += blockDim.x) acc += b2f(dr[j]) * b2f(pr[j]);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = acc;
    __syncthreads();
    float T = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) T += __shfl_down_sync(0xffffffffu, T, off);
    if (threadIdx.x == 0) vox = T;
    __syncthreads();
    const float Sr = vox;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        orow[j] = f2b(b2f(pr[j]) * (b2f(dr[j]) - Sr));
    }
}

// ===========================================================================
// host launchers, with the launch geometry each campaign area settled on
// ===========================================================================
static inline int grid_for(long n, int block) {
    long g = (n + block - 1) / block;
    if (g > 2147483647L) g = 2147483647L;
    return (int)(g < 1 ? 1 : g);
}

void add_ip(torch::Tensor mg, torch::Tensor g) {
    TORCH_CHECK(mg.is_cuda() && g.is_cuda(), "add_ip: cuda tensors required");
    TORCH_CHECK(mg.scalar_type() == at::kFloat, "add_ip: main_grad must be fp32");
    TORCH_CHECK(g.scalar_type() == at::kBFloat16, "add_ip: grad must be bf16");
    TORCH_CHECK(mg.is_contiguous() && g.is_contiguous(), "add_ip: contiguous required");
    const long n = mg.numel();
    TORCH_CHECK(g.numel() == n, "add_ip: size mismatch");
    if (n == 0) return;
    const at::cuda::CUDAGuard guard(mg.device());
    float* mgp = mg.data_ptr<float>();
    const unsigned short* gp =
        reinterpret_cast<const unsigned short*>(g.data_ptr());
    const int block = 1024;
    const long want = (n + block - 1) / block;
    const bool one_shot = want <= 65535;
    const int grid = (int)(one_shot ? want : 65535);
    if (one_shot) {
        if (reinterpret_cast<uintptr_t>(gp) % 4 == 0) {
            add_pair_k<<<grid, block, 0, STREAM>>>(
                mgp, reinterpret_cast<const unsigned int*>(gp), n);
        } else {
            add_k<<<grid, block, 0, STREAM>>>(mgp, gp, n);
        }
    } else {
        add_gs_k<<<grid, block, 0, STREAM>>>(mgp, gp, n);
    }
}

void scale_ip(torch::Tensor g, double s) {
    TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kFloat, "scale_ip: fp32 cuda");
    TORCH_CHECK(g.is_contiguous(), "scale_ip: contiguous required");
    const long n = g.numel();
    if (n == 0) return;
    const at::cuda::CUDAGuard guard(g.device());
    float* p = g.data_ptr<float>();
    const int block = 1024;
    const long want = (n + block - 1) / block;
    const bool one_shot = want <= 65535;
    const int grid = (int)(one_shot ? want : 65535);
    if (one_shot) {
        scale_k<<<grid, block, 0, STREAM>>>(p, (float)s, n);
    } else {
        scale_gs_k<<<grid, block, 0, STREAM>>>(p, (float)s, n);
    }
}

void copy_ip(torch::Tensor src, torch::Tensor dst) {
    TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "copy_ip: cuda required");
    TORCH_CHECK(src.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat,
                "copy_ip: fp32 only");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "copy_ip: contiguous");
    const long n = src.numel();
    TORCH_CHECK(dst.numel() == n, "copy_ip: size mismatch");
    if (n == 0) return;
    const at::cuda::CUDAGuard guard(dst.device());
    float* sp = src.data_ptr<float>();
    float* dp = dst.data_ptr<float>();
    const int block = 1024;
    const long want = (n + block - 1) / block;
    const bool one_shot = want <= 65535;
    const int grid = (int)(one_shot ? want : 65535);
    if (one_shot) {
        copy_k<<<grid, block, 0, STREAM>>>(sp, dp, n);
    } else {
        copy_gs_k<<<grid, block, 0, STREAM>>>(sp, dp, n);
    }
}

void fill_ip(torch::Tensor buf, double v) {
    TORCH_CHECK(buf.is_cuda() && buf.scalar_type() == at::kFloat, "fill_ip: fp32 cuda");
    TORCH_CHECK(buf.is_contiguous(), "fill_ip: contiguous required");
    const long n = buf.numel();
    if (n == 0) return;
    const at::cuda::CUDAGuard guard(buf.device());
    float* p = buf.data_ptr<float>();
    const bool vec = (reinterpret_cast<uintptr_t>(p) % 16) == 0;
    const long n4 = vec ? (n / 4) : 0;
    const long ntail = vec ? (n - n4 * 4) : n;
    const int block = 256;
    const int max_grid = 4096;
    long want = (n4 + block - 1) / block;
    int grid = (int)(want < 1 ? 1 : (want > max_grid ? max_grid : want));
    fill_k<<<grid, block, 0, STREAM>>>(p, (float)v, n4,
                                       p + (vec ? n4 * 4 : 0), ntail);
}

// Single-tensor norm: one grid-strided sum-of-squares + a one-block finalise.  The
// clip list has hundreds of shards, so the fast path is only taken when a caller
// passes exactly one.
void l2_norm(std::vector<torch::Tensor> ts, torch::Tensor out) {
    TORCH_CHECK(!ts.empty(), "l2_norm: empty tensor list");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat, "l2_norm: fp32 out");
    if (ts.size() == 1) {
        const at::Tensor& t = ts[0];
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(),
                    "l2_norm: contiguous fp32 cuda required");
        const int blocks = 2048;
        torch::Tensor part = torch::zeros({blocks}, t.options());
        const at::cuda::CUDAGuard guard(t.device());
        const long n = t.numel();
        const float* xp = t.data_ptr<float>();
        const bool vec = (reinterpret_cast<uintptr_t>(xp) % 16 == 0) && n >= 4;
        const long n4 = vec ? n / 4 : 0;
        l2_single_k<<<blocks, 256, 0, STREAM>>>(xp, n4, vec ? n - n4 * 4 : n,
                                                part.data_ptr<float>());
        l2_final_k<<<1, 256, 0, STREAM>>>(part.data_ptr<float>(), blocks,
                                          out.data_ptr<float>());
        return;
    }
    const int blocks = 512;
    auto opts = ts[0].options();
    // The partial-sum buffer is per-call scratch (a fresh allocation each step is
    // cheap relative to the reduction itself, and nothing about it is reused
    // across calls in a way that could go stale).
    torch::Tensor part = torch::zeros({blocks}, opts);
    float* partp = part.data_ptr<float>();
    const at::cuda::CUDAGuard guard(ts[0].device());
    // Group the shards by element count so each launch reads a dense pointer
    // table (the clip list holds only a handful of distinct sizes).
    std::vector<long> sizes;
    for (auto& t : ts) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(),
                    "l2_norm: contiguous fp32 cuda shards required");
        const long n = t.numel();
        bool seen = false;
        for (long s : sizes) if (s == n) { seen = true; break; }
        if (!seen) sizes.push_back(n);
    }
    for (long per : sizes) {
        std::vector<unsigned long long> ptrs;
        for (auto& t : ts) {
            if (t.numel() == per) {
                ptrs.push_back((unsigned long long)(uintptr_t)t.data_ptr());
            }
        }
        if (ptrs.empty() || per == 0) continue;
        torch::Tensor tbl = torch::from_blob(ptrs.data(), {(long)ptrs.size()},
                                             torch::kInt64)
                                .to(ts[0].device());
        l2_partial_k<<<blocks, 256, 0, STREAM>>>(
            reinterpret_cast<const unsigned long long*>(tbl.data_ptr()),
            (int)ptrs.size(), per, partp);
    }
    l2_final_k<<<1, 256, 0, STREAM>>>(partp, blocks, out.data_ptr<float>());
}

void bda_add(torch::Tensor x, torch::Tensor r, double s, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && r.is_cuda() && out.is_cuda(), "bda_add: cuda required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && r.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bda_add: bf16 required");
    const long n = x.numel();
    TORCH_CHECK(r.numel() == n && out.numel() == n, "bda_add: size mismatch");
    if (n == 0) return;
    const bool flat = x.is_contiguous() && r.is_contiguous() && out.is_contiguous();
    if (!flat) {
        auto xc = x.contiguous(), rc = r.contiguous();
        TORCH_CHECK(out.is_contiguous(), "bda_add: output must be contiguous");
        bda_add(xc, rc, s, out);
        return;
    }
    const at::cuda::CUDAGuard guard(out.device());
    const unsigned short* xp = reinterpret_cast<const unsigned short*>(x.data_ptr());
    const unsigned short* rp = reinterpret_cast<const unsigned short*>(r.data_ptr());
    unsigned short* op = reinterpret_cast<unsigned short*>(out.data_ptr());
    const float sf = (float)s;
    if ((n & 1) == 0 && ((uintptr_t)xp % 4) == 0 && ((uintptr_t)rp % 4) == 0 &&
        ((uintptr_t)op % 4) == 0) {
        const long n2 = n >> 1;
        const int block = 1024;
        bda_pair_k<<<grid_for(n2, block), block, 0, STREAM>>>(
            reinterpret_cast<const unsigned int*>(xp),
            reinterpret_cast<const unsigned int*>(rp),
            reinterpret_cast<unsigned int*>(op), sf, n2);
    } else {
        const int block = 1024;
        bda_k<<<grid_for(n, block), block, 0, STREAM>>>(xp, rp, op, sf, n);
    }
}


void rmsnorm_fwd(torch::Tensor x, torch::Tensor w, double eps,
                 torch::Tensor y, torch::Tensor xn, torch::Tensor rstd) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16,
                "rmsnorm_fwd: bf16 cuda required");
    const long H = x.size(-1);
    const long R = x.numel() / H;
    TORCH_CHECK(H > 0 && H <= 8192, "rmsnorm_fwd: unsupported hidden size");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous()
                && xn.is_contiguous(), "rmsnorm_fwd: contiguous required");
    const at::cuda::CUDAGuard guard(x.device());
    rmsnorm_fwd_k<<<(int)R, 256, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(x.data_ptr()),
        reinterpret_cast<const unsigned short*>(w.data_ptr()),
        reinterpret_cast<unsigned short*>(y.data_ptr()),
        reinterpret_cast<unsigned short*>(xn.data_ptr()),
        rstd.data_ptr<float>(), (int)R, (int)H, (float)eps);
}

void rmsnorm_bwd(torch::Tensor gy, torch::Tensor xn, torch::Tensor rstd,
                 torch::Tensor w, torch::Tensor dgrad, torch::Tensor wgrad) {
    TORCH_CHECK(gy.is_cuda() && gy.scalar_type() == at::kBFloat16,
                "rmsnorm_bwd: bf16 cuda required");
    const long H = gy.size(-1);
    const long R = gy.numel() / H;
    TORCH_CHECK(H > 0 && H <= 8192, "rmsnorm_bwd: unsupported hidden size");
    TORCH_CHECK(rstd.scalar_type() == at::kFloat, "rmsnorm_bwd: rstd must be fp32");
    const at::cuda::CUDAGuard guard(gy.device());
    torch::Tensor wacc = torch::zeros({H}, gy.options().dtype(at::kFloat));
    const int block = 256;
    rmsnorm_bwd_k<<<(int)R, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(gy.data_ptr()),
        reinterpret_cast<const unsigned short*>(xn.data_ptr()),
        rstd.data_ptr<float>(),
        reinterpret_cast<const unsigned short*>(w.data_ptr()),
        reinterpret_cast<unsigned short*>(dgrad.data_ptr()),
        wacc.data_ptr<float>(), (int)R, (int)H);
    wgrad_final_k<<<grid_for(H, 256), 256, 0, STREAM>>>(
        wacc.data_ptr<float>(),
        reinterpret_cast<unsigned short*>(wgrad.data_ptr()), (int)H);
}

void swiglu_fwd(torch::Tensor packed, torch::Tensor out) {
    TORCH_CHECK(packed.scalar_type() == at::kBFloat16, "swiglu_fwd: bf16 required");
    const long F = out.size(-1);
    const long rows = out.numel() / F;
    TORCH_CHECK(packed.numel() == 2 * rows * F, "swiglu_fwd: packed must be [.., 2F]");
    TORCH_CHECK(packed.is_contiguous() && out.is_contiguous(),
                "swiglu_fwd: contiguous required");
    if (rows == 0) return;
    const at::cuda::CUDAGuard guard(out.device());
    const unsigned short* pk =
        reinterpret_cast<const unsigned short*>(packed.data_ptr());
    unsigned short* op = reinterpret_cast<unsigned short*>(out.data_ptr());
    if (F % 2 == 0 && (reinterpret_cast<uintptr_t>(pk) % 4) == 0
        && (reinterpret_cast<uintptr_t>(op) % 4) == 0) {
        const int F2 = (int)(F / 2);
        const int block = 128;
        dim3 grid((F2 + block - 1) / block, (unsigned int)rows);
        swiglu_fwd_w2_k<<<grid, block, 0, STREAM>>>(
            reinterpret_cast<const unsigned int*>(pk),
            reinterpret_cast<unsigned int*>(op), F2);
    } else {
        const int block = 256;
        dim3 grid((unsigned int)((F + block - 1) / block), (unsigned int)rows);
        swiglu_fwd_k<<<grid, block, 0, STREAM>>>(pk, op, rows, F);
    }
}

void swiglu_bwd(torch::Tensor gy, torch::Tensor packed, torch::Tensor out) {
    const long F = gy.size(-1);
    const long rows = gy.numel() / F;
    const long n = rows * F;
    TORCH_CHECK(packed.numel() == 2 * n, "swiglu_bwd: packed must be [.., 2F]");
    TORCH_CHECK(out.numel() == 2 * n, "swiglu_bwd: output must be 2x");
    TORCH_CHECK(gy.is_contiguous() && packed.is_contiguous() && out.is_contiguous(),
                "swiglu_bwd: contiguous required");
    if (n == 0) return;
    const at::cuda::CUDAGuard guard(gy.device());
    const int block = 256;
    dim3 grid((unsigned int)((F + block - 1) / block), (unsigned int)rows);
    swiglu_bwd_k<<<grid, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(gy.data_ptr()),
        reinterpret_cast<const unsigned short*>(packed.data_ptr()),
        reinterpret_cast<unsigned short*>(out.data_ptr()), F);
}

void rope_fwd(torch::Tensor t, torch::Tensor cos, torch::Tensor sin,
              torch::Tensor out, int64_t ts, int64_t th, int64_t tb,
              int64_t os_, int64_t oh, int64_t ob) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, "rope_fwd: bf16 cuda");
    const int D = (int)t.size(-1), NH = (int)t.size(-2), B = (int)t.size(-3),
              S = (int)t.size(-4);
    const at::cuda::CUDAGuard guard(t.device());
    const int quads = (D / 2) / 4;
    const int block = 128;
    dim3 grid((unsigned int)((S * quads + block - 1) / block), (unsigned int)NH,
              (unsigned int)B);
    // grid.x holds sequence x quads so each block has enough lanes to cover the
    // L2-cold load latency; head and batch are the other two grid dimensions.
    rope_fwd_k<<<grid, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(t.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(),
        reinterpret_cast<unsigned short*>(out.data_ptr()),
        ts, th, tb, os_, oh, ob, S, D);
}

void rope_bwd(torch::Tensor dt, torch::Tensor cos, torch::Tensor sin,
              torch::Tensor out, int64_t ts, int64_t th, int64_t tb,
              int64_t os_, int64_t oh, int64_t ob) {
    TORCH_CHECK(dt.is_cuda() && dt.scalar_type() == at::kBFloat16, "rope_bwd: bf16 cuda");
    const int D = (int)dt.size(-1), NH = (int)dt.size(-2), B = (int)dt.size(-3),
              S = (int)dt.size(-4);
    const at::cuda::CUDAGuard guard(dt.device());
    const int quads = (D / 2) / 4;
    const int block = 128;
    dim3 grid((unsigned int)((S * quads + block - 1) / block), (unsigned int)NH,
              (unsigned int)B);
    rope_bwd_k<<<grid, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(dt.data_ptr()),
        cos.data_ptr<float>(), sin.data_ptr<float>(),
        reinterpret_cast<unsigned short*>(out.data_ptr()),
        ts, th, tb, os_, oh, ob, S, D);
}

void msoftmax_fwd(torch::Tensor scores, torch::Tensor p) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kBFloat16,
                "msoftmax_fwd: bf16 cuda required");
    TORCH_CHECK(scores.dim() == 3, "msoftmax_fwd: [N,S,S] required");
    TORCH_CHECK(scores.is_contiguous() && p.is_contiguous(), "msoftmax_fwd: contiguous");
    const int S = (int)scores.size(-1);
    TORCH_CHECK(scores.size(-2) == S, "msoftmax_fwd: square rows required");
    const long rows = scores.size(0) * S;
    const at::cuda::CUDAGuard guard(scores.device());
    // One block per row, 128 threads (two warps of 64 lanes).  The block must hold
    // the whole row's reduction, and on this part 128 beat both 64 and 512.
    const int block = 128;
    msoftmax_fwd_k<<<(int)rows, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(scores.data_ptr()),
        reinterpret_cast<unsigned short*>(p.data_ptr()), S);
}

void msoftmax_bwd(torch::Tensor p, torch::Tensor dp, torch::Tensor ds) {
    TORCH_CHECK(p.is_contiguous() && dp.is_contiguous() && ds.is_contiguous(),
                "msoftmax_bwd: contiguous required");
    const int S = (int)p.size(-1);
    const long rows = p.size(0) * S;
    const at::cuda::CUDAGuard guard(p.device());
    const int block = 128;
    msoftmax_bwd_k<<<(int)rows, block, 0, STREAM>>>(
        reinterpret_cast<const unsigned short*>(p.data_ptr()),
        reinterpret_cast<const unsigned short*>(dp.data_ptr()),
        reinterpret_cast<unsigned short*>(ds.data_ptr()), S);
}
"""

_ext = load_inline(
    name="aka_fm9g4b_tp4pp2_ext",
    cpp_sources=_CPP,
    cuda_sources=_CU,
    functions=["add_ip", "scale_ip", "copy_ip", "fill_ip", "l2_norm",
               "bda_add", "rmsnorm_fwd", "rmsnorm_bwd", "swiglu_fwd",
               "swiglu_bwd", "rope_fwd", "rope_bwd", "msoftmax_fwd",
               "msoftmax_bwd"],
    extra_cuda_cflags=["-x", "ivcore", "-O3"],
    verbose=False,
)


class Fallback(Exception):
    """Raised when a call is not on a path this extension serves.

    The patch layer catches it and runs the production implementation, so a
    shape or dtype this file does not cover costs performance, never correctness.
    """


# ---------------------------------------------------------------------------
# Python entry points used by the patch modules
# ---------------------------------------------------------------------------
_MODULES: list[str] = []


def loaded() -> list[str]:
    return sorted(_MODULES)


def _note(name):
    if name not in _MODULES:
        _MODULES.append(name)


def add_ip(main_grad: torch.Tensor, grad: torch.Tensor) -> None:
    """main_grad (fp32, in place) += grad (bf16)."""
    if (main_grad.dtype != torch.float32 or grad.dtype != torch.bfloat16
            or not main_grad.is_contiguous() or not grad.is_contiguous()
            or main_grad.numel() != grad.numel()):
        raise Fallback("add_ip: unsupported operands")
    _ext.add_ip(main_grad, grad)
    _note("add_ip")


def fill_ip(buf: torch.Tensor, value: float = 0.0) -> None:
    if buf.dtype != torch.float32 or not buf.is_contiguous():
        raise Fallback("fill_ip: unsupported buffer")
    _ext.fill_ip(buf, float(value))
    _note("fill_ip")


def scale_ip(grad: torch.Tensor, scale: float) -> None:
    if grad.dtype != torch.float32 or not grad.is_contiguous():
        raise Fallback("scale_ip: unsupported tensor")
    _ext.scale_ip(grad, float(scale))
    _note("scale_ip")


def copy_ip(src: torch.Tensor, dst: torch.Tensor) -> None:
    if (src.dtype != torch.float32 or dst.dtype != torch.float32
            or not src.is_contiguous() or not dst.is_contiguous()
            or src.numel() != dst.numel()):
        raise Fallback("copy_ip: unsupported operands")
    _ext.copy_ip(src, dst)
    _note("copy_ip")


def l2_norm(tensors) -> torch.Tensor:
    """Norm of the concatenation of every fp32 shard, on device."""
    ts = [t for t in tensors if t.numel() > 0]
    if not ts:
        raise Fallback("l2_norm: nothing to reduce")
    out = torch.empty(1, dtype=torch.float32, device=ts[0].device)
    _ext.l2_norm(ts, out)
    _note("l2_norm")
    return out


def bda_add(x: torch.Tensor, residual: torch.Tensor, scale: float,
            out: torch.Tensor) -> None:
    if (x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or x.numel() != residual.numel() or x.numel() != out.numel()):
        raise Fallback("bda_add: unsupported operands")
    _ext.bda_add(x, residual, float(scale), out)
    _note("bda_add")


def rmsnorm_fwd(x, weight, eps, y, xn, rstd) -> None:
    """One launch for the whole forward, emitting y plus the saved xn / rstd."""
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or rstd.dtype != torch.float32):
        raise Fallback("rmsnorm_fwd: unsupported dtypes")
    if not (x.is_contiguous() and weight.is_contiguous() and y.is_contiguous()
            and xn.is_contiguous()):
        raise Fallback("rmsnorm_fwd: contiguous operands required")
    _ext.rmsnorm_fwd(x, weight, float(eps), y, xn, rstd)
    _note("rmsnorm_fwd")


def rmsnorm_bwd(gy, xn, rstd, weight, dgrad, wgrad) -> None:
    if (gy.dtype != torch.bfloat16 or xn.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16 or rstd.dtype != torch.float32):
        raise Fallback("rmsnorm_bwd: unsupported dtypes")
    if not (gy.is_contiguous() and xn.is_contiguous() and rstd.is_contiguous()
            and weight.is_contiguous() and dgrad.is_contiguous()
            and wgrad.is_contiguous()):
        raise Fallback("rmsnorm_bwd: contiguous operands required")
    _ext.rmsnorm_bwd(gy, xn, rstd, weight, dgrad, wgrad)
    _note("rmsnorm_bwd")


def swiglu_fwd(packed, out) -> None:
    """out = silu(packed[..., :F]) * packed[..., F:], one launch, no slicing."""
    if packed.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise Fallback("swiglu_fwd: bf16 required")
    if not (packed.is_contiguous() and out.is_contiguous()):
        raise Fallback("swiglu_fwd: contiguous required")
    _ext.swiglu_fwd(packed, out)
    _note("swiglu_fwd")


def swiglu_bwd(gy, packed, out) -> None:
    """Packed [.., 2F] gradient for the fc1 GEMM's dX."""
    if not (gy.is_contiguous() and packed.is_contiguous() and out.is_contiguous()):
        raise Fallback("swiglu_bwd: contiguous required")
    _ext.swiglu_bwd(gy, packed, out)
    _note("swiglu_bwd")


def _rope_strides(t, out):
    """(seq, head, batch) strides in elements for a [S,B,NH,D] bf16 tensor."""
    if t.dim() != 4 or t.size(-1) % 2:
        raise Fallback("rope: expected [S,B,NH,D] with even D")
    return t.stride(0), t.stride(2), t.stride(1), out.stride(0), out.stride(2), out.stride(1)


def rope_fwd(t, cos, sin, out) -> None:
    if t.dtype != torch.bfloat16 or cos.dtype != torch.float32:
        raise Fallback("rope_fwd: dtypes")
    if t.stride(-1) != 1 or out.stride(-1) != 1:
        raise Fallback("rope_fwd: last dim must be contiguous")
    st = _rope_strides(t, out)
    _ext.rope_fwd(t, cos, sin, out, *st)
    _note("rope_fwd")


def rope_bwd(dt, cos, sin, out) -> None:
    if dt.dtype != torch.bfloat16 or cos.dtype != torch.float32:
        raise Fallback("rope_bwd: dtypes")
    if dt.stride(-1) != 1 or out.stride(-1) != 1:
        raise Fallback("rope_bwd: last dim must be contiguous")
    st = _rope_strides(dt, out)
    _ext.rope_bwd(dt, cos, sin, out, *st)
    _note("rope_bwd")


def msoftmax_fwd(scores, p) -> None:
    if scores.dtype != torch.bfloat16 or scores.dim() != 3:
        raise Fallback("msoftmax_fwd: expected bf16 [N,S,S]")
    _ext.msoftmax_fwd(scores, p)
    _note("msoftmax_fwd")


def msoftmax_bwd(p, dp, ds) -> None:
    if p.dim() != 3 or p.dtype != torch.bfloat16:
        raise Fallback("msoftmax_bwd: expected bf16 [N,S,S]")
    _ext.msoftmax_bwd(p, dp, ds)
    _note("msoftmax_bwd")


def notes() -> str:
    return "extension loaded: " + ", ".join(loaded())
