"""v2 CUDA C++ 扩展：全部算子的 dimension-specialized kernel，一次 load_inline。

核心机制 = 按维度分配最优 kernel：每个生产符号一个 dispatch 函数，内部按运行时
输入元素数 N（或 R×H）switch 到该维度离线扫描+择优出的最优 (vec, block[, nb])
模板实例；未识别维度回退 generic 实例。生产接口与 exp2 完全一致（in-place,
alias-safe），调用方零改动。

配置来源：scripts/dispatch/best_configs.json（43 个工作区逐维度扫描 + v0/v1/v2
择优，见 logs/final_best.json）。
"""
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/corex")

import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load_inline  # noqa: E402

_CPP = r"""
#include <torch/extension.h>
void add_ip(torch::Tensor main_grad, torch::Tensor grad);
void sgd_ip(torch::Tensor param, torch::Tensor grad, double lr);
void scale_ip(torch::Tensor grad, double scale);
void copy_ip(torch::Tensor src_fp32, torch::Tensor dst);
void fill_ip(torch::Tensor buf, double value);
void sqsum_row(torch::Tensor x, torch::Tensor row);
void l2_stage2(torch::Tensor part, torch::Tensor out, long N);
void l2_full(torch::Tensor x, torch::Tensor out);
void ssb_ip(torch::Tensor master, torch::Tensor grad, double lr, double scale,
            torch::Tensor model_out);
void resid_rmsnorm(torch::Tensor x, torch::Tensor residual, torch::Tensor w,
                   double eps, torch::Tensor normed, torch::Tensor sum_out);
void rmsnorm_bwd(torch::Tensor gy, torch::Tensor xn, torch::Tensor rstd,
                 torch::Tensor w, torch::Tensor dgrad, torch::Tensor wgrad_f32);
void rmsnorm_bwd_raw(torch::Tensor gy, torch::Tensor x, torch::Tensor rstd,
                     torch::Tensor w, torch::Tensor dgrad,
                     torch::Tensor wgrad_f32);
void swiglu_bwd(torch::Tensor gy, torch::Tensor gate, torch::Tensor up,
                torch::Tensor out);
"""

_CU = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
#include <cuda_bf16.h>

#define STREAM c10::cuda::getCurrentCUDAStream()

// =========================================================================
// flat elementwise templates (grid-stride, VEC elems/thread, BLOCK threads)
// in-place / alias-safe: o may alias the read operand
// =========================================================================
template <int VEC, int BLOCK>
__global__ void add_t(float* __restrict__ m, const c10::BFloat16* __restrict__ g,
                      long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) m[i] = m[i] + float(g[i]);
        }
    }
}
template <int VEC, int BLOCK>
__global__ void addf_t(float* __restrict__ m, const float* __restrict__ g, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) m[i] = m[i] + g[i];
        }
    }
}
template <int VEC, int BLOCK>
__global__ void sgd_t(float* __restrict__ p, const float* __restrict__ g,
                      float lr, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) p[i] = p[i] - lr * g[i];
        }
    }
}
template <int VEC, int BLOCK>
__global__ void scale_t(float* __restrict__ g, float s, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) g[i] = g[i] * s;
        }
    }
}
template <int VEC, int BLOCK>
__global__ void copy_t(const float* __restrict__ s, c10::BFloat16* __restrict__ d,
                       long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) d[i] = c10::BFloat16(s[i]);
        }
    }
}
template <int VEC, int BLOCK>
__global__ void fill_t(float* __restrict__ o, float v, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) o[i] = v;
        }
    }
}
// fused Gradient Scale + SGD + BF16 copyback: master -= lr*(scale*grad) (fp32 ip),
// model_out = cast_bf16(master). lr/scale 分开传入、按生产舍入顺序计算
// (g'=fl(scale*g) 再 fma(-lr,g',m))，与原生产 g*=coeff + p-=lr*g 逐位一致。
template <int VEC, int BLOCK>
__global__ void ssb_t(float* __restrict__ m, const float* __restrict__ g,
                      float lr, float s, c10::BFloat16* __restrict__ bo, long n) {
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) {
                float v = m[i] - lr * (s * g[i]);
                m[i] = v;
                bo[i] = c10::BFloat16(v);
            }
        }
    }
}

#define GRID_FOR(n, V, B) ({ \
    const long chunk_ = (long)(B) * (V); \
    long g_ = ((n) + chunk_ - 1) / chunk_; \
    const long mg_ = 65535L * 16; \
    if (g_ > mg_) g_ = mg_; \
    g_; })

// ---------------- per-family N dispatch ----------------
void add_ip(torch::Tensor main_grad, torch::Tensor grad) {
    const long n = main_grad.numel();
    float* m = static_cast<float*>(main_grad.data_ptr());
    const bool bf = grad.scalar_type() == torch::kBFloat16;
    #define A_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        if (bf) add_t<V,B><<<g_, B, 0, STREAM>>>(m, (const c10::BFloat16*)grad.data_ptr(), n); \
        else    addf_t<V,B><<<g_, B, 0, STREAM>>>(m, (const float*)grad.data_ptr(), n); \
        return; } while (0)
    if (n == 122572800L) A_GO(1, 1024);
    if (n == 29360128L)  A_GO(1, 512);
    if (n == 14680064L)  A_GO(2, 1024);
    if (n == 12582912L)  A_GO(1, 1024);
    if (n == 4194304L)   A_GO(1, 1024);
    if (n == 4096L)      A_GO(2, 1024);
    A_GO(1, 256);   // generic fallback
    #undef A_GO
}
void sgd_ip(torch::Tensor param, torch::Tensor grad, double lr) {
    const long n = param.numel();
    float* p = static_cast<float*>(param.data_ptr());
    const float* g = static_cast<const float*>(grad.data_ptr());
    const float l = (float)lr;
    #define S_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        sgd_t<V,B><<<g_, B, 0, STREAM>>>(p, g, l, n); return; } while (0)
    if (n == 122572800L) S_GO(8, 1024);
    if (n == 29360128L)  S_GO(1, 512);
    if (n == 14680064L)  S_GO(1, 256);
    if (n == 12582912L)  S_GO(1, 256);
    if (n == 4194304L)   S_GO(1, 256);
    if (n == 4096L)      S_GO(1, 1024);
    S_GO(1, 256);
    #undef S_GO
}
void scale_ip(torch::Tensor grad, double scale) {
    const long n = grad.numel();
    float* g = static_cast<float*>(grad.data_ptr());
    const float s = (float)scale;
    #define SC_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        scale_t<V,B><<<g_, B, 0, STREAM>>>(g, s, n); return; } while (0)
    if (n == 122572800L) SC_GO(1, 256);
    if (n == 29360128L)  SC_GO(1, 256);
    if (n == 14680064L)  SC_GO(1, 512);
    if (n == 12582912L)  SC_GO(1, 1024);
    if (n == 4194304L)   SC_GO(8, 1024);
    if (n == 4096L)      SC_GO(2, 1024);
    SC_GO(1, 256);
    #undef SC_GO
}
void copy_ip(torch::Tensor src_fp32, torch::Tensor dst) {
    const long n = dst.numel();
    const float* s = static_cast<const float*>(src_fp32.data_ptr());
    c10::BFloat16* d = static_cast<c10::BFloat16*>(dst.data_ptr());
    #define C_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        copy_t<V,B><<<g_, B, 0, STREAM>>>(s, d, n); return; } while (0)
    if (n == 122572800L) C_GO(8, 512);
    if (n == 29360128L)  C_GO(2, 512);
    if (n == 14680064L)  C_GO(2, 1024);
    if (n == 12582912L)  C_GO(4, 512);
    if (n == 4194304L)   C_GO(8, 256);
    if (n == 4096L)      C_GO(2, 1024);
    C_GO(4, 256);
    #undef C_GO
}
void fill_ip(torch::Tensor buf, double value) {
    const long n = buf.numel();
    float* o = static_cast<float*>(buf.data_ptr());
    const float v = (float)value;
    #define F_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        fill_t<V,B><<<g_, B, 0, STREAM>>>(o, v, n); return; } while (0)
    if (n == 122572800L) F_GO(2, 1024);
    if (n == 4096L)      F_GO(4, 1024);
    if (n == 264L)       F_GO(4, 512);
    if (n == 1L)         F_GO(4, 512);
    F_GO(4, 256);
    #undef F_GO
}
void ssb_ip(torch::Tensor master, torch::Tensor grad, double lr, double scale,
            torch::Tensor model_out) {
    const long n = master.numel();
    float* m = static_cast<float*>(master.data_ptr());
    const float* g = static_cast<const float*>(grad.data_ptr());
    c10::BFloat16* bo = static_cast<c10::BFloat16*>(model_out.data_ptr());
    const float lr_ = (float)lr, s_ = (float)scale;
    #define SS_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        ssb_t<V,B><<<g_, B, 0, STREAM>>>(m, g, lr_, s_, bo, n); return; } while (0)
    if (n == 122572800L) SS_GO(1, 1024);
    if (n == 29360128L)  SS_GO(1, 512);
    if (n == 14680064L)  SS_GO(1, 512);
    if (n == 12582912L)  SS_GO(1, 512);
    if (n == 4194304L)   SS_GO(1, 1024);
    if (n == 4096L)      SS_GO(2, 1024);
    SS_GO(1, 256);
    #undef SS_GO
}

// =========================================================================
// grad_l2norm: two-stage sum-of-squares (BLOCK, NB partial blocks, VEC)
// =========================================================================
template <int BLOCK>
__device__ __forceinline__ float bred(float acc) {
    __shared__ float sm[BLOCK];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    return sm[0];
}
template <int VEC, int BLOCK>
__global__ void l2_p1(const float* __restrict__ x, float* __restrict__ parts,
                      long n) {
    float acc = 0.f;
    const long stride = (long)gridDim.x * BLOCK * VEC;
    for (long base = ((long)blockIdx.x * BLOCK) * VEC + threadIdx.x;
         base < n; base += stride) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const long i = base + (long)k * BLOCK;
            if (i < n) { float v = x[i]; acc += v * v; }
        }
    }
    acc = bred<BLOCK>(acc);
    if (threadIdx.x == 0) parts[blockIdx.x] = acc;
}
template <int BLOCK>
__global__ void l2_p2(const float* __restrict__ parts, float* __restrict__ out,
                      int np, int sqrt_) {
    float acc = 0.f;
    for (int i = threadIdx.x; i < np; i += BLOCK) acc += parts[i];
    acc = bred<BLOCK>(acc);
    if (threadIdx.x == 0) out[0] = sqrt_ ? sqrtf(acc) : acc;
}
// single-block partial / full reduce for small n
__global__ void l2_small_k(const float* __restrict__ x, float* __restrict__ out,
                           long n, int sqrt_) {
    float acc = 0.f;
    for (long i = threadIdx.x; i < n; i += blockDim.x) { float v = x[i]; acc += v * v; }
    float t = bred<1024>(acc);
    if (threadIdx.x == 0) out[0] = sqrt_ ? sqrtf(t) : t;
}

static float* s_l2_parts = nullptr;   // device partial buffer, sized to max NB

// per-tensor partial sum-of-squares -> row (no sqrt). N-dispatch to the
// dimension-specialized winner; row must hold >= NB entries for large n.
void sqsum_row(torch::Tensor x, torch::Tensor row) {
    const long n = x.numel();
    const float* xp = static_cast<const float*>(x.data_ptr());
    float* rp = static_cast<float*>(row.data_ptr());
    #define L2S_GO(V, B, NB) do { \
        l2_p1<V,B><<<NB, B, 0, STREAM>>>(xp, rp, n); return; } while (0)
    if (n == 122572800L) L2S_GO(1, 1024, 4096);
    if (n == 29360128L)  L2S_GO(1, 1024, 1024);
    if (n == 14680064L)  L2S_GO(1, 512, 2048);
    if (n == 12582912L)  L2S_GO(1, 256, 512);
    if (n == 4194304L)   L2S_GO(1, 256, 512);
    if (n <= 262144L) { l2_small_k<<<1, 1024, 0, STREAM>>>(xp, rp, n, 0); return; }
    { long nb = n / 8192; if (nb < 1024) nb = 1024; if (nb > 8192) nb = 8192;
      l2_p1<1, 256><<<(int)nb, 256, 0, STREAM>>>(xp, rp, n); }
    #undef L2S_GO
}
void l2_stage2(torch::Tensor part, torch::Tensor out, long N) {
    l2_p2<1024><<<1, 1024, 0, STREAM>>>(static_cast<const float*>(part.data_ptr()),
                                        static_cast<float*>(out.data_ptr()), (int)N, 1);
}

// dimension-specialized full l2 (p1 + p2) for a single tensor (tests/standalone)
void l2_full(torch::Tensor x, torch::Tensor out) {
    const long n = x.numel();
    const float* xp = static_cast<const float*>(x.data_ptr());
    float* op = static_cast<float*>(out.data_ptr());
    if (s_l2_parts == nullptr)
        cudaMalloc(&s_l2_parts, 8192 * sizeof(float));
    #define L2_GO(V, B, NB) do { \
        l2_p1<V,B><<<NB, B, 0, STREAM>>>(xp, s_l2_parts, n); \
        l2_p2<B><<<1, B, 0, STREAM>>>(s_l2_parts, op, NB, 1); \
        return; } while (0)
    if (n == 122572800L) L2_GO(1, 1024, 4096);
    if (n == 29360128L)  L2_GO(1, 1024, 1024);
    if (n == 14680064L)  L2_GO(1, 512, 2048);
    if (n == 12582912L)  L2_GO(1, 256, 512);
    if (n == 4194304L)   L2_GO(1, 256, 512);
    if (n == 4096L)      { l2_small_k<<<1, 1024, 0, STREAM>>>(xp, op, n, 1); return; }
    { long nb = n / 8192; if (nb < 1024) nb = 1024; if (nb > 8192) nb = 8192;
      l2_p1<1, 256><<<(int)nb, 256, 0, STREAM>>>(xp, s_l2_parts, n);
      l2_p2<1024><<<1, 1024, 0, STREAM>>>(s_l2_parts, op, (int)nb, 1); }
    #undef L2_GO
}

// =========================================================================
// seq (row-based) kernels — production shape fixed; config = sweep best
// =========================================================================
// resid_rmsnorm fwd: block=512 (sweep best, 23.4us)
__global__ void rr_k(const __nv_bfloat16* __restrict__ x,
                     const __nv_bfloat16* __restrict__ r,
                     const __nv_bfloat16* __restrict__ w, float eps,
                     __nv_bfloat16* __restrict__ normed,
                     __nv_bfloat16* __restrict__ sum_out, int H) {
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[512];
    float acc = 0.f;
    for (int i = tid; i < H; i += 512) {
        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);
        acc += s * s;
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = 256; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)H + eps);
    for (int i = tid; i < H; i += 512) {
        float s = __bfloat162float(x[base + i]) + __bfloat162float(r[base + i]);
        sum_out[base + i] = __float2bfloat16(s);
        normed[base + i] = __float2bfloat16(s * inv * __bfloat162float(w[i]));
    }
}
void resid_rmsnorm(torch::Tensor x, torch::Tensor residual, torch::Tensor w,
                   double eps, torch::Tensor normed, torch::Tensor sum_out) {
    const int H = x.size(-1);
    const long rows = x.numel() / H;
    rr_k<<<rows, 512, 0, STREAM>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)residual.data_ptr(),
        (const __nv_bfloat16*)w.data_ptr(), (float)eps,
        (__nv_bfloat16*)normed.data_ptr(), (__nv_bfloat16*)sum_out.data_ptr(), H);
}

// rmsnorm_bwd: block=512 (sweep best, 21.2us). rstd templated: harness passes
// bf16 [R,1,1]; production TE fwd saves fp32 invvar [R].
template <typename RSTD>
__global__ void rmb_k(const __nv_bfloat16* __restrict__ gy,
                      const __nv_bfloat16* __restrict__ xn,
                      const RSTD* __restrict__ rstd,
                      const __nv_bfloat16* __restrict__ w,
                      __nv_bfloat16* __restrict__ dgrad,
                      float* __restrict__ wgrad_f32, int H) {
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[512];
    float acc = 0.f;
    for (int i = tid; i < H; i += 512) {
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(xn[base + i]);
        acc += xv * gyw;
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = 256; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)H;
    // RSTD is __nv_bfloat16 (harness) or float (production TE invvar)
    const float rs = std::is_same<RSTD, float>::value
        ? ((const float*)rstd)[row]
        : __bfloat162float(((const __nv_bfloat16*)rstd)[row]);
    for (int i = tid; i < H; i += 512) {
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(xn[base + i]);
        dgrad[base + i] = __float2bfloat16(rs * (gyw - xv * mean));
        atomicAdd(&wgrad_f32[i], xv * __bfloat162float(gy[base + i]));
    }
}
void rmsnorm_bwd(torch::Tensor gy, torch::Tensor xn, torch::Tensor rstd,
                 torch::Tensor w, torch::Tensor dgrad, torch::Tensor wgrad_f32) {
    const int H = gy.size(-1);
    const long rows = gy.numel() / H;
    if (rstd.scalar_type() == torch::kFloat32) {
        rmb_k<float><<<rows, 512, 0, STREAM>>>(
            (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)xn.data_ptr(),
            (const float*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);
    } else {
        rmb_k<__nv_bfloat16><<<rows, 512, 0, STREAM>>>(
            (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)xn.data_ptr(),
            (const __nv_bfloat16*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);
    }
}

// production variant: takes raw x (fwd-saved) + fp32 invvar, computes xn = x*rs
// inline (fp32) — saves the wrapper's separate xn materialization pass (~12B/elem).
__global__ void rmb_raw_k(const __nv_bfloat16* __restrict__ gy,
                          const __nv_bfloat16* __restrict__ x,
                          const float* __restrict__ rstd,
                          const __nv_bfloat16* __restrict__ w,
                          __nv_bfloat16* __restrict__ dgrad,
                          float* __restrict__ wgrad_f32, int H) {
    const int row = blockIdx.x;
    const long base = (long)row * H;
    const int tid = threadIdx.x;
    __shared__ float red[512];
    const float rs = rstd[row];
    float acc = 0.f;
    for (int i = tid; i < H; i += 512) {
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(x[base + i]) * rs;
        acc += xv * gyw;
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = 256; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)H;
    for (int i = tid; i < H; i += 512) {
        float gyw = __bfloat162float(gy[base + i]) * __bfloat162float(w[i]);
        float xv = __bfloat162float(x[base + i]) * rs;
        dgrad[base + i] = __float2bfloat16(rs * (gyw - xv * mean));
        atomicAdd(&wgrad_f32[i], xv * __bfloat162float(gy[base + i]));
    }
}
void rmsnorm_bwd_raw(torch::Tensor gy, torch::Tensor x, torch::Tensor rstd,
                     torch::Tensor w, torch::Tensor dgrad,
                     torch::Tensor wgrad_f32) {
    const int H = gy.size(-1);
    const long rows = gy.numel() / H;
    rmb_raw_k<<<rows, 512, 0, STREAM>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
        (const float*)rstd.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
        (__nv_bfloat16*)dgrad.data_ptr(), (float*)wgrad_f32.data_ptr(), H);
}

// swiglu_bwd: 2D-grid thread-per-element (v0 winner, 34.6us)
__global__ void swb_k(const __nv_bfloat16* __restrict__ gy,
                      const __nv_bfloat16* __restrict__ gate,
                      const __nv_bfloat16* __restrict__ up,
                      __nv_bfloat16* __restrict__ out, int F) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (f >= F) return;
    const long in_off = (long)row * F + f;
    const long out_off = (long)row * 2 * F + f;
    const float gyv = __bfloat162float(gy[in_off]);
    const float g = __bfloat162float(gate[in_off]);
    const float u = __bfloat162float(up[in_off]);
    const float sig = 1.f / (1.f + expf(-g));
    out[out_off] = __float2bfloat16(gyv * u * sig * (1.f + g * (1.f - sig)));
    out[out_off + F] = __float2bfloat16(gyv * g * sig);
}
void swiglu_bwd(torch::Tensor gy, torch::Tensor gate, torch::Tensor up,
                torch::Tensor out) {
    const int F = gy.size(-1);
    const long rows = gy.numel() / F;
    dim3 grid((F + 255) / 256, rows);
    swb_k<<<grid, 256, 0, STREAM>>>(
        (const __nv_bfloat16*)gy.data_ptr(), (const __nv_bfloat16*)gate.data_ptr(),
        (const __nv_bfloat16*)up.data_ptr(), (__nv_bfloat16*)out.data_ptr(), F);
}
"""

mod = load_inline(name="aka_v2_kernels", cpp_sources=_CPP, cuda_sources=_CU,
                  functions=["add_ip", "sgd_ip", "scale_ip", "copy_ip", "fill_ip",
                             "ssb_ip", "resid_rmsnorm", "rmsnorm_bwd",
                             "rmsnorm_bwd_raw", "swiglu_bwd",
                             "sqsum_row", "l2_stage2", "l2_full"],
                  extra_cuda_cflags=["-O3"], verbose=False)

PMAX = 8192   # 必须 >= sqsum_row 各路线的最大 NB（embed 4096 / generic 8192）
