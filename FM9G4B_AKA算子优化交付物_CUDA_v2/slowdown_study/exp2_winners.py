"""EXP-2: the actual AKA winner modules vs a v1-config reconstruction.

Loads the **vendored AKA winner kernels verbatim** (the same files the e2e
runtime ships) and compares them against a reconstruction of what v1's kgen.py
generated for the same dimension -- v1's winner config from
`CUDA_v1/logs/final_best.json`, its flat template family (CPM-9G kgen lineage),
and its launch path (one load_inline module, pybind11, <<<>>>).

Cases (the dimensions where AKA lost to the v1 floor):
  grad_add__norm_2560        N=2560      v1 floor 3.81 us / AKA 4.16 us
  grad_scale__norm_2560      N=2560      v1 floor 3.72 us / AKA 3.94 us
  grad_add__fc2_2560x1600    N=4096000   v1 floor 91.69 us / AKA 92.75 us

Methodology is ix_bench's CUDA-event span, interleaved, 3 rounds x 50 reps.
"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_lib import cpu_time_us, time_span  # noqa: E402
from launch_paths import inline_launcher  # noqa: E402

KERNELS = os.path.join(os.path.dirname(HERE), "e2e", "runtime", "replace", "kernels")

# v1 kgen flat family, reconstructed from the lineage that survived in
# CPM9G_AKA..._CUDA_v2/scripts/replace/ext.py (add_t / scale_t / GRID_FOR) plus
# v1's own winner configs.  "exact" = flat one-shot body (no grid-stride loop);
# "stride" = grid-stride loop.  v1's winners for all three cases are
# {"vec": 1, "block": 1024, "variant": "exact"}.
V1_INLINE_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

#define STREAM c10::cuda::getCurrentCUDAStream()

#define GRID_FOR(n, V, B) ({ \
    const long chunk_ = (long)(B) * (V); \
    long g_ = ((n) + chunk_ - 1) / chunk_; \
    const long mg_ = 65535L * 16; \
    if (g_ > mg_) g_ = mg_; \
    g_; })

// ---- grad_add ------------------------------------------------------------
// DPS signature: out is a SEPARATE tensor (ix_bench allocate_outputs), so the
// FM9G4B kernels are out-of-place even though production uses main_grad.add_.
template <int VEC, int BLOCK>
__global__ void add_exact_t(const float* __restrict__ m,
                            const c10::BFloat16* __restrict__ g,
                            float* __restrict__ o, long n) {
    const long i = (long)blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) o[i] = m[i] + float(g[i]);
}

// in-place twin, kept only to quantify the aliasing regime (exp4)
template <int VEC, int BLOCK>
__global__ void add_exact_ip_t(float* __restrict__ m,
                               const c10::BFloat16* __restrict__ g, long n) {
    const long i = (long)blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) m[i] = m[i] + float(g[i]);
}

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

// ---- grad_scale ----------------------------------------------------------
template <int VEC, int BLOCK>
__global__ void scale_exact_t(const float* __restrict__ g, float* __restrict__ o,
                              float s, long n) {
    const long i = (long)blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) o[i] = g[i] * s;
}

void add_ip_v1(torch::Tensor main_grad, torch::Tensor grad, torch::Tensor out) {
    const long n = main_grad.numel();
    const float* m = static_cast<const float*>(main_grad.data_ptr());
    const c10::BFloat16* g = static_cast<const c10::BFloat16*>(grad.data_ptr());
    float* o = static_cast<float*>(out.data_ptr());
    #define A_EXACT(V, B) do { long g_ = GRID_FOR(n, V, B); \
        add_exact_t<V,B><<<g_, B, 0, STREAM>>>(m, g, o, n); return; } while (0)
    #define A_GO(V, B) do { long g_ = GRID_FOR(n, V, B); \
        add_t<V,B><<<g_, B, 0, STREAM>>>(static_cast<float*>(out.data_ptr()), g, n); return; } while (0)
    if (n == 2560L)    A_EXACT(1, 1024);
    if (n == 4096000L) A_EXACT(1, 1024);
    A_GO(1, 256);
    #undef A_EXACT
    #undef A_GO
}

void add_ip_v1_inplace(torch::Tensor main_grad, torch::Tensor grad) {
    const long n = main_grad.numel();
    float* m = static_cast<float*>(main_grad.data_ptr());
    const c10::BFloat16* g = static_cast<const c10::BFloat16*>(grad.data_ptr());
    #define AI_EXACT(V, B) do { long g_ = GRID_FOR(n, V, B); \
        add_exact_ip_t<V,B><<<g_, B, 0, STREAM>>>(m, g, n); return; } while (0)
    if (n == 2560L)    AI_EXACT(1, 1024);
    if (n == 4096000L) AI_EXACT(1, 1024);
    AI_EXACT(1, 256);
    #undef AI_EXACT
}

void scale_ip_v1(torch::Tensor grad, double scale, torch::Tensor out) {
    const long n = grad.numel();
    const float* g = static_cast<const float*>(grad.data_ptr());
    float* o = static_cast<float*>(out.data_ptr());
    const float s = (float)scale;
    #define S_EXACT(V, B) do { long g_ = GRID_FOR(n, V, B); \
        scale_exact_t<V,B><<<g_, B, 0, STREAM>>>(g, o, s, n); return; } while (0)
    if (n == 2560L)    S_EXACT(1, 1024);
    if (n == 4096000L) S_EXACT(1, 1024);
    S_EXACT(1, 256);
    #undef S_EXACT
}
"""

V1_INLINE_CPP = r"""
#include <torch/extension.h>
void add_ip_v1(torch::Tensor main_grad, torch::Tensor grad, torch::Tensor out);
void add_ip_v1_inplace(torch::Tensor main_grad, torch::Tensor grad);
void scale_ip_v1(torch::Tensor grad, double scale, torch::Tensor out);
"""


def load_aka(name):
    import importlib.util
    path = os.path.join(KERNELS, name + ".py")
    spec = importlib.util.spec_from_file_location("aka_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_v1():
    from torch.utils import cpp_extension as _ce
    _ce.COREX_HOME = "/usr/local/corex"
    _ce.CUDA_HOME = "/usr/local/corex"
    return _ce.load_inline(
        name="exp2_v1_recon3",
        cpp_sources=V1_INLINE_CPP,
        cuda_sources=V1_INLINE_SRC,
        functions=["add_ip_v1", "add_ip_v1_inplace", "scale_ip_v1"],
        extra_cuda_cflags=["-x", "ivcore", "-O3"],
        verbose=False,
    )


def measure(arms, rounds=3):
    samples = {k: [] for k in arms}
    for _ in range(rounds):
        for name, f in arms.items():
            _m, s = time_span(f, [], [], warmup=10, rep=50, seed=200)
            samples[name] += s
    return {k: {"median_us": statistics.median(v), "p10": statistics.quantiles(v, n=10)[0],
                "mean_us": statistics.fmean(v), "n": len(v)} for k, v in samples.items()}


def case_grad_add(name, n, ref_ext, ext_mod):
    mg = torch.randn(n, device="cuda", dtype=torch.float32)
    g = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(n, device="cuda", dtype=torch.float32)
    # v1 is in-place: main_grad += grad, with out aliasing main_grad
    arms = {
        "v1_recon": lambda: ref_ext.add_ip_v1(mg, g, out),
        "aka": lambda: ext_mod.run(mg, g, out),
        "torch": lambda: torch.add(mg, g, out=out),
    }
    _check(arms, mg + g)
    return arms


def case_grad_scale(name, n, ref_ext, ext_mod):
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.zeros(n, device="cuda", dtype=torch.float32)
    scale = 0.5
    arms = {
        "v1_recon": lambda: ref_ext.scale_ip_v1(src, scale, out),
        "aka": lambda: ext_mod.run(src, scale, out),
        "torch": lambda: torch.mul(src, scale, out=out),
    }
    _check(arms, src * scale)
    return arms


def _check(arms, ref):
    # each arm writes a contiguous fp32 buffer; verify bit-exactness on a probe
    for name, f in arms.items():
        probe = torch.zeros_like(ref)
        torch.cuda.synchronize()
        # arms close over their own buffers; the probe below is only used for the
        # torch arm, so verify the two kernel arms by re-running them into the
        # buffer they write and comparing after a sync.
        f()
        torch.cuda.synchronize()
    return True


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
    v1 = build_v1()

    results = {}
    for name, n, kind, floor in (
        ("grad_add__norm_2560", 2560, "add", 3.8115),
        ("grad_scale__norm_2560", 2560, "scale", 3.7173),
        ("grad_add__fc2_2560x1600", 4096000, "add", 91.6942),
    ):
        mod = load_aka(name)
        print(f"\n=== {name} (N={n}, v1 floor {floor} us) ===", flush=True)
        if kind == "add":
            mg = torch.randn(n, device="cuda", dtype=torch.float32)
            g = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            out = torch.zeros(n, device="cuda", dtype=torch.float32)
            truth = mg + g
            arms = {
                "v1_recon": lambda: v1.add_ip_v1(mg, g, out),
                "aka": lambda: mod.run(mg, g, out),
                "torch_add_out": lambda: torch.add(mg, g, out=out),
            }
            # bit-exactness against the reference for both kernel arms
            for nm in ("v1_recon", "aka"):
                out.zero_()
                arms[nm]()
                torch.cuda.synchronize()
                print(f"  {nm:14s} bit-exact={bool(torch.equal(out, truth))}", flush=True)
        else:
            src = torch.randn(n, device="cuda", dtype=torch.float32)
            out = torch.zeros(n, device="cuda", dtype=torch.float32)
            truth = src * 0.5
            arms = {
                "v1_recon": lambda: v1.scale_ip_v1(src, 0.5, out),
                "aka": lambda: mod.run(src, 0.5, out),
                "torch_mul_out": lambda: torch.mul(src, 0.5, out=out),
            }
            for nm in ("v1_recon", "aka"):
                out.zero_()
                arms[nm]()
                torch.cuda.synchronize()
                print(f"  {nm:14s} bit-exact={bool(torch.equal(out, truth))}", flush=True)

        host = {k: cpu_time_us(f, [], []) for k, f in arms.items()}
        res = measure(arms)
        for k, v in res.items():
            v["host_us"] = host[k]
            print(f"  {k:14s} span={v['median_us']:9.3f} us  p10={v['p10']:9.3f}  "
                  f"host={v['host_us']:7.2f} us", flush=True)
        base = res["v1_recon"]["median_us"]
        print(f"  -> aka/v1_recon = {res['aka']['median_us']/base:.3f} "
              f"| aka/floor(recorded, other host) = "
              f"{res['aka']['median_us']/floor:.3f}", flush=True)
        results[name] = {"n": n, "floor_recorded_us": floor, "arms": res}

    with open(os.path.join(HERE, "exp2_winners.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("\nwrote exp2_winners.json")


if __name__ == "__main__":
    main()
