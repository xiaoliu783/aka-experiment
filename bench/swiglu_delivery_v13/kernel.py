# V13 experiment: v10 wide-LDS Gluon swiglu for sm_70 + issue-overhead removal.
#
#   gate = x @ w_gate^T          # [M, K] x [K, N] -> [M, N]
#   up   = x @ w_up^T            # [M, K] x [K, N] -> [M, N]
#   out  = silu(gate) * up       # elementwise, fp16 output
#
# Algorithm, tiling (16x32x64), grid (64 CTAs), warp count (4), numerics (fp32
# FMA over ascending k, fp32 sigmoid epilogue), wide-LDS.128 k-grouped fragment
# loads and xor-swizzled SMEM are identical to the v10 incumbent. This version
# removes pure issue-slot overhead from the mainloop:
#
# 1. Scalar-uniform fast path: when the CTA's tile is fully in-bounds
#    (m/n edges and K % BLOCK_K == 0, all scalar-uniform conditions), the
#    staging loads run WITHOUT vector masks. The masked fallback path is
#    retained for arbitrary shapes. Steady-state chunks previously recomputed
#    (k < k_rem) vector masks for all 3 loads every iteration.
# 2. The final chunk is peeled out of the pipelined loop: it needs no
#    prefetch, no staging stores, and no trailing barrier. Previously the last
#    iteration issued 3 fully-masked-off LDGs + cvt + STS that were never read.
#
# Numerics are bit-identical to v10: same fragments, same ascending-k FMA
# order, same fp32 epilogue.
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl


@gluon.jit
def _chunk_fma(xsb, gsb, usb, acc_g, acc_u,
               BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr,
               BLOCK_K: ttgl.constexpr):
    # Layouts identical to the v10 incumbent; see kernel-level comment.
    L_ACC: ttgl.constexpr = ttgl.BlockedLayout([2, 1], [4, 8], [4, 1], [1, 0])
    L_A4: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [8, 4], [1, 4], [0, 1])
    L_G4: ttgl.constexpr = ttgl.BlockedLayout([2, 4], [4, 8], [4, 1], [1, 0])
    L_A_SL: ttgl.constexpr = ttgl.SliceLayout(0, L_ACC)
    L_G_SL: ttgl.constexpr = ttgl.SliceLayout(1, L_ACC)

    for kg in ttgl.static_range(0, BLOCK_K, 4):
        a4 = ttgl.reshape(xsb.slice(kg, 4, dim=1).load(L_A4),
                          [BLOCK_M, 2, 2])
        g4 = ttgl.reshape(gsb.slice(kg, 4, dim=1).load(L_G4),
                          [BLOCK_N, 2, 2])
        u4 = ttgl.reshape(usb.slice(kg, 4, dim=1).load(L_G4),
                          [BLOCK_N, 2, 2])

        # k = kg + 2*i + j; split peels j then i. Per-thread ownership of
        # each [rows] slice matches the v10 slice layouts, so the converts
        # are register-renames only (asserted trivial at compile time).
        a_p, a_q = ttgl.split(a4)
        g_p, g_q = ttgl.split(g4)
        u_p, u_q = ttgl.split(u4)
        a_e0, a_e2 = ttgl.split(a_p)
        a_e1, a_e3 = ttgl.split(a_q)
        g_e0, g_e2 = ttgl.split(g_p)
        g_e1, g_e3 = ttgl.split(g_q)
        u_e0, u_e2 = ttgl.split(u_p)
        u_e1, u_e3 = ttgl.split(u_q)

        a_0 = ttgl.expand_dims(
            ttgl.convert_layout(a_e0, L_A_SL, assert_trivial=True), 0)
        g_0 = ttgl.expand_dims(
            ttgl.convert_layout(g_e0, L_G_SL, assert_trivial=True), 1)
        u_0 = ttgl.expand_dims(
            ttgl.convert_layout(u_e0, L_G_SL, assert_trivial=True), 1)
        acc_g = ttgl.fma(g_0, a_0, acc_g)
        acc_u = ttgl.fma(u_0, a_0, acc_u)

        a_1 = ttgl.expand_dims(
            ttgl.convert_layout(a_e1, L_A_SL, assert_trivial=True), 0)
        g_1 = ttgl.expand_dims(
            ttgl.convert_layout(g_e1, L_G_SL, assert_trivial=True), 1)
        u_1 = ttgl.expand_dims(
            ttgl.convert_layout(u_e1, L_G_SL, assert_trivial=True), 1)
        acc_g = ttgl.fma(g_1, a_1, acc_g)
        acc_u = ttgl.fma(u_1, a_1, acc_u)

        a_2 = ttgl.expand_dims(
            ttgl.convert_layout(a_e2, L_A_SL, assert_trivial=True), 0)
        g_2 = ttgl.expand_dims(
            ttgl.convert_layout(g_e2, L_G_SL, assert_trivial=True), 1)
        u_2 = ttgl.expand_dims(
            ttgl.convert_layout(u_e2, L_G_SL, assert_trivial=True), 1)
        acc_g = ttgl.fma(g_2, a_2, acc_g)
        acc_u = ttgl.fma(u_2, a_2, acc_u)

        a_3 = ttgl.expand_dims(
            ttgl.convert_layout(a_e3, L_A_SL, assert_trivial=True), 0)
        g_3 = ttgl.expand_dims(
            ttgl.convert_layout(g_e3, L_G_SL, assert_trivial=True), 1)
        u_3 = ttgl.expand_dims(
            ttgl.convert_layout(u_e3, L_G_SL, assert_trivial=True), 1)
        acc_g = ttgl.fma(g_3, a_3, acc_g)
        acc_u = ttgl.fma(u_3, a_3, acc_u)

    return acc_g, acc_u


@gluon.jit
def _swiglu_gluon_kernel(
    x_ptr, wg_ptr, wu_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wgn, stride_wgk,
    stride_wun, stride_wuk,
    stride_om, stride_on,
    BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr, BLOCK_K: ttgl.constexpr,
):
    # Transposed-accumulator layout on [BLOCK_N, BLOCK_M]: thread owns 2
    # consecutive n-rows x {m, m+8} (16x32 tile, 4 warps, 128 threads,
    # 4 outputs/matrix).
    L_ACC: ttgl.constexpr = ttgl.BlockedLayout([2, 1], [4, 8], [4, 1], [1, 0])

    # Staging load layouts, all natural orientation with 8 contiguous fp16 per
    # thread along global-contiguous K (LDG.128).
    L_LDX: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    L_LDW: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])

    # All SMEM is k-contiguous with the v10 xor swizzle over 16B units
    # (vec=4 fp32, 8 phases across 8 rows): the 8 distinct rows a warp touches
    # in each wide fragment load land in 8 distinct 16B units (conflict-free),
    # and the 16B staging stores stay conflict-free per wavefront.
    SMEM_W: ttgl.constexpr = ttgl.SwizzledSharedLayout(4, 1, 8, order=[1, 0])

    pid_m = ttgl.program_id(0)
    pid_n = ttgl.program_id(1)

    mx = ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, L_LDX))
    kx = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(0, L_LDX))
    nw = ttgl.arange(0, BLOCK_N, layout=ttgl.SliceLayout(1, L_LDW))
    kw = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(0, L_LDW))

    offs_m = pid_m * BLOCK_M + mx
    offs_n = pid_n * BLOCK_N + nw

    # All tiles natural orientation: element [row, k].
    x_ptrs = x_ptr + ttgl.expand_dims(offs_m, 1) * stride_xm \
        + ttgl.expand_dims(kx, 0) * stride_xk
    wg_ptrs = wg_ptr + ttgl.expand_dims(offs_n, 1) * stride_wgn \
        + ttgl.expand_dims(kw, 0) * stride_wgk
    wu_ptrs = wu_ptr + ttgl.expand_dims(offs_n, 1) * stride_wun \
        + ttgl.expand_dims(kw, 0) * stride_wuk

    mask_x_base = ttgl.expand_dims(offs_m < M, 1)
    mask_w_base = ttgl.expand_dims(offs_n < N, 1)

    # Scalar-uniform fast-path condition: the whole CTA tile is in-bounds and
    # K divides BLOCK_K, so every staging load of every chunk is full.
    full_tile = ((pid_m + 1) * BLOCK_M <= M) \
        & ((pid_n + 1) * BLOCK_N <= N) & (K % BLOCK_K == 0)

    xs = ttgl.allocate_shared_memory(ttgl.float32, [2, BLOCK_M, BLOCK_K], SMEM_W)
    gs = ttgl.allocate_shared_memory(ttgl.float32, [2, BLOCK_N, BLOCK_K], SMEM_W)
    us = ttgl.allocate_shared_memory(ttgl.float32, [2, BLOCK_N, BLOCK_K], SMEM_W)

    # Prologue: stage chunk 0 (converted to fp32) into buffer 0.
    if full_tile:
        a_t = ttgl.load(x_ptrs).to(ttgl.float32)
        g_t = ttgl.load(wg_ptrs).to(ttgl.float32)
        u_t = ttgl.load(wu_ptrs).to(ttgl.float32)
    else:
        mask_x = mask_x_base & ttgl.expand_dims(kx < K, 0)
        mask_w = mask_w_base & ttgl.expand_dims(kw < K, 0)
        a_t = ttgl.load(x_ptrs, mask=mask_x, other=0.0).to(ttgl.float32)
        g_t = ttgl.load(wg_ptrs, mask=mask_w, other=0.0).to(ttgl.float32)
        u_t = ttgl.load(wu_ptrs, mask=mask_w, other=0.0).to(ttgl.float32)
    xs.index(0).store(a_t)
    gs.index(0).store(g_t)
    us.index(0).store(u_t)
    ttgl.thread_barrier()

    acc_g = ttgl.full([BLOCK_N, BLOCK_M], 0.0, ttgl.float32, layout=L_ACC)
    acc_u = ttgl.full([BLOCK_N, BLOCK_M], 0.0, ttgl.float32, layout=L_ACC)

    num_chunks = ttgl.cdiv(K, BLOCK_K)
    # Pipelined loop over chunks 0..num_chunks-2: prefetch chunk c+1, compute
    # chunk c from SMEM, store the prefetched tile into the other buffer.
    for c in range(num_chunks - 1):
        buf = c % 2
        nbuf = (c + 1) % 2

        x_ptrs += BLOCK_K * stride_xk
        wg_ptrs += BLOCK_K * stride_wgk
        wu_ptrs += BLOCK_K * stride_wuk
        if full_tile:
            a_n = ttgl.load(x_ptrs).to(ttgl.float32)
            g_n = ttgl.load(wg_ptrs).to(ttgl.float32)
            u_n = ttgl.load(wu_ptrs).to(ttgl.float32)
        else:
            k_rem = K - (c + 1) * BLOCK_K
            mask_x_n = mask_x_base & ttgl.expand_dims(kx < k_rem, 0)
            mask_w_n = mask_w_base & ttgl.expand_dims(kw < k_rem, 0)
            a_n = ttgl.load(x_ptrs, mask=mask_x_n, other=0.0).to(ttgl.float32)
            g_n = ttgl.load(wg_ptrs, mask=mask_w_n, other=0.0).to(ttgl.float32)
            u_n = ttgl.load(wu_ptrs, mask=mask_w_n, other=0.0).to(ttgl.float32)

        acc_g, acc_u = _chunk_fma(xs.index(buf), gs.index(buf),
                                  us.index(buf), acc_g, acc_u,
                                  BLOCK_M, BLOCK_N, BLOCK_K)

        # Store the prefetched chunk into the other buffer. Safe: that buffer
        # was last read in iteration c-1, closed by this loop's barrier.
        xs.index(nbuf).store(a_n)
        gs.index(nbuf).store(g_n)
        us.index(nbuf).store(u_n)
        ttgl.thread_barrier()

    # Peeled final chunk: its tile is already staged; nothing follows it, so
    # no prefetch, no stores, and no barrier.
    lbuf = (num_chunks - 1) % 2
    acc_g, acc_u = _chunk_fma(xs.index(lbuf), gs.index(lbuf), us.index(lbuf),
                              acc_g, acc_u, BLOCK_M, BLOCK_N, BLOCK_K)

    # silu(gate) * up in fp32, identical arithmetic order to the incumbent:
    # sig = 1 / (1 + exp(-g)); res = (g * sig) * u  (all on acc_t [BN, BM])
    sig = 1.0 / (1.0 + ttgl.exp(-acc_g))
    res = acc_g * sig * acc_u

    # Transposed store: acc_t[n, m] -> out[m, n].
    offs_on = pid_n * BLOCK_N + ttgl.arange(0, BLOCK_N,
                                            layout=ttgl.SliceLayout(1, L_ACC))
    offs_om = pid_m * BLOCK_M + ttgl.arange(0, BLOCK_M,
                                            layout=ttgl.SliceLayout(0, L_ACC))
    out_ptrs = out_ptr + ttgl.expand_dims(offs_om, 0) * stride_om \
        + ttgl.expand_dims(offs_on, 1) * stride_on
    mask_o = ttgl.expand_dims(offs_om < M, 0) & ttgl.expand_dims(offs_on < N, 1)
    ttgl.store(out_ptrs, res.to(ttgl.float16), mask=mask_o)


def run(x, w_gate, w_up, out):
    M, K = x.shape
    N = w_gate.shape[0]

    BLOCK_M, BLOCK_N, BLOCK_K = 16, 32, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _swiglu_gluon_kernel[grid](
        x, w_gate, w_up, out,
        M, N, K,
        x.stride(0), x.stride(1),
        w_gate.stride(0), w_gate.stride(1),
        w_up.stride(0), w_up.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
        maxnreg=168,
    )
