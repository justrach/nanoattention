// MSL 4.0/4.1 MPP (NAX) BF16 Q4 g=64 W*X^T kernels for Muse-Glimmer-1.5-30B.
// Loaded separately via `fm_open_fast_hybrid(source, glimmer_mpp_source)`.
// Uses exact MLX dequant arithmetic bfloat4(fma(float4(q), sw, bw)) and
// #pragma clang loop unroll(full).
//
// Kernels:
//   - mk_gl_q4_bf16_nax_tg_128x64: double-buffered TG-shared W (16 KiB), BM=128 BN=64 BK=64, 4 SGs (group=128)
//   - mk_gl_q4_bf16_nax_tg_64x64:  double-buffered TG-shared W (16 KiB), BM=64  BN=64 BK=64, 4 SGs (group=128)
//     Both take pre-packed tight BF16 X[rows, K] (ushort/bfloat buffer 0) from mk_gl_f32_to_bf16.
//   - mk_gl_q4_bf16_nax_16x128:    zero-TG direct-CT 32x16x32/SG, BM=16 BN=128 BK=64, 4 SGs (group=128)
//     Reads FP32 X directly from arena/src (no Stage A buffer), ideal for DFlash2 verify & draft.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

inline void gl_mpp_swizzle(uint tgid, uint m_tiles, uint n_tiles, thread uint &tm, thread uint &tn) {
    constexpr uint GROUP_M = 8u;
    if (m_tiles < 4u) {
        tn = tgid % n_tiles;
        tm = tgid / n_tiles;
        return;
    }
    const uint panel_tiles = GROUP_M * n_tiles;
    const uint panel = tgid / panel_tiles;
    const uint first_m = panel * GROUP_M;
    const uint group_m = min(GROUP_M, m_tiles - first_m);
    const uint in_panel = tgid - panel * panel_tiles;
    tm = first_m + (in_panel % group_m);
    tn = in_panel / group_m;
}

inline uint gl_mpp_load_u32(device const uchar *wb, ulong off) {
    return uint(wb[off]) | (uint(wb[off + 1ul]) << 8u) |
           (uint(wb[off + 2ul]) << 16u) | (uint(wb[off + 3ul]) << 24u);
}

inline void gl_mpp_unpack8_exact(uint vw, float sw, float bw, thread bfloat4 &lo, thread bfloat4 &hi) {
    const float4 q0 = float4(
        float(vw & 0xfu), float((vw >> 4u) & 0xfu),
        float((vw >> 8u) & 0xfu), float((vw >> 12u) & 0xfu));
    const float4 q1 = float4(
        float((vw >> 16u) & 0xfu), float((vw >> 20u) & 0xfu),
        float((vw >> 24u) & 0xfu), float((vw >> 28u) & 0xfu));
    lo = bfloat4(fma(q0, sw, bw));
    hi = bfloat4(fma(q1, sw, bw));
}

template <bool W_AL8>
inline void gl_mpp_unpack_row32(
    device const uchar *wptr,
    uint g,
    float sw,
    float bw,
    threadgroup bfloat4 *wdst) {
    const ulong off = ulong(g) * 32ul;
    uint4 packed;
    if (W_AL8) {
        const uint2 p0 = *reinterpret_cast<const device uint2 *>(wptr + off);
        const uint2 p1 = *reinterpret_cast<const device uint2 *>(wptr + off + 8ul);
        packed = uint4(p0, p1);
    } else {
        packed = uint4(
            gl_mpp_load_u32(wptr, off + 0ul),
            gl_mpp_load_u32(wptr, off + 4ul),
            gl_mpp_load_u32(wptr, off + 8ul),
            gl_mpp_load_u32(wptr, off + 12ul));
    }
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        bfloat4 lo, hi;
        gl_mpp_unpack8_exact(packed[w], sw, bw, lo, hi);
        wdst[w * 2u + 0u] = lo;
        wdst[w * 2u + 1u] = hi;
    }
}

template <uint BM, bool W_AL8>
inline void gl_q4_bf16_nax_tg_impl(
    device const bfloat *X,
    device const uchar *W,
    device const uchar *S,
    device const uchar *B,
    device float *dst,
    constant MK &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const uint M = p.rows;
    const uint N = p.m;
    const uint K = p.n;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6u;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    gl_mpp_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(int(K), int(M)));
    auto tWs0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(tWs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const uint wr = lid >> 1u;
    const uint wc_half = lid & 1u;
    const uint gn = min(n0 + wr, N - 1u);
    device const uchar *wptr = W + p.w + ulong(gn) * rb + ulong(wc_half * 16u);
    const ulong sb_base = p.s + ulong(gn) * ulong(groups) * 2ul;
    const ulong bb_base = p.b + ulong(gn) * ulong(groups) * 2ul;
    const uint dst_off = wr * 64u + wc_half * 32u;

    {
        const float sw = W_AL8 ? mk_load_bf16_al2(S, sb_base) : mk_load_bf16_u(S, sb_base);
        const float bw = W_AL8 ? mk_load_bf16_al2(B, bb_base) : mk_load_bf16_u(B, bb_base);
        gl_mpp_unpack_row32<W_AL8>(wptr, 0u, sw, bw, reinterpret_cast<threadgroup bfloat4 *>(Ws0 + dst_off));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
        if (g + 1u < groups) {
            threadgroup bfloat *wnxt = (((g + 1u) & 1u) == 0u) ? Ws0 : Ws1;
            const ulong goff = ulong(g + 1u) * 2ul;
            const float sw = W_AL8 ? mk_load_bf16_al2(S, sb_base + goff) : mk_load_bf16_u(S, sb_base + goff);
            const float bw = W_AL8 ? mk_load_bf16_al2(B, bb_base + goff) : mk_load_bf16_u(B, bb_base + goff);
            gl_mpp_unpack_row32<W_AL8>(wptr, g + 1u, sw, bw, reinterpret_cast<threadgroup bfloat4 *>(wnxt + dst_off));
        }
        auto sX = tX.slice(int(g << 6u), int(m0));
        if ((g & 1u) == 0u) op.run(sX, tWs0, acc);
        else                op.run(sX, tWs1, acc);
        if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (row < M && col < N) {
            const float v = acc[i];
            dst[p.y + ulong(p.row0 + row) * p.ys + col] = round_out ? mk_bf16(v) : v;
        }
    }
}

template <uint BM>
inline void gl_q4_bf16_nax_tg_dispatch(
    device const bfloat *X,
    device const uchar *W,
    device const uchar *S,
    device const uchar *B,
    device float *dst,
    constant MK &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const bool w_al8 =
        ((p.w & 7ul) == 0ul) && (((ulong)W & 7ul) == 0ul) &&
        ((p.s & 1ul) == 0ul) && (((ulong)S & 1ul) == 0ul) &&
        ((p.b & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    if (w_al8) {
        gl_q4_bf16_nax_tg_impl<BM, true>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
    } else {
        gl_q4_bf16_nax_tg_impl<BM, false>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
    }
}

kernel void mk_gl_q4_bf16_nax_tg_128x64(
    device const bfloat *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const uchar *S [[buffer(2)]],
    device const uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_q4_bf16_nax_tg_dispatch<128u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void mk_gl_q4_bf16_nax_tg_64x64(
    device const bfloat *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const uchar *S [[buffer(2)]],
    device const uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_q4_bf16_nax_tg_dispatch<64u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// Zero-TG direct-CT 32x16x32/SG, BM=16 BN=128 (4 SGs, group=128). Reads FP32 X directly.
template <bool W_AL4, bool X_AL16>
inline void gl_q4_bf16_nax_16x128_impl(
    device const float *src,
    device const uchar *wb,
    device const uchar *sb,
    device const uchar *bb,
    device float *dst,
    constant MK &p,
    uint tgid,
    uint sg,
    uint lane) {
    const uint M = p.rows;
    const uint N = p.m;
    const uint K = p.n;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + 15u) >> 4u;
    const uint n_tiles = (N + 127u) >> 7u;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    gl_mpp_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint t_sg = tm * 16u;
    const uint n_sg = tn * 128u + sg * 32u;
    if (t_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;

    constexpr auto desc = matmul2d_descriptor(
        32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    device const uchar *w_row[4];
    ulong s_base[4], b_base[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint ni = min(n_sg + (r >> 1u) * 16u + (r & 1u) * 8u + fm, N - 1u);
        w_row[r] = wb + p.w + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = p.s + ulong(ni) * ulong(groups) * 2ul;
        b_base[r] = p.b + ulong(ni) * ulong(groups) * 2ul;
    }
    device const float *x_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint tr = min(t_sg + r * 8u + fm, M - 1u);
        x_row[r] = src + p.x + ulong(p.row0 + tr) * p.xs + ulong(fcol);
    }

    for (uint g = 0u; g < groups; ++g) {
        const ulong goff = ulong(g) * 2ul;
        float sw[4], bw[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            sw[r] = W_AL4 ? mk_load_bf16_al2(sb, s_base[r] + goff) : mk_load_bf16_u(sb, s_base[r] + goff);
            bw[r] = W_AL4 ? mk_load_bf16_al2(bb, b_base[r] + goff) : mk_load_bf16_u(bb, b_base[r] + goff);
        }
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            #pragma clang loop unroll(full)
            for (uint nb = 0u; nb < 2u; ++nb) {
                const uint vw0 = W_AL4
                    ? *reinterpret_cast<const device uint *>(w_row[nb * 2u + 0u] + kb)
                    : gl_mpp_load_u32(w_row[nb * 2u + 0u], kb);
                const uint vw1 = W_AL4
                    ? *reinterpret_cast<const device uint *>(w_row[nb * 2u + 1u] + kb)
                    : gl_mpp_load_u32(w_row[nb * 2u + 1u], kb);
                bfloat4 a0l, a0h, a1l, a1h;
                gl_mpp_unpack8_exact(vw0, sw[nb * 2u + 0u], bw[nb * 2u + 0u], a0l, a0h);
                gl_mpp_unpack8_exact(vw1, sw[nb * 2u + 1u], bw[nb * 2u + 1u], a1l, a1h);
                const uint base = nb * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[base + 0u + j] = a0l[j];
                    ct_a[base + 4u + j] = a1l[j];
                    ct_a[base + 8u + j] = a0h[j];
                    ct_a[base + 12u + j] = a1h[j];
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                float4 fx0, fx1;
                if (X_AL16) {
                    fx0 = *reinterpret_cast<const device float4 *>(x_row[r] + k_off);
                    fx1 = *reinterpret_cast<const device float4 *>(x_row[r] + k_off + 4u);
                } else {
                    device const float *px = x_row[r] + k_off;
                    fx0 = float4(px[0], px[1], px[2], px[3]);
                    fx1 = float4(px[4], px[5], px[6], px[7]);
                }
                const bfloat4 x0 = bfloat4(fx0);
                const bfloat4 x1 = bfloat4(fx1);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_b[r * 4u + j] = x0[j];
                    ct_b[8u + r * 4u + j] = x1[j];
                }
            }
            op.run(ct_a, ct_b, ct_c);
        }
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint nb = 0u; nb < 2u; ++nb) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = n_sg + nb * 16u + fm + r * 8u;
            if (ni >= N) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint ti = t_sg + fn + j;
                if (ti < M) {
                    const float v = ct_c[nb * 8u + r * 4u + j];
                    dst[p.y + ulong(p.row0 + ti) * p.ys + ni] = round_out ? mk_bf16(v) : v;
                }
            }
        }
    }
}

kernel void mk_gl_q4_bf16_nax_16x128(
    device const float *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]],
    device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool w_al4 =
        ((p.w & 3ul) == 0ul) && (((ulong)wb & 3ul) == 0ul) &&
        ((p.s & 1ul) == 0ul) && (((ulong)sb & 1ul) == 0ul) &&
        ((p.b & 1ul) == 0ul) && (((ulong)bb & 1ul) == 0ul);
    const bool x_al16 =
        ((((ulong)(src + p.x)) & 15ul) == 0ul) && ((p.xs & 3u) == 0u);
    if (w_al4 && x_al16) {
        gl_q4_bf16_nax_16x128_impl<true, true>(src, wb, sb, bb, dst, p, tgid, sg, lane);
    } else if (x_al16) {
        gl_q4_bf16_nax_16x128_impl<false, true>(src, wb, sb, bb, dst, p, tgid, sg, lane);
    } else {
        gl_q4_bf16_nax_16x128_impl<false, false>(src, wb, sb, bb, dst, p, tgid, sg, lane);
    }
}

// Split-K BN=16 BM=16 NAX Q4 g=64 (16x16x32/SG, verified 19.0 ms 52L+head vs 64.9 ms 16x128).
// SK=8 (256 threads) excels on N<=6656; SK=4 (128 threads) excels on N>6656 & small-N prefill.
template <uint SK, bool X_IS_BF16, bool W_AL4, bool X_AL16>
inline void gl_q4_bf16_nax_16x16_sk_impl(
    device const uchar *src_raw,
    device const uchar *wb,
    device const uchar *sb,
    device const uchar *bb,
    device float *dst,
    constant MK &p,
    uint tgid,
    uint sg,
    uint lane,
    threadgroup float *red) {
    const uint M = p.rows;
    const uint N = p.m;
    const uint K = p.n;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint n_tiles = (N + 15u) >> 4u;
    const uint m_tiles = (M + 15u) >> 4u;
    if (tgid >= m_tiles * n_tiles) return;

    const uint tm = tgid / n_tiles;
    const uint tn = tgid % n_tiles;
    const uint t_sg = tm * 16u;
    const uint n_sg = tn * 16u;
    if (t_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    device const uchar *w_row[2];
    ulong s_base[2], b_base[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n_sg + r * 8u + fm, N - 1u);
        w_row[r] = wb + p.w + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = p.s + ulong(ni) * ulong(groups) * 2ul;
        b_base[r] = p.b + ulong(ni) * ulong(groups) * 2ul;
    }

    device const bfloat *xb_row[2];
    device const float *xf_row[2];
    const device bfloat *src_b = reinterpret_cast<const device bfloat *>(src_raw);
    const device float *src_f = reinterpret_cast<const device float *>(src_raw);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint tr = min(t_sg + r * 8u + fm, M - 1u);
        xb_row[r] = src_b + ulong(tr) * ulong(K) + ulong(fcol);
        xf_row[r] = src_f + p.x + ulong(p.row0 + tr) * p.xs + ulong(fcol);
    }

    for (uint g = sg; g < groups; g += SK) {
        const ulong goff = ulong(g) * 2ul;
        const float sw0 = W_AL4 ? mk_load_bf16_al2(sb, s_base[0] + goff) : mk_load_bf16_u(sb, s_base[0] + goff);
        const float bw0 = W_AL4 ? mk_load_bf16_al2(bb, b_base[0] + goff) : mk_load_bf16_u(bb, b_base[0] + goff);
        const float sw1 = W_AL4 ? mk_load_bf16_al2(sb, s_base[1] + goff) : mk_load_bf16_u(sb, s_base[1] + goff);
        const float bw1 = W_AL4 ? mk_load_bf16_al2(bb, b_base[1] + goff) : mk_load_bf16_u(bb, b_base[1] + goff);
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            const uint vw0 = W_AL4
                ? *reinterpret_cast<const device uint *>(w_row[0] + kb)
                : gl_mpp_load_u32(w_row[0], kb);
            const uint vw1 = W_AL4
                ? *reinterpret_cast<const device uint *>(w_row[1] + kb)
                : gl_mpp_load_u32(w_row[1], kb);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_mpp_unpack8_exact(vw0, sw0, bw0, a0l, a0h);
            gl_mpp_unpack8_exact(vw1, sw1, bw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_a[0u + j] = a0l[j];
                ct_a[4u + j] = a1l[j];
                ct_a[8u + j] = a0h[j];
                ct_a[12u + j] = a1h[j];
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 x0, x1;
                if (X_IS_BF16) {
                    x0 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + k_off);
                    x1 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + k_off + 4u);
                } else if (X_AL16) {
                    x0 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + k_off));
                    x1 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + k_off + 4u));
                } else {
                    const device float *px = xf_row[r] + k_off;
                    x0 = bfloat4(float4(px[0], px[1], px[2], px[3]));
                    x1 = bfloat4(float4(px[4], px[5], px[6], px[7]));
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_b[r * 4u + j] = x0[j];
                    ct_b[8u + r * 4u + j] = x1[j];
                }
            }
            op.run(ct_a, ct_b, ct_c);
        }
    }

    threadgroup float *my_red = red + sg * 256u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            my_red[(fm + r * 8u) * 16u + fn + j] = ct_c[r * 4u + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = n_sg + fm + r * 8u;
            if (ni >= N) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint ti = t_sg + fn + j;
                if (ti < M) {
                    const uint idx = (fm + r * 8u) * 16u + fn + j;
                    float sum;
                    if (SK == 8u) {
                        sum = ((red[0u * 256u + idx] + red[1u * 256u + idx]) + (red[2u * 256u + idx] + red[3u * 256u + idx])) +
                              ((red[4u * 256u + idx] + red[5u * 256u + idx]) + (red[6u * 256u + idx] + red[7u * 256u + idx]));
                    } else {
                        sum = (red[0u * 256u + idx] + red[1u * 256u + idx]) + (red[2u * 256u + idx] + red[3u * 256u + idx]);
                    }
                    dst[p.y + ulong(p.row0 + ti) * p.ys + ni] = round_out ? mk_bf16(sum) : sum;
                }
            }
        }
    }
}

template <uint SK, bool X_IS_BF16>
inline void gl_q4_bf16_nax_16x16_sk_dispatch(
    device const uchar *src_raw,
    device const uchar *wb,
    device const uchar *sb,
    device const uchar *bb,
    device float *dst,
    constant MK &p,
    uint tgid,
    uint sg,
    uint lane,
    threadgroup float *red) {
    const bool w_al4 =
        ((p.w & 3ul) == 0ul) && (((ulong)wb & 3ul) == 0ul) &&
        ((p.s & 1ul) == 0ul) && (((ulong)sb & 1ul) == 0ul) &&
        ((p.b & 1ul) == 0ul) && (((ulong)bb & 1ul) == 0ul);
    if (X_IS_BF16) {
        if (w_al4) gl_q4_bf16_nax_16x16_sk_impl<SK, true, true, true>(src_raw, wb, sb, bb, dst, p, tgid, sg, lane, red);
        else       gl_q4_bf16_nax_16x16_sk_impl<SK, true, false, true>(src_raw, wb, sb, bb, dst, p, tgid, sg, lane, red);
    } else {
        const device float *src_f = reinterpret_cast<const device float *>(src_raw);
        const bool x_al16 = ((((ulong)(src_f + p.x)) & 15ul) == 0ul) && ((p.xs & 3u) == 0u);
        if (w_al4 && x_al16) gl_q4_bf16_nax_16x16_sk_impl<SK, false, true, true>(src_raw, wb, sb, bb, dst, p, tgid, sg, lane, red);
        else if (x_al16)     gl_q4_bf16_nax_16x16_sk_impl<SK, false, false, true>(src_raw, wb, sb, bb, dst, p, tgid, sg, lane, red);
        else                 gl_q4_bf16_nax_16x16_sk_impl<SK, false, false, false>(src_raw, wb, sb, bb, dst, p, tgid, sg, lane, red);
    }
}

kernel void mk_gl_q4_bf16_nax_16x16_sk8_bf16(
    device const uchar *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]],
    device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8u * 256u];
    gl_q4_bf16_nax_16x16_sk_dispatch<8u, true>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

kernel void mk_gl_q4_bf16_nax_16x16_sk4_bf16(
    device const uchar *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]],
    device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 256u];
    gl_q4_bf16_nax_16x16_sk_dispatch<4u, true>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

kernel void mk_gl_q4_bf16_nax_16x16_sk8_f32(
    device const uchar *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]],
    device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8u * 256u];
    gl_q4_bf16_nax_16x16_sk_dispatch<8u, false>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

kernel void mk_gl_q4_bf16_nax_16x16_sk4_f32(
    device const uchar *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]],
    device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 256u];
    gl_q4_bf16_nax_16x16_sk_dispatch<4u, false>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

// Zero-barrier device-KV BF16 NAX FlashAttention (BQ=64, BK=32, D=128, 4 SGs, 24 KiB TG SRAM).
// Uses zero-copy device tensor slices when the 32-row KV block is fully valid and does not cross
// the ring wrap boundary; copies into KVs_wrap[32 * 128] only for the 1-2 tail/seam blocks.
template <bool GATED_ELEM>
inline void gl_nax_attention_bf16_impl(
    device float *arena,
    device const uchar *Kc,
    device const uchar *Vc,
    constant MK &p,
    uint tgid,
    uint sg,
    uint lane,
    uint lid,
    threadgroup bfloat *Qs,
    threadgroup bfloat *KVs_wrap) {
    const uint NQ = (p.rows + 63u) >> 6u;
    const uint q0 = (tgid % NQ) * 64u;
    const uint h = tgid / NQ;
    if (h >= p.heads) return;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint first = p.pos + p.row0;
    const uint kL = first + p.rows;
    const uint origin = (p.window != 0u && first + 1u > p.window) ? (first + 1u - p.window) : 0u;
    const uint qpos0 = first + q0;
    const uint qlast = first + min(q0 + 64u, p.rows) - 1u;
    const uint kv_stride = p.kv_heads * 128u;
    const ulong slot_words = ulong(kv_stride);

    for (uint i = lid; i < 64u * 32u; i += 128u) {
        const uint r = i >> 5u;
        const uint c4 = i & 31u;
        const float4 qv = (q0 + r < p.rows)
            ? *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + q0 + r) * p.xs + ulong(h) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat *Kb = reinterpret_cast<const device bfloat *>(Kc);
    device const bfloat *Vb = reinterpret_cast<const device bfloat *>(Vc);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(p.capacity)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(p.capacity)));
    auto tKV_wrap = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        KVs_wrap, dextents<int32_t, 2>(128, 32));

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;
    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_all.slice(0, 0)), float>();
    auto ct_p = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_p)>, decltype(tV_all.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint rpos0 = qpos0 + sg * 16u + fm;
    const uint rpos1 = rpos0 + 8u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = p.scale * M_LOG2E_F;
    uint kb_first = 0u;
    if (p.window != 0u && qpos0 + 1u > p.window) kb_first = (qpos0 + 1u - p.window - origin) / 32u;
    const uint kb_end = min((kL - origin + 31u) / 32u, (qlast + 1u - origin + 31u) / 32u);

    for (uint kb = kb_first; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_mod = (c0 < p.capacity) ? c0 : (c0 % p.capacity);
        const bool fast_blk = (c0 + 31u < kL) && (c0_mod + 32u <= p.capacity);

        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                const uint key = c0 + j;
                const bfloat4 kv = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < p.capacity ? key : key % p.capacity) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = (c0 + 31u < kL) && (c0 + 31u <= qpos0) && (p.window == 0u || qlast < c0 + p.window);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const float v0 = ct_s[b * 8u + j] * scale;
                const float v1 = ct_s[b * 8u + 4u + j] * scale;
                const bool vis0 = all_vis || (col < kL && col <= rpos0 && (p.window == 0u || rpos0 < col + p.window));
                const bool vis1 = all_vis || (col < kL && col <= rpos1 && (p.window == 0u || rpos1 < col + p.window));
                sv[b * 8u + j] = vis0 ? v0 : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? v1 : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = fast::exp2(m0 - s0_max);
        const float f1 = fast::exp2(m1 - s1_max);
        m0 = s0_max;
        m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float p0 = fast::exp2(sv[b * 8u + j] - m0);
                const float p1 = fast::exp2(sv[b * 8u + 4u + j] - m1);
                sum0 += p0;
                sum1 += p1;
                ct_p[b * 8u + j] = bfloat(p0);
                ct_p[b * 8u + 4u + j] = bfloat(p1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1));
        sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1));
        sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0;
        l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_o[nb * 8u + j] *= f0;
                ct_o[nb * 8u + 4u + j] *= f1;
            }
        }

        if (fast_blk) {
            auto sV = tV_all.slice(int(kvh * 128u), int(c0_mod));
            op_pv.run(ct_p, sV, ct_o);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                const uint key = c0 + j;
                const bfloat4 vv = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < p.capacity ? key : key % p.capacity) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv0 = 1.0f / l0;
    const float inv1 = 1.0f / l1;
    const uint r0 = q0 + sg * 16u + fm;
    const uint r1 = r0 + 8u;
    if (r0 < p.rows) {
        const uint row = p.row0 + r0;
        device float *out0 = arena + p.y + ulong(row) * p.ys + ulong(h) * 128ul;
        const device float *gp0 = GATED_ELEM ? (arena + p.z + ulong(row) * p.zs + ulong(h) * 128ul) : out0;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                const float a = ct_o[nb * 8u + j] * inv0;
                out0[d] = GATED_ELEM ? (a * mk_act(gp0[d], p.act_b)) : a;
            }
        }
    }
    if (r1 < p.rows) {
        const uint row = p.row0 + r1;
        device float *out1 = arena + p.y + ulong(row) * p.ys + ulong(h) * 128ul;
        const device float *gp1 = GATED_ELEM ? (arena + p.z + ulong(row) * p.zs + ulong(h) * 128ul) : out1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                const float a = ct_o[nb * 8u + 4u + j] * inv1;
                out1[d] = GATED_ELEM ? (a * mk_act(gp1[d], p.act_b)) : a;
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mk_gl_nax_attention_bf16(
    device float *arena [[buffer(0)]],
    device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[64u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];
    gl_nax_attention_bf16_impl<false>(arena, K, V, p, tgid, sg, lane, lid, Qs, KVs_wrap);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mk_gl_nax_attention_bf16_gated_elem(
    device float *arena [[buffer(0)]],
    device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[64u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];
    gl_nax_attention_bf16_impl<true>(arena, K, V, p, tgid, sg, lane, lid, Qs, KVs_wrap);
}
