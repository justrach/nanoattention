// MSL 4.0/4.1 MPP (NAX) kernels for Muse-Glimmer-1.5-30B.
// Exact MLX dequant arithmetic bfloat4(fma(float4(q), sw, bw)), dynamic tX.slice(...),
// #pragma clang loop unroll(full), and zero-barrier device-KV BF16 FlashAttention.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GLParams {
    uint u[16];
};

inline float gl_m4_bf16_bits_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float gl_m4_ld_bf16_u(const device uchar *p, ulong off) {
    ushort b = ushort(p[off]) | (ushort(p[off + 1ul]) << 8u);
    return gl_m4_bf16_bits_to_f32(b);
}

inline float gl_m4_ld_bf16_al2(const device uchar *p, ulong off) {
    return gl_m4_bf16_bits_to_f32(*reinterpret_cast<const device ushort *>(p + off));
}

inline uint gl_m4_ld_u32(const device uchar *wb, ulong off) {
    return uint(wb[off]) | (uint(wb[off + 1ul]) << 8u) |
           (uint(wb[off + 2ul]) << 16u) | (uint(wb[off + 3ul]) << 24u);
}

inline float gl_m4_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline void gl_m4_swizzle(uint tgid, uint m_tiles, uint n_tiles, thread uint &tm, thread uint &tn) {
    constexpr uint GROUP_M = 8u;
    if (m_tiles < 4u) {
        tn = tgid % n_tiles;
        tm = tgid / n_tiles;
        return;
    }
    uint panel_tiles = GROUP_M * n_tiles;
    uint panel = tgid / panel_tiles;
    uint first_m = panel * GROUP_M;
    uint group_m = min(GROUP_M, m_tiles - first_m);
    uint in_panel = tgid - panel * panel_tiles;
    tm = first_m + (in_panel % group_m);
    tn = in_panel / group_m;
}

inline void gl_m4_unpack8_exact(uint vw, float sw, float bw, thread bfloat4 &lo, thread bfloat4 &hi) {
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
inline void gl_m4_unpack_row32(
    const device uchar *wptr,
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
            gl_m4_ld_u32(wptr, off + 0ul),
            gl_m4_ld_u32(wptr, off + 4ul),
            gl_m4_ld_u32(wptr, off + 8ul),
            gl_m4_ld_u32(wptr, off + 12ul));
    }
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        bfloat4 lo, hi;
        gl_m4_unpack8_exact(packed[w], sw, bw, lo, hi);
        wdst[w * 2u + 0u] = lo;
        wdst[w * 2u + 1u] = hi;
    }
}

// Double-buffered TG-shared W (16 KiB), BM={128,64} BN=64 BK=64, 4 SGs (group=128).
// buf0: X_bf16[M, K], buf1: W, buf2: S, buf3: B, buf4: dst[M, N] (f32)
// u0=M, u1=N, u2=K
template <uint BM, bool W_AL8, uint NSG = 4u>
inline void gl_m4_q4_bf16_nax_tg_impl(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6u;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, m_tiles, n_tiles, tm, tn);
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
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(tWs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const uint wr = (NSG == 8u) ? (lid >> 2u) : (lid >> 1u);
    const uint wc = (NSG == 8u) ? (lid & 3u) : (lid & 1u);
    const uint gn = min(n0 + wr, N - 1u);
    const device uchar *wptr = W + ulong(gn) * rb + ulong(wc * ((NSG == 8u) ? 8u : 16u));
    const ulong sb_base = ulong(gn) * ulong(groups) * 2ul;
    const uint dst_off = wr * 64u + wc * ((NSG == 8u) ? 16u : 32u);

    auto ld_grp = [&](uint g, threadgroup bfloat *wnxt) {
        const ulong goff = ulong(g) * 2ul;
        const float sw = W_AL8 ? gl_m4_ld_bf16_al2(S, sb_base + goff) : gl_m4_ld_bf16_u(S, sb_base + goff);
        const float bw = W_AL8 ? gl_m4_ld_bf16_al2(B, sb_base + goff) : gl_m4_ld_bf16_u(B, sb_base + goff);
        if constexpr (NSG == 8u) {
            const ulong wb = ulong(g) * 32ul;
            const uint2 pk = W_AL8
                ? *reinterpret_cast<const device uint2 *>(wptr + wb)
                : uint2(gl_m4_ld_u32(wptr, wb), gl_m4_ld_u32(wptr, wb + 4ul));
            threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(wnxt + dst_off);
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 2u; ++w) {
                bfloat4 lo, hi;
                gl_m4_unpack8_exact(pk[w], sw, bw, lo, hi);
                wd[w * 2u] = lo;
                wd[w * 2u + 1u] = hi;
            }
        } else {
            gl_m4_unpack_row32<W_AL8>(wptr, g, sw, bw, reinterpret_cast<threadgroup bfloat4 *>(wnxt + dst_off));
        }
    };
    ld_grp(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
        if (g + 1u < groups) ld_grp(g + 1u, (((g + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        auto sX = tX.slice(int(g << 6u), int(m0));
        if ((g & 1u) == 0u) op.run(sX, tWs0, acc);
        else                op.run(sX, tWs1, acc);
        if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (row < M && col < N) {
            dst[ulong(row) * N + col] = acc[i];
        }
    }
}

template <uint BM, uint NSG = 4u>
inline void gl_m4_q4_bf16_nax_tg_dispatch(
    const device bfloat *X,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const bool w_al8 =
        (((ulong)W & 7ul) == 0ul) && (((ulong)S & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    if (w_al8) gl_m4_q4_bf16_nax_tg_impl<BM, true, NSG>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
    else       gl_m4_q4_bf16_nax_tg_impl<BM, false, NSG>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void gl_m4_q4_bf16_nax_tg_128x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q4_bf16_nax_tg_dispatch<128u, 4u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void gl_m4_q4_bf16_nax_tg_128x64_8sg(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q4_bf16_nax_tg_dispatch<128u, 8u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void gl_m4_q4_bf16_nax_tg_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q4_bf16_nax_tg_dispatch<64u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void gl_m4_q4_bf16_nax_tg_32x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q4_bf16_nax_tg_dispatch<32u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// Split-K BN=16 BM=16 NAX Q4 g=64 (16x16x32/SG). Reads FP32 X directly.
// Handles both al4 and odd-byte-aligned DFlash2 weights automatically.
// buf0: X_f32[M, K], buf1: W, buf2: S, buf3: B, buf4: dst[M, N] (f32)
// u0=M, u1=N, u2=K
// Dispatch: ceil(M/16) * ceil(N/16) TGs of SK*32 threads (SK=8 -> 256, SK=4 -> 128).
template <uint SK, bool W_AL4, bool X_AL16>
inline void gl_m4_q4_bf16_nax_16x16_sk_impl(
    const device float *src,
    const device uchar *wb,
    const device uchar *sb,
    const device uchar *bb,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint sg,
    uint lane,
    threadgroup float *red) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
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
    const device uchar *w_row[2];
    ulong s_base[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n_sg + r * 8u + fm, N - 1u);
        w_row[r] = wb + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = ulong(ni) * ulong(groups) * 2ul;
    }

    const device float *xf_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint tr = min(t_sg + r * 8u + fm, M - 1u);
        xf_row[r] = src + ulong(tr) * K + ulong(fcol);
    }

    for (uint g = sg; g < groups; g += SK) {
        const ulong goff = ulong(g) * 2ul;
        const float sw0 = W_AL4 ? gl_m4_ld_bf16_al2(sb, s_base[0] + goff) : gl_m4_ld_bf16_u(sb, s_base[0] + goff);
        const float bw0 = W_AL4 ? gl_m4_ld_bf16_al2(bb, s_base[0] + goff) : gl_m4_ld_bf16_u(bb, s_base[0] + goff);
        const float sw1 = W_AL4 ? gl_m4_ld_bf16_al2(sb, s_base[1] + goff) : gl_m4_ld_bf16_u(sb, s_base[1] + goff);
        const float bw1 = W_AL4 ? gl_m4_ld_bf16_al2(bb, s_base[1] + goff) : gl_m4_ld_bf16_u(bb, s_base[1] + goff);
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            const uint vw0 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[0] + kb) : gl_m4_ld_u32(w_row[0], kb);
            const uint vw1 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[1] + kb) : gl_m4_ld_u32(w_row[1], kb);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_exact(vw0, sw0, bw0, a0l, a0h);
            gl_m4_unpack8_exact(vw1, sw1, bw1, a1l, a1h);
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
                if (X_AL16) {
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
                    dst[ulong(ti) * N + ni] = sum;
                }
            }
        }
    }
}

template <uint SK>
inline void gl_m4_q4_bf16_nax_16x16_sk_dispatch(
    const device float *src,
    const device uchar *wb,
    const device uchar *sb,
    const device uchar *bb,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint sg,
    uint lane,
    threadgroup float *red) {
    const bool w_al4 = (((ulong)wb & 3ul) == 0ul) && (((ulong)sb & 1ul) == 0ul) && (((ulong)bb & 1ul) == 0ul);
    const bool x_al16 = (((ulong)src & 15ul) == 0ul) && ((p.u[2] & 3u) == 0u);
    if (w_al4 && x_al16) gl_m4_q4_bf16_nax_16x16_sk_impl<SK, true, true>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
    else if (x_al16)     gl_m4_q4_bf16_nax_16x16_sk_impl<SK, false, true>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
    else                 gl_m4_q4_bf16_nax_16x16_sk_impl<SK, false, false>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

kernel void gl_m4_q4_bf16_nax_16x16_sk8_f32(
    const device float *src [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8u * 256u];
    gl_m4_q4_bf16_nax_16x16_sk_dispatch<8u>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

kernel void gl_m4_q4_bf16_nax_16x16_sk4_f32(
    const device float *src [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 256u];
    gl_m4_q4_bf16_nax_16x16_sk_dispatch<4u>(src, wb, sb, bb, dst, p, tgid, sg, lane, red);
}

// Zero-barrier device-KV BF16 NAX FlashAttention with fused elementwise sigmoid gate.
// buf0: q[T, Hq*128], buf1: gate[T, Hq*128], buf2: k_slab (bf16), buf3: v_slab (bf16), buf4: out[T, Hq*128]
// u0=T, u1=Hq, u2=Hkv, u3=pos, u4=window, u5=cap, u6=scale_bits, u7=layer_off_lo, u8=layer_off_hi, u9=slot_idx
// Dispatch: ceil(T/64) * Hq TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_bf16_gated(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device ushort *k_slab [[buffer(2)]],
    const device ushort *v_slab [[buffer(3)]],
    device float *out_buf [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    float scale_in = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    uint slot_idx = p.u[9];
    if (T == 0u || Hkv == 0u || Hq == 0u || (Hq % Hkv) != 0u) return;

    const uint NQ = (T + 63u) >> 6u;
    const uint q0 = (tgid % NQ) * 64u;
    const uint h = tgid / NQ;
    if (h >= Hq) return;
    const uint kvh = h / (Hq / Hkv);
    const uint kL = pos0 + T;
    const uint origin = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    const uint qpos0 = pos0 + q0;
    const uint qlast = pos0 + min(q0 + 64u, T) - 1u;
    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    const ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * slot_words;

    threadgroup bfloat Qs[64u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];
    for (uint i = lid; i < 64u * 32u; i += 128u) {
        const uint r = i >> 5u;
        const uint c4 = i & 31u;
        const float4 qv = (q0 + r < T)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(q0 + r) * ulong(Hq) * 128ul + ulong(h) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_slab + sbase);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_slab + sbase);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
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
    const float scale = scale_in * M_LOG2E_F;
    uint kb_first = 0u;
    if (window != 0u && qpos0 + 1u > window) kb_first = (qpos0 + 1u - window - origin) / 32u;
    const uint kb_end = min((kL - origin + 31u) / 32u, (qlast + 1u - origin + 31u) / 32u);

    for (uint kb = kb_first; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (c0 + 31u < kL) && (c0_mod + 32u <= cap);

        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                const uint key = c0 + j;
                const bfloat4 kv = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = (c0 + 31u < kL) && (c0 + 31u <= qpos0) && (window == 0u || qlast < c0 + window);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const float v0 = ct_s[b * 8u + j] * scale;
                const float v1 = ct_s[b * 8u + 4u + j] * scale;
                const bool vis0 = all_vis || (col < kL && col <= rpos0 && (window == 0u || rpos0 < col + window));
                const bool vis1 = all_vis || (col < kL && col <= rpos1 && (window == 0u || rpos1 < col + window));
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
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j];
                const float v1 = sv[b * 8u + 4u + j];
                const float p0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float p1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += p0; sum1 += p1;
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
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint r0 = q0 + sg * 16u + fm;
    const uint r1 = r0 + 8u;
    if (r0 < T) {
        const ulong off0 = ulong(r0) * ulong(Hq) * 128ul + ulong(h) * 128ul;
        device float *out0 = out_buf + off0;
        const device float *gp0 = g_buf + off0;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                out0[d] = (ct_o[nb * 8u + j] * inv0) * gl_m4_sigmoid(gp0[d]);
            }
        }
    }
    if (r1 < T) {
        const ulong off1 = ulong(r1) * ulong(Hq) * 128ul + ulong(h) * 128ul;
        device float *out1 = out_buf + off1;
        const device float *gp1 = g_buf + off1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint d = nb * 16u + fn + j;
                out1[d] = (ct_o[nb * 8u + 4u + j] * inv1) * gl_m4_sigmoid(gp1[d]);
            }
        }
    }
}

// ---- T2: Zero-TG Direct-CT BF16 NAX 16x64 (zero TG SRAM, zero barriers, zero SK reduction) ----
// 4 SGs -> BN_TG=64 (16 cols/SG), BM=16.
// Reads prepacked bfloat X[M, K]. Templated on W_AL4 for target & unaligned DFlash2 weights.
// buf0: X_bf16[M, K], buf1: W, buf2: S, buf3: B, buf4: dst[M, N] (f32)
// u0=M, u1=N, u2=K; Dispatch: ceil(M/16) * ceil(N/64) TGs of 128 threads.
template <bool W_AL4>
inline void gl_m4_q4_bf16_nax_dir_impl(
    const device bfloat *Xb,
    const device uchar *W,
    const device uchar *S,
    const device uchar *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint sg,
    uint lane) {
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + 15u) >> 4u;
    const uint n_tiles = (N + 63u) >> 6u;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * 16u;
    const uint n0 = tn * 64u + sg * 16u;
    if (m0 >= M || n0 >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_w = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_x = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_w)>,
        metal::remove_addrspace_t<decltype(ct_x)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;

    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const device uchar *w_row[2];
    ulong s_base[2];
    const device bfloat *xb_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n0 + r * 8u + fm, N - 1u);
        w_row[r] = W + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = ulong(ni) * ulong(groups) * 2ul;
        const uint tr = min(m0 + r * 8u + fm, M - 1u);
        xb_row[r] = Xb + ulong(tr) * K + ulong(fcol);
    }

    for (uint g = 0u; g < groups; ++g) {
        const ulong goff = ulong(g) * 2ul;
        const float sw0 = W_AL4 ? gl_m4_ld_bf16_al2(S, s_base[0] + goff) : gl_m4_ld_bf16_u(S, s_base[0] + goff);
        const float bw0 = W_AL4 ? gl_m4_ld_bf16_al2(B, s_base[0] + goff) : gl_m4_ld_bf16_u(B, s_base[0] + goff);
        const float sw1 = W_AL4 ? gl_m4_ld_bf16_al2(S, s_base[1] + goff) : gl_m4_ld_bf16_u(S, s_base[1] + goff);
        const float bw1 = W_AL4 ? gl_m4_ld_bf16_al2(B, s_base[1] + goff) : gl_m4_ld_bf16_u(B, s_base[1] + goff);
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            const uint vw0 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[0] + kb) : gl_m4_ld_u32(w_row[0], kb);
            const uint vw1 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[1] + kb) : gl_m4_ld_u32(w_row[1], kb);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_exact(vw0, sw0, bw0, a0l, a0h);
            gl_m4_unpack8_exact(vw1, sw1, bw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_w[j] = a0l[j];
                ct_w[4u + j] = a1l[j];
                ct_w[8u + j] = a0h[j];
                ct_w[12u + j] = a1h[j];
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const bfloat4 x0 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + k_off);
                const bfloat4 x1 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + k_off + 4u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_x[r * 4u + j] = x0[j];
                    ct_x[8u + r * 4u + j] = x1[j];
                }
            }
            op.run(ct_w, ct_x, c0);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = n0 + fm + r * 8u;
        if (ni >= N) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint ti = m0 + fn + j;
            if (ti < M) {
                dst[ulong(ti) * N + ni] = c0[r * 4u + j];
            }
        }
    }
}

kernel void gl_m4_q4_bf16_nax_dir_16x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device uchar *S [[buffer(2)]],
    const device uchar *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool w_al4 = (((ulong)W & 3ul) == 0ul) && (((ulong)S & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    if (w_al4) gl_m4_q4_bf16_nax_dir_impl<true>(X, W, S, B, dst, p, tgid, sg, lane);
    else       gl_m4_q4_bf16_nax_dir_impl<false>(X, W, S, B, dst, p, tgid, sg, lane);
}

// ---- T2: GQA-4 Split-K NAX Attention (T in [2..64], shares K/V across 4 Q heads/TG + splits KV seq) ----
// buf0: q[T, Hq*128], buf1: k_slab (bf16), buf2: v_slab (bf16),
// buf3: part_o[Hq, S, T, 128], buf4: part_ml[Hq, S, T] (float2)
// u0=T, u1=Hq, u2=Hkv, u3=pos0, u4=window, u5=cap, u6=scale_bits, u7=S, u8=lOffLo, u9=lOffHi, u10=slot_idx
// Dispatch: ceil(T/16) * (Hkv * (Hq/Hkv/4)) * S TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_bf16_gqa4_sk(
    const device float *q_buf [[buffer(0)]],
    const device ushort *k_slab [[buffer(1)]],
    const device ushort *v_slab [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    const uint slot_idx = p.u[10];
    if (T == 0u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint gqa = Hq / Hkv;
    const uint qg_per_kv = gqa >> 2u;
    const uint per_qblk = Hkv * qg_per_kv * S;
    const uint q_blk = tgid / per_qblk;
    const uint rem0 = tgid - q_blk * per_qblk;
    const uint sp = rem0 % S;
    const uint tmp = rem0 / S;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint q0 = q_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (q0 >= T || kvh >= Hkv || h >= Hq) return;

    const uint kL = pos0 + T;
    const uint origin = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    const uint qpos0 = pos0 + q0;
    const uint qlast = pos0 + min(q0 + 16u, T) - 1u;
    const uint kb_first = (window != 0u && qpos0 + 1u > window) ? ((qpos0 + 1u - window - origin) / 32u) : 0u;
    const uint kb_all_end = min((kL - origin + 31u) / 32u, (qlast + 1u - origin + 31u) / 32u);
    const uint span_kbs = (kb_all_end > kb_first) ? (kb_all_end - kb_first) : 0u;
    const uint per_sp = (span_kbs + S - 1u) / S;
    const uint kb_start = kb_first + sp * per_sp;
    const uint kb_end = min(kb_all_end, kb_start + per_sp);
    if (kb_start >= kb_end) {
        if (lane == 0u) {
            for (uint r = q0; r < min(q0 + 16u, T); ++r) {
                part_ml[(ulong(h) * S + sp) * T + r] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    const ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * slot_words;
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];

    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u;
        const uint rem = i & 511u;
        const uint r = rem >> 5u;
        const uint c4 = rem & 31u;
        const uint qh = kvh * gqa + qg * 4u + qsg;
        const float4 qv = (q0 + r < T)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(q0 + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_slab + sbase);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_slab + sbase);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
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
    const uint r0 = q0 + fm;
    const uint r1 = r0 + 8u;
    const uint rpos0 = pos0 + r0;
    const uint rpos1 = pos0 + r1;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (c0 + 31u < kL) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                const uint key = c0 + j;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = (c0 + 31u < kL) && (c0 + 31u <= qpos0) && (window == 0u || qlast < c0 + window);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const bool vis0 = all_vis || (col < kL && col <= rpos0 && (window == 0u || rpos0 < col + window));
                const bool vis1 = all_vis || (col < kL && col <= rpos1 && (window == 0u || rpos1 < col + window));
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j];
                const float v1 = sv[b * 8u + 4u + j];
                const float p0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float p1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += p0; sum1 += p1;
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
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r0 < T) {
        const ulong off = (ulong(h) * S + sp) * T + r0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < T) {
        const ulong off = (ulong(h) * S + sp) * T + r1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// Reduce split-K partial attention + apply elementwise sigmoid gate.
// buf0: part_o, buf1: part_ml, buf2: g_buf[T, Hq*128], buf3: out_buf[T, Hq*128]
// u0=T, u1=Hq, u2=S; Dispatch: Hq * T TGs of 32 threads.
kernel void gl_m4_nax_attention_gqa4_sk_reduce(
    const device float *part_o [[buffer(0)]],
    const device float2 *part_ml [[buffer(1)]],
    const device float *g_buf [[buffer(2)]],
    device float *out_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint T = p.u[0], Hq = p.u[1], S = p.u[2];
    if (T == 0u) return;
    const uint r = tgid % T;
    const uint h = tgid / T;
    if (h >= Hq) return;

    float gm = -FLT_MAX;
    for (uint sp = 0u; sp < S; ++sp) {
        gm = max(gm, part_ml[(ulong(h) * S + sp) * T + r].x);
    }
    float gs = 0.0f;
    float4 acc = float4(0.0f);
    const uint d0 = lane * 4u;
    for (uint sp = 0u; sp < S; ++sp) {
        const ulong off = (ulong(h) * S + sp) * T + r;
        const float2 ml = part_ml[off];
        if (ml.y > 0.0f) {
            const float w = fast::exp2(ml.x - gm);
            gs += w * ml.y;
            acc += w * (*reinterpret_cast<const device float4 *>(part_o + off * 128ul + d0));
        }
    }
    const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    float4 y = acc * inv;
    if (p.u[3] != 0u) {
        float a0 = y.x + y.y, a1 = y.x - y.y;
        float a2 = y.z + y.w, a3 = y.z - y.w;
        float4 r = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (uint m = 1u; m < 32u; m <<= 1u) {
            float4 o = simd_shuffle_xor(r, ushort(m));
            r = ((lane & m) == 0u) ? (r + o) : (o - r);
        }
        y = r * 0.08838834764831845f;
    }
    const ulong ooff = (ulong(r) * Hq + h) * 128ul + d0;
    const float4 gv = *reinterpret_cast<const device float4 *>(g_buf + ooff);
    const float4 sigv = 1.0f / (1.0f + metal::precise::exp(-gv));
    *reinterpret_cast<device float4 *>(out_buf + ooff) = y * sigv;
}

// ---- T3: GQA-4 Split-K NAX Tree-Mask Attention (T in [2..64], uint64_t mask + depth-based SWA) ----
// buf0: q[T, Hq*128], buf1: k_slab (bf16), buf2: v_slab (bf16),
// buf3: part_o[Hq, S, T, 128], buf4: part_ml[Hq, S, T] (float2),
// buf5: tree_mask[T] (uint64_t), buf6: tree_depth[T] (uint)
// u0=T, u1=Hq, u2=Hkv, u3=pos0, u4=window, u5=cap, u6=scale_bits, u7=S, u8=lOffLo, u9=lOffHi, u10=slot_idx
// Dispatch: ceil(T/16) * (Hkv * (Hq/Hkv/4)) * S TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_bf16_tree(
    const device float *q_buf [[buffer(0)]],
    const device ushort *k_slab [[buffer(1)]],
    const device ushort *v_slab [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]],
    const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    const uint slot_idx = p.u[10];
    if (T == 0u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint gqa = Hq / Hkv;
    const uint qg_per_kv = gqa >> 2u;
    const uint per_qblk = Hkv * qg_per_kv * S;
    const uint q_blk = tgid / per_qblk;
    const uint rem0 = tgid - q_blk * per_qblk;
    const uint sp = rem0 % S;
    const uint tmp = rem0 / S;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint q0 = q_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (q0 >= T || kvh >= Hkv || h >= Hq) return;

    const uint kL = pos0 + T;
    const uint origin = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    const uint qlast_slot = pos0 + min(q0 + 16u, T) - 1u;
    const uint kb_first = 0u;
    const uint kb_all_end = min((kL - origin + 31u) / 32u, (qlast_slot + 1u - origin + 31u) / 32u);
    const uint span_kbs = (kb_all_end > kb_first) ? (kb_all_end - kb_first) : 0u;
    const uint per_sp = (span_kbs + S - 1u) / S;
    const uint kb_start = kb_first + sp * per_sp;
    const uint kb_end = min(kb_all_end, kb_start + per_sp);
    if (kb_start >= kb_end) {
        if (lane == 0u) {
            for (uint r = q0; r < min(q0 + 16u, T); ++r) {
                part_ml[(ulong(h) * S + sp) * T + r] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    const ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * slot_words;
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];

    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u;
        const uint rem = i & 511u;
        const uint r = rem >> 5u;
        const uint c4 = rem & 31u;
        const uint qh = kvh * gqa + qg * 4u + qsg;
        const float4 qv = (q0 + r < T)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(q0 + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_slab + sbase);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_slab + sbase);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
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
    const uint r0 = q0 + fm;
    const uint r1 = r0 + 8u;
    const uint d0 = (r0 < T) ? tree_depth[r0] : 0u;
    const uint d1 = (r1 < T) ? tree_depth[r1] : 0u;
    const ulong mask0 = (r0 < T) ? tree_mask[r0] : 0ul;
    const ulong mask1 = (r1 < T) ? tree_mask[r1] : 0ul;
    const uint rpos0 = pos0 + d0;
    const uint rpos1 = pos0 + d1;
    const uint max_rpos = pos0 + T - 1u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (c0 + 31u < kL) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                const uint key = c0 + j;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = (c0 + 31u < pos0) && (window == 0u || max_rpos < c0 + window);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const bool vis0 = all_vis || (col < pos0 ? (window == 0u || rpos0 < col + window) : (col < kL && ((mask0 >> (col - pos0)) & 1ul) != 0ul));
                const bool vis1 = all_vis || (col < pos0 ? (window == 0u || rpos1 < col + window) : (col < kL && ((mask1 >> (col - pos0)) & 1ul) != 0ul));
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        // Guard against -FLT_MAX - (-FLT_MAX) = NaN when no column is visible yet in this split.
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j];
                const float v1 = sv[b * 8u + 4u + j];
                const float p0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float p1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += p0; sum1 += p1;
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
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r0 < T) {
        const ulong off = (ulong(h) * S + sp) * T + r0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < T) {
        const ulong off = (ulong(h) * S + sp) * T + r1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// ---- T3: DFlash2 Non-Causal GQA-4 Split-K NAX Attention (B<=16, Hq=32, Hkv=8, hd=128) ----
// buf0: q_buf[B, Hq*128], buf1: k_blk[B, Hkv*128], buf2: v_blk[B, Hkv*128],
// buf3: k_ring (bf16), buf4: v_ring (bf16), buf5: part_o, buf6: part_ml (float2)
// u0=B, u1=Hq, u2=Hkv, u3=ctx_pos, u4=window, u5=cap, u6=scale_bits, u7=S, u8=lOffLo, u9=lOffHi
// Dispatch: Hkv * S TGs of 128 threads (4 Q heads/TG = 1 KV head/TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_df_attention_gqa4_nax(
    const device float *q_buf [[buffer(0)]],
    const device float *k_blk [[buffer(1)]],
    const device float *v_blk [[buffer(2)]],
    const device ushort *k_ring [[buffer(3)]],
    const device ushort *v_ring [[buffer(4)]],
    device float *part_o [[buffer(5)]],
    device float2 *part_ml [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], ctx_pos = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    if (B == 0u || B > 16u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint sp = tgid % S;
    const uint kvh = tgid / S;
    const uint h = kvh * 4u + sg;
    if (kvh >= Hkv || h >= Hq) return;

    const uint origin = (window != 0u && ctx_pos + 1u > window) ? (ctx_pos + 1u - window) : 0u;
    const uint ring_len = (ctx_pos > origin) ? (ctx_pos - origin) : 0u;
    const uint ring_kbs = (ring_len + 31u) / 32u;
    const uint per_sp = (ring_kbs + S - 1u) / S;
    const uint kb_start = sp * per_sp;
    const uint kb_end = min(ring_kbs, kb_start + per_sp);
    const bool do_blk = (sp == S - 1u);
    if (kb_start >= kb_end && !do_blk) {
        if (lane == 0u) {
            for (uint r = 0u; r < B; ++r) {
                part_ml[(ulong(h) * S + sp) * B + r] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];

    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u;
        const uint rem = i & 511u;
        const uint r = rem >> 5u;
        const uint c4 = rem & 31u;
        const uint qh = kvh * 4u + qsg;
        const float4 qv = (r < B)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_ring + layer_off);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_ring + layer_off);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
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
    const uint r0 = fm;
    const uint r1 = fm + 8u;
    const uint start0 = (window != 0u && ctx_pos + r0 + 1u > window) ? min(ctx_pos, ctx_pos + r0 + 1u - window) : 0u;
    const uint start1 = (window != 0u && ctx_pos + r1 + 1u > window) ? min(ctx_pos, ctx_pos + r1 + 1u - window) : 0u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    const uint n_ring = (kb_end > kb_start) ? (kb_end - kb_start) : 0u;
    const uint total_iters = n_ring + (do_blk ? 1u : 0u);
    for (uint it = 0u; it < total_iters; ++it) {
        const bool is_blk = do_blk && (it == n_ring);
        const uint c0 = is_blk ? ctx_pos : (origin + (kb_start + it) * 32u);
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (!is_blk) && (c0 + 31u < ctx_pos) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u;
                const uint c4 = i & 31u;
                bfloat4 kv = bfloat4(bfloat(0.0f));
                if (is_blk) {
                    if (j < B) kv = bfloat4(*reinterpret_cast<const device float4 *>(k_blk + ulong(j) * slot_words + ulong(kvh) * 128ul + c4 * 4u));
                } else {
                    const uint key = c0 + j;
                    if (key < ctx_pos) kv = *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = is_blk ? (B >= 32u) : ((c0 + 31u < ctx_pos) && (c0 >= start1));
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col_rel = b * 16u + fn + j;
                bool vis0, vis1;
                if (is_blk) {
                    vis0 = col_rel < B;
                    vis1 = col_rel < B;
                } else {
                    const uint col = c0 + col_rel;
                    vis0 = all_vis || (col < ctx_pos && col >= start0);
                    vis1 = all_vis || (col < ctx_pos && col >= start1);
                }
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j];
                const float v1 = sv[b * 8u + 4u + j];
                const float p0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float p1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += p0; sum1 += p1;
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
                bfloat4 vv = bfloat4(bfloat(0.0f));
                if (is_blk) {
                    if (j < B) vv = bfloat4(*reinterpret_cast<const device float4 *>(v_blk + ulong(j) * slot_words + ulong(kvh) * 128ul + c4 * 4u));
                } else {
                    const uint key = c0 + j;
                    if (key < ctx_pos) vv = *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r0 < B) {
        const ulong off = (ulong(h) * S + sp) * B + r0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < B) {
        const ulong off = (ulong(h) * S + sp) * B + r1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// Reduce split-K partial attention without sigmoid gate (for DFlash2).
// buf0: part_o, buf1: part_ml, buf2: out_buf[B, Hq*128]
// u0=B, u1=Hq, u2=S; Dispatch: Hq * B TGs of 32 threads.
kernel void gl_m4_df_attention_gqa4_reduce(
    const device float *part_o [[buffer(0)]],
    const device float2 *part_ml [[buffer(1)]],
    device float *out_buf [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint B = p.u[0], Hq = p.u[1], S = p.u[2];
    if (B == 0u) return;
    const uint r = tgid % B;
    const uint h = tgid / B;
    if (h >= Hq) return;

    float gm = -FLT_MAX;
    for (uint sp = 0u; sp < S; ++sp) {
        gm = max(gm, part_ml[(ulong(h) * S + sp) * B + r].x);
    }
    float gs = 0.0f;
    float4 acc = float4(0.0f);
    const uint d0 = lane * 4u;
    for (uint sp = 0u; sp < S; ++sp) {
        const ulong off = (ulong(h) * S + sp) * B + r;
        const float2 ml = part_ml[off];
        if (ml.y > 0.0f) {
            const float w = fast::exp2(ml.x - gm);
            gs += w * ml.y;
            acc += w * (*reinterpret_cast<const device float4 *>(part_o + off * 128ul + d0));
        }
    }
    const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    const ulong ooff = (ulong(r) * Hq + h) * 128ul + d0;
    *reinterpret_cast<device float4 *>(out_buf + ooff) = acc * inv;
}

// ---- T4: Cascade Shared-Prefix BF16 NAX, Batched Tree BF16 NAX & Unified Q4 WHT-128 NAX ----

inline void gl_m4_unpack_q4_kv_32x128(
    const device uchar *slab,
    threadgroup bfloat *dst,
    uint c0, uint k_limit, uint cap, uint kv_bytes, uint kvh, uint lid, uint pfx_off = 0u) {
    const uint j = lid >> 2u;
    const uint g = lid & 3u;
    const uint key = c0 + j;
    threadgroup bfloat4 *out4 = reinterpret_cast<threadgroup bfloat4 *>(dst + j * 128u + g * 32u);
    if (key >= k_limit) {
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) out4[w] = bfloat4(bfloat(0.0f));
        return;
    }
    const uint key_rel = key - pfx_off;
    const uint row_idx = (key_rel < cap) ? key_rel : (key_rel % cap);
    const device uchar *row = slab + ulong(row_idx) * kv_bytes + ulong(kvh) * 80ul;
    const uint4 pk = *reinterpret_cast<const device uint4 *>(row + g * 16u);
    const half2 sb = *reinterpret_cast<const device half2 *>(row + 64u + g * 4u);
    const float sc = float(sb.x), bi = float(sb.y);
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        bfloat4 lo, hi;
        gl_m4_unpack8_exact(pk[w], sc, bi, lo, hi);
        out4[w * 2u + 0u] = lo;
        out4[w * 2u + 1u] = hi;
    }
}

// Cascade Stage 1 (BF16 shared prefix): attends B decode queries (or T_tot=B*K_ag tree queries) to [0..P).
// buf0: q[T_tot, Hq*128], buf1: k_pfx, buf2: v_pfx, buf3: part_o, buf4: part_ml, buf5: slot_pos[B], buf6: tree_depth[T_tot]
// u0=T_tot, u1=Hq, u2=Hkv, u3=P, u4=window, u5=pfx_cap, u6=scale_bits, u7=S, u8=lOffLo, u9=lOffHi, u10=K_ag(0=>AR), u11=S_tot(0=>S)
// Dispatch: ceilDiv(T_tot,16) * (Hkv * qg_per_kv) * S TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_cascade_prefix_nax_bf16(
    const device float *q_buf [[buffer(0)]],
    const device ushort *k_pfx [[buffer(1)]],
    const device ushort *v_pfx [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]],
    const device uint *slot_pos [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], P = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    const uint K_ag = p.u[10];
    const uint S_tot = (p.u[11] > 0u) ? p.u[11] : S;
    if (B == 0u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint gqa = Hq / Hkv;
    const uint qg_per_kv = gqa >> 2u;
    const uint per_qblk = Hkv * qg_per_kv * S;
    const uint q_blk = tgid / per_qblk;
    const uint rem0 = tgid - q_blk * per_qblk;
    const uint sp = rem0 % S;
    const uint tmp = rem0 / S;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint q0 = q_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (q0 >= B || kvh >= Hkv || h >= Hq) return;

    uint my_st = P;
    if (lane < 16u && q0 + lane < B) {
        const uint rr = q0 + lane;
        const uint pp = (K_ag > 0u) ? (slot_pos[rr / K_ag] + tree_depth[rr]) : slot_pos[rr];
        my_st = (window != 0u && pp + 1u > window) ? min(P, pp + 1u - window) : 0u;
    }
    const uint origin = min(P, simd_min(my_st));
    const uint span_kbs = (P > origin) ? ((P - origin + 31u) / 32u) : 0u;
    const uint per_sp = (span_kbs + S - 1u) / S;
    const uint kb_start = sp * per_sp;
    const uint kb_end = min(span_kbs, kb_start + per_sp);
    if (kb_start >= kb_end) {
        if (lane == 0u) {
            for (uint r = q0; r < min(q0 + 16u, B); ++r) {
                part_ml[(ulong(h) * S_tot + sp) * B + r] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];
    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u, rem = i & 511u, r = rem >> 5u, c4 = rem & 31u;
        const uint qh = kvh * gqa + qg * 4u + qsg;
        const float4 qv = (q0 + r < B)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(q0 + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_pfx + layer_off);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_pfx + layer_off);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tKV_wrap = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KVs_wrap, dextents<int32_t, 2>(128, 32));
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
    const uint r0 = q0 + fm, r1 = r0 + 8u;
    const uint p0 = (r0 < B) ? ((K_ag > 0u) ? (slot_pos[r0 / K_ag] + tree_depth[r0]) : slot_pos[r0]) : 0u;
    const uint p1 = (r1 < B) ? ((K_ag > 0u) ? (slot_pos[r1 / K_ag] + tree_depth[r1]) : slot_pos[r1]) : 0u;
    const uint start0 = (window != 0u && p0 + 1u > window) ? (p0 + 1u - window) : 0u;
    const uint start1 = (window != 0u && p1 + 1u > window) ? (p1 + 1u - window) : 0u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (c0 + 31u < P) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u, key = c0 + j;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < P)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = (c0 + 31u < P) && (window == 0u || (c0 >= start0 && c0 >= start1));
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const bool vis0 = all_vis || (col < P && col >= start0);
                const bool vis1 = all_vis || (col < P && col >= start1);
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1)));
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j], v1 = sv[b * 8u + 4u + j];
                const float pr0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float pr1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += pr0; sum1 += pr1;
                ct_p[b * 8u + j] = bfloat(pr0);
                ct_p[b * 8u + 4u + j] = bfloat(pr1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1)); sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1)); sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0; l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_o[nb * 8u + j] *= f0; ct_o[nb * 8u + 4u + j] *= f1; }

        if (fast_blk) {
            auto sV = tV_all.slice(int(kvh * 128u), int(c0_mod));
            op_pv.run(ct_p, sV, ct_o);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u, key = c0 + j;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < P)
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r0 < B) {
        const ulong off = (ulong(h) * S_tot + sp) * B + r0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < B) {
        const ulong off = (ulong(h) * S_tot + sp) * B + r1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// Batched GQA-4 split-K NAX tree-mask attention (BF16 KV, optional Cascade suffix split).
// u0=K_ag, u1=Hq, u2=Hkv, u3=B, u4=window, u5=cap, u6=scale_bits, u7=S, u8=lOffLo, u9=lOffHi, u10=P, u11=S_pfx, u12=S_tot
// Dispatch: B * ceilDiv(K_ag,16) * (Hkv * qg_per_kv) * S TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_bf16_tree_batched(
    const device float *q_buf [[buffer(0)]],
    const device ushort *k_slab [[buffer(1)]],
    const device ushort *v_slab [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]],
    const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    const device uint *slot_pos [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint K_ag = p.u[0], Hq = p.u[1], Hkv = p.u[2], B = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    const uint P = p.u[10], S_pfx = p.u[11];
    const uint S_tot = (p.u[12] > 0u) ? p.u[12] : S;
    const uint sp_offset = (p.u[12] > 0u) ? S_pfx : 0u;
    if (K_ag == 0u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint gqa = Hq / Hkv;
    const uint qg_per_kv = gqa >> 2u;
    const uint q_blks = (K_ag + 15u) >> 4u;
    const uint per_qblk = Hkv * qg_per_kv * S;
    const uint per_agent = q_blks * per_qblk;
    const uint ab = tgid / per_agent;
    const uint rem_a = tgid - ab * per_agent;
    const uint q_blk = rem_a / per_qblk;
    const uint rem0 = rem_a - q_blk * per_qblk;
    const uint sp = rem0 % S;
    const uint tmp = rem0 / S;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint q0 = q_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (ab >= B || q0 >= K_ag || kvh >= Hkv || h >= Hq) return;

    const uint T_tot = B * K_ag;
    const uint pos0 = slot_pos[ab];
    const uint kL = pos0 + K_ag;
    uint origin = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
    if (P > 0u && origin < P) origin = P;
    const uint qlast_slot = pos0 + min(q0 + 16u, K_ag) - 1u;
    const uint kb_all_end = (kL > origin && qlast_slot + 1u > origin)
        ? min((kL - origin + 31u) / 32u, (qlast_slot + 1u - origin + 31u) / 32u) : 0u;
    const uint per_sp = (kb_all_end + S - 1u) / S;
    const uint kb_start = sp * per_sp;
    const uint kb_end = min(kb_all_end, kb_start + per_sp);
    if (kb_start >= kb_end) {
        if (lane == 0u) {
            for (uint r = q0; r < min(q0 + 16u, K_ag); ++r) {
                part_ml[(ulong(h) * S_tot + sp_offset + sp) * T_tot + (ab * K_ag + r)] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    const ulong sbase = layer_off + ulong(ab) * ulong(cap) * slot_words;
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];
    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u, rem = i & 511u, r = rem >> 5u, c4 = rem & 31u;
        const uint qh = kvh * gqa + qg * 4u + qsg;
        const float4 qv = (q0 + r < K_ag)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(ab * K_ag + q0 + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_slab + sbase);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_slab + sbase);
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tKV_wrap = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KVs_wrap, dextents<int32_t, 2>(128, 32));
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
    const uint r0 = q0 + fm, r1 = r0 + 8u;
    const uint gr0 = ab * K_ag + r0, gr1 = ab * K_ag + r1;
    const uint d0 = (r0 < K_ag) ? tree_depth[gr0] : 0u;
    const uint d1 = (r1 < K_ag) ? tree_depth[gr1] : 0u;
    const ulong mask0 = (r0 < K_ag) ? tree_mask[gr0] : 0ul;
    const ulong mask1 = (r1 < K_ag) ? tree_mask[gr1] : 0ul;
    const uint rpos0 = pos0 + d0, rpos1 = pos0 + d1;
    const uint max_rpos = pos0 + K_ag - 1u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        const uint c0_rel = (P > 0u) ? (c0 - P) : c0;
        const uint c0_mod = (c0_rel < cap) ? c0_rel : (c0_rel % cap);
        const bool fast_blk = (c0 + 31u < kL) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u, key = c0 + j;
                const uint kr = (P > 0u) ? (key - P) : key;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Kb + ulong(kr < cap ? kr : kr % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const bool all_vis = (c0 + 31u < pos0) && (window == 0u || max_rpos < c0 + window);
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                const bool vis0 = all_vis || (col < pos0 ? (window == 0u || rpos0 < col + window) : (col < kL && ((mask0 >> (col - pos0)) & 1ul) != 0ul));
                const bool vis1 = all_vis || (col < pos0 ? (window == 0u || rpos1 < col + window) : (col < kL && ((mask1 >> (col - pos0)) & 1ul) != 0ul));
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1))); s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1))); s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j], v1 = sv[b * 8u + 4u + j];
                const float pr0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float pr1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += pr0; sum1 += pr1;
                ct_p[b * 8u + j] = bfloat(pr0);
                ct_p[b * 8u + 4u + j] = bfloat(pr1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1)); sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1)); sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0; l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_o[nb * 8u + j] *= f0; ct_o[nb * 8u + 4u + j] *= f1; }

        if (fast_blk) {
            auto sV = tV_all.slice(int(kvh * 128u), int(c0_mod));
            op_pv.run(ct_p, sV, ct_o);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u, key = c0 + j;
                const uint kr = (P > 0u) ? (key - P) : key;
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = (key < kL)
                    ? *reinterpret_cast<const device bfloat4 *>(Vb + ulong(kr < cap ? kr : kr % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u)
                    : bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (r0 < K_ag) {
        const ulong off = (ulong(h) * S_tot + sp_offset + sp) * T_tot + gr0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < K_ag) {
        const ulong off = (ulong(h) * S_tot + sp_offset + sp) * T_tot + gr1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// Unified Q4 g=32 WHT-128 GQA-4 split-K NAX attention:
// Mode 0 = causal single-stream, Mode 1 = tree single-stream,
// Mode 2 = cascade shared-prefix (buf5=slot_pos, u0=B, u3=P),
// Mode 3 = batched tree (buf5=mask, buf6=depth, buf7=slot_pos, u0=K_ag, u3=B).
template <uint Mode>
inline void gl_m4_nax_attention_q4_impl(
    const device float *q_buf,
    const device uchar *k_slab,
    const device uchar *v_slab,
    device float *part_o,
    device float2 *part_ml,
    const device ulong *tree_mask,
    const device uint *tree_depth,
    const device uint *slot_pos,
    threadgroup bfloat *Qs,
    threadgroup bfloat *KVs,
    constant GLParams &p,
    uint tgid, uint sg, uint lane, uint lid) {
    const uint Hq = p.u[1], Hkv = p.u[2], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong layer_off = ulong(p.u[8]) | (ulong(p.u[9]) << 32u);
    if (p.u[0] == 0u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;
    const uint gqa = Hq / Hkv;
    const uint qg_per_kv = gqa >> 2u;
    const uint per_qblk = Hkv * qg_per_kv * S;

    uint ab = 0u, rem_a = tgid, T_ag = p.u[0], B_ag = 1u, pos0 = p.u[3], slot_idx = 0u;
    if (Mode == 3u) {
        B_ag = p.u[3];
        const uint per_agent = ((T_ag + 15u) >> 4u) * per_qblk;
        ab = tgid / per_agent;
        rem_a = tgid - ab * per_agent;
        if (ab >= B_ag) return;
        pos0 = slot_pos[ab];
        slot_idx = ab;
    } else if (Mode == 0u || Mode == 1u) {
        slot_idx = p.u[10];
    }

    const uint q_blk = rem_a / per_qblk;
    const uint rem0 = rem_a - q_blk * per_qblk;
    const uint sp = rem0 % S;
    const uint tmp = rem0 / S;
    const uint qg = tmp % qg_per_kv;
    const uint kvh = tmp / qg_per_kv;
    const uint q0 = q_blk * 16u;
    const uint h = kvh * gqa + qg * 4u + sg;
    if (q0 >= T_ag || kvh >= Hkv || h >= Hq) return;

    const uint T_tot = B_ag * T_ag;
    const uint P = p.u[3];
    const uint cas_pfx = (Mode == 3u) ? p.u[10] : 0u;
    const uint K_cas = (Mode == 2u) ? p.u[10] : 0u;
    const uint S_pfx = (Mode == 3u) ? p.u[11] : 0u;
    const uint S_tot_raw = (Mode == 2u) ? p.u[11] : ((Mode == 3u) ? p.u[12] : 0u);
    const uint S_tot = (S_tot_raw > 0u) ? S_tot_raw : S;
    const uint sp_offset = (Mode == 3u && S_tot_raw > 0u) ? S_pfx : 0u;
    uint origin = 0u, kL = 0u, kb_first = 0u, kb_all_end = 0u;
    if (Mode == 2u) {
        uint my_st = P;
        if (lane < 16u && q0 + lane < T_ag) {
            const uint rr = q0 + lane;
            const uint pp = (K_cas > 0u) ? (slot_pos[rr / K_cas] + tree_depth[rr]) : slot_pos[rr];
            my_st = (window != 0u && pp + 1u > window) ? min(P, pp + 1u - window) : 0u;
        }
        origin = min(P, simd_min(my_st));
        kL = P;
        kb_all_end = (P > origin) ? ((P - origin + 31u) / 32u) : 0u;
    } else {
        kL = pos0 + T_ag;
        origin = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
        if (cas_pfx > 0u && origin < cas_pfx) origin = cas_pfx;
        const uint qlast = pos0 + min(q0 + 16u, T_ag) - 1u;
        kb_first = (Mode == 0u && window != 0u && pos0 + q0 + 1u > window) ? ((pos0 + q0 + 1u - window - origin) / 32u) : 0u;
        kb_all_end = (kL > origin && qlast + 1u > origin)
            ? min((kL - origin + 31u) / 32u, (qlast + 1u - origin + 31u) / 32u) : 0u;
    }
    const uint span_kbs = (kb_all_end > kb_first) ? (kb_all_end - kb_first) : 0u;
    const uint per_sp = (span_kbs + S - 1u) / S;
    const uint kb_start = kb_first + sp * per_sp;
    const uint kb_end = min(kb_all_end, kb_start + per_sp);
    if (kb_start >= kb_end) {
        if (lane == 0u) {
            for (uint r = q0; r < min(q0 + 16u, T_ag); ++r) {
                part_ml[(ulong(h) * S_tot + sp_offset + sp) * T_tot + (ab * T_ag + r)] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_bytes = Hkv * 80u;
    const ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_bytes;
    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u, rem = i & 511u, r = rem >> 5u, c4 = rem & 31u;
        const uint qh = kvh * gqa + qg * 4u + qsg;
        const float4 qv = (q0 + r < T_ag)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(ab * T_ag + q0 + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KVs, dextents<int32_t, 2>(128, 32));
    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;
    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    auto ct_p = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_o = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_p)>, decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint r0 = q0 + fm, r1 = r0 + 8u;
    const uint gr0 = ab * T_ag + r0, gr1 = ab * T_ag + r1;
    uint rpos0 = pos0 + r0, rpos1 = pos0 + r1, start0 = 0u, start1 = 0u;
    ulong mask0 = 0ul, mask1 = 0ul;
    if (Mode == 1u || Mode == 3u) {
        rpos0 = pos0 + ((r0 < T_ag) ? tree_depth[gr0] : 0u);
        rpos1 = pos0 + ((r1 < T_ag) ? tree_depth[gr1] : 0u);
        mask0 = (r0 < T_ag) ? tree_mask[gr0] : 0ul;
        mask1 = (r1 < T_ag) ? tree_mask[gr1] : 0ul;
    } else if (Mode == 2u) {
        const uint p0 = (r0 < T_ag) ? ((K_cas > 0u) ? (slot_pos[r0 / K_cas] + tree_depth[r0]) : slot_pos[r0]) : 0u;
        const uint p1 = (r1 < T_ag) ? ((K_cas > 0u) ? (slot_pos[r1 / K_cas] + tree_depth[r1]) : slot_pos[r1]) : 0u;
        start0 = (window != 0u && p0 + 1u > window) ? (p0 + 1u - window) : 0u;
        start1 = (window != 0u && p1 + 1u > window) ? (p1 + 1u - window) : 0u;
    }
    const uint qpos0 = pos0 + q0, qlast = pos0 + min(q0 + 16u, T_ag) - 1u;
    const uint max_rpos = pos0 + T_ag - 1u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;
    const device uchar *Kb = k_slab + sbase;
    const device uchar *Vb = v_slab + sbase;

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const uint c0 = origin + kb * 32u;
        gl_m4_unpack_q4_kv_32x128(Kb, KVs, c0, kL, cap, kv_bytes, kvh, lid, cas_pfx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ, tKV, ct_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool all_vis = false;
        if (Mode == 0u) all_vis = (c0 + 31u < kL) && (c0 + 31u <= qpos0) && (window == 0u || qlast < c0 + window);
        else if (Mode == 2u) all_vis = (c0 + 31u < P) && (window == 0u || (c0 >= start0 && c0 >= start1));
        else all_vis = (c0 + 31u < pos0) && (window == 0u || max_rpos < c0 + window);

        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = c0 + b * 16u + fn + j;
                bool vis0, vis1;
                if (Mode == 0u) {
                    vis0 = all_vis || (col < kL && col <= rpos0 && (window == 0u || rpos0 < col + window));
                    vis1 = all_vis || (col < kL && col <= rpos1 && (window == 0u || rpos1 < col + window));
                } else if (Mode == 2u) {
                    vis0 = all_vis || (col < P && col >= start0);
                    vis1 = all_vis || (col < P && col >= start1);
                } else {
                    vis0 = all_vis || (col < pos0 ? (window == 0u || rpos0 < col + window) : (col < kL && ((mask0 >> (col - pos0)) & 1ul) != 0ul));
                    vis1 = all_vis || (col < pos0 ? (window == 0u || rpos1 < col + window) : (col < kL && ((mask1 >> (col - pos0)) & 1ul) != 0ul));
                }
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1))); s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1))); s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j], v1 = sv[b * 8u + 4u + j];
                const float pr0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float pr1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += pr0; sum1 += pr1;
                ct_p[b * 8u + j] = bfloat(pr0);
                ct_p[b * 8u + 4u + j] = bfloat(pr1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1)); sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1)); sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0; l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_o[nb * 8u + j] *= f0; ct_o[nb * 8u + 4u + j] *= f1; }

        gl_m4_unpack_q4_kv_32x128(Vb, KVs, c0, kL, cap, kv_bytes, kvh, lid, cas_pfx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(ct_p, tKV, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 < T_ag) {
        const ulong off = (ulong(h) * S_tot + sp_offset + sp) * T_tot + gr0;
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < T_ag) {
        const ulong off = (ulong(h) * S_tot + sp_offset + sp) * T_tot + gr1;
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_q4_gqa4_sk(
    const device float *q_buf [[buffer(0)]], const device uchar *k_slab [[buffer(1)]],
    const device uchar *v_slab [[buffer(2)]], device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]], constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs[32u * 128u];
    gl_m4_nax_attention_q4_impl<0u>(q_buf, k_slab, v_slab, part_o, part_ml, nullptr, nullptr, nullptr, Qs, KVs, p, tgid, sg, lane, lid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_q4_tree(
    const device float *q_buf [[buffer(0)]], const device uchar *k_slab [[buffer(1)]],
    const device uchar *v_slab [[buffer(2)]], device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]], const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]], constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs[32u * 128u];
    gl_m4_nax_attention_q4_impl<1u>(q_buf, k_slab, v_slab, part_o, part_ml, tree_mask, tree_depth, nullptr, Qs, KVs, p, tgid, sg, lane, lid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_cascade_prefix_nax_q4(
    const device float *q_buf [[buffer(0)]], const device uchar *k_slab [[buffer(1)]],
    const device uchar *v_slab [[buffer(2)]], device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]], const device uint *slot_pos [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs[32u * 128u];
    gl_m4_nax_attention_q4_impl<2u>(q_buf, k_slab, v_slab, part_o, part_ml, nullptr, tree_depth, slot_pos, Qs, KVs, p, tgid, sg, lane, lid);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_nax_attention_q4_tree_batched(
    const device float *q_buf [[buffer(0)]], const device uchar *k_slab [[buffer(1)]],
    const device uchar *v_slab [[buffer(2)]], device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]], const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]], const device uint *slot_pos [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs[32u * 128u];
    gl_m4_nax_attention_q4_impl<3u>(q_buf, k_slab, v_slab, part_o, part_ml, tree_mask, tree_depth, slot_pos, Qs, KVs, p, tgid, sg, lane, lid);
}

// ---- T6: Uniform Q3 g=64 affine BF16 NAX kernels (zero WHT, zero LUT) ----

inline void gl_m4_unpack8_q3(uint v24, float sw, float bw, thread bfloat4 &lo, thread bfloat4 &hi) {
    lo = bfloat4(fma(float4(float(v24 & 7u), float((v24 >> 3u) & 7u), float((v24 >> 6u) & 7u), float((v24 >> 9u) & 7u)), sw, bw));
    hi = bfloat4(fma(float4(float((v24 >> 12u) & 7u), float((v24 >> 15u) & 7u), float((v24 >> 18u) & 7u), float((v24 >> 21u) & 7u)), sw, bw));
}

// Zero-TG Direct-CT BF16 NAX 16x64 for Q3 g=64 affine.
// buf0: X_bf16[M, K], buf1: W_q3, buf2: S_q3(half), buf3: B_q3(half), buf4: dst[M, N](f32)
// u0=M, u1=N, u2=K; Dispatch: ceilDiv(M, 16) * ceilDiv(N, 64) TGs of 128 threads.
template <bool X_F32, bool X_AL16>
inline void gl_m4_q3_bf16_nax_dir_impl(
    const device uchar *X_raw,
    const device uchar *W,
    const device half *S,
    const device half *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint sg,
    uint lane) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint mt = (M + 15u) >> 4u, nt = (N + 63u) >> 6u;
    if (tgid >= mt * nt) return;
    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, mt, nt, tm, tn);
    const uint m0 = tm * 16u, n0 = tn * 64u + sg * 16u;
    if (m0 >= M || n0 >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;
    const uint fi = fcol >> 3u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_w = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_x = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_w)>,
        metal::remove_addrspace_t<decltype(ct_x)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;

    const uint ng = K >> 6u;
    const ulong rb = ulong(ng) * 24ul;
    const device uchar *wr[2];
    const device half *sr[2];
    const device half *br[2];
    const device bfloat *xb_row[2];
    const device float *xf_row[2];
    const device bfloat *Xb = reinterpret_cast<const device bfloat *>(X_raw);
    const device float *Xf = reinterpret_cast<const device float *>(X_raw);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n0 + r * 8u + fm, N - 1u);
        wr[r] = W + ulong(ni) * rb + ulong(fi * 3u);
        sr[r] = S + ulong(ni) * ulong(ng);
        br[r] = B + ulong(ni) * ulong(ng);
        const uint tr = min(m0 + r * 8u + fm, M - 1u);
        xb_row[r] = Xb + ulong(tr) * K + ulong(fcol);
        xf_row[r] = Xf + ulong(tr) * K + ulong(fcol);
    }

    for (uint g = 0u; g < ng; ++g) {
        const float sw0 = float(sr[0][g]), bw0 = float(br[0][g]);
        const float sw1 = float(sr[1][g]), bw1 = float(br[1][g]);
        const ulong gkb = ulong(g) * 24ul;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const device uchar *p0 = wr[0] + gkb + ulong(sub) * 12ul;
            const device uchar *p1 = wr[1] + gkb + ulong(sub) * 12ul;
            const uint v0 = uint(p0[0]) | (uint(p0[1]) << 8u) | (uint(p0[2]) << 16u);
            const uint v1 = uint(p1[0]) | (uint(p1[1]) << 8u) | (uint(p1[2]) << 16u);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_q3(v0, sw0, bw0, a0l, a0h);
            gl_m4_unpack8_q3(v1, sw1, bw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_w[j] = a0l[j];
                ct_w[4u + j] = a1l[j];
                ct_w[8u + j] = a0h[j];
                ct_w[12u + j] = a1h[j];
            }
            const uint koff = (g << 6u) + (sub << 5u);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 x0, x1;
                if (X_F32) {
                    if (X_AL16) {
                        x0 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + koff));
                        x1 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + koff + 4u));
                    } else {
                        const device float *px = xf_row[r] + koff;
                        x0 = bfloat4(float4(px[0], px[1], px[2], px[3]));
                        x1 = bfloat4(float4(px[4], px[5], px[6], px[7]));
                    }
                } else {
                    x0 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + koff);
                    x1 = *reinterpret_cast<const device bfloat4 *>(xb_row[r] + koff + 4u);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_x[r * 4u + j] = x0[j];
                    ct_x[8u + r * 4u + j] = x1[j];
                }
            }
            op.run(ct_w, ct_x, c0);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = n0 + fm + r * 8u;
        if (ni >= N) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint ti = m0 + fn + j;
            if (ti < M) dst[ulong(ti) * N + ni] = c0[r * 4u + j];
        }
    }
}

kernel void gl_m4_q3_bf16_nax_dir_16x64(
    const device bfloat *Xb [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device half *S [[buffer(2)]],
    const device half *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    gl_m4_q3_bf16_nax_dir_impl<false, true>(reinterpret_cast<const device uchar *>(Xb), W, S, B, dst, p, tgid, sg, lane);
}

kernel void gl_m4_q3_bf16_nax_dir_16x64_f32(
    const device float *Xf [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device half *S [[buffer(2)]],
    const device half *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al16 = (((ulong)Xf & 15ul) == 0ul) && ((p.u[2] & 3u) == 0u);
    const device uchar *Xr = reinterpret_cast<const device uchar *>(Xf);
    if (x_al16) gl_m4_q3_bf16_nax_dir_impl<true, true>(Xr, W, S, B, dst, p, tgid, sg, lane);
    else        gl_m4_q3_bf16_nax_dir_impl<true, false>(Xr, W, S, B, dst, p, tgid, sg, lane);
}

// Double-buffered TG-shared W (16 KiB), BM={64,128} BN=64 BK=64, 4 SGs (group=128).
template <uint BM>
inline void gl_m4_q3_bf16_nax_tg_impl(
    const device bfloat *X,
    const device uchar *W,
    const device half *S,
    const device half *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint lid,
    threadgroup bfloat *Ws0,
    threadgroup bfloat *Ws1) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint mt = (M + BM - 1u) / BM, nt = (N + 63u) >> 6u;
    if (tgid >= mt * nt) return;
    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, mt, nt, tm, tn);
    const uint m0 = tm * BM, n0 = tn * 64u;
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

    const uint ng = K >> 6u;
    const ulong rb = ulong(ng) * 24ul;
    const uint wr = lid >> 1u, wc = lid & 1u;
    const uint gn = min(n0 + wr, N - 1u);
    const device uchar *wptr = W + ulong(gn) * rb + ulong(wc * 12u);
    const device half *sptr = S + ulong(gn) * ulong(ng);
    const device half *bptr = B + ulong(gn) * ulong(ng);
    const uint doff = wr * 64u + wc * 32u;

    auto ld32 = [&](uint g, threadgroup bfloat4 *wd) {
        const float sw = float(sptr[g]);
        const float bw = float(bptr[g]);
        const device uint *wp = reinterpret_cast<const device uint *>(wptr + ulong(g) * 24ul);
        const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
        bfloat4 l, h;
        gl_m4_unpack8_q3(u0 & 0xffffffu, sw, bw, l, h); wd[0] = l; wd[1] = h;
        gl_m4_unpack8_q3((u0 >> 24u) | ((u1 & 0xffffu) << 8u), sw, bw, l, h); wd[2] = l; wd[3] = h;
        gl_m4_unpack8_q3((u1 >> 16u) | ((u2 & 0xffu) << 16u), sw, bw, l, h); wd[4] = l; wd[5] = h;
        gl_m4_unpack8_q3(u2 >> 8u, sw, bw, l, h); wd[6] = l; wd[7] = h;
    };

    ld32(0u, reinterpret_cast<threadgroup bfloat4 *>(Ws0 + doff));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < ng; ++g) {
        if (g + 1u < ng) {
            threadgroup bfloat *wnxt = (((g + 1u) & 1u) == 0u) ? Ws0 : Ws1;
            ld32(g + 1u, reinterpret_cast<threadgroup bfloat4 *>(wnxt + doff));
        }
        auto sX = tX.slice(int(g << 6u), int(m0));
        if ((g & 1u) == 0u) op.run(sX, tWs0, acc);
        else                op.run(sX, tWs1, acc);
        if (g + 1u < ng) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (row < M && col < N) dst[ulong(row) * N + col] = acc[i];
    }
}

kernel void gl_m4_q3_bf16_nax_tg_64x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device half *S [[buffer(2)]],
    const device half *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q3_bf16_nax_tg_impl<64u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

kernel void gl_m4_q3_bf16_nax_tg_128x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device half *S [[buffer(2)]],
    const device half *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    gl_m4_q3_bf16_nax_tg_impl<128u>(X, W, S, B, dst, p, tgid, lid, Ws0, Ws1);
}

// Split-K BN=16 BM=16 NAX Q3 g=64 (16x16x32/SG, SK=4, 128 threads). Reads FP32 X directly.
// Dispatch: ceilDiv(M, 16) * ceilDiv(N, 16) TGs of 128 threads.
template <bool X_AL16>
inline void gl_m4_q3_bf16_nax_16x16_sk4_impl(
    const device float *src,
    const device uchar *W,
    const device half *S,
    const device half *B,
    device float *dst,
    constant GLParams &p,
    uint tgid,
    uint sg,
    uint lane,
    threadgroup float *red) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint n_tiles = (N + 15u) >> 4u;
    const uint m_tiles = (M + 15u) >> 4u;
    if (tgid >= m_tiles * n_tiles) return;
    const uint t_sg = (tgid / n_tiles) * 16u;
    const uint n_sg = (tgid % n_tiles) * 16u;
    if (t_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;
    const uint fi = fcol >> 3u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint ng = K >> 6u;
    const ulong rb = ulong(ng) * 24ul;
    const device uchar *wr[2];
    const device half *sr[2];
    const device half *br[2];
    const device float *xf_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n_sg + r * 8u + fm, N - 1u);
        wr[r] = W + ulong(ni) * rb + ulong(fi * 3u);
        sr[r] = S + ulong(ni) * ulong(ng);
        br[r] = B + ulong(ni) * ulong(ng);
        xf_row[r] = src + ulong(min(t_sg + r * 8u + fm, M - 1u)) * K + ulong(fcol);
    }

    for (uint g = sg; g < ng; g += 4u) {
        const float sw0 = float(sr[0][g]), bw0 = float(br[0][g]);
        const float sw1 = float(sr[1][g]), bw1 = float(br[1][g]);
        const ulong gkb = ulong(g) * 24ul;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const device uchar *p0 = wr[0] + gkb + ulong(sub) * 12ul;
            const device uchar *p1 = wr[1] + gkb + ulong(sub) * 12ul;
            const uint v0 = uint(p0[0]) | (uint(p0[1]) << 8u) | (uint(p0[2]) << 16u);
            const uint v1 = uint(p1[0]) | (uint(p1[1]) << 8u) | (uint(p1[2]) << 16u);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_q3(v0, sw0, bw0, a0l, a0h);
            gl_m4_unpack8_q3(v1, sw1, bw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_a[0u + j] = a0l[j];
                ct_a[4u + j] = a1l[j];
                ct_a[8u + j] = a0h[j];
                ct_a[12u + j] = a1h[j];
            }
            const uint k_off = (g << 6u) + (sub << 5u);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 x0, x1;
                if (X_AL16) {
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
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = n_sg + fm + r * 8u;
            if (ni >= N) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint ti = t_sg + fn + j;
                if (ti < M) {
                    const uint idx = (fm + r * 8u) * 16u + fn + j;
                    dst[ulong(ti) * N + ni] = (red[0u * 256u + idx] + red[1u * 256u + idx]) +
                                              (red[2u * 256u + idx] + red[3u * 256u + idx]);
                }
            }
        }
    }
}

kernel void gl_m4_q3_bf16_nax_16x16_sk4_f32(
    const device float *src [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    const device half *S [[buffer(2)]],
    const device half *B [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 256u];
    const bool x_al16 = (((ulong)src & 15ul) == 0ul) && ((p.u[2] & 3u) == 0u);
    if (x_al16) gl_m4_q3_bf16_nax_16x16_sk4_impl<true>(src, W, S, B, dst, p, tgid, sg, lane, red);
    else        gl_m4_q3_bf16_nax_16x16_sk4_impl<false>(src, W, S, B, dst, p, tgid, sg, lane, red);
}

// ---- T9: Lossless fused verify kernels (gate+up+SwiGLU sk4, 4-way QKV+G sk4, lm_head+argmax) ----

inline float gl_m4_silu_exact(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

template <bool W_AL4, bool X_AL16>
inline void gl_m4_q4_gate_up_swiglu_sk4_impl(
    const device float *src,
    const device uchar *gW, const device uchar *gS, const device uchar *gB,
    const device uchar *uW, const device uchar *uS, const device uchar *uB,
    device float *dst,
    constant GLParams &p,
    uint tgid, uint sg, uint lane,
    threadgroup float *red) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint n_tiles = (N + 15u) >> 4u;
    const uint tm = tgid / n_tiles, tn = tgid % n_tiles;
    const uint t_sg = tm * 16u, n_sg = tn * 16u;
    if (t_sg >= M || n_sg >= N) return;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_wg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_wu = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_x  = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cg = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_wg)>, metal::remove_addrspace_t<decltype(ct_x)>, float>();
    auto cu = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_wu)>, metal::remove_addrspace_t<decltype(ct_x)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cg.get_capacity(); ++i) { cg[i] = 0.0f; cu[i] = 0.0f; }

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = ((lane & 1u) << 3u) | ((qid & 2u) << 3u);
    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const device uchar *gw_row[2], *uw_row[2];
    ulong s_base[2];
    const device float *xf_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n_sg + r * 8u + fm, N - 1u);
        gw_row[r] = gW + ulong(ni) * rb + ulong(fcol >> 1u);
        uw_row[r] = uW + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = ulong(ni) * ulong(groups) * 2ul;
        xf_row[r] = src + ulong(min(t_sg + r * 8u + fm, M - 1u)) * K + ulong(fcol);
    }

    for (uint g = sg; g < groups; g += 4u) {
        const ulong goff = ulong(g) * 2ul;
        const float gsw0 = W_AL4 ? gl_m4_ld_bf16_al2(gS, s_base[0]+goff) : gl_m4_ld_bf16_u(gS, s_base[0]+goff);
        const float gbw0 = W_AL4 ? gl_m4_ld_bf16_al2(gB, s_base[0]+goff) : gl_m4_ld_bf16_u(gB, s_base[0]+goff);
        const float gsw1 = W_AL4 ? gl_m4_ld_bf16_al2(gS, s_base[1]+goff) : gl_m4_ld_bf16_u(gS, s_base[1]+goff);
        const float gbw1 = W_AL4 ? gl_m4_ld_bf16_al2(gB, s_base[1]+goff) : gl_m4_ld_bf16_u(gB, s_base[1]+goff);
        const float usw0 = W_AL4 ? gl_m4_ld_bf16_al2(uS, s_base[0]+goff) : gl_m4_ld_bf16_u(uS, s_base[0]+goff);
        const float ubw0 = W_AL4 ? gl_m4_ld_bf16_al2(uB, s_base[0]+goff) : gl_m4_ld_bf16_u(uB, s_base[0]+goff);
        const float usw1 = W_AL4 ? gl_m4_ld_bf16_al2(uS, s_base[1]+goff) : gl_m4_ld_bf16_u(uS, s_base[1]+goff);
        const float ubw1 = W_AL4 ? gl_m4_ld_bf16_al2(uB, s_base[1]+goff) : gl_m4_ld_bf16_u(uB, s_base[1]+goff);
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 x0, x1;
                if (X_AL16) {
                    x0 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + k_off));
                    x1 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r] + k_off + 4u));
                } else {
                    const device float *px = xf_row[r] + k_off;
                    x0 = bfloat4(float4(px[0], px[1], px[2], px[3]));
                    x1 = bfloat4(float4(px[4], px[5], px[6], px[7]));
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) { ct_x[r*4u+j] = x0[j]; ct_x[8u+r*4u+j] = x1[j]; }
            }
            const uint gv0 = W_AL4 ? *reinterpret_cast<const device uint *>(gw_row[0]+kb) : gl_m4_ld_u32(gw_row[0], kb);
            const uint gv1 = W_AL4 ? *reinterpret_cast<const device uint *>(gw_row[1]+kb) : gl_m4_ld_u32(gw_row[1], kb);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_exact(gv0, gsw0, gbw0, a0l, a0h);
            gl_m4_unpack8_exact(gv1, gsw1, gbw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_wg[j]=a0l[j]; ct_wg[4u+j]=a1l[j]; ct_wg[8u+j]=a0h[j]; ct_wg[12u+j]=a1h[j]; }
            op.run(ct_wg, ct_x, cg);
            const uint uv0 = W_AL4 ? *reinterpret_cast<const device uint *>(uw_row[0]+kb) : gl_m4_ld_u32(uw_row[0], kb);
            const uint uv1 = W_AL4 ? *reinterpret_cast<const device uint *>(uw_row[1]+kb) : gl_m4_ld_u32(uw_row[1], kb);
            gl_m4_unpack8_exact(uv0, usw0, ubw0, a0l, a0h);
            gl_m4_unpack8_exact(uv1, usw1, ubw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_wu[j]=a0l[j]; ct_wu[4u+j]=a1l[j]; ct_wu[8u+j]=a0h[j]; ct_wu[12u+j]=a1h[j]; }
            op.run(ct_wu, ct_x, cu);
        }
    }
    threadgroup float *mg = red + sg * 512u, *mu = mg + 256u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            mg[(fm+r*8u)*16u+fn+j] = cg[r*4u+j];
            mu[(fm+r*8u)*16u+fn+j] = cu[r*4u+j];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = n_sg + fm + r * 8u;
            if (ni >= N) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint ti = t_sg + fn + j;
                if (ti < M) {
                    const uint idx = (fm+r*8u)*16u+fn+j;
                    float gv = (red[idx]+red[512u+idx])+(red[1024u+idx]+red[1536u+idx]);
                    float uv = (red[256u+idx]+red[768u+idx])+(red[1280u+idx]+red[1792u+idx]);
                    dst[ulong(ti)*N+ni] = gl_m4_silu_exact(gv)*uv;
                }
            }
        }
    }
}

kernel void gl_m4_q4_gate_up_swiglu_sk4_f32(
    const device float *src [[buffer(0)]],
    const device uchar *gW [[buffer(1)]], const device uchar *gS [[buffer(2)]], const device uchar *gB [[buffer(3)]],
    const device uchar *uW [[buffer(4)]], const device uchar *uS [[buffer(5)]], const device uchar *uB [[buffer(6)]],
    device float *dst [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 2u * 256u];
    const bool w_al4 = (((ulong)gW & 3ul) == 0ul) && (((ulong)uW & 3ul) == 0ul) &&
                       (((ulong)gS & 1ul) == 0ul) && (((ulong)gB & 1ul) == 0ul) &&
                       (((ulong)uS & 1ul) == 0ul) && (((ulong)uB & 1ul) == 0ul);
    const bool x_al16 = (((ulong)src & 15ul) == 0ul) && ((p.u[2] & 3u) == 0u);
    if (w_al4 && x_al16) gl_m4_q4_gate_up_swiglu_sk4_impl<true, true>(src,gW,gS,gB,uW,uS,uB,dst,p,tgid,sg,lane,red);
    else if (x_al16)     gl_m4_q4_gate_up_swiglu_sk4_impl<false, true>(src,gW,gS,gB,uW,uS,uB,dst,p,tgid,sg,lane,red);
    else                 gl_m4_q4_gate_up_swiglu_sk4_impl<false, false>(src,gW,gS,gB,uW,uS,uB,dst,p,tgid,sg,lane,red);
}

// 4-way fused Q+K+V+G projection (same shard buffer + u64 offset table[nL*12]).
// buf0: X_f32[T, K], buf1: shard, buf2: yQ, buf3: yK, buf4: yV, buf5: yG, buf6: offTable
// u0=T, u1=K, u2=qDim, u3=kvDim, u4=layerIdx, u5=w_al4(0/1)
template <bool W_AL4, bool X_AL16>
inline void gl_m4_q4_multi4_sk4_impl(
    const device float *src,
    const device uchar *shard,
    device float *yQ, device float *yK, device float *yV, device float *yG,
    const device ulong *off_tab,
    constant GLParams &p,
    uint tgid, uint sg, uint lane,
    threadgroup float *red) {
    const uint M = p.u[0], K = p.u[1], qDim = p.u[2], kvDim = p.u[3], li = p.u[4];
    if (M == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint t0 = (qDim + 15u) >> 4u;
    const uint t1 = t0 + ((kvDim + 15u) >> 4u);
    const uint t2 = t1 + ((kvDim + 15u) >> 4u);
    const uint t3 = t2 + ((qDim + 15u) >> 4u);
    const uint tm = tgid / t3, tn_all = tgid % t3;
    if (tm * 16u >= M) return;
    uint which, tn, N;
    device float *dst;
    if (tn_all < t0)      { which = 0u; tn = tn_all;      N = qDim;  dst = yQ; }
    else if (tn_all < t1) { which = 1u; tn = tn_all - t0; N = kvDim; dst = yK; }
    else if (tn_all < t2) { which = 2u; tn = tn_all - t1; N = kvDim; dst = yV; }
    else                  { which = 3u; tn = tn_all - t2; N = qDim;  dst = yG; }
    const ulong base = ulong(li) * 12ul + ulong(which) * 3ul;
    const device uchar *wb = shard + off_tab[base + 0ul];
    const device uchar *sb = shard + off_tab[base + 1ul];
    const device uchar *bb = shard + off_tab[base + 2ul];
    const uint t_sg = tm * 16u, n_sg = tn * 16u;
    if (n_sg >= N) return;

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = ((lane & 1u) << 3u) | ((qid & 2u) << 3u);
    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const device uchar *w_row[2];
    ulong s_base[2];
    const device float *xf_row[2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint ni = min(n_sg + r * 8u + fm, N - 1u);
        w_row[r] = wb + ulong(ni) * rb + ulong(fcol >> 1u);
        s_base[r] = ulong(ni) * ulong(groups) * 2ul;
        xf_row[r] = src + ulong(min(t_sg + r * 8u + fm, M - 1u)) * K + ulong(fcol);
    }

    for (uint g = sg; g < groups; g += 4u) {
        const ulong goff = ulong(g) * 2ul;
        const float sw0 = W_AL4 ? gl_m4_ld_bf16_al2(sb, s_base[0]+goff) : gl_m4_ld_bf16_u(sb, s_base[0]+goff);
        const float bw0 = W_AL4 ? gl_m4_ld_bf16_al2(bb, s_base[0]+goff) : gl_m4_ld_bf16_u(bb, s_base[0]+goff);
        const float sw1 = W_AL4 ? gl_m4_ld_bf16_al2(sb, s_base[1]+goff) : gl_m4_ld_bf16_u(sb, s_base[1]+goff);
        const float bw1 = W_AL4 ? gl_m4_ld_bf16_al2(bb, s_base[1]+goff) : gl_m4_ld_bf16_u(bb, s_base[1]+goff);
        const ulong g_kb = ulong(g) << 5u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const ulong kb = g_kb + (ulong(sub) << 4u);
            const uint k_off = (g << 6u) + (sub << 5u);
            const uint vw0 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[0]+kb) : gl_m4_ld_u32(w_row[0], kb);
            const uint vw1 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[1]+kb) : gl_m4_ld_u32(w_row[1], kb);
            bfloat4 a0l, a0h, a1l, a1h;
            gl_m4_unpack8_exact(vw0, sw0, bw0, a0l, a0h);
            gl_m4_unpack8_exact(vw1, sw1, bw1, a1l, a1h);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_a[j]=a0l[j]; ct_a[4u+j]=a1l[j]; ct_a[8u+j]=a0h[j]; ct_a[12u+j]=a1h[j]; }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 x0, x1;
                if (X_AL16) {
                    x0 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r]+k_off));
                    x1 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r]+k_off+4u));
                } else {
                    const device float *px = xf_row[r] + k_off;
                    x0 = bfloat4(float4(px[0], px[1], px[2], px[3]));
                    x1 = bfloat4(float4(px[4], px[5], px[6], px[7]));
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) { ct_b[r*4u+j]=x0[j]; ct_b[8u+r*4u+j]=x1[j]; }
            }
            op.run(ct_a, ct_b, ct_c);
        }
    }
    threadgroup float *my_red = red + sg * 256u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) my_red[(fm+r*8u)*16u+fn+j] = ct_c[r*4u+j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = n_sg + fm + r * 8u;
            if (ni >= N) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint ti = t_sg + fn + j;
                if (ti < M) {
                    const uint idx = (fm+r*8u)*16u+fn+j;
                    dst[ulong(ti)*N+ni] = (red[idx]+red[256u+idx])+(red[512u+idx]+red[768u+idx]);
                }
            }
        }
    }
}

kernel void gl_m4_q4_multi4_sk4_f32(
    const device float *src [[buffer(0)]],
    const device uchar *shard [[buffer(1)]],
    device float *yQ [[buffer(2)]], device float *yK [[buffer(3)]],
    device float *yV [[buffer(4)]], device float *yG [[buffer(5)]],
    const device ulong *off_tab [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4u * 256u];
    const bool w_al4 = (p.u[5] != 0u) && (((ulong)shard & 3ul) == 0ul);
    const bool x_al16 = (((ulong)src & 15ul) == 0ul) && ((p.u[1] & 3u) == 0u);
    if (w_al4 && x_al16) gl_m4_q4_multi4_sk4_impl<true, true>(src,shard,yQ,yK,yV,yG,off_tab,p,tgid,sg,lane,red);
    else if (x_al16)     gl_m4_q4_multi4_sk4_impl<false, true>(src,shard,yQ,yK,yV,yG,off_tab,p,tgid,sg,lane,red);
    else                 gl_m4_q4_multi4_sk4_impl<false, false>(src,shard,yQ,yK,yV,yG,off_tab,p,tgid,sg,lane,red);
}

// Fused Q4 dir_16x64_f32 lm_head + softcap + per-TG argmax (zero logits materialization).
// buf0: X_f32[T, K], buf1: W, buf2: S, buf3: B, buf4: part_val[T, nTiles], buf5: part_id[T, nTiles]
// u0=T, u1=V, u2=K, u3=out_mult_bits, u4=softcap_bits
template <bool W_AL4, bool X_AL16>
inline void gl_m4_q4_lmhead_argmax_impl(
    const device float *src,
    const device uchar *W, const device uchar *S, const device uchar *B,
    device float *part_val, device uint *part_id,
    constant GLParams &p,
    uint tgid, uint sg, uint lane,
    threadgroup float *sv, threadgroup uint *si) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    const float mult = as_type<float>(p.u[3]);
    const float cap = as_type<float>(p.u[4]);
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint n_tiles = (N + 63u) >> 6u;
    const uint tm = tgid / n_tiles, tn = tgid % n_tiles;
    const uint m0 = tm * 16u, n0 = tn * 64u + sg * 16u;
    if (m0 >= M || tn * 64u >= N) return;

    if (n0 < N) {
        constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

        const uint qid = lane >> 2u;
        const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
        const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
        const uint fcol = ((lane & 1u) << 3u) | ((qid & 2u) << 3u);
        const uint groups = K >> 6u;
        const ulong rb = ulong(K >> 1u);
        const device uchar *w_row[2];
        ulong s_base[2];
        const device float *xf_row[2];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint ni = min(n0 + fm + r * 8u, N - 1u);
            w_row[r] = W + ulong(ni) * rb + ulong(fcol >> 1u);
            s_base[r] = ulong(ni) * ulong(groups) * 2ul;
            xf_row[r] = src + ulong(min(m0 + fm + r * 8u, M - 1u)) * K + ulong(fcol);
        }

        for (uint g = 0u; g < groups; ++g) {
            const ulong goff = ulong(g) * 2ul;
            const float sw0 = W_AL4 ? gl_m4_ld_bf16_al2(S, s_base[0]+goff) : gl_m4_ld_bf16_u(S, s_base[0]+goff);
            const float bw0 = W_AL4 ? gl_m4_ld_bf16_al2(B, s_base[0]+goff) : gl_m4_ld_bf16_u(B, s_base[0]+goff);
            const float sw1 = W_AL4 ? gl_m4_ld_bf16_al2(S, s_base[1]+goff) : gl_m4_ld_bf16_u(S, s_base[1]+goff);
            const float bw1 = W_AL4 ? gl_m4_ld_bf16_al2(B, s_base[1]+goff) : gl_m4_ld_bf16_u(B, s_base[1]+goff);
            const ulong g_kb = ulong(g) << 5u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                const ulong kb = g_kb + (ulong(sub) << 4u);
                const uint k_off = (g << 6u) + (sub << 5u);
                const uint vw0 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[0]+kb) : gl_m4_ld_u32(w_row[0], kb);
                const uint vw1 = W_AL4 ? *reinterpret_cast<const device uint *>(w_row[1]+kb) : gl_m4_ld_u32(w_row[1], kb);
                bfloat4 a0l, a0h, a1l, a1h;
                gl_m4_unpack8_exact(vw0, sw0, bw0, a0l, a0h);
                gl_m4_unpack8_exact(vw1, sw1, bw1, a1l, a1h);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) { ct_a[j]=a0l[j]; ct_a[4u+j]=a1l[j]; ct_a[8u+j]=a0h[j]; ct_a[12u+j]=a1h[j]; }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    bfloat4 x0, x1;
                    if (X_AL16) {
                        x0 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r]+k_off));
                        x1 = bfloat4(*reinterpret_cast<const device float4 *>(xf_row[r]+k_off+4u));
                    } else {
                        const device float *px = xf_row[r] + k_off;
                        x0 = bfloat4(float4(px[0], px[1], px[2], px[3]));
                        x1 = bfloat4(float4(px[4], px[5], px[6], px[7]));
                    }
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) { ct_b[r*4u+j]=x0[j]; ct_b[8u+r*4u+j]=x1[j]; }
                }
                op.run(ct_a, ct_b, ct_c);
            }
        }

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint ti = m0 + fn + j;
            float bv = -INFINITY;
            uint bi = 0xffffffffu;
            if (ti < M) {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    const uint ni = n0 + fm + r * 8u;
                    if (ni < N) {
                        float v = ct_c[r*4u+j] * mult;
                        if (cap > 0.0f) {
                            float s = v / cap;
                            float av = fabs(s);
                            v = (av > 18.0f ? copysign(1.0f, s) : tanh(s)) * cap;
                        }
                        if (v > bv || (v == bv && ni < bi)) { bv = v; bi = ni; }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint off : {2u, 4u, 16u}) {
                float ov = simd_shuffle_xor(bv, ushort(off));
                uint  oi = simd_shuffle_xor(bi, ushort(off));
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (fm == 0u) {
                sv[sg * 16u + fn + j] = bv;
                si[sg * 16u + fn + j] = bi;
            }
        }
    } else {
        const uint qid = lane >> 2u;
        const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
        const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
        if (fm == 0u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                sv[sg * 16u + fn + j] = -INFINITY;
                si[sg * 16u + fn + j] = 0xffffffffu;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && m0 + lane < M) {
        float bv = sv[lane]; uint bi = si[lane];
        for (uint s = 1u; s < 4u; ++s) {
            float ov = sv[s*16u+lane]; uint oi = si[s*16u+lane];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        part_val[ulong(m0 + lane) * n_tiles + tn] = bv;
        part_id[ulong(m0 + lane) * n_tiles + tn] = bi;
    }
}

kernel void gl_m4_q4_lmhead_argmax_dir_16x64_f32(
    const device float *src [[buffer(0)]],
    const device uchar *W [[buffer(1)]], const device uchar *S [[buffer(2)]], const device uchar *B [[buffer(3)]],
    device float *part_val [[buffer(4)]], device uint *part_id [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[4u * 16u];
    threadgroup uint  si[4u * 16u];
    const bool w_al4 = (((ulong)W & 3ul) == 0ul) && (((ulong)S & 1ul) == 0ul) && (((ulong)B & 1ul) == 0ul);
    const bool x_al16 = (((ulong)src & 15ul) == 0ul) && ((p.u[2] & 3u) == 0u);
    if (w_al4 && x_al16) gl_m4_q4_lmhead_argmax_impl<true, true>(src,W,S,B,part_val,part_id,p,tgid,sg,lane,sv,si);
    else if (x_al16)     gl_m4_q4_lmhead_argmax_impl<false, true>(src,W,S,B,part_val,part_id,p,tgid,sg,lane,sv,si);
    else                 gl_m4_q4_lmhead_argmax_impl<false, false>(src,W,S,B,part_val,part_id,p,tgid,sg,lane,sv,si);
}

// ---- T10: Batched DFlash2 Non-Causal GQA-4 Split-K NAX Attention ----
// buf0: q[B_ag*blk, Hq*128], buf1: k_blk[B_ag*blk, Hkv*128], buf2: v_blk[B_ag*blk, Hkv*128],
// buf3: k_ring (bf16), buf4: v_ring (bf16), buf5: part_o, buf6: part_ml (float2), buf7: slot_pos[B_ag]
// u0=blk, u1=Hq, u2=Hkv, u3=B_ag, u4=window, u5=cap, u6=scale_bits, u7=S, u8=layStr, u9=slotStr, u10=li
// Dispatch: B_ag * Hkv * S TGs of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_m4_df_attention_gqa4_nax_batched(
    const device float *q_buf [[buffer(0)]],
    const device float *k_blk [[buffer(1)]],
    const device float *v_blk [[buffer(2)]],
    const device ushort *k_ring [[buffer(3)]],
    const device ushort *v_ring [[buffer(4)]],
    device float *part_o [[buffer(5)]],
    device float2 *part_ml [[buffer(6)]],
    const device uint *slot_pos [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    const uint blk = p.u[0], Hq = p.u[1], Hkv = p.u[2], B_ag = p.u[3], window = p.u[4], cap = p.u[5];
    const float scale_in = as_type<float>(p.u[6]);
    const uint S = p.u[7];
    const ulong lay_str = ulong(p.u[8]), slot_str = ulong(p.u[9]), li = ulong(p.u[10]);
    if (blk == 0u || blk > 16u || S == 0u || Hkv == 0u || Hq == 0u || (Hq % (Hkv * 4u)) != 0u) return;

    const uint per_ag = Hkv * S;
    const uint ab = tgid / per_ag;
    const uint rem = tgid - ab * per_ag;
    const uint sp = rem % S;
    const uint kvh = rem / S;
    const uint h = kvh * 4u + sg;
    if (ab >= B_ag || kvh >= Hkv || h >= Hq) return;

    const uint ctx_pos = slot_pos[ab];
    const uint T_tot = B_ag * blk;
    const uint origin = (window != 0u && ctx_pos + 1u > window) ? (ctx_pos + 1u - window) : 0u;
    const uint ring_len = (ctx_pos > origin) ? (ctx_pos - origin) : 0u;
    const uint ring_kbs = (ring_len + 31u) / 32u;
    const uint per_sp = (ring_kbs + S - 1u) / S;
    const uint kb_start = sp * per_sp;
    const uint kb_end = min(ring_kbs, kb_start + per_sp);
    const bool do_blk = (sp == S - 1u);
    if (kb_start >= kb_end && !do_blk) {
        if (lane == 0u) {
            for (uint r = 0u; r < blk; ++r) {
                part_ml[(ulong(h) * S + sp) * T_tot + (ab * blk + r)] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    const uint kv_stride = Hkv * 128u;
    const ulong slot_words = ulong(kv_stride);
    const ulong ring_off = ulong(ab) * slot_str + li * lay_str;
    const ulong blk_off = ulong(ab) * ulong(blk) * slot_words;
    threadgroup bfloat Qs[4u * 16u * 128u];
    threadgroup bfloat KVs_wrap[32u * 128u];

    for (uint i = lid; i < 4u * 16u * 32u; i += 128u) {
        const uint qsg = i >> 9u, qrem = i & 511u, r = qrem >> 5u, c4 = qrem & 31u;
        const uint qh = kvh * 4u + qsg;
        const float4 qv = (r < blk)
            ? *reinterpret_cast<const device float4 *>(q_buf + ulong(ab * blk + r) * ulong(Hq) * 128ul + ulong(qh) * 128ul + c4 * 4u)
            : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(Qs + qsg * 16u * 128u + r * 128u + c4 * 4u) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat *Kb = reinterpret_cast<const device bfloat *>(k_ring + ring_off);
    const device bfloat *Vb = reinterpret_cast<const device bfloat *>(v_ring + ring_off);
    const device float *k_a = k_blk + blk_off;
    const device float *v_a = v_blk + blk_off;
    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Qs + sg * 16u * 128u, dextents<int32_t, 2>(128, 16));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Kb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)Vb, dextents<int32_t, 2>(int(kv_stride), int(cap)));
    auto tKV_wrap = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KVs_wrap, dextents<int32_t, 2>(128, 32));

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
    const uint r0 = fm, r1 = fm + 8u;
    const uint start0 = (window != 0u && ctx_pos + r0 + 1u > window) ? min(ctx_pos, ctx_pos + r0 + 1u - window) : 0u;
    const uint start1 = (window != 0u && ctx_pos + r1 + 1u > window) ? min(ctx_pos, ctx_pos + r1 + 1u - window) : 0u;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    const float scale = scale_in * M_LOG2E_F;

    const uint n_ring = (kb_end > kb_start) ? (kb_end - kb_start) : 0u;
    const uint total_iters = n_ring + (do_blk ? 1u : 0u);
    for (uint it = 0u; it < total_iters; ++it) {
        const bool is_blk = do_blk && (it == n_ring);
        const uint c0 = is_blk ? ctx_pos : (origin + (kb_start + it) * 32u);
        const uint c0_mod = (c0 < cap) ? c0 : (c0 % cap);
        const bool fast_blk = (!is_blk) && (c0 + 31u < ctx_pos) && (c0_mod + 32u <= cap);
        if (fast_blk) {
            auto sK = tK_all.slice(int(kvh * 128u), int(c0_mod));
            op_qk.run(tQ, sK, ct_s);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u;
                bfloat4 kv = bfloat4(bfloat(0.0f));
                if (is_blk) {
                    if (j < blk) kv = bfloat4(*reinterpret_cast<const device float4 *>(k_a + ulong(j) * slot_words + ulong(kvh) * 128ul + c4 * 4u));
                } else {
                    const uint key = c0 + j;
                    if (key < ctx_pos) kv = *reinterpret_cast<const device bfloat4 *>(Kb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV_wrap, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool all_vis = is_blk ? (blk >= 32u) : ((c0 + 31u < ctx_pos) && (c0 >= start1));
        float s0_max = m0, s1_max = m1;
        float sv[16];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint col_rel = b * 16u + fn + j;
                bool vis0, vis1;
                if (is_blk) { vis0 = col_rel < blk; vis1 = col_rel < blk; }
                else {
                    const uint col = c0 + col_rel;
                    vis0 = all_vis || (col < ctx_pos && col >= start0);
                    vis1 = all_vis || (col < ctx_pos && col >= start1);
                }
                sv[b * 8u + j] = vis0 ? ct_s[b * 8u + j] * scale : -FLT_MAX;
                sv[b * 8u + 4u + j] = vis1 ? ct_s[b * 8u + 4u + j] * scale : -FLT_MAX;
                s0_max = max(s0_max, sv[b * 8u + j]);
                s1_max = max(s1_max, sv[b * 8u + 4u + j]);
            }
        }
        s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(1))); s0_max = max(s0_max, simd_shuffle_xor(s0_max, ushort(8)));
        s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(1))); s1_max = max(s1_max, simd_shuffle_xor(s1_max, ushort(8)));
        const float f0 = (m0 > -1e30f) ? fast::exp2(m0 - s0_max) : 0.0f;
        const float f1 = (m1 > -1e30f) ? fast::exp2(m1 - s1_max) : 0.0f;
        m0 = s0_max; m1 = s1_max;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = sv[b * 8u + j], v1 = sv[b * 8u + 4u + j];
                const float p0 = (v0 > -1e30f) ? fast::exp2(v0 - m0) : 0.0f;
                const float p1 = (v1 > -1e30f) ? fast::exp2(v1 - m1) : 0.0f;
                sum0 += p0; sum1 += p1;
                ct_p[b * 8u + j] = bfloat(p0); ct_p[b * 8u + 4u + j] = bfloat(p1);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(1)); sum0 += simd_shuffle_xor(sum0, ushort(8));
        sum1 += simd_shuffle_xor(sum1, ushort(1)); sum1 += simd_shuffle_xor(sum1, ushort(8));
        l0 = l0 * f0 + sum0; l1 = l1 * f1 + sum1;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { ct_o[nb * 8u + j] *= f0; ct_o[nb * 8u + 4u + j] *= f1; }

        if (fast_blk) {
            auto sV = tV_all.slice(int(kvh * 128u), int(c0_mod));
            op_pv.run(ct_p, sV, ct_o);
        } else {
            for (uint i = lid; i < 32u * 32u; i += 128u) {
                const uint j = i >> 5u, c4 = i & 31u;
                bfloat4 vv = bfloat4(bfloat(0.0f));
                if (is_blk) {
                    if (j < blk) vv = bfloat4(*reinterpret_cast<const device float4 *>(v_a + ulong(j) * slot_words + ulong(kvh) * 128ul + c4 * 4u));
                } else {
                    const uint key = c0 + j;
                    if (key < ctx_pos) vv = *reinterpret_cast<const device bfloat4 *>(Vb + ulong(key < cap ? key : key % cap) * slot_words + ulong(kvh) * 128ul + c4 * 4u);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(KVs_wrap + j * 128u + c4 * 4u) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(ct_p, tKV_wrap, ct_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r0 < blk) {
        const ulong off = (ulong(h) * S + sp) * T_tot + (ab * blk + r0);
        if (fn == 0u) part_ml[off] = float2(m0, l0);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + j];
    }
    if (r1 < blk) {
        const ulong off = (ulong(h) * S + sp) * T_tot + (ab * blk + r1);
        if (fn == 0u) part_ml[off] = float2(m1, l1);
        device float *optr = part_o + off * 128ul;
        #pragma clang loop unroll(full)
        for (uint nb = 0u; nb < 8u; ++nb)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) optr[nb * 16u + fn + j] = ct_o[nb * 8u + 4u + j];
    }
}

// ---- T12: Opt-in W4A8 i32 NAX prefill / large-batch decode (exact Q4 g=64 weights + out-of-loop BF16 bias GEMM) ----

// Quantize X[M, K] (f32) -> int8_t Xq[M, K] + bf16 sx[M, K/64] + bf16 sxxs[M, K/64].
// u0=M, u1=K. Dispatch: ceilDiv(M * (K/64), 8) TGs of 256 threads (1 SG per g=64 group).
kernel void gl_m4_quant_x_g64(
    const device float *x [[buffer(0)]],
    device int8_t *xq [[buffer(1)]],
    device bfloat *sx [[buffer(2)]],
    device bfloat *sxxs [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint M = p.u[0], K = p.u[1];
    if (M == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint ng = K >> 6u;
    const uint gid = tgid * 8u + simd;
    if (gid >= M * ng) return;
    const uint r = gid / ng, g = gid % ng;
    const ulong base = ulong(r) * K + ulong(g) * 64ul + ulong(lane * 2u);
    const float2 v = (((ulong)x & 7ul) == 0ul)
        ? *reinterpret_cast<const device float2 *>(x + base)
        : float2(x[base], x[base + 1ul]);
    float am = max(fabs(v.x), fabs(v.y));
    am = max(am, simd_shuffle_xor(am, ushort(16)));
    am = max(am, simd_shuffle_xor(am, ushort(8)));
    am = max(am, simd_shuffle_xor(am, ushort(4)));
    am = max(am, simd_shuffle_xor(am, ushort(2)));
    am = max(am, simd_shuffle_xor(am, ushort(1)));
    const float sc = (am > 0.0f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int q0 = int(clamp(rint(v.x * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(v.y * inv), -127.0f, 127.0f));
    xq[base] = int8_t(q0);
    xq[base + 1ul] = int8_t(q1);
    const int qs = simd_sum(q0 + q1);
    if (lane == 0u) {
        sx[gid] = bfloat(sc);
        sxxs[gid] = bfloat(sc * float(qs));
    }
}

template <bool W_AL8>
inline void gl_m4_q4_w4a8_128x64_8sg_impl(
    const device int8_t *Xq, const device bfloat *sx,
    const device uchar *W, const device uchar *S,
    device float *dst, constant GLParams &p,
    uint tgid, uint lid,
    threadgroup int8_t *Ws0, threadgroup int8_t *Ws1,
    threadgroup float *sw_tg, threadgroup float *sx_tg) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint mt = (M + 127u) >> 7u, nt = (N + 63u) >> 6u;
    if (tgid >= mt * nt) return;
    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, mt, nt, tm, tn);
    const uint m0 = tm * 128u, n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;
    auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t *)Xq, dextents<int32_t, 2>(int(K), int(M)));
    auto tWs0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto ci = op.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(tWs0), int>();
    float acc[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) acc[i] = 0.0f;
    const uint groups = K >> 6u;
    const ulong rb = ulong(K >> 1u);
    const uint wr = lid >> 2u, wc = lid & 3u, gn = min(n0 + wr, N - 1u);
    const device uchar *wptr = W + ulong(gn) * rb + ulong(wc * 8u);
    const ulong sb = ulong(gn) * ulong(groups) * 2ul;
    const uint doff = wr * 64u + wc * 16u;
    auto ld = [&](uint g, threadgroup int8_t *d) {
        const ulong wb = ulong(g) * 32ul;
        const uint2 pk = W_AL8
            ? *reinterpret_cast<const device uint2 *>(wptr + wb)
            : uint2(gl_m4_ld_u32(wptr, wb), gl_m4_ld_u32(wptr, wb + 4ul));
        threadgroup uchar4 *wd = reinterpret_cast<threadgroup uchar4 *>(d + doff);
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 2u; ++w) {
            const uint vw = pk[w];
            wd[w * 2u] = uchar4(uchar(vw & 0xfu), uchar((vw >> 4u) & 0xfu), uchar((vw >> 8u) & 0xfu), uchar((vw >> 12u) & 0xfu));
            wd[w * 2u + 1u] = uchar4(uchar((vw >> 16u) & 0xfu), uchar((vw >> 20u) & 0xfu), uchar((vw >> 24u) & 0xfu), uchar((vw >> 28u) & 0xfu));
        }
        const uint b = g & 1u;
        if (wc == 0u) {
            const ulong goff = ulong(g) * 2ul;
            sw_tg[b * 64u + wr] = W_AL8 ? gl_m4_ld_bf16_al2(S, sb + goff) : gl_m4_ld_bf16_u(S, sb + goff);
        }
        if (lid < 128u) sx_tg[b * 128u + lid] = float(sx[ulong(min(m0 + lid, M - 1u)) * groups + g]);
    };
    ld(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < groups; ++g) {
        if (g + 1u < groups) ld(g + 1u, ((g + 1u) & 1u) == 0u ? Ws0 : Ws1);
        auto sX = tX.slice(int(g << 6u), int(m0));
        if ((g & 1u) == 0u) op.run(sX, tWs0, ci); else op.run(sX, tWs1, ci);
        const uint bs = (g & 1u) * 64u, bm = (g & 1u) * 128u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
            if (!ci.is_valid_element(i)) continue;
            auto idx = ci.get_multidimensional_index(i);
            acc[i] = fma(sx_tg[bm + uint(idx[1])] * sw_tg[bs + uint(idx[0])], float(ci[i]), acc[i]);
        }
        if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (!ci.is_valid_element(i)) continue;
        auto idx = ci.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]), row = m0 + uint(idx[1]);
        if (row < M && col < N) dst[ulong(row) * N + col] = acc[i];
    }
}

kernel void gl_m4_q4_w4a8_128x64_8sg(
    const device int8_t *Xq [[buffer(0)]], const device bfloat *sx [[buffer(1)]],
    const device uchar *W [[buffer(2)]], const device uchar *S [[buffer(3)]],
    device float *dst [[buffer(4)]], constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup int8_t Ws0[64 * 64];
    alignas(16) threadgroup int8_t Ws1[64 * 64];
    threadgroup float sw_tg[128], sx_tg[256];
    const bool w_al8 = (((ulong)W & 7ul) == 0ul) && (((ulong)S & 1ul) == 0ul);
    if (w_al8) gl_m4_q4_w4a8_128x64_8sg_impl<true>(Xq, sx, W, S, dst, p, tgid, lid, Ws0, Ws1, sw_tg, sx_tg);
    else       gl_m4_q4_w4a8_128x64_8sg_impl<false>(Xq, sx, W, S, dst, p, tgid, lid, Ws0, Ws1, sw_tg, sx_tg);
}

template <bool B_AL2>
inline void gl_m4_q4_w4a8_bias_128x64_8sg_impl(
    const device bfloat *sxxs, const device uchar *B,
    device float *dst, constant GLParams &p,
    uint tgid, uint lid, threadgroup bfloat *As, threadgroup bfloat *Bs) {
    const uint M = p.u[0], N = p.u[1], K = p.u[2];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;
    const uint ng = K >> 6u;
    const uint mt = (M + 127u) >> 7u, nt = (N + 63u) >> 6u;
    if (tgid >= mt * nt) return;
    uint tm = 0u, tn = 0u;
    gl_m4_swizzle(tgid, mt, nt, tm, tn);
    const uint m0 = tm * 128u, n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;
    auto tAs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 128));
    auto tBs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
    constexpr auto desc = matmul2d_descriptor(128, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tAs), decltype(tBs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint k0 = 0u; k0 < ng; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 16u; ++e) {
            const uint idx = lid + e * 256u;
            const uint r = idx >> 5u, c = idx & 31u;
            const uint mr = m0 + r, kc = k0 + c;
            As[idx] = (mr < M && kc < ng) ? sxxs[ulong(mr) * ng + kc] : bfloat(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 8u; ++e) {
            const uint idx = lid + e * 256u;
            const uint r = idx >> 5u, c = idx & 31u;
            const uint nr = n0 + r, kc = k0 + c;
            Bs[idx] = (nr < N && kc < ng)
                ? bfloat(B_AL2 ? gl_m4_ld_bf16_al2(B, (ulong(nr) * ng + kc) * 2ul)
                               : gl_m4_ld_bf16_u(B, (ulong(nr) * ng + kc) * 2ul))
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tAs, tBs, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]), row = m0 + uint(idx[1]);
        if (row < M && col < N) dst[ulong(row) * N + col] += acc[i];
    }
}

kernel void gl_m4_q4_w4a8_bias_128x64_8sg(
    const device bfloat *sxxs [[buffer(0)]], const device uchar *B [[buffer(1)]],
    device float *dst [[buffer(2)]], constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat As[128 * 32], Bs[64 * 32];
    if (((ulong)B & 1ul) == 0ul) gl_m4_q4_w4a8_bias_128x64_8sg_impl<true>(sxxs, B, dst, p, tgid, lid, As, Bs);
    else                         gl_m4_q4_w4a8_bias_128x64_8sg_impl<false>(sxxs, B, dst, p, tgid, lid, As, Bs);
}
