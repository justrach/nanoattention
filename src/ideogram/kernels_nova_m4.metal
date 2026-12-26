// NOVA Rational Winograd (arXiv:2512.18453) + Single-Dispatch Batched Metal 4 NAX BF16 GEMM
// kernels for Flux2 VAE 3x3 convolutions.
// Concatenated after kernels_m4.metal by gpu.zig; reuses IdParams, id_bf16_to_f32, id_f32_to_bf16,
// id_load_val, id_m4_u64, id_m4_pack_bf16_pair, id_m4_swizzle_mn, and mpp::tensor_ops::* without
// redeclaring them.
//
// Transform constants are bit-exact mirrors of comptime L2-balanced rational synthesis in
// src/ideogram/nova_winograd.zig:
//   - NOVA F(4,3): {0, +-2/3, +-3/2, inf}      (6x6 -> 4x4, P = 36 planes, 4.00x FLOP cut)
//   - NOVA F(6,3): {0, +-1/2, +-1, +-2, inf}   (8x8 -> 6x6, P = 64 planes, 5.06x FLOP cut)

#if __METAL_VERSION__ >= 400

static inline float2 id_m4_nova_unpack_bf16x2(uint packed) {
    return float2(
        id_bf16_to_f32(ushort(packed & 0xFFFFu)),
        id_bf16_to_f32(ushort(packed >> 16u)));
}

static inline uint id_m4_nova_pack_bf16x2(float2 v) {
    return id_m4_pack_bf16_pair(id_f32_to_bf16(v.x), id_f32_to_bf16(v.y));
}

// ============================================================================
// 1D Factored Symmetric Butterfly Transforms (FP32 registers, 0 B TG memory)
// ============================================================================

static inline void id_m4_nova_f43_g_1d(float g0, float g1, float g2, thread float *out) {
    constexpr float G10 = +0.780398965f;
    constexpr float G11 = +0.520265996f;
    constexpr float G12 = +0.346843988f;

    const float e1 = fma(G10, g0, G12 * g2);
    const float o1 = G11 * g1;
    const float e2 = fma(G12, g0, G10 * g2);
    out[0] = g0;
    out[1] = e1 + o1;
    out[2] = e1 - o1;
    out[3] = e2 + o1;
    out[4] = e2 - o1;
    out[5] = g2;
}

static inline void id_m4_nova_f43_bt_1d_f2(
    float2 d0, float2 d1, float2 d2, float2 d3, float2 d4, float2 d5, thread float2 *out)
{
    constexpr float C00 = +0.328619838f;
    constexpr float C02 = -0.885447919f;
    constexpr float C11 = +0.506891429f;
    constexpr float C12 = +0.760337174f;
    constexpr float C13 = -0.225285083f;
    constexpr float C14 = -0.337927639f;

    const float2 e1 = fma(float2(C12), d2, C14 * d4);
    const float2 o1 = fma(float2(C11), d1, C13 * d3);
    const float2 e2 = fma(float2(C13), d2, C11 * d4);
    const float2 o2 = fma(float2(C14), d1, C12 * d3);
    out[0] = fma(float2(C00), d0 + d4, C02 * d2);
    out[1] = e1 + o1;
    out[2] = e1 - o1;
    out[3] = e2 + o2;
    out[4] = e2 - o2;
    out[5] = fma(float2(C00), d1 + d5, C02 * d3);
}

static inline void id_m4_nova_f43_at_1d_f2(
    float2 m0, float2 m1, float2 m2, float2 m3, float2 m4, float2 m5, thread float2 *out)
{
    constexpr float A00 = +3.04302979f;
    constexpr float A01 = +2.36266017f;
    constexpr float A03 = +0.700047493f;
    constexpr float A11 = +1.57510686f;
    constexpr float A13 = +1.05007124f;

    const float2 s1 = m1 + m2;
    const float2 d1 = m1 - m2;
    const float2 s2 = m3 + m4;
    const float2 d2 = m3 - m4;
    out[0] = fma(float2(A00), m0, fma(float2(A01), s1, A03 * s2));
    out[1] = fma(float2(A11), d1, A13 * d2);
    out[2] = fma(float2(A13), s1, A11 * s2);
    out[3] = fma(float2(A03), d1, fma(float2(A01), d2, A00 * m5));
}

static inline void id_m4_nova_f63_g_1d(float g0, float g1, float g2, thread float *out) {
    constexpr float G10 = +0.872871578f;
    constexpr float G11 = +0.436435789f;
    constexpr float G12 = +0.218217894f;
    constexpr float G30 = +0.577350259f;

    const float e1 = fma(G10, g0, G12 * g2);
    const float o1 = G11 * g1;
    const float e2 = G30 * (g0 + g2);
    const float o2 = G30 * g1;
    const float e3 = fma(G12, g0, G10 * g2);
    out[0] = g0;
    out[1] = e1 + o1;
    out[2] = e1 - o1;
    out[3] = e2 + o2;
    out[4] = e2 - o2;
    out[5] = e3 + o1;
    out[6] = e3 - o1;
    out[7] = g2;
}

static inline void id_m4_nova_f63_bt_1d(
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7, thread float *out)
{
    constexpr float C00 = +0.132308245f;
    constexpr float C02 = -0.694618285f;
    constexpr float C11 = +0.276026219f;
    constexpr float C12 = +0.552052438f;
    constexpr float C13 = -0.345032781f;
    constexpr float C14 = -0.690065563f;
    constexpr float C15 = +0.0690065548f;
    constexpr float C16 = +0.13801311f;
    constexpr float C31 = -0.157867402f;
    constexpr float C33 = +0.670936465f;

    const float e1 = fma(C12, d2, fma(C14, d4, C16 * d6));
    const float o1 = fma(C11, d1, fma(C13, d3, C15 * d5));
    const float e2 = fma(C31, d2 + d6, C33 * d4);
    const float o2 = fma(C31, d1 + d5, C33 * d3);
    const float e3 = fma(C15, d2, fma(C13, d4, C11 * d6));
    const float o3 = fma(C16, d1, fma(C14, d3, C12 * d5));
    out[0] = fma(C00, d0 - d6, C02 * (d2 - d4));
    out[1] = e1 + o1;
    out[2] = e1 - o1;
    out[3] = e2 + o2;
    out[4] = e2 - o2;
    out[5] = e3 + o3;
    out[6] = e3 - o3;
    out[7] = fma(C00, d7 - d1, -C02 * (d3 - d5));
}

static inline void id_m4_nova_f63_at_1d(
    float m0, float m1, float m2, float m3,
    float m4, float m5, float m6, float m7, thread float *out)
{
    constexpr float A00 = +7.55810833f;
    constexpr float A01 = +5.90291834f;
    constexpr float A11 = +2.95145917f;
    constexpr float A21 = +1.47572958f;
    constexpr float A31 = +0.737864792f;
    constexpr float A41 = +0.368932396f;
    constexpr float A51 = +0.184466198f;
    constexpr float A03 = +2.43812323f;

    const float s1 = m1 + m2;
    const float d1 = m1 - m2;
    const float s2 = m3 + m4;
    const float d2 = m3 - m4;
    const float s3 = m5 + m6;
    const float d3 = m5 - m6;
    out[0] = fma(A00, m0, fma(A01, s1, fma(A03, s2, A51 * s3)));
    out[1] = fma(A11, d1, fma(A03, d2, A41 * d3));
    out[2] = fma(A21, s1, fma(A03, s2, A31 * s3));
    out[3] = fma(A31, d1, fma(A03, d2, A21 * d3));
    out[4] = fma(A41, s1, fma(A03, s2, A11 * s3));
    out[5] = fma(A51, d1, fma(A03, d2, fma(A01, d3, A00 * m7)));
}

// ============================================================================
// 1. Offline Weight Transform: OHWI [O, col_k] -> Winograd U [P, O, I] BF16
//    Bindings: 0=src_ohwi, 1=dst_u_bf16, 8=IdParams
//    Params:   a_off=src_off, b_off=dst_off, m=O, n=I, k=col_k (>= I*9)
//              flags: bit 0 = src_bf16
//    Grid:     ((O * I + 255) / 256) * 256, tg = 256 (0 B TG mem)
// ============================================================================

kernel void id_m4_nova_weight_f43(
    device const uchar *src_buf [[buffer(0)]],
    device uchar *dst_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    const ulong total = ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;

    const bool src_bf16 = (p.flags & 1u) != 0u;
    const uint o = uint(ulong(gid) / ulong(p.n));
    const uint ic = uint(ulong(gid) % ulong(p.n));
    const ulong o_base = ulong(o) * ulong(p.k) + ulong(ic);
    const ulong ic_stride = ulong(p.n);

    float tmp[3][6];
    #pragma unroll
    for (uint ky = 0u; ky < 3u; ++ky) {
        const ulong row_base = o_base + ulong(ky * 3u) * ic_stride;
        const float g0 = id_load_val(src_buf, p.a_off, row_base + 0ul * ic_stride, src_bf16);
        const float g1 = id_load_val(src_buf, p.a_off, row_base + 1ul * ic_stride, src_bf16);
        const float g2 = id_load_val(src_buf, p.a_off, row_base + 2ul * ic_stride, src_bf16);
        id_m4_nova_f43_g_1d(g0, g1, g2, tmp[ky]);
    }

    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.b_off);
    const ulong plane_stride = total;
    const ulong oi_idx = ulong(o) * ulong(p.n) + ulong(ic);

    #pragma unroll
    for (uint q = 0u; q < 6u; ++q) {
        float u_col[6];
        id_m4_nova_f43_g_1d(tmp[0][q], tmp[1][q], tmp[2][q], u_col);
        #pragma unroll
        for (uint r = 0u; r < 6u; ++r) {
            dst_u16[ulong(r * 6u + q) * plane_stride + oi_idx] = id_f32_to_bf16(u_col[r]);
        }
    }
}

kernel void id_m4_nova_weight_f63(
    device const uchar *src_buf [[buffer(0)]],
    device uchar *dst_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;
    const ulong total = ulong(p.m) * ulong(p.n);
    if (ulong(gid) >= total) return;

    const bool src_bf16 = (p.flags & 1u) != 0u;
    const uint o = uint(ulong(gid) / ulong(p.n));
    const uint ic = uint(ulong(gid) % ulong(p.n));
    const ulong o_base = ulong(o) * ulong(p.k) + ulong(ic);
    const ulong ic_stride = ulong(p.n);

    float tmp[3][8];
    #pragma unroll
    for (uint ky = 0u; ky < 3u; ++ky) {
        const ulong row_base = o_base + ulong(ky * 3u) * ic_stride;
        const float g0 = id_load_val(src_buf, p.a_off, row_base + 0ul * ic_stride, src_bf16);
        const float g1 = id_load_val(src_buf, p.a_off, row_base + 1ul * ic_stride, src_bf16);
        const float g2 = id_load_val(src_buf, p.a_off, row_base + 2ul * ic_stride, src_bf16);
        id_m4_nova_f63_g_1d(g0, g1, g2, tmp[ky]);
    }

    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.b_off);
    const ulong plane_stride = total;
    const ulong oi_idx = ulong(o) * ulong(p.n) + ulong(ic);

    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        float u_col[8];
        id_m4_nova_f63_g_1d(tmp[0][q], tmp[1][q], tmp[2][q], u_col);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            dst_u16[ulong(r * 8u + q) * plane_stride + oi_idx] = id_f32_to_bf16(u_col[r]);
        }
    }
}

// ============================================================================
// 2. Input Transform: NHWC BF16 [H, W, in_c] -> V [P, T_strip, in_c] BF16
//    Bindings: 0=x_nhwc_bf16, 1=v_bf16, 8=IdParams
//    Params:   a_off=x_off, b_off=v_off, m=H, n=W, k=in_c (mult of 32, >= 64)
//              extra0=tiles_x, extra1=tile_start, extra2=T_strip
//    Grid:
//      - f43 (2 ch/thr, 128 B/simdgroup coalesced): ((T_strip * ((in_c + 63) / 64) + 3) / 4) TGs, tg = 128
//      - f63 (1 ch/thr, 64 B/simdgroup coalesced):  ((T_strip * (in_c / 32) + 3) / 4) TGs, tg = 128
// ============================================================================

kernel void id_m4_nova_in_f43(
    device const uchar *x_buf [[buffer(0)]],
    device uchar *v_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k < 32u || p.extra0 == 0u || p.extra2 == 0u) return;
    const uint c_pairs = p.k >> 1u;
    const uint c_blocks = (p.k + 63u) >> 6u;
    const ulong work_id = ulong(tgid) * 4ul + ulong(tid >> 5u);
    const ulong total_work = ulong(p.extra2) * ulong(c_blocks);
    if (work_id >= total_work) return;

    const uint local_t = uint(work_id / ulong(c_blocks));
    const uint c_blk = uint(work_id % ulong(c_blocks));
    const uint c2 = (c_blk << 5u) + (tid & 31u);
    if (c2 >= c_pairs) return;

    const uint global_t = p.extra1 + local_t;
    const uint ty = global_t / p.extra0;
    const uint tx = global_t % p.extra0;
    const int y0 = int(ty * 4u) - 1;
    const int x0 = int(tx * 4u) - 1;

    const device uint *x_u32 = reinterpret_cast<const device uint *>(x_buf + p.a_off);
    device uint *v_u32 = reinterpret_cast<device uint *>(v_buf + p.b_off);
    const ulong c2_ul = ulong(c_pairs);
    const ulong row_stride = ulong(p.n) * c2_ul;
    const bool full_inside = (y0 >= 0) && (y0 + 6 <= int(p.m)) && (x0 >= 0) && (x0 + 6 <= int(p.n));

    float2 h_mat[6][6];
    if (full_inside) {
        const ulong base_off = ulong(y0) * row_stride + ulong(x0) * c2_ul + ulong(c2);
        #pragma unroll
        for (uint yr = 0u; yr < 6u; ++yr) {
            const ulong rb = base_off + ulong(yr) * row_stride;
            const float2 d0 = id_m4_nova_unpack_bf16x2(x_u32[rb + 0ul * c2_ul]);
            const float2 d1 = id_m4_nova_unpack_bf16x2(x_u32[rb + 1ul * c2_ul]);
            const float2 d2 = id_m4_nova_unpack_bf16x2(x_u32[rb + 2ul * c2_ul]);
            const float2 d3 = id_m4_nova_unpack_bf16x2(x_u32[rb + 3ul * c2_ul]);
            const float2 d4 = id_m4_nova_unpack_bf16x2(x_u32[rb + 4ul * c2_ul]);
            const float2 d5 = id_m4_nova_unpack_bf16x2(x_u32[rb + 5ul * c2_ul]);
            id_m4_nova_f43_bt_1d_f2(d0, d1, d2, d3, d4, d5, h_mat[yr]);
        }
    } else {
        const int h_i = int(p.m);
        const int w_i = int(p.n);
        #pragma unroll
        for (uint yr = 0u; yr < 6u; ++yr) {
            const int iy = y0 + int(yr);
            if (iy < 0 || iy >= h_i) {
                #pragma unroll
                for (uint q = 0u; q < 6u; ++q) h_mat[yr][q] = float2(0.0f);
                continue;
            }
            const ulong rb = ulong(iy) * row_stride + ulong(c2);
            float2 d[6];
            #pragma unroll
            for (uint xc = 0u; xc < 6u; ++xc) {
                const int ix = x0 + int(xc);
                d[xc] = (ix >= 0 && ix < w_i)
                    ? id_m4_nova_unpack_bf16x2(x_u32[rb + ulong(ix) * c2_ul])
                    : float2(0.0f);
            }
            id_m4_nova_f43_bt_1d_f2(d[0], d[1], d[2], d[3], d[4], d[5], h_mat[yr]);
        }
    }

    const ulong plane_stride = ulong(p.extra2) * c2_ul;
    const ulong v_base = ulong(local_t) * c2_ul + ulong(c2);
    #pragma unroll
    for (uint q = 0u; q < 6u; ++q) {
        float2 v_col[6];
        id_m4_nova_f43_bt_1d_f2(
            h_mat[0][q], h_mat[1][q], h_mat[2][q],
            h_mat[3][q], h_mat[4][q], h_mat[5][q], v_col);
        #pragma unroll
        for (uint r = 0u; r < 6u; ++r) {
            v_u32[ulong(r * 6u + q) * plane_stride + v_base] = id_m4_nova_pack_bf16x2(v_col[r]);
        }
    }
}

kernel void id_m4_nova_in_f63(
    device const uchar *x_buf [[buffer(0)]],
    device uchar *v_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k < 32u || p.extra0 == 0u || p.extra2 == 0u) return;
    const uint c_blocks = p.k >> 5u;
    const ulong work_id = ulong(tgid) * 4ul + ulong(tid >> 5u);
    const ulong total_work = ulong(p.extra2) * ulong(c_blocks);
    if (work_id >= total_work) return;

    const uint local_t = uint(work_id / ulong(c_blocks));
    const uint c_blk = uint(work_id % ulong(c_blocks));
    const uint c = (c_blk << 5u) + (tid & 31u);

    const uint global_t = p.extra1 + local_t;
    const uint ty = global_t / p.extra0;
    const uint tx = global_t % p.extra0;
    const int y0 = int(ty * 6u) - 1;
    const int x0 = int(tx * 6u) - 1;

    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_buf + p.a_off);
    device ushort *v_u16 = reinterpret_cast<device ushort *>(v_buf + p.b_off);
    const ulong in_c_ul = ulong(p.k);
    const ulong row_stride = ulong(p.n) * in_c_ul;
    const bool full_inside = (y0 >= 0) && (y0 + 8 <= int(p.m)) && (x0 >= 0) && (x0 + 8 <= int(p.n));

    float h_mat[8][8];
    if (full_inside) {
        const ulong base_off = ulong(y0) * row_stride + ulong(x0) * in_c_ul + ulong(c);
        #pragma unroll
        for (uint yr = 0u; yr < 8u; ++yr) {
            const ulong rb = base_off + ulong(yr) * row_stride;
            const float d0 = id_bf16_to_f32(x_u16[rb + 0ul * in_c_ul]);
            const float d1 = id_bf16_to_f32(x_u16[rb + 1ul * in_c_ul]);
            const float d2 = id_bf16_to_f32(x_u16[rb + 2ul * in_c_ul]);
            const float d3 = id_bf16_to_f32(x_u16[rb + 3ul * in_c_ul]);
            const float d4 = id_bf16_to_f32(x_u16[rb + 4ul * in_c_ul]);
            const float d5 = id_bf16_to_f32(x_u16[rb + 5ul * in_c_ul]);
            const float d6 = id_bf16_to_f32(x_u16[rb + 6ul * in_c_ul]);
            const float d7 = id_bf16_to_f32(x_u16[rb + 7ul * in_c_ul]);
            id_m4_nova_f63_bt_1d(d0, d1, d2, d3, d4, d5, d6, d7, h_mat[yr]);
        }
    } else {
        const int h_i = int(p.m);
        const int w_i = int(p.n);
        #pragma unroll
        for (uint yr = 0u; yr < 8u; ++yr) {
            const int iy = y0 + int(yr);
            if (iy < 0 || iy >= h_i) {
                #pragma unroll
                for (uint q = 0u; q < 8u; ++q) h_mat[yr][q] = 0.0f;
                continue;
            }
            const ulong rb = ulong(iy) * row_stride + ulong(c);
            float d[8];
            #pragma unroll
            for (uint xc = 0u; xc < 8u; ++xc) {
                const int ix = x0 + int(xc);
                d[xc] = (ix >= 0 && ix < w_i)
                    ? id_bf16_to_f32(x_u16[rb + ulong(ix) * in_c_ul])
                    : 0.0f;
            }
            id_m4_nova_f63_bt_1d(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], h_mat[yr]);
        }
    }

    const ulong plane_stride = ulong(p.extra2) * in_c_ul;
    const ulong v_base = ulong(local_t) * in_c_ul + ulong(c);
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        float v_col[8];
        id_m4_nova_f63_bt_1d(
            h_mat[0][q], h_mat[1][q], h_mat[2][q], h_mat[3][q],
            h_mat[4][q], h_mat[5][q], h_mat[6][q], h_mat[7][q], v_col);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            v_u16[ulong(r * 8u + q) * plane_stride + v_base] = id_f32_to_bf16(v_col[r]);
        }
    }
}

// ============================================================================
// 3. Single-Dispatch Batched Metal 4 NAX BF16 GEMM (0 B TG mem, 2D swizzled)
//    Computes M[p] = V[p] @ U[p]^T for all p in [0, P) in ONE dispatch.
//    Bindings: 0=v_buf ([P, M, K] bf16), 1=u_buf ([P, N, K] bf16), 2=m_buf ([P, M, N] bf16), 8=IdParams
//    Params:   a_off=v_off, b_off=u_off, d_off=m_off
//              m=T_strip, n=out_c (>=64, mult 32), k=in_c (>=64, mult 32), extra0=P (36 or 64)
//    Grid:     P * ceil(T_strip / BM) * ceil(out_c / BN) TGs, tg = NSG * 32
// ============================================================================

template <int BM, int BN, int NSG>
kernel void id_m4_nova_gemm_bf16_impl(
    const device uchar *v_buf [[buffer(0)]],
    const device uchar *u_buf [[buffer(1)]],
    device uchar *m_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u || p.extra0 == 0u) return;

    const uint m_tiles = (p.m + uint(BM) - 1u) / uint(BM);
    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint tiles_per_plane = m_tiles * n_tiles;
    const uint plane = tg_lin / tiles_per_plane;
    if (plane >= p.extra0) return;

    const uint local_tg = tg_lin % tiles_per_plane;
    const uint2 mn_t = id_m4_swizzle_mn(local_tg, m_tiles, n_tiles);
    const uint m0 = mn_t.x * uint(BM);
    const uint n0 = mn_t.y * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);

    const ulong v_plane_bytes = ulong(p.m) * ulong(p.k) * 2ul;
    const ulong u_plane_bytes = ulong(p.n) * ulong(p.k) * 2ul;
    const ulong m_plane_bytes = ulong(p.m) * ulong(p.n) * 2ul;

    const device uchar *x_base = v_buf + p.a_off + ulong(plane) * v_plane_bytes;
    const device uchar *w_base = u_buf + p.b_off + ulong(plane) * u_plane_bytes;
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(
        m_buf + p.d_off + ulong(plane) * m_plane_bytes);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(x_base + ulong(m0) * ulong(p.k) * 2ul),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
        array<int32_t, 2>{1, int32_t(p.k)});
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(w_base + ulong(n0) * ulong(p.k) * 2ul),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(N_rem)),
        array<int32_t, 2>{1, int32_t(p.k)});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, acc);

    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);
    const uint16_t cap = acc.get_capacity();
    if (inside) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const ulong out_idx = ulong(m0 + uint(idx[1])) * ulong(p.n) + ulong(n0 + uint(idx[0]));
            dst_u16[out_idx] = id_f32_to_bf16(acc[i]);
        }
    } else {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(idx[0]);
            const uint m = m0 + uint(idx[1]);
            if (m >= p.m || n >= p.n) continue;
            dst_u16[ulong(m) * ulong(p.n) + ulong(n)] = id_f32_to_bf16(acc[i]);
        }
    }
}

template [[host_name("id_m4_nova_gemm_bf16_32x64")]]
kernel void id_m4_nova_gemm_bf16_impl<32, 64, 4>(
    const device uchar *, const device uchar *, device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_nova_gemm_bf16_64x64")]]
kernel void id_m4_nova_gemm_bf16_impl<64, 64, 4>(
    const device uchar *, const device uchar *, device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_nova_gemm_bf16_64x128")]]
kernel void id_m4_nova_gemm_bf16_impl<64, 128, 4>(
    const device uchar *, const device uchar *, device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_nova_gemm_bf16_128x128")]]
kernel void id_m4_nova_gemm_bf16_impl<128, 128, 8>(
    const device uchar *, const device uchar *, device uchar *, constant IdParams &, uint);

// ============================================================================
// 4. Output Inverse Transform + Fused Bias + Optional Residual Add
//    M [P, T_strip, out_c] BF16 -> NHWC [H, W, out_c] BF16
//    Bindings: 0=m_buf, 1=bias_buf, 2=dst_buf, 8=IdParams
//    Params:   a_off=m_off, b_off=bias_off, d_off=dst_off
//              m=H, n=W, k=out_c (mult of 32, >= 64)
//              extra0=tiles_x, extra1=tile_start, extra2=T_strip
//              flags: bit 0 = has_bias, bit 1 = bias_bf16, bit 2 = add_dst
//    Grid:
//      - f43 (2 ch/thr, 128 B/simdgroup coalesced): ((T_strip * ((out_c + 63) / 64) + 3) / 4) TGs, tg = 128
//      - f63 (1 ch/thr, 64 B/simdgroup coalesced):  ((T_strip * (out_c / 32) + 3) / 4) TGs, tg = 128
// ============================================================================

kernel void id_m4_nova_out_f43(
    device const uchar *m_buf [[buffer(0)]],
    device const uchar *bias_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k < 32u || p.extra0 == 0u || p.extra2 == 0u) return;
    const uint c_pairs = p.k >> 1u;
    const uint c_blocks = (p.k + 63u) >> 6u;
    const ulong work_id = ulong(tgid) * 4ul + ulong(tid >> 5u);
    const ulong total_work = ulong(p.extra2) * ulong(c_blocks);
    if (work_id >= total_work) return;

    const uint local_t = uint(work_id / ulong(c_blocks));
    const uint c_blk = uint(work_id % ulong(c_blocks));
    const uint c2 = (c_blk << 5u) + (tid & 31u);
    if (c2 >= c_pairs) return;
    const uint c0 = c2 << 1u;

    const uint global_t = p.extra1 + local_t;
    const uint ty = global_t / p.extra0;
    const uint tx = global_t % p.extra0;
    const uint oy0 = ty * 4u;
    const uint ox0 = tx * 4u;

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool bias_bf16 = (p.flags & 2u) != 0u;
    const bool add_dst = (p.flags & 4u) != 0u;
    const float2 bias_v = has_bias
        ? float2(
            id_load_val(bias_buf, p.b_off, ulong(c0), bias_bf16),
            id_load_val(bias_buf, p.b_off, ulong(c0 + 1u), bias_bf16))
        : float2(0.0f);

    const device uint *m_u32 = reinterpret_cast<const device uint *>(m_buf + p.a_off);
    device uint *dst_u32 = reinterpret_cast<device uint *>(dst_buf + p.d_off);
    const ulong c2_ul = ulong(c_pairs);
    const ulong plane_stride = ulong(p.extra2) * c2_ul;
    const ulong m_base = ulong(local_t) * c2_ul + ulong(c2);

    // Vertical Pass 1: S[0..3][q] = AT @ M[0..5][q]
    float2 s_mat[4][6];
    #pragma unroll
    for (uint q = 0u; q < 6u; ++q) {
        const float2 m0 = id_m4_nova_unpack_bf16x2(m_u32[ulong(0u * 6u + q) * plane_stride + m_base]);
        const float2 m1 = id_m4_nova_unpack_bf16x2(m_u32[ulong(1u * 6u + q) * plane_stride + m_base]);
        const float2 m2 = id_m4_nova_unpack_bf16x2(m_u32[ulong(2u * 6u + q) * plane_stride + m_base]);
        const float2 m3 = id_m4_nova_unpack_bf16x2(m_u32[ulong(3u * 6u + q) * plane_stride + m_base]);
        const float2 m4 = id_m4_nova_unpack_bf16x2(m_u32[ulong(4u * 6u + q) * plane_stride + m_base]);
        const float2 m5 = id_m4_nova_unpack_bf16x2(m_u32[ulong(5u * 6u + q) * plane_stride + m_base]);
        float2 s_col[4];
        id_m4_nova_f43_at_1d_f2(m0, m1, m2, m3, m4, m5, s_col);
        s_mat[0][q] = s_col[0];
        s_mat[1][q] = s_col[1];
        s_mat[2][q] = s_col[2];
        s_mat[3][q] = s_col[3];
    }

    // Horizontal Pass 2: Y[i][0..3] = AT @ S[i][0..5] + bias (+ residual)
    const ulong row_stride = ulong(p.n) * c2_ul;
    const bool full_x = (ox0 + 4u <= p.n);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint oy = oy0 + i;
        if (oy >= p.m) break;
        float2 y_row[4];
        id_m4_nova_f43_at_1d_f2(
            s_mat[i][0], s_mat[i][1], s_mat[i][2],
            s_mat[i][3], s_mat[i][4], s_mat[i][5], y_row);
        const ulong dst_row = ulong(oy) * row_stride + ulong(ox0) * c2_ul + ulong(c2);
        if (full_x) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const ulong idx = dst_row + ulong(j) * c2_ul;
                float2 v = y_row[j] + bias_v;
                if (add_dst) v += id_m4_nova_unpack_bf16x2(dst_u32[idx]);
                dst_u32[idx] = id_m4_nova_pack_bf16x2(v);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (ox0 + j >= p.n) break;
                const ulong idx = dst_row + ulong(j) * c2_ul;
                float2 v = y_row[j] + bias_v;
                if (add_dst) v += id_m4_nova_unpack_bf16x2(dst_u32[idx]);
                dst_u32[idx] = id_m4_nova_pack_bf16x2(v);
            }
        }
    }
}

kernel void id_m4_nova_out_f63(
    device const uchar *m_buf [[buffer(0)]],
    device const uchar *bias_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.m == 0u || p.n == 0u || p.k < 32u || p.extra0 == 0u || p.extra2 == 0u) return;
    const uint c_blocks = p.k >> 5u;
    const ulong work_id = ulong(tgid) * 4ul + ulong(tid >> 5u);
    const ulong total_work = ulong(p.extra2) * ulong(c_blocks);
    if (work_id >= total_work) return;

    const uint local_t = uint(work_id / ulong(c_blocks));
    const uint c_blk = uint(work_id % ulong(c_blocks));
    const uint c = (c_blk << 5u) + (tid & 31u);

    const uint global_t = p.extra1 + local_t;
    const uint ty = global_t / p.extra0;
    const uint tx = global_t % p.extra0;
    const uint oy0 = ty * 6u;
    const uint ox0 = tx * 6u;

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool bias_bf16 = (p.flags & 2u) != 0u;
    const bool add_dst = (p.flags & 4u) != 0u;
    const float bias_v = has_bias ? id_load_val(bias_buf, p.b_off, ulong(c), bias_bf16) : 0.0f;

    const device ushort *m_u16 = reinterpret_cast<const device ushort *>(m_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.d_off);
    const ulong out_c_ul = ulong(p.k);
    const ulong plane_stride = ulong(p.extra2) * out_c_ul;
    const ulong m_base = ulong(local_t) * out_c_ul + ulong(c);

    // Vertical Pass 1: S[0..5][q] = AT @ M[0..7][q]
    float s_mat[6][8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const float m0 = id_bf16_to_f32(m_u16[ulong(0u * 8u + q) * plane_stride + m_base]);
        const float m1 = id_bf16_to_f32(m_u16[ulong(1u * 8u + q) * plane_stride + m_base]);
        const float m2 = id_bf16_to_f32(m_u16[ulong(2u * 8u + q) * plane_stride + m_base]);
        const float m3 = id_bf16_to_f32(m_u16[ulong(3u * 8u + q) * plane_stride + m_base]);
        const float m4 = id_bf16_to_f32(m_u16[ulong(4u * 8u + q) * plane_stride + m_base]);
        const float m5 = id_bf16_to_f32(m_u16[ulong(5u * 8u + q) * plane_stride + m_base]);
        const float m6 = id_bf16_to_f32(m_u16[ulong(6u * 8u + q) * plane_stride + m_base]);
        const float m7 = id_bf16_to_f32(m_u16[ulong(7u * 8u + q) * plane_stride + m_base]);
        float s_col[6];
        id_m4_nova_f63_at_1d(m0, m1, m2, m3, m4, m5, m6, m7, s_col);
        s_mat[0][q] = s_col[0];
        s_mat[1][q] = s_col[1];
        s_mat[2][q] = s_col[2];
        s_mat[3][q] = s_col[3];
        s_mat[4][q] = s_col[4];
        s_mat[5][q] = s_col[5];
    }

    // Horizontal Pass 2: Y[i][0..5] = AT @ S[i][0..7] + bias (+ residual)
    const ulong row_stride = ulong(p.n) * out_c_ul;
    const bool full_x = (ox0 + 6u <= p.n);
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint oy = oy0 + i;
        if (oy >= p.m) break;
        float y_row[6];
        id_m4_nova_f63_at_1d(
            s_mat[i][0], s_mat[i][1], s_mat[i][2], s_mat[i][3],
            s_mat[i][4], s_mat[i][5], s_mat[i][6], s_mat[i][7], y_row);
        const ulong dst_row = ulong(oy) * row_stride + ulong(ox0) * out_c_ul + ulong(c);
        if (full_x) {
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                const ulong idx = dst_row + ulong(j) * out_c_ul;
                float v = y_row[j] + bias_v;
                if (add_dst) v += id_bf16_to_f32(dst_u16[idx]);
                dst_u16[idx] = id_f32_to_bf16(v);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                if (ox0 + j >= p.n) break;
                const ulong idx = dst_row + ulong(j) * out_c_ul;
                float v = y_row[j] + bias_v;
                if (add_dst) v += id_bf16_to_f32(dst_u16[idx]);
                dst_u16[idx] = id_f32_to_bf16(v);
            }
        }
    }
}

#endif // __METAL_VERSION__ >= 400
