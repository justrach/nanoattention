#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NCParams {
    uint u[16];
};

struct NCExpertEntry {
    ulong w1_ptr;
    ulong w1_scale_ptr;
    ulong w2_ptr;
    ulong w2_scale_ptr;
};

constant float M4_E2M1_TABLE[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float m4_e8m0_to_f32(uchar s) {
    return (s == 0u) ? ldexp(1.0f, -127) : as_type<float>(uint(s) << 23);
}

inline float clamped_relu2_bf16(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float v = x / clamp_scale;
    float av = abs(v);
    float t = (av > 18.0f) ? copysign(1.0f, v) : tanh(v);
    float c = float(bfloat(clamp_scale * t));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// Metal 4 cooperative-tensor BF16 GEMM (MPP matmul2d natively on bfloat).
// buf0: X (bfloat[M, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float[M, N])
// u0=M(T), u1=N, u2=K, u3=act_mode(0=none,1=clamped_relu2), u4=clamp_bits, u5=out_f32
template <int TM, int TN, int NSG>
kernel void nc_m4_gemm_bf16_impl(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);

    const uint n_tiles = (uint(N) + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    if (m0 >= M || n0 >= N) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (m >= M || n >= N)) continue;
        float v = acc[i];
        if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
        ulong out_idx = ulong(m) * ulong(N) + ulong(n);
        if (out_f32) {
            reinterpret_cast<device float *>(Y)[out_idx] = v;
        } else {
            reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
        }
    }
}

template [[host_name("nc_m4_gemm_bf16_8x32")]]
kernel void nc_m4_gemm_bf16_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_16x32")]]
kernel void nc_m4_gemm_bf16_impl<16, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_16x64")]]
kernel void nc_m4_gemm_bf16_impl<16, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_32x32")]]
kernel void nc_m4_gemm_bf16_impl<32, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_32x64")]]
kernel void nc_m4_gemm_bf16_impl<32, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

// Fused up-to-4-way Metal 4 cooperative-tensor BF16 GEMM sharing X across W0..W3.
// buf0: X, buf1: W0, buf2: Y0, buf3: W1, buf4: Y1, buf5: W2, buf6: Y2, buf7: W3, buf8: Y3
// u0=M(T), u1=K, u2=N0, u3=N1, u4=N2, u5=N3, u6=f32_mask (bits 0..3)
template <int TM, int TN, int NSG>
kernel void nc_m4_gemm_bf16_multi4_impl(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W0 [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *W1 [[buffer(3)]],
    device uchar *Y1 [[buffer(4)]],
    const device bfloat *W2 [[buffer(5)]],
    device uchar *Y2 [[buffer(6)]],
    const device bfloat *W3 [[buffer(7)]],
    device uchar *Y3 [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint N0 = p.u[2];
    const uint N1 = p.u[3];
    const uint N2 = p.u[4];
    const uint N3 = p.u[5];
    const uint f32_mask = p.u[6];

    const uint t0 = (N0 + uint(TN) - 1u) / uint(TN);
    const uint t1 = (N1 + uint(TN) - 1u) / uint(TN);
    const uint t2 = (N2 + uint(TN) - 1u) / uint(TN);
    const uint t3 = (N3 + uint(TN) - 1u) / uint(TN);
    const uint t01 = t0 + t1;
    const uint t012 = t01 + t2;
    const uint tot_nt = t012 + t3;
    if (tot_nt == 0u) return;

    const int m0 = int((tg_lin / tot_nt) * uint(TM));
    const uint nt_loc = tg_lin % tot_nt;
    if (m0 >= M) return;

    const device bfloat *W_ptr;
    device uchar *Y_ptr;
    int N_loc;
    int n0;
    bool out_f32;
    if (nt_loc < t0) {
        W_ptr = W0; Y_ptr = Y0; N_loc = int(N0); n0 = int(nt_loc * uint(TN)); out_f32 = (f32_mask & 1u) != 0u;
    } else if (nt_loc < t01) {
        W_ptr = W1; Y_ptr = Y1; N_loc = int(N1); n0 = int((nt_loc - t0) * uint(TN)); out_f32 = (f32_mask & 2u) != 0u;
    } else if (nt_loc < t012) {
        W_ptr = W2; Y_ptr = Y2; N_loc = int(N2); n0 = int((nt_loc - t01) * uint(TN)); out_f32 = (f32_mask & 4u) != 0u;
    } else {
        W_ptr = W3; Y_ptr = Y3; N_loc = int(N3); n0 = int((nt_loc - t012) * uint(TN)); out_f32 = (f32_mask & 8u) != 0u;
    }
    if (n0 >= N_loc) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W_ptr, dextents<int32_t, 2>(K, N_loc));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N_loc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (m >= M || n >= N_loc)) continue;
        ulong out_idx = ulong(m) * ulong(N_loc) + ulong(n);
        if (out_f32) {
            reinterpret_cast<device float *>(Y_ptr)[out_idx] = acc[i];
        } else {
            reinterpret_cast<device bfloat *>(Y_ptr)[out_idx] = bfloat(acc[i]);
        }
    }
}

template [[host_name("nc_m4_gemm_bf16_multi4_8x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_multi4_16x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<16, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_multi4_32x32")]]
kernel void nc_m4_gemm_bf16_multi4_impl<32, 32, 4>(
    const device bfloat *, const device bfloat *, device uchar *, const device bfloat *, device uchar *,
    const device bfloat *, device uchar *, const device bfloat *, device uchar *, constant NCParams &, uint);

// Metal 4 batched DSA indexer scorer: runs matmul2d across idx_q_hm [H_idx, M, dim] x idx_k_cache [kv_end, dim]^T.
// buf0: idx_q_hm (bfloat[H_idx, M, dim]), buf1: idx_w (bfloat[M, H_idx]),
// buf2: idx_k_cache (bfloat[kv_end, dim]), buf3: scores (float[M, stride_kv])
// u0=M(T), u1=kv_end(start_pos + T), u2=H_idx, u3=dim, u4=stride_kv, u5=w_scale_bits, u6=start_pos
template <int TM, int TN, int NSG>
kernel void nc_m4_dsa_scores_impl(
    const device bfloat *Q_hm [[buffer(0)]],
    const device bfloat *W_hm [[buffer(1)]],
    const device bfloat *K_cache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint tg_lin [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int H_idx = int(p.u[2]);
    const int K = int(p.u[3]);
    const int stride_kv = int(p.u[4]);
    const float w_scale = as_type<float>(p.u[5]);
    const int start_pos = int(p.u[6]);

    const uint n_tiles = (uint(N) + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    if (m0 >= M || n0 >= N) return;

    threadgroup float tile[TM * TN];
    for (uint idx = tid; idx < uint(TM * TN); idx += uint(NSG * 32)) {
        tile[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(K, N));
    auto mK = tK.slice(0, n0);
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    for (int h = 0; h < H_idx; ++h) {
        const device bfloat *Qh = Q_hm + ulong(h) * ulong(M) * ulong(K);
        auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)Qh, dextents<int32_t, 2>(K, M));
        auto mQ = tQ.slice(0, m0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        op.run(mQ, mK, acc);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (!inside && (m >= M || n >= N)) continue;
            float d = acc[i];
            if (d > 0.0f) {
                float w = float(W_hm[ulong(m) * ulong(H_idx) + ulong(h)]) * w_scale;
                tile[idx[1] * TN + idx[0]] = fma(w, d, tile[idx[1] * TN + idx[0]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < uint(TM * TN); idx += uint(NSG * 32)) {
        const int lm = int(idx / uint(TN));
        const int ln = int(idx % uint(TN));
        const int m = m0 + lm;
        const int n = n0 + ln;
        if (m < M && n < N) {
            scores[ulong(m) * ulong(stride_kv) + ulong(n)] = (n <= start_pos + m) ? tile[idx] : -INFINITY;
        }
    }
}

template [[host_name("nc_m4_dsa_scores_8x32")]]
kernel void nc_m4_dsa_scores_impl<8, 32, 4>(
    const device bfloat *, const device bfloat *, const device bfloat *, device float *, constant NCParams &, uint, uint);

template [[host_name("nc_m4_dsa_scores_16x64")]]
kernel void nc_m4_dsa_scores_impl<16, 64, 4>(
    const device bfloat *, const device bfloat *, const device bfloat *, device float *, constant NCParams &, uint, uint);

inline uint4 m4_load_16b_kind(const device uchar *p, uint kind) {
    if (kind == 0u) return *reinterpret_cast<const device uint4 *>(p);
    if (kind == 1u) {
        const device uint *u = reinterpret_cast<const device uint *>(p);
        return uint4(u[0], u[1], u[2], u[3]);
    }
    if (kind == 2u) {
        const device ushort *h = reinterpret_cast<const device ushort *>(p);
        return uint4(
            uint(h[0]) | (uint(h[1]) << 16u),
            uint(h[2]) | (uint(h[3]) << 16u),
            uint(h[4]) | (uint(h[5]) << 16u),
            uint(h[6]) | (uint(h[7]) << 16u));
    }
    return uint4(
        uint(p[0])  | (uint(p[1])  << 8u) | (uint(p[2])  << 16u) | (uint(p[3])  << 24u),
        uint(p[4])  | (uint(p[5])  << 8u) | (uint(p[6])  << 16u) | (uint(p[7])  << 24u),
        uint(p[8])  | (uint(p[9])  << 8u) | (uint(p[10]) << 16u) | (uint(p[11]) << 24u),
        uint(p[12]) | (uint(p[13]) << 8u) | (uint(p[14]) << 16u) | (uint(p[15]) << 24u));
}

inline void m4_unpack_u32_lut(uint word, float sc, threadgroup bfloat *dst) {
    float4 lo = float4(
        M4_E2M1_TABLE[word & 0xFu],
        M4_E2M1_TABLE[(word >> 4u) & 0xFu],
        M4_E2M1_TABLE[(word >> 8u) & 0xFu],
        M4_E2M1_TABLE[(word >> 12u) & 0xFu]) * sc;
    float4 hi = float4(
        M4_E2M1_TABLE[(word >> 16u) & 0xFu],
        M4_E2M1_TABLE[(word >> 20u) & 0xFu],
        M4_E2M1_TABLE[(word >> 24u) & 0xFu],
        M4_E2M1_TABLE[word >> 28u]) * sc;
    *reinterpret_cast<threadgroup bfloat4 *>(dst) = bfloat4(lo);
    *reinterpret_cast<threadgroup bfloat4 *>(dst + 4u) = bfloat4(hi);
}

// Metal 4 Cooperative-Tensor Grouped MXFP4 MoE (BN=64, BK=64, NSG=4 => 128 threads, 1 MXFP4 block/thread).
// grid = (ceilDiv(N, 64), gy, 1), tg = (128, 1, 1)
// W1: out is bfloat[T*topk, N] with clamped_relu2; W2: out is float[T*topk, N].
template <int BM, bool IS_W1>
kernel void nc_m4_mxfp4_moe_impl(
    const device bfloat *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint *group_off [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device uchar *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint topk = p.u[1];
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const uint E = IS_W1 ? p.u[5] : p.u[4];

    const uint n_active = uint(active_eids[E]);
    const uint ag = tgp.y;
    const uint n0 = tgp.x * 64u;
    if (ag >= n_active || n0 >= N) return;

    const int eid = active_eids[ag];
    const uint g_beg = group_off[ag];
    const uint g_end = group_off[ag + 1u];

    NCExpertEntry ent = table[eid];
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_ptr : ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_scale_ptr : ent.w2_scale_ptr);
    const uint K2 = K >> 1u;
    const uint n_blocks = K >> 5u;

    threadgroup uint s_tok[BM];
    threadgroup uint s_k[BM];
    threadgroup bfloat sX[BM * 64];
    threadgroup bfloat sW[64 * 64];

    auto tX = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX, dextents<int32_t, 2>(64, BM));
    auto tW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sW, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const uint lr = tid >> 1u;
    const uint lb = tid & 1u;
    const uint gr = n0 + lr;
    const bool valid_row = (gr < N);
    const device uchar *w_row = valid_row ? (exp_base + ulong(gr) * K2) : exp_base;
    const device uchar *sc_row = valid_row ? (sc_base + ulong(gr) * n_blocks) : sc_base;
    const ulong addr = (ulong)w_row;
    const uint align_kind = ((addr & 15ul) == 0ul) ? 0u : ((addr & 3ul) == 0ul) ? 1u : ((addr & 1ul) == 0ul) ? 2u : 3u;
    const uint n_xvec = uint(BM) * 16u;

    for (uint m_off = g_beg; m_off < g_end; m_off += uint(BM)) {
        const uint m_cnt = min(uint(BM), g_end - m_off);
        if (tid < m_cnt) {
            s_tok[tid] = pair_tok[m_off + tid];
            s_k[tid] = pair_k[m_off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 2u) {
            for (uint idx4 = tid; idx4 < n_xvec; idx4 += 128u) {
                uint mr = idx4 >> 4u;
                uint mk4 = idx4 & 15u;
                uint k_off = blk0 * 32u + mk4 * 4u;
                bfloat4 xv = bfloat4(float4(0.0f));
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device bfloat4 *>(X + xrow * K + k_off);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(sX + mr * 64u + mk4 * 4u) = xv;
            }

            uint blk = blk0 + lb;
            uint wdst = lr * 64u + lb * 32u;
            if (valid_row && blk < n_blocks) {
                float sc = m4_e8m0_to_f32(sc_row[blk]);
                uint4 bw = m4_load_16b_kind(w_row + ulong(blk) * 16u, align_kind);
                m4_unpack_u32_lut(bw.x, sc, sW + wdst);
                m4_unpack_u32_lut(bw.y, sc, sW + wdst + 8u);
                m4_unpack_u32_lut(bw.z, sc, sW + wdst + 16u);
                m4_unpack_u32_lut(bw.w, sc, sW + wdst + 24u);
            } else {
                for (uint wi = 0u; wi < 8u; ++wi) {
                    *reinterpret_cast<threadgroup bfloat4 *>(sW + wdst + wi * 4u) = bfloat4(float4(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tX, tW, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint ln = uint(idx[0]);
            const uint lm = uint(idx[1]);
            const uint n = n0 + ln;
            if (lm < m_cnt && n < N) {
                ulong out_slot = ulong(s_tok[lm]) * topk + s_k[lm];
                float v = acc[i];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Flattened 2x16 sW-Sharing Prefill MXFP4 MoE (BM=32 per tile, 2x 16x64 inner matmul2d sharing sW).
// buf6: tile_recs (uint4[max_tiles + 1], tile_recs[0].x = n_tiles, tile_recs[tile_id + 1] = (ag, m_beg, m_end, 0))
// grid = (ceilDiv(N, 64), max_tiles, 1), tg = (128, 1, 1)
template <bool IS_W1>
kernel void nc_m4_mxfp4_moe_2x16_flat_impl(
    const device bfloat *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device uint *pair_tok [[buffer(3)]],
    const device uint *pair_k [[buffer(4)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device uchar *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint topk = p.u[1];
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_half = IS_W1 && (p.u[6] != 0u);

    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 64u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = m_end - m_beg;
    const int eid = active_eids[ag];

    NCExpertEntry ent = table[eid];
    const device uchar *exp_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_ptr : ent.w2_ptr);
    const device uchar *sc_base = reinterpret_cast<const device uchar *>(IS_W1 ? ent.w1_scale_ptr : ent.w2_scale_ptr);
    const uint K2 = K >> 1u;
    const uint n_blocks = K >> 5u;

    threadgroup uint s_tok[32];
    threadgroup uint s_k[32];
    threadgroup uint4 sX_raw[32 * 8];
    threadgroup uint4 sW_raw[64 * 8];
    threadgroup bfloat *sX = reinterpret_cast<threadgroup bfloat *>(sX_raw);
    threadgroup bfloat *sW = reinterpret_cast<threadgroup bfloat *>(sW_raw);

    if (tid < m_cnt) {
        s_tok[tid] = pair_tok[m_beg + tid];
        s_k[tid] = pair_k[m_beg + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr = tid >> 1u;
    const uint lb = tid & 1u;
    const uint gr = n0 + lr;
    const bool valid_row = (gr < N);
    const device uchar *w_row = valid_row ? (exp_base + ulong(gr) * K2) : exp_base;
    const device uchar *sc_row = valid_row ? (sc_base + ulong(gr) * n_blocks) : sc_base;
    const ulong addr = (ulong)w_row;
    const uint align_kind = ((addr & 15ul) == 0ul) ? 0u : ((addr & 3ul) == 0ul) ? 1u : ((addr & 1ul) == 0ul) ? 2u : 3u;
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul) && ((K & 7u) == 0u);

    auto tW = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sW, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX, dextents<int32_t, 2>(64, 16));
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tX0), decltype(tW), float>();
    const bool has_t1 = (m_cnt > 16u);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (has_t1 && acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    const uint n_xvec16 = has_t1 ? 256u : 128u;
    const uint n_xvec4 = has_t1 ? 512u : 256u;
    for (uint blk0 = 0u; blk0 < n_blocks; blk0 += 2u) {
        if (x_al16) {
            for (uint idx8 = tid; idx8 < n_xvec16; idx8 += 128u) {
                uint mr = idx8 >> 3u;
                uint mk8 = idx8 & 7u;
                uint k_off = blk0 * 32u + mk8 * 8u;
                uint4 xv = uint4(0u);
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device uint4 *>(X + xrow * K + k_off);
                }
                sX_raw[mr * 8u + mk8] = xv;
            }
        } else {
            for (uint idx4 = tid; idx4 < n_xvec4; idx4 += 128u) {
                uint mr = idx4 >> 4u;
                uint mk4 = idx4 & 15u;
                uint k_off = blk0 * 32u + mk4 * 4u;
                bfloat4 xv = bfloat4(float4(0.0f));
                if (mr < m_cnt && k_off < K) {
                    ulong xrow = IS_W1 ? ulong(s_tok[mr]) : (ulong(s_tok[mr]) * topk + s_k[mr]);
                    xv = *reinterpret_cast<const device bfloat4 *>(X + xrow * K + k_off);
                }
                *reinterpret_cast<threadgroup bfloat4 *>(sX + mr * 64u + mk4 * 4u) = xv;
            }
        }

        uint blk = blk0 + lb;
        uint wdst = lr * 64u + lb * 32u;
        if (valid_row && blk < n_blocks) {
            float sc = m4_e8m0_to_f32(sc_row[blk]);
            uint4 bw = m4_load_16b_kind(w_row + ulong(blk) * 16u, align_kind);
            m4_unpack_u32_lut(bw.x, sc, sW + wdst);
            m4_unpack_u32_lut(bw.y, sc, sW + wdst + 8u);
            m4_unpack_u32_lut(bw.z, sc, sW + wdst + 16u);
            m4_unpack_u32_lut(bw.w, sc, sW + wdst + 24u);
        } else {
            for (uint wi = 0u; wi < 8u; ++wi) {
                *reinterpret_cast<threadgroup bfloat4 *>(sW + wdst + wi * 4u) = bfloat4(float4(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tX0, tW, acc0);
        if (has_t1) {
            auto tX1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sX + 1024u, dextents<int32_t, 2>(64, 16));
            op.run(tX1, tW, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (!acc0.is_valid_element(i)) continue;
        auto idx = acc0.get_multidimensional_index(i);
        const uint ln = uint(idx[0]);
        const uint lm = uint(idx[1]);
        const uint n = n0 + ln;
        if (n >= N) continue;
        if (lm < m_cnt) {
            float v = acc0[i];
            if (out_half) {
                reinterpret_cast<device half *>(out_buf)[ulong(m_beg + lm) * N + n] =
                    half(clamped_relu2_bf16(v, clamp_scale));
            } else {
                ulong out_slot = ulong(s_tok[lm]) * topk + s_k[lm];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
        if (has_t1 && (16u + lm) < m_cnt) {
            float v = acc1[i];
            if (out_half) {
                reinterpret_cast<device half *>(out_buf)[ulong(m_beg + 16u + lm) * N + n] =
                    half(clamped_relu2_bf16(v, clamp_scale));
            } else {
                ulong out_slot = ulong(s_tok[16u + lm]) * topk + s_k[16u + lm];
                if (IS_W1) {
                    reinterpret_cast<device bfloat *>(out_buf)[out_slot * N + n] =
                        bfloat(clamped_relu2_bf16(v, clamp_scale));
                } else {
                    reinterpret_cast<device float *>(out_buf)[out_slot * N + n] = v;
                }
            }
        }
    }
}

template [[host_name("nc_m4_mxfp4_moe_w1_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, true>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_8x64")]]
kernel void nc_m4_mxfp4_moe_impl<8, false>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, true>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_16x64")]]
kernel void nc_m4_mxfp4_moe_impl<16, false>(
    const device bfloat *, const device int *, const device uint *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w1_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<true>(
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_m4_mxfp4_moe_w2_2x16_flat")]]
kernel void nc_m4_mxfp4_moe_2x16_flat_impl<false>(
    const device bfloat *, const device int *, const device uint4 *, const device uint *,
    const device uint *, const device NCExpertEntry *, device uchar *, constant NCParams &, uint2, uint);

// ---- M5 Ultra Zero-TG Direct-CT 64x64 GROUP_M=8 Swizzled BF16 NAX GEMM ----
// buf0: X (bfloat[M, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float[M, N])
// u0=M(T), u1=N, u2=K, u3=act_mode, u4=clamp_bits, u5=out_f32
// grid = (ceilDiv(M, 64) * ceilDiv(N, 64), 1, 1), tg = (128, 1, 1) (4 SGs, 0B TG SRAM, 0 barriers)
kernel void nc_m4_gemm_bf16_64x64_ztg(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) return;

    const uint m_tiles = (M + 63u) >> 6u;
    const uint n_tiles = (N + 63u) >> 6u;
    if (ulong(tgid) >= ulong(m_tiles) * ulong(n_tiles)) return;

    uint tm, tn;
    if (m_tiles >= 8u) {
        constexpr uint GROUP_M = 8u;
        const uint group_size = GROUP_M * n_tiles;
        const uint gid = tgid / group_size;
        const uint first_m = gid * GROUP_M;
        const uint group_m = min(m_tiles - first_m, GROUP_M);
        const uint local = tgid % group_size;
        tm = first_m + (local % group_m);
        tn = local / group_m;
    } else {
        tm = tgid / n_tiles;
        tn = tgid % n_tiles;
    }

    const uint m_sg = tm * 64u + (sg >> 1u) * 32u;
    const uint n_sg = tn * 64u + (sg & 1u) * 32u;
    if (m_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = 2u * fn;

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    device const bfloat *a_row[4];
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint mr = min(m_sg + mb * 16u + fm + r * 8u, M - 1u);
            a_row[mb * 2u + r] = X + ulong(mr) * ulong(K) + ulong(fcol);
        }
    }
    device const bfloat *b_row[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint nr = min(n_sg + (r >> 1u) * 16u + (r & 1u) * 8u + fm, N - 1u);
        b_row[r] = W + ulong(nr) * ulong(K) + ulong(fcol);
    }

    for (uint kk = 0u; kk < K; kk += 32u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint4 v = *reinterpret_cast<device const uint4 *>(b_row[r] + kk);
            const bfloat4 b0 = as_type<bfloat4>(v.xy);
            const bfloat4 b1 = as_type<bfloat4>(v.zw);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_b[r * 4u + j] = b0[j];
                ct_b[16u + r * 4u + j] = b1[j];
            }
        }
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < 2u; ++mb) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint4 v = *reinterpret_cast<device const uint4 *>(a_row[mb * 2u + r] + kk);
                const bfloat4 a0 = as_type<bfloat4>(v.xy);
                const bfloat4 a1 = as_type<bfloat4>(v.zw);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[mb * 16u + r * 4u + j] = a0[j];
                    ct_a[mb * 16u + 8u + r * 4u + j] = a1[j];
                }
            }
        }
        op.run(ct_a, ct_b, ct_c);
    }

    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint tn_i = 0u; tn_i < 2u; ++tn_i) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint m_idx = m_sg + mb * 16u + fm + r * 8u;
                if (m_idx >= M) continue;
                const ulong out_row = ulong(m_idx) * ulong(N);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint n_idx = n_sg + tn_i * 16u + fn + j;
                    if (n_idx < N) {
                        float v = ct_c[mb * 16u + tn_i * 8u + r * 4u + j];
                        if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
                        if (out_f32) reinterpret_cast<device float *>(Y)[out_row + ulong(n_idx)] = v;
                        else         reinterpret_cast<device bfloat *>(Y)[out_row + ulong(n_idx)] = bfloat(v);
                    }
                }
            }
        }
    }
}

inline void nc_m4_q8_split4_store(
    device bfloat *Y0, device bfloat *Y1, device bfloat *Y2, device bfloat *Y3,
    uint n0, uint n1, uint n2, uint n3, uint row, uint tok, float v)
{
    if (row < n0) {
        Y0[ulong(tok) * ulong(n0) + ulong(row)] = bfloat(v);
    } else if (row < n0 + n1) {
        Y1[ulong(tok) * ulong(n1) + ulong(row - n0)] = bfloat(v);
    } else if (row < n0 + n1 + n2) {
        Y2[ulong(tok) * ulong(n2) + ulong(row - n0 - n1)] = bfloat(v);
    } else {
        Y3[ulong(tok) * ulong(n3) + ulong(row - n0 - n1 - n2)] = bfloat(v);
    }
}

// ---- M5 Ultra W8A8 INT8 NAX Q8 Affine gs=64 Prefill (zero TG SRAM, zero barriers) ----
// buf1: W (uchar[N, K]), buf2: Y (bfloat/float[T, N]), buf3: S (bfloat[N, K/64]), buf4: B (bfloat[N, K/64])
// buf5: qa (signed char[T, K]), buf6: sa (float[K/64, sa_stride]), buf7: ra (short[K/64, sa_stride])
// split4 adds buf8..10: Y1..Y3, u3..6=n0..n3, u7=sa_stride
// u0=T, u1=N, u2=K, u3=act_mode, u4=clamp_bits, u5=out_f32, u6=sa_stride
template <uint BM_TOK, uint WM, uint WN, bool IS_SPLIT4 = false>
static inline void nc_m4_q8_a8_nax_impl(
    const device uchar *wb,
    device uchar *Y,
    const device uchar *sb,
    const device uchar *bb,
    const device signed char *qa,
    const device float *sa,
    const device short *ra,
    device bfloat *Y1,
    device bfloat *Y2,
    device bfloat *Y3,
    constant NCParams &p,
    uint tgid,
    uint sg,
    uint lane)
{
    static_assert(WN == 4u && (WM == 1u || WM == 2u), "unsupported 1acc Q8A8 SG grid");
    constexpr uint BN_OUT = WN * 16u;
    const uint T = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    const uint sa_stride = IS_SPLIT4 ? p.u[7] : p.u[6];
    if (T == 0u || N == 0u || K == 0u || (K & 63u) != 0u || sa_stride < T) return;

    const uint m_tiles = (T + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (N + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    uint m_tile, n_tile;
    if (m_tiles >= 8u) {
        constexpr uint GROUP_M = 8u;
        const uint group_size = GROUP_M * n_tiles;
        const uint gid = tgid / group_size;
        const uint first_m = gid * GROUP_M;
        const uint group_m = min(m_tiles - first_m, GROUP_M);
        const uint local = tgid % group_size;
        m_tile = first_m + (local % group_m);
        n_tile = local / group_m;
    } else {
        m_tile = tgid / n_tiles;
        n_tile = tgid % n_tiles;
    }
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = n_tile * BN_OUT + sg_n * 16u;
    if (tok_sg >= T || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint cx = fn >> 2u;

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_mac, execution_simdgroup> op_mac;

    auto ct_a = op_mac.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_mac.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op_mac.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float out_acc[16];
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) out_acc[e] = 0.0f;

    const uint groups = K >> 6u;
    const uint n_eff0 = min(n_sg + fm, N - 1u);
    const uint n_eff1 = min(n_sg + fm + 8u, N - 1u);
    device const uchar *w_base0 = wb + ulong(n_eff0) * ulong(K) + ulong(cx) * 16ul;
    device const uchar *w_base1 = wb + ulong(n_eff1) * ulong(K) + ulong(cx) * 16ul;
    device const bfloat *s0 = reinterpret_cast<device const bfloat *>(sb) + ulong(n_eff0) * ulong(groups);
    device const bfloat *s1 = reinterpret_cast<device const bfloat *>(sb) + ulong(n_eff1) * ulong(groups);
    device const bfloat *b0 = reinterpret_cast<device const bfloat *>(bb) + ulong(n_eff0) * ulong(groups);
    device const bfloat *b1 = reinterpret_cast<device const bfloat *>(bb) + ulong(n_eff1) * ulong(groups);

    device const signed char *qa_base[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint m_eff = min(tok_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, T - 1u);
        qa_base[q] = qa + ulong(m_eff) * ulong(K) + ulong(cx) * 16ul;
    }

    const bool cap_al4 = (sa_stride & 3u) == 0u;
    const bool h0_vec_ok = cap_al4 && (tok_sg + 16u <= T);
    const bool h1_vec_ok = cap_al4 && (tok_sg + 32u <= T);

    for (uint g = 0u; g < groups; ++g) {
        const ulong g_byte = ulong(g) * 64ul;
        const uint4 wg[2] = {
            *reinterpret_cast<const device uint4 *>(w_base0 + g_byte),
            *reinterpret_cast<const device uint4 *>(w_base1 + g_byte)
        };

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const ulong qt_off = g_byte + ulong(t) * 4ul;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint a_word = *reinterpret_cast<const device uint *>(qa_base[q] + qt_off);
                const char4 quad = as_type<char4>(a_word);
                const uint base = q * 4u;
                ct_b[base + 0u] = quad.x;
                ct_b[base + 1u] = quad.y;
                ct_b[base + 2u] = quad.z;
                ct_b[base + 3u] = quad.w;
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const char4 quad = as_type<char4>(wg[r][t] ^ 0x80808080u);
                ct_a[r * 4u + 0u] = quad.x;
                ct_a[r * 4u + 1u] = quad.y;
                ct_a[r * 4u + 2u] = quad.z;
                ct_a[r * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_mul.run(ct_a, ct_b, ct_c);
            else         op_mac.run(ct_a, ct_b, ct_c);
        }

        const float sw0 = float(s0[g]);
        const float sw1 = float(s1[g]);
        const float bw0 = float(b0[g]);
        const float bw1 = float(b1[g]);
        const float corr0 = fma(128.0f, sw0, bw0);
        const float corr1 = fma(128.0f, sw1, bw1);

        const ulong g_meta = ulong(g) * ulong(sa_stride);
        device const float *srow = sa + g_meta;
        device const short *rrow = ra + g_meta;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            const uint t0 = tok_sg + h * 16u + fn;
            const bool vec_ok = (h == 0u) ? h0_vec_ok : h1_vec_ok;
            float4 sv, rv;
            if (vec_ok) {
                sv = *reinterpret_cast<const device float4 *>(srow + t0);
                const short4 r4 = *reinterpret_cast<const device short4 *>(rrow + t0);
                rv = float4(float(r4.x), float(r4.y), float(r4.z), float(r4.w));
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const bool valid = (t0 + c) < T;
                    sv[c] = valid ? srow[t0 + c] : 0.0f;
                    rv[c] = valid ? float(rrow[t0 + c]) : 0.0f;
                }
            }
            const uint base = h * 8u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const float s_g = sv[c];
                const float rg = rv[c];
                out_acc[base + c] = fma(s_g, fma(sw0, float(ct_c[base + c]), corr0 * rg), out_acc[base + c]);
                out_acc[base + 4u + c] = fma(s_g, fma(sw1, float(ct_c[base + 4u + c]), corr1 * rg), out_acc[base + 4u + c]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < T && out_idx < N) {
            float val = out_acc[e];
            if (IS_SPLIT4) {
                nc_m4_q8_split4_store(reinterpret_cast<device bfloat *>(Y), Y1, Y2, Y3,
                                      p.u[3], p.u[4], p.u[5], p.u[6], out_idx, tok_idx, val);
            } else {
                if (act_mode == 1u) val = clamped_relu2_bf16(val, clamp_scale);
                const ulong o = ulong(tok_idx) * ulong(N) + ulong(out_idx);
                if (out_f32) reinterpret_cast<device float *>(Y)[o] = val;
                else         reinterpret_cast<device bfloat *>(Y)[o] = bfloat(val);
            }
        }
    }
}

kernel void nc_m4_q8_a8_nax_32x64(
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device uchar *S [[buffer(3)]],
    const device uchar *B [[buffer(4)]],
    const device signed char *qa [[buffer(5)]],
    const device float *sa [[buffer(6)]],
    const device short *ra [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_a8_nax_impl<32u, 1u, 4u, false>(W, Y, S, B, qa, sa, ra, nullptr, nullptr, nullptr, p, tgid, sg, lane);
}

kernel void nc_m4_q8_a8_nax_64x64(
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device uchar *S [[buffer(3)]],
    const device uchar *B [[buffer(4)]],
    const device signed char *qa [[buffer(5)]],
    const device float *sa [[buffer(6)]],
    const device short *ra [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_a8_nax_impl<64u, 2u, 4u, false>(W, Y, S, B, qa, sa, ra, nullptr, nullptr, nullptr, p, tgid, sg, lane);
}

kernel void nc_m4_q8_a8_nax_split4_64x64(
    const device uchar *W [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device uchar *S [[buffer(3)]],
    const device uchar *B [[buffer(4)]],
    const device signed char *qa [[buffer(5)]],
    const device float *sa [[buffer(6)]],
    const device short *ra [[buffer(7)]],
    device bfloat *Y1 [[buffer(8)]],
    device bfloat *Y2 [[buffer(9)]],
    device bfloat *Y3 [[buffer(10)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_a8_nax_impl<64u, 2u, 4u, true>(W, Y0, S, B, qa, sa, ra, Y1, Y2, Y3, p, tgid, sg, lane);
}

// ---- M5 Ultra Direct NAX 16x32x32 BF16 Sparse MQA (dim=256, H_q % 16 == 0) ----
// buf0: q (bfloat[T, H_q, 256]), buf1: k_cache, buf2: v_cache, buf3: topk_idxs (int[T, topk]), buf4: out
// batched adds buf5: tok_seq (uint[T]), buf6: tok_pos (uint[T]) with u1=kvMax
// u0=T, u1=start_pos|kvMax, u2=H_q, u3=head_dim(256), u4=topk, u5=scale_bits
// grid=(T * (H_q / 16), 1, 1), tg=(64, 1, 1) (2 SGs: dh in {0, 1}, 4 KiB xchg)
template <bool IS_BATCHED>
static inline void nc_m4_dsa_sparse_mqa_nax_impl(
    const device bfloat *q,
    const device bfloat *k_cache,
    const device bfloat *v_cache,
    const device int *topk_idxs,
    device bfloat *out,
    const device uint *tok_seq,
    const device uint *tok_pos,
    constant NCParams &p,
    threadgroup float (*xchg)[512],
    uint tgid,
    uint dh,
    uint lane)
{
    const uint T = p.u[0];
    const uint u1 = p.u[1];
    const uint H_q = p.u[2];
    const uint head_dim = p.u[3];
    const uint topk = p.u[4];
    const float scale = as_type<float>(p.u[5]);
    if (T == 0u || head_dim != 256u || H_q == 0u || (H_q & 15u) != 0u) return;

    constexpr uint SB = 32u;

    const uint h_groups = H_q >> 4u;
    const uint hg = tgid % h_groups;
    const uint t = tgid / h_groups;
    if (t >= T) return;

    const uint valid_len = IS_BATCHED ? (tok_pos[t] + 1u) : (u1 + t + 1u);
    const ulong slot_base = IS_BATCHED ? (ulong(tok_seq[t]) * ulong(u1) * 256ul) : 0ul;
    const bool use_sparse = (valid_len > topk);
    const uint eff_len = use_sparse ? topk : valid_len;
    const float scale2 = scale * 1.4426950408889634f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = 2u * fn;
    const uint h0 = hg * 16u + fm;
    const uint h1 = h0 + 8u;

    if (eff_len == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            device bfloat *op = out + (ulong(t) * H_q + ((i == 0u) ? h0 : h1)) * 256ul + dh * 128u + fcol;
            #pragma clang loop unroll(full)
            for (uint jj = 0u; jj < 4u; ++jj) {
                *reinterpret_cast<device vec<bfloat, 8> *>(op + jj * 32u) = vec<bfloat, 8>(bfloat(0.0f));
            }
        }
        return;
    }

    const device bfloat *qp0 = q + (ulong(t) * H_q + h0) * 256ul + dh * 128u + fcol;
    const device bfloat *qp1 = q + (ulong(t) * H_q + h1) * 256ul + dh * 128u + fcol;
    const device bfloat *kb = k_cache + slot_base + dh * 128u + fcol;
    const device bfloat *vb = v_cache + slot_base + dh * 128u + fcol;
    const device int *sel = use_sparse ? (topk_idxs + ulong(t) * topk) : nullptr;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;

    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; of2[i] = 0.0f; of3[i] = 0.0f; }

    float max_s[2] = {-INFINITY, -INFINITY}, sum_s[2] = {0.0f, 0.0f};
    uint nrow[4], ncol[2][4];
    bool nrow_in[4], ncol_in[2][4];
    auto fetch = [&](uint s0) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint idx = s0 + 16u * (r >> 1u) + fm + 8u * (r & 1u);
            if (idx < eff_len) {
                const int raw = use_sparse ? sel[idx] : int(idx);
                nrow_in[r] = (raw >= 0 && uint(raw) < valid_len);
                nrow[r] = nrow_in[r] ? uint(raw) : 0u;
            } else {
                nrow_in[r] = false;
                nrow[r] = 0u;
            }
        }
        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = s0 + 16u * f + fn + j;
                if (idx < eff_len) {
                    const int raw = use_sparse ? sel[idx] : int(idx);
                    ncol_in[f][j] = (raw >= 0 && uint(raw) < valid_len);
                    ncol[f][j] = ncol_in[f][j] ? uint(raw) : 0u;
                } else {
                    ncol_in[f][j] = false;
                    ncol[f][j] = 0u;
                }
            }
        }
    };
    fetch(0u);

    for (uint s0 = 0u; s0 < eff_len; s0 += SB) {
        uint krow[4];
        bool vis_row[4], vis[2][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            vis_row[r] = nrow_in[r];
            krow[r] = vis_row[r] ? nrow[r] : 0u;
        }
        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) vis[f][j] = ncol_in[f][j];
        }
        if (s0 + SB < eff_len) fetch(s0 + SB);

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) s_ct[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint jj = 0u; jj < 4u; ++jj) {
            const vec<bfloat, 8> qa = *reinterpret_cast<const device vec<bfloat, 8> *>(qp0 + jj * 32u);
            const vec<bfloat, 8> qb = *reinterpret_cast<const device vec<bfloat, 8> *>(qp1 + jj * 32u);
            const vec<bfloat, 8> a0 = vis_row[0] ? *reinterpret_cast<const device vec<bfloat, 8> *>(kb + ulong(krow[0]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a1 = vis_row[1] ? *reinterpret_cast<const device vec<bfloat, 8> *>(kb + ulong(krow[1]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a2 = vis_row[2] ? *reinterpret_cast<const device vec<bfloat, 8> *>(kb + ulong(krow[2]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a3 = vis_row[3] ? *reinterpret_cast<const device vec<bfloat, 8> *>(kb + ulong(krow[3]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                qa_ct[j] = qa[j]; qa_ct[4u + j] = qb[j]; qa_ct[8u + j] = qa[4u + j]; qa_ct[12u + j] = qb[4u + j];
                kb_ct[j] = a0[j]; kb_ct[4u + j] = a1[j]; kb_ct[8u + j] = a2[j]; kb_ct[12u + j] = a3[j];
                kb_ct[16u + j] = a0[4u + j]; kb_ct[20u + j] = a1[4u + j]; kb_ct[24u + j] = a2[4u + j]; kb_ct[28u + j] = a3[4u + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }

        threadgroup float *mine = xchg[dh];
        threadgroup const float *peer = xchg[1u - dh];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) mine[lane * 16u + i] = s_ct[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[2][8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            s[0][i] = s_ct[i] + peer[lane * 16u + i];
            s[1][i] = s_ct[8u + i] + peer[lane * 16u + 8u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float v0 = vis[f][j] ? (s[f][j] * scale2) : -INFINITY;
                const float v1 = vis[f][j] ? (s[f][4u + j] * scale2) : -INFINITY;
                s[f][j] = isfinite(v0) ? v0 : -INFINITY;
                s[f][4u + j] = isfinite(v1) ? v1 : -INFINITY;
            }
        }
        float factor[2];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            float m = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint f = 0u; f < 2u; ++f)
                m = max(m, max(max(s[f][4u * i], s[f][4u * i + 1u]), max(s[f][4u * i + 2u], s[f][4u * i + 3u])));
            m = max(m, simd_shuffle_xor(m, ushort(1u)));
            m = max(m, simd_shuffle_xor(m, ushort(8u)));
            const float new_max = max(max_s[i], m);
            if (new_max > -INFINITY) {
                float rs = 0.0f;
                #pragma clang loop unroll(full)
                for (uint f = 0u; f < 2u; ++f) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        const float sv = s[f][4u * i + j];
                        const float pv = isfinite(sv) ? metal::fast::exp2(sv - new_max) : 0.0f;
                        s[f][4u * i + j] = pv;
                        rs += pv;
                    }
                }
                rs += simd_shuffle_xor(rs, ushort(1u));
                rs += simd_shuffle_xor(rs, ushort(8u));
                factor[i] = isfinite(max_s[i]) ? metal::fast::exp2(max_s[i] - new_max) : 0.0f;
                max_s[i] = new_max;
                sum_s[i] = sum_s[i] * factor[i] + rs;
            } else {
                #pragma clang loop unroll(full)
                for (uint f = 0u; f < 2u; ++f) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) s[f][4u * i + j] = 0.0f;
                }
                factor[i] = 1.0f;
            }
        }
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            #pragma clang loop unroll(full)
            for (uint t_i = 0u; t_i < 2u; ++t_i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    of0[8u * t_i + j] *= factor[0]; of0[8u * t_i + 4u + j] *= factor[1];
                    of1[8u * t_i + j] *= factor[0]; of1[8u * t_i + 4u + j] *= factor[1];
                    of2[8u * t_i + j] *= factor[0]; of2[8u * t_i + 4u + j] *= factor[1];
                    of3[8u * t_i + j] *= factor[0]; of3[8u * t_i + 4u + j] *= factor[1];
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const half hi = half(s[f][i]);
                pa_ct[i] = hi;
                pa_ct[8u + i] = half(s[f][i] - float(hi));
            }
            const bool va = vis_row[2u * f], vb_ok = vis_row[2u * f + 1u];
            const ulong voa = ulong(krow[2u * f]) * 256ul, vob = ulong(krow[2u * f + 1u]) * 256ul;
            #pragma clang loop unroll(full)
            for (uint jj = 0u; jj < 4u; ++jj) {
                const vec<bfloat, 8> ra = va ? *reinterpret_cast<const device vec<bfloat, 8> *>(vb + voa + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
                const vec<bfloat, 8> rb = vb_ok ? *reinterpret_cast<const device vec<bfloat, 8> *>(vb + vob + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    vb_ct[j] = ra[j]; vb_ct[4u + j] = rb[j]; vb_ct[8u + j] = ra[4u + j]; vb_ct[12u + j] = rb[4u + j];
                    vb_ct[16u + j] = ra[j]; vb_ct[20u + j] = rb[j]; vb_ct[24u + j] = ra[4u + j]; vb_ct[28u + j] = rb[4u + j];
                }
                if (jj == 0u) pv_op.run(pa_ct, vb_ct, of0);
                else if (jj == 1u) pv_op.run(pa_ct, vb_ct, of1);
                else if (jj == 2u) pv_op.run(pa_ct, vb_ct, of2);
                else pv_op.run(pa_ct, vb_ct, of3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const float rr = (sum_s[i] > 0.0f && isfinite(sum_s[i])) ? (1.0f / sum_s[i]) : 0.0f;
        device bfloat *op = out + (ulong(t) * H_q + ((i == 0u) ? h0 : h1)) * 256ul + dh * 128u + fcol;
        #pragma clang loop unroll(full)
        for (uint jj = 0u; jj < 4u; ++jj) {
            vec<bfloat, 8> wv;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float e0, e1;
                if (jj == 0u) { e0 = of0[4u * i + j]; e1 = of0[8u + 4u * i + j]; }
                else if (jj == 1u) { e0 = of1[4u * i + j]; e1 = of1[8u + 4u * i + j]; }
                else if (jj == 2u) { e0 = of2[4u * i + j]; e1 = of2[8u + 4u * i + j]; }
                else { e0 = of3[4u * i + j]; e1 = of3[8u + 4u * i + j]; }
                wv[j] = bfloat(e0 * rr);
                wv[4u + j] = bfloat(e1 * rr);
            }
            *reinterpret_cast<device vec<bfloat, 8> *>(op + jj * 32u) = wv;
        }
    }
}

kernel void nc_m4_dsa_sparse_mqa_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint dh [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float xchg[2][512];
    nc_m4_dsa_sparse_mqa_nax_impl<false>(q, k_cache, v_cache, topk_idxs, out, nullptr, nullptr, p, xchg, tgid, dh, lane);
}

kernel void nc_m4_dsa_sparse_mqa_nax_batched(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    const device uint *tok_seq [[buffer(5)]],
    const device uint *tok_pos [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint dh [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float xchg[2][512];
    nc_m4_dsa_sparse_mqa_nax_impl<true>(q, k_cache, v_cache, topk_idxs, out, tok_seq, tok_pos, p, xchg, tgid, dh, lane);
}

// ---- M5 Ultra Direct-CT W*X^T 16x16x32 BF16-Activation Q8 Affine gs=64 NAX (T=6..32, exact centered-BF16 FP32 group dequant, 0 TG SRAM, 0 barriers) ----
template <uint WT, uint WN, bool IS_SPLIT4>
static inline void nc_m4_q8_bf16_nax_impl(
    const device bfloat *X,
    const device uchar *W,
    device uchar *Y0,
    const device bfloat *S,
    const device bfloat *B,
    device bfloat *Y1,
    device bfloat *Y2,
    device bfloat *Y3,
    constant NCParams &p,
    uint tgid,
    uint sg,
    uint lane)
{
    constexpr uint BM_TOK = WT * 16u;
    constexpr uint BN_OUT = WN * 16u;
    const uint T = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    if (T == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (T + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (N + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    const uint tm = tgid / n_tiles;
    const uint tn = tgid % n_tiles;
    const uint sg_t = (WT == 1u) ? 0u : (sg / WN);
    const uint sg_n = (WT == 1u) ? sg : (sg % WN);
    const uint t_sg = tm * BM_TOK + sg_t * 16u;
    const uint n_sg = tn * BN_OUT + sg_n * 16u;
    if (t_sg >= T || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;
    const uint t_half = fn >> 3u;
    const uint src_base = (fn & 4u) << 2u;
    const bool x_al16 = ((((ulong)X) & 15ul) == 0ul);
    const bool w_al8 = ((((ulong)W) & 7ul) == 0ul);

    constexpr auto desc_mul = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroup> op_mul;
    matmul2d<desc_mac, execution_simdgroup> op_mac;
    auto ct_a = op_mac.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op_mac.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op_mac.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    float out_acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) out_acc[i] = 0.0f;

    const uint groups = K >> 6u;
    const uint n0 = min(n_sg + fm, N - 1u);
    const uint n1 = min(n_sg + fm + 8u, N - 1u);
    const device uchar *w0 = W + ulong(n0) * ulong(K) + ulong(fcol);
    const device uchar *w1 = W + ulong(n1) * ulong(K) + ulong(fcol);
    const device bfloat *s0 = S + ulong(n0) * ulong(groups);
    const device bfloat *s1 = S + ulong(n1) * ulong(groups);
    const device bfloat *b0 = B + ulong(n0) * ulong(groups);
    const device bfloat *b1 = B + ulong(n1) * ulong(groups);
    const device bfloat *x0 = X + ulong(min(t_sg + fm, T - 1u)) * ulong(K) + ulong(fcol);
    const device bfloat *x1 = X + ulong(min(t_sg + fm + 8u, T - 1u)) * ulong(K) + ulong(fcol);

    for (uint g = 0u; g < groups; ++g) {
        float xs0 = 0.0f, xs1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k_off = (g << 6u) + (sub << 5u);
            uchar4 wc0l, wc0h, wc1l, wc1h;
            if (w_al8) {
                const uint2 vw0 = *reinterpret_cast<const device uint2 *>(w0 + k_off);
                const uint2 vw1 = *reinterpret_cast<const device uint2 *>(w1 + k_off);
                wc0l = as_type<uchar4>(vw0.x); wc0h = as_type<uchar4>(vw0.y);
                wc1l = as_type<uchar4>(vw1.x); wc1h = as_type<uchar4>(vw1.y);
            } else {
                const device uchar *pw0 = w0 + k_off;
                const device uchar *pw1 = w1 + k_off;
                wc0l = uchar4(pw0[0], pw0[1], pw0[2], pw0[3]);
                wc0h = uchar4(pw0[4], pw0[5], pw0[6], pw0[7]);
                wc1l = uchar4(pw1[0], pw1[1], pw1[2], pw1[3]);
                wc1h = uchar4(pw1[4], pw1[5], pw1[6], pw1[7]);
            }
            const bfloat4 wl0 = bfloat4(float4(wc0l) - 128.0f);
            const bfloat4 wh0 = bfloat4(float4(wc0h) - 128.0f);
            const bfloat4 wl1 = bfloat4(float4(wc1l) - 128.0f);
            const bfloat4 wh1 = bfloat4(float4(wc1h) - 128.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_a[j] = wl0[j]; ct_a[4u + j] = wl1[j];
                ct_a[8u + j] = wh0[j]; ct_a[12u + j] = wh1[j];
            }
            bfloat4 xl0, xh0, xl1, xh1;
            if (x_al16) {
                const uint4 vx0 = *reinterpret_cast<const device uint4 *>(x0 + k_off);
                const uint4 vx1 = *reinterpret_cast<const device uint4 *>(x1 + k_off);
                xl0 = as_type<bfloat4>(vx0.xy); xh0 = as_type<bfloat4>(vx0.zw);
                xl1 = as_type<bfloat4>(vx1.xy); xh1 = as_type<bfloat4>(vx1.zw);
            } else {
                const device bfloat *px0 = x0 + k_off;
                const device bfloat *px1 = x1 + k_off;
                xl0 = bfloat4(px0[0], px0[1], px0[2], px0[3]);
                xh0 = bfloat4(px0[4], px0[5], px0[6], px0[7]);
                xl1 = bfloat4(px1[0], px1[1], px1[2], px1[3]);
                xh1 = bfloat4(px1[4], px1[5], px1[6], px1[7]);
            }
            const float4 f0 = float4(xl0) + float4(xh0);
            const float4 f1 = float4(xl1) + float4(xh1);
            xs0 += (f0.x + f0.y) + (f0.z + f0.w);
            xs1 += (f1.x + f1.y) + (f1.z + f1.w);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_b[j] = xl0[j]; ct_b[4u + j] = xl1[j];
                ct_b[8u + j] = xh0[j]; ct_b[12u + j] = xh1[j];
            }
            if (sub == 0u) op_mul.run(ct_a, ct_b, ct_c);
            else           op_mac.run(ct_a, ct_b, ct_c);
        }
        const float sw0 = float(s0[g]), co0 = fma(128.0f, sw0, float(b0[g]));
        const float sw1 = float(s1[g]), co1 = fma(128.0f, sw1, float(b1[g]));
        xs0 += simd_shuffle_xor(xs0, ushort(1u));
        xs0 += simd_shuffle_xor(xs0, ushort(8u));
        xs1 += simd_shuffle_xor(xs1, ushort(1u));
        xs1 += simd_shuffle_xor(xs1, ushort(8u));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const ushort sl = ushort(src_base + 2u * j);
            const float x0_j = simd_shuffle(xs0, sl);
            const float x1_j = simd_shuffle(xs1, sl);
            const float xv = (t_half == 0u) ? x0_j : x1_j;
            out_acc[0u + j] = fma(sw0, ct_c[0u + j], fma(co0, xv, out_acc[0u + j]));
            out_acc[4u + j] = fma(sw1, ct_c[4u + j], fma(co1, xv, out_acc[4u + j]));
        }
    }

    const uint act_mode = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const bool out_f32 = (p.u[5] != 0u);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        const uint n_idx = n_sg + fm + r * 8u;
        if (n_idx >= N) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint t_idx = t_sg + fn + j;
            if (t_idx >= T) continue;
            float v = out_acc[r * 4u + j];
            if (IS_SPLIT4) {
                nc_m4_q8_split4_store(
                    reinterpret_cast<device bfloat *>(Y0), Y1, Y2, Y3,
                    p.u[3], p.u[4], p.u[5], p.u[6], n_idx, t_idx, v);
            } else {
                if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
                const ulong o = ulong(t_idx) * ulong(N) + ulong(n_idx);
                if (out_f32) reinterpret_cast<device float *>(Y0)[o] = v;
                else         reinterpret_cast<device bfloat *>(Y0)[o] = bfloat(v);
            }
        }
    }
}

kernel void nc_m4_q8_bf16_nax_16x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_bf16_nax_impl<1u, 4u, false>(X, W, Y, S, B, nullptr, nullptr, nullptr, p, tgid, sg, lane);
}

kernel void nc_m4_q8_bf16_nax_32x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_bf16_nax_impl<2u, 4u, false>(X, W, Y, S, B, nullptr, nullptr, nullptr, p, tgid, sg, lane);
}

kernel void nc_m4_q8_bf16_nax_split4_16x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    device bfloat *Y1 [[buffer(5)]],
    device bfloat *Y2 [[buffer(6)]],
    device bfloat *Y3 [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_bf16_nax_impl<1u, 4u, true>(X, W, Y0, S, B, Y1, Y2, Y3, p, tgid, sg, lane);
}

kernel void nc_m4_q8_bf16_nax_split4_32x64(
    const device bfloat *X [[buffer(0)]],
    const device uchar *W [[buffer(1)]],
    device uchar *Y0 [[buffer(2)]],
    const device bfloat *S [[buffer(3)]],
    const device bfloat *B [[buffer(4)]],
    device bfloat *Y1 [[buffer(5)]],
    device bfloat *Y2 [[buffer(6)]],
    device bfloat *Y3 [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    nc_m4_q8_bf16_nax_impl<2u, 4u, true>(X, W, Y0, S, B, Y1, Y2, Y3, p, tgid, sg, lane);
}

// ---- M5 Ultra MSL 4.1 Native fp4_e2m1 + ue8m0 BN=128 4sg MoE w1/w2 (BM=32 and BM=64) ----
#if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) && defined(__HAVE_TENSOR_MULTIPLANE__)
template <int BM>
kernel void nc_m4_mxfp4_moe_w2_fp4_tmpl(
    const device half *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device float *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    const uint N = p.u[2];
    const uint K = p.u[3];
    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 128u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = min(m_end - m_beg, uint(BM));
    if (m_cnt == 0u) return;

    const int eid = active_eids[ag];
    NCExpertEntry ent = table[eid];

    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;
    using CTensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;

    const int bm_eff = int(m_cnt);
    const int bn_eff = int(min(128u, N - n0));
    ATensor tA(const_cast<device half *>(X) + ulong(m_beg) * ulong(K),
               metal::dextents<int, 2>(int(K), bm_eff));
    device uchar *w_base = reinterpret_cast<device uchar *>(ent.w2_ptr);
    device uchar *s_base = reinterpret_cast<device uchar *>(ent.w2_scale_ptr);
    BTensor tB(w_base + ulong(n0) * ulong(K >> 1u),
               metal::dextents<int, 2>(int(K), bn_eff),
               ScaleTag(s_base + ulong(n0) * ulong(K >> 5u)));
    CTensor tC(out_buf + ulong(m_beg) * ulong(N) + ulong(n0),
               metal::dextents<int, 2>(bn_eff, bm_eff),
               metal::array<int, 2>{1, int(N)});
    constexpr auto desc = matmul2d_descriptor(
        BM, 128, static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

template <int BM>
kernel void nc_m4_mxfp4_moe_w1_fp4_tmpl(
    const device half *X [[buffer(0)]],
    const device int *active_eids [[buffer(1)]],
    const device uint4 *tile_recs [[buffer(2)]],
    const device NCExpertEntry *table [[buffer(5)]],
    device half *out_buf [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    const uint N = p.u[2];
    const uint K = p.u[3];
    const float clamp_scale = as_type<float>(p.u[4]);
    const uint n_tiles = tile_recs[0].x;
    const uint tile_id = tgp.y;
    const uint n0 = tgp.x * 128u;
    if (tile_id >= n_tiles || n0 >= N) return;

    const uint4 rec = tile_recs[tile_id + 1u];
    const uint ag = rec.x;
    const uint m_beg = rec.y;
    const uint m_end = rec.z;
    const uint m_cnt = min(m_end - m_beg, uint(BM));
    if (m_cnt == 0u) return;

    const int eid = active_eids[ag];
    NCExpertEntry ent = table[eid];

    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;

    const int bm_eff = int(m_cnt);
    const int bn_eff = int(min(128u, N - n0));
    ATensor tA(const_cast<device half *>(X) + ulong(m_beg) * ulong(K),
               metal::dextents<int, 2>(int(K), bm_eff));
    device uchar *w_base = reinterpret_cast<device uchar *>(ent.w1_ptr);
    device uchar *s_base = reinterpret_cast<device uchar *>(ent.w1_scale_ptr);
    BTensor tB(w_base + ulong(n0) * ulong(K >> 1u),
               metal::dextents<int, 2>(int(K), bn_eff),
               ScaleTag(s_base + ulong(n0) * ulong(K >> 5u)));
    constexpr auto desc = matmul2d_descriptor(
        BM, 128, static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<ATensor, BTensor, float>();
    op.run(tA, tB, acc);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint ln = uint(idx[0]);
        const uint lm = uint(idx[1]);
        if (lm < m_cnt && (n0 + ln) < N) {
            out_buf[ulong(m_beg + lm) * ulong(N) + ulong(n0 + ln)] =
                half(float(bfloat(clamped_relu2_bf16(acc[i], clamp_scale))));
        }
    }
}

template [[host_name("nc_m4_mxfp4_moe_w1_fp4_bm16")]]
kernel void nc_m4_mxfp4_moe_w1_fp4_tmpl<16>(
    const device half *, const device int *, const device uint4 *,
    const device NCExpertEntry *, device half *, constant NCParams &, uint2);

template [[host_name("nc_m4_mxfp4_moe_w2_fp4_bm16")]]
kernel void nc_m4_mxfp4_moe_w2_fp4_tmpl<16>(
    const device half *, const device int *, const device uint4 *,
    const device NCExpertEntry *, device float *, constant NCParams &, uint2);

template [[host_name("nc_m4_mxfp4_moe_w1_fp4_flat")]]
kernel void nc_m4_mxfp4_moe_w1_fp4_tmpl<32>(
    const device half *, const device int *, const device uint4 *,
    const device NCExpertEntry *, device half *, constant NCParams &, uint2);

template [[host_name("nc_m4_mxfp4_moe_w2_fp4_flat")]]
kernel void nc_m4_mxfp4_moe_w2_fp4_tmpl<32>(
    const device half *, const device int *, const device uint4 *,
    const device NCExpertEntry *, device float *, constant NCParams &, uint2);
#endif

// ---- Lean-4-Certified 3-Stage Decoupled Parallel Schur-Euler WY + Metal 4 NAX GDP ----
// Certified by proofs/TreeWyProofs.lean (euler_neumann_exact, leaf4_wy_exact,
// block2x2_schur_euler_exact, block3x3_schur_euler_exact, nemochonk_euler_wy_bounds).
//
// Algebraic decomposition for chunk C=16 tokens (hh=3 => M=48 micro-steps), dk=128, dv%32==0 (dv<=128):
//   Stage 1 (nc_m4_gdp_wy_prep, grid=(H, nChunks), tg=(128,1,1), 24,064 B TG SRAM):
//     100% parallel across all heads & chunks (zero S_0 dependency, zero duplication across dv):
//     computes A_inv = (I+L)^{-1} via FP32 4->8->16 leaf + 3-step NAX 16->48 Schur-Euler merge,
//     then writes Wk = A_inv@(B*Gam*K), Gam_q*Q, K_end, U = A_inv@(B*V), QK_causal, and Gamma_end/sc_U.
//   Stage 2 (nc_m4_gdp_wy_scan[_f16], grid=(H, dv/32), tg=(128,1,1), 11,328 B TG SRAM):
//     Ultra-lean persistent-FP32-register state scan: ONLY 2 NAX ops + 3 barriers per 16 tokens:
//       [Wk_c; Gam_q*Q_c] @ S_cur^T -> W_c = U_c - Wk_c@S_cur^T (overwrites U_c in-place), QS_c;
//       S_cur = Gamma_end * S_cur + W_c^T @ K_end_c.
//   Stage 3 (nc_m4_gdp_wy_out, grid=(H, nChunks, dv/32), tg=(32,1,1), 0 B TG SRAM, 0 barriers):
//     100% parallel across all heads, chunks, and dv tiles:
//       Y_c = QS_c + QK_causal_c @ W_c -> out (bfloat).
inline float nc_m4_ld_scalar(const device uchar *p, uint idx, bool is_f32) {
    return is_f32 ? reinterpret_cast<const device float *>(p)[idx]
                  : float(reinterpret_cast<const device bfloat *>(p)[idx]);
}

struct NCWyWsPtrs {
    device half *wkq;    // [N, 64, 128]      = N * 16384 B (rows 0..47: Wk, rows 48..63: Gam_q*Q)
    device half *kend;   // [N, 48, 128]      = N * 12288 B
    device half *uw;     // [N, n_vt, 48, 32] = N * n_vt * 3072 B (Stage 1 writes U, Stage 2 overwrites W)
    device half *qk;     // [N, 3, 16, 16]    = N * 1536 B
    device float *qs;    // [N, n_vt, 16, 32] = N * n_vt * 2048 B
    device float *meta;  // [N, 16]           = N * 64 B (0:gend, 1..4:sc_U[vt], 8..11:sc_W[vt])
};

inline NCWyWsPtrs nc_m4_wy_ws_layout(device uchar *ws_raw, ulong N, ulong n_vt) {
    NCWyWsPtrs w;
    ulong off = 0ul;
    w.wkq  = reinterpret_cast<device half *>(ws_raw + off);  off += N * 16384ul;
    w.kend = reinterpret_cast<device half *>(ws_raw + off);  off += N * 12288ul;
    w.uw   = reinterpret_cast<device half *>(ws_raw + off);  off += N * n_vt * 3072ul;
    w.qk   = reinterpret_cast<device half *>(ws_raw + off);  off += N * 1536ul;
    w.qs   = reinterpret_cast<device float *>(ws_raw + off); off += N * n_vt * 2048ul;
    w.meta = reinterpret_cast<device float *>(ws_raw + off);
    return w;
}

// ---- Stage 1: Parallel Chunkwise Schur-Euler WY Prep ----
// buf0: norm_qkv, buf1: a, buf2: b, buf3: A_log, buf4: dt_bias, buf5: euler_ws
// u0=T, u1=H, u2=dk(128), u3=dv(dv%32==0, dv<=128), u4=hh(3), u5=nChunks, u7=is_f32_sc
// grid = (H, nChunks, 1), tg = (128, 1, 1) (4 SGs, 24,064 B TG SRAM)
kernel void nc_m4_gdp_wy_prep(
    const device float *norm_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device uchar *A_log [[buffer(3)]],
    const device uchar *dt_bias [[buffer(4)]],
    device uchar *ws_raw [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    constexpr uint TB = 16u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;
    constexpr uint MB = TB * HS; // 48

    const uint T = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint nChunks = p.u[5];
    const bool is_f32_sc = (p.u[7] != 0u);

    const uint h = tgp.x;
    const uint c = tgp.y;
    if (T == 0u || h >= H || c >= nChunks || dk != DK || hh != HS || (dv & (DB - 1u)) != 0u || dv > 128u) return;

    const uint t0 = c * TB;
    if (t0 >= T) return;
    const uint tt = min(TB, T - t0);
    const uint m_eff = tt * HS;
    const uint n_vt = dv >> 5u;

    const uint sg = lid >> 5u;
    const uint lane = lid & 31u;

    const uint q_dim = H * DK;
    const uint k_dim = H * HS * DK;
    const uint v_dim = H * HS * dv;
    const ulong C = ulong(q_dim) + ulong(k_dim) + ulong(v_dim);

    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    NCWyWsPtrs ws = nc_m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    // Static TG SRAM = 16,384 + 6,144 + 1,024 + 512 = 24,064 B (<= 32,768 B)
    alignas(16) threadgroup half sKQ[64u * 128u];      // 16,384 B (sK[48,128] + sQ[16,128]; Ph 5 -> sBV[48,32])
    alignas(16) threadgroup half sPool[3072u];         //  6,144 B (sBlk[6][256] 3072B + sDiag[3][256] 3072B -> sT[3][256])
    alignas(16) threadgroup float sDec[16u * 16u];     //  1,024 B (precomputed exp(min(g[tp]-g[tr], 0)))
    alignas(16) threadgroup float sMeta[128u];         //    512 B (sG[16], sGam[16], sBeta[48], sDecEnd[16], sRed[4])

    threadgroup float *sG = sMeta;
    threadgroup float *sGam = sMeta + 16u;
    threadgroup float *sBeta = sMeta + 32u;
    threadgroup float *sDecEnd = sMeta + 80u;
    threadgroup float *sRed = sMeta + 96u;

    threadgroup half *sBlk = sPool;
    threadgroup float *sDiag = reinterpret_cast<threadgroup float *>(sPool + 1536u);
    threadgroup half *sT = sPool + 1536u;
    threadgroup float *sTmpF = reinterpret_cast<threadgroup float *>(sKQ + MB * DK); // 4096 B dead sQ tail

    using TGMat = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto desc_16x32x128 = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x16x128 = matmul2d_descriptor(
        16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x16x16 = matmul2d_descriptor(
        16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x128x16_mac = matmul2d_descriptor(
        16, 128, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_16x32x16_mac = matmul2d_descriptor(
        16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_16x32x128, execution_simdgroup> op_16x32x128;
    matmul2d<desc_16x16x128, execution_simdgroup> op_16x16x128;
    matmul2d<desc_16x16x16, execution_simdgroup> op_16x16x16;
    matmul2d<desc_16x128x16_mac, execution_simdgroups<4>> op_wk_mac;
    matmul2d<desc_16x32x16_mac, execution_simdgroup> op_u_mac;

    // ---- Phase 0: Stage K[48,128], Q[16,128], cumulative log-decay g, Gamma, DecEnd, beta ----
    for (uint idx = lid; idx < MB * 32u; idx += 128u) {
        const uint p_idx = idx >> 5u;
        const uint c4 = idx & 31u;
        half4 kv = half4(0.0f);
        if (p_idx < m_eff) {
            const uint r = p_idx / HS;
            const uint j = p_idx - r * HS;
            const device float *kp = norm_qkv + ulong(t0 + r) * C + ulong(q_dim) + (ulong(h) * HS + j) * DK;
            kv = half4(reinterpret_cast<const device float4 *>(kp)[c4]);
        }
        reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK)[c4] = kv;
    }

    for (uint idx = lid; idx < TB * 32u; idx += 128u) {
        const uint r = idx >> 5u;
        const uint c4 = idx & 31u;
        half4 qv = half4(0.0f);
        if (r < tt) {
            const device float *qp = norm_qkv + ulong(t0 + r) * C + ulong(h) * DK;
            qv = half4(reinterpret_cast<const device float4 *>(qp)[c4]);
        }
        reinterpret_cast<threadgroup half4 *>(sKQ + (MB + r) * DK)[c4] = qv;
    }

    if (sg == 0u) {
        const float neg_exp_a = -exp(nc_m4_ld_scalar(A_log, h, is_f32_sc));
        const float dtb = nc_m4_ld_scalar(dt_bias, h, is_f32_sc);
        float log_a = 0.0f;
        if (lane < tt) {
            const uint t = t0 + lane;
            const float x = float(a[ulong(t) * ulong(H) + ulong(h)]) + dtb;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            log_a = neg_exp_a * sp;
        }
        const float g_val = simd_prefix_inclusive_sum(log_a);
        const float g_end = simd_shuffle(g_val, ushort(tt - 1u));
        if (lane < TB) {
            sG[lane] = g_val;
            const float gam = exp(g_val);
            sGam[lane] = gam;
            sDecEnd[lane] = (lane < tt) ? exp(min(g_end - g_val, 0.0f)) : 0.0f;
            if (lane == tt - 1u) ws.meta[cid * 16ul + 0ul] = gam; // Gamma_end
        }
    }
    if (lid < MB) {
        float bv = 0.0f;
        if (lid < m_eff) {
            const uint r = lid / HS;
            const uint j = lid - r * HS;
            const float b_raw = float(b[ulong(t0 + r) * ulong(H * HS) + ulong(h) * HS + j]);
            bv = 1.0f / (1.0f + exp(-b_raw));
        }
        sBeta[lid] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1

    // ---- Phase 1: Precompute 16x16 decay table sDec (2 exp/thread!) + write Kend_buf & Gam_q*Q ----
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
        const uint idx = k * 128u + lid;
        const uint tp = idx >> 4u;
        const uint tr = idx & 15u;
        sDec[idx] = (tr <= tp) ? exp(min(sG[tp] - sG[tr], 0.0f)) : 0.0f;
    }

    device half *kend_dst = ws.kend + cid * 6144ul;
    for (uint idx = lid; idx < MB * 32u; idx += 128u) {
        const uint p_idx = idx >> 5u;
        const uint c4 = idx & 31u;
        const float dec = (p_idx < m_eff) ? sDecEnd[p_idx / HS] : 0.0f;
        const half4 kv = reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK)[c4];
        reinterpret_cast<device half4 *>(kend_dst + p_idx * DK)[c4] = half4(float4(kv) * dec);
    }

    device half *gq_dst = ws.wkq + cid * 8192ul + 6144ul; // rows 48..63 of WkQ_buf
    for (uint idx = lid; idx < TB * 32u; idx += 128u) {
        const uint r = idx >> 5u;
        const uint c4 = idx & 31u;
        const float gam = (r < tt) ? sGam[r] : 0.0f;
        const half4 qv = reinterpret_cast<threadgroup half4 *>(sKQ + (MB + r) * DK)[c4];
        reinterpret_cast<device half4 *>(gq_dst + r * DK)[c4] = half4(float4(qv) * gam);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2 (sDec, Kend_buf, Gam_q*Q ready)

    // ---- Phase 2: Balanced lower-triangular [KK; QK] = [K; Q] @ K^T (2 NAX ops / SG, O(1) sDec lookup) ----
    auto tK0 = TGMat(sKQ + 0u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto tK1 = TGMat(sKQ + 1u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto tK2 = TGMat(sKQ + 2u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto acc_kk = op_16x16x128.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

    if (sg == 0u) {
        op_16x16x128.run(tK0, tK0, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            float lv = 0.0f;
            if (ir < ip && ip < m_eff) {
                lv = sBeta[ip] * sDec[(ip / HS) * 16u + (ir / HS)] * acc_kk[i];
            }
            sDiag[0u * 256u + ip * 16u + ir] = lv;
        }
        op_16x16x128.run(tK2, tK0, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            const uint p_idx = 32u + ip;
            float lv = 0.0f;
            if (p_idx < m_eff) {
                lv = sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (ir / HS)] * acc_kk[i];
            }
            sBlk[3u * 256u + ip * 16u + ir] = half(lv);
        }
    } else if (sg == 1u) {
        op_16x16x128.run(tK1, tK0, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            const uint p_idx = 16u + ip;
            float lv = 0.0f;
            if (p_idx < m_eff) {
                lv = sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (ir / HS)] * acc_kk[i];
            }
            sBlk[1u * 256u + ip * 16u + ir] = half(lv);
        }
        op_16x16x128.run(tK1, tK1, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            const uint p_idx = 16u + ip;
            const uint r_idx = 16u + ir;
            float lv = 0.0f;
            if (ir < ip && p_idx < m_eff) {
                lv = sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i];
            }
            sDiag[1u * 256u + ip * 16u + ir] = lv;
        }
    } else if (sg == 2u) {
        op_16x16x128.run(tK2, tK1, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            const uint p_idx = 32u + ip;
            const uint r_idx = 16u + ir;
            float lv = 0.0f;
            if (p_idx < m_eff) {
                lv = sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i];
            }
            sBlk[4u * 256u + ip * 16u + ir] = half(lv);
        }
        op_16x16x128.run(tK2, tK2, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]);
            const uint ip = uint(idx[1]);
            const uint p_idx = 32u + ip;
            const uint r_idx = 32u + ir;
            float lv = 0.0f;
            if (ir < ip && p_idx < m_eff) {
                lv = sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i];
            }
            sDiag[2u * 256u + ip * 16u + ir] = lv;
        }
    } else {
        device half *qk_dst = ws.qk + cid * 768ul;
        auto tQ = TGMat(sKQ + MB * DK, dextents<int32_t, 2>(128, 16));
        auto tK01 = TGMat(sKQ, dextents<int32_t, 2>(128, 32));
        auto acc_qk = op_16x32x128.template get_destination_cooperative_tensor<TGMat, TGMat, float>();
        op_16x32x128.run(tQ, tK01, acc_qk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_qk.get_capacity(); ++i) {
            if (!acc_qk.is_valid_element(i)) continue;
            const auto idx = acc_qk.get_multidimensional_index(i);
            const uint r_idx = uint(idx[0]);
            const uint t_loc = uint(idx[1]);
            float qkv = 0.0f;
            if (t_loc < tt && r_idx < HS * (t_loc + 1u)) {
                qkv = sDec[t_loc * 16u + (r_idx / HS)] * acc_qk[i];
            }
            const uint mb = r_idx >> 4u;
            const uint rc = r_idx & 15u;
            qk_dst[mb * 256u + t_loc * 16u + rc] = half(qkv);
        }
        op_16x16x128.run(tQ, tK2, acc_kk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint rc = uint(idx[0]);
            const uint t_loc = uint(idx[1]);
            const uint r_idx = 32u + rc;
            float qkv = 0.0f;
            if (t_loc < tt && r_idx < HS * (t_loc + 1u)) {
                qkv = sDec[t_loc * 16u + (r_idx / HS)] * acc_kk[i];
            }
            qk_dst[2u * 256u + t_loc * 16u + rc] = half(qkv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3 (sQ tail of sKQ is now DEAD!)

    // ---- Phase 3a: Exact FP32 1->4->8->16 Euler-Neumann on sgs 0..2 + in-place B*Gam*K on sg 3 ----
    if (sg < 3u) {
        threadgroup float *D = sDiag + sg * 256u;
        threadgroup float *T_sg = sTmpF + sg * 64u;

        // Level 0 (4x4 leaves, L^4 = 0): A = (I - L)(I + L^2)
        if (lane < 4u) {
            const uint o = lane * 4u;
            const float l10 = D[(o + 1u) * 16u + (o + 0u)];
            const float l20 = D[(o + 2u) * 16u + (o + 0u)];
            const float l21 = D[(o + 2u) * 16u + (o + 1u)];
            const float l30 = D[(o + 3u) * 16u + (o + 0u)];
            const float l31 = D[(o + 3u) * 16u + (o + 1u)];
            const float l32 = D[(o + 3u) * 16u + (o + 2u)];
            const float q20 = l21 * l10;
            const float q30 = fma(l31, l10, l32 * l20);
            const float q31 = l32 * l21;
            D[(o + 0u) * 16u + (o + 0u)] = 1.0f;
            D[(o + 1u) * 16u + (o + 0u)] = -l10;
            D[(o + 1u) * 16u + (o + 1u)] = 1.0f;
            D[(o + 2u) * 16u + (o + 0u)] = -l20 + q20;
            D[(o + 2u) * 16u + (o + 1u)] = -l21;
            D[(o + 2u) * 16u + (o + 2u)] = 1.0f;
            D[(o + 3u) * 16u + (o + 0u)] = fma(-l32, q20, -l30 + q30);
            D[(o + 3u) * 16u + (o + 1u)] = -l31 + q31;
            D[(o + 3u) * 16u + (o + 2u)] = -l32;
            D[(o + 3u) * 16u + (o + 3u)] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Level 1 (4 -> 8 Schur-Euler merge, U^2 = 0)
        {
            const uint blk4 = lane >> 4u;
            const uint cell = lane & 15u;
            const uint r4 = cell >> 2u;
            const uint c4 = cell & 3u;
            const uint o0 = blk4 * 8u;
            const uint o1 = o0 + 4u;
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                s = fma(D[(o1 + r4) * 16u + (o0 + k)], D[(o0 + k) * 16u + (o0 + c4)], s);
            }
            T_sg[lane] = s;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float a_val = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                a_val = fma(D[(o1 + r4) * 16u + (o1 + k)], T_sg[blk4 * 16u + k * 4u + c4], a_val);
            }
            D[(o1 + r4) * 16u + (o0 + c4)] = -a_val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Level 2 (8 -> 16 Schur-Euler merge, U^2 = 0)
        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint cell = half_i * 32u + lane;
            const uint r8 = cell >> 3u;
            const uint c8 = cell & 7u;
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                s = fma(D[(8u + r8) * 16u + k], D[k * 16u + c8], s);
            }
            T_sg[cell] = s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint cell = half_i * 32u + lane;
            const uint r8 = cell >> 3u;
            const uint c8 = cell & 7u;
            float a_val = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                a_val = fma(D[(8u + r8) * 16u + (8u + k)], T_sg[k * 8u + c8], a_val);
            }
            D[(8u + r8) * 16u + c8] = -a_val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint diag_slot = (sg == 0u) ? 0u : ((sg == 1u) ? 2u : 5u);
        threadgroup half *dst_blk = sBlk + diag_slot * 256u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint e = k * 32u + lane;
            dst_blk[e] = half(D[e]);
        }
    } else {
        // sg 3 scales sK[0..47, 0..127] in-place by B*Gam while sgs 0..2 invert diagonal blocks
        for (uint p_idx = 0u; p_idx < MB; ++p_idx) {
            const float bg = (p_idx < m_eff) ? (sBeta[p_idx] * sGam[p_idx / HS]) : 0.0f;
            threadgroup half4 *krow4 = reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK);
            krow4[lane] = half4(float4(krow4[lane]) * bg);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4 (A00,A11,A22 & B*Gam*K ready; sDiag DEAD!)

    // ---- Phase 3b: Parallel 3-step NAX Schur-Euler Merge (16 -> 48) ----
    // Certified by TreeWy.WyRing.block3x3_schur_euler_exact
    auto acc_m = op_16x16x16.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

    if (sg < 3u) {
        const uint left_slot = (sg == 0u) ? 1u : ((sg == 1u) ? 3u : 4u);
        const uint right_slot = (sg == 2u) ? 2u : 0u;
        auto tL = TGMat(sBlk + left_slot * 256u, dextents<int32_t, 2>(16, 16));
        auto tR = TGMat(sBlk + right_slot * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tL, tR, acc_m);
        threadgroup half *dstT = sT + sg * 256u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
            if (!acc_m.is_valid_element(i)) continue;
            const auto idx = acc_m.get_multidimensional_index(i);
            dstT[uint(idx[1]) * 16u + uint(idx[0])] = half(acc_m[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 5

    if (sg < 3u) {
        const uint left_slot = (sg == 0u) ? 2u : 5u;
        auto tL = TGMat(sBlk + left_slot * 256u, dextents<int32_t, 2>(16, 16));
        auto tR = TGMat(sT + sg * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tL, tR, acc_m);
        if (sg == 1u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
                if (!acc_m.is_valid_element(i)) continue;
                const auto idx = acc_m.get_multidimensional_index(i);
                sTmpF[uint(idx[1]) * 16u + uint(idx[0])] = -acc_m[i]; // sZ20 FP32
            }
        } else {
            threadgroup half *dstA = sBlk + ((sg == 0u) ? 1u : 4u) * 256u;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
                if (!acc_m.is_valid_element(i)) continue;
                const auto idx = acc_m.get_multidimensional_index(i);
                dstA[uint(idx[1]) * 16u + uint(idx[0])] = half(-acc_m[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 6

    if (sg == 0u) {
        auto tA21 = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
        auto tT10 = TGMat(sT + 0u * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tA21, tT10, acc_m);
        threadgroup half *dstA20 = sBlk + 3u * 256u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
            if (!acc_m.is_valid_element(i)) continue;
            const auto idx = acc_m.get_multidimensional_index(i);
            const uint pos = uint(idx[1]) * 16u + uint(idx[0]);
            dstA20[pos] = half(sTmpF[pos] - acc_m[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 7 (full 48x48 A_inv ready in sBlk[0..5]!)

    // ---- Phase 4: Wk[48, 128] = A_inv @ (B*Gam*K) -> WkQ_buf[cid, 0..47] via 4-SG NAX ----
    {
        device half *wk_dst = ws.wkq + cid * 8192ul;
        auto tBK0 = TGMat(sKQ + 0u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tBK1 = TGMat(sKQ + 1u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tBK2 = TGMat(sKQ + 2u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tA00 = TGMat(sBlk + 0u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA10 = TGMat(sBlk + 1u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA11 = TGMat(sBlk + 2u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA20 = TGMat(sBlk + 3u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA21 = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA22 = TGMat(sBlk + 5u * 256u, dextents<int32_t, 2>(16, 16));
        auto acc_wk = op_wk_mac.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

        // Row block 0: A00 @ BK0
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        }
        op_wk_mac.run(tA00, tBK0, acc_wk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }

        // Row block 1: A10 @ BK0 + A11 @ BK1
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        }
        op_wk_mac.run(tA10, tBK0, acc_wk);
        op_wk_mac.run(tA11, tBK1, acc_wk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = 16u + uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }

        // Row block 2: A20 @ BK0 + A21 @ BK1 + A22 @ BK2
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        }
        op_wk_mac.run(tA20, tBK0, acc_wk);
        op_wk_mac.run(tA21, tBK1, acc_wk);
        op_wk_mac.run(tA22, tBK2, acc_wk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = 32u + uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 8 (sKQ is now 100% DEAD -> reuse as sBV!)

    // ---- Phase 5: U[48, dv] = A_inv @ (B*V) -> UW_buf[cid, vt, 0..2] (parallel across sgs 1..3 per vt) ----
    threadgroup half *sBV = sKQ; // 48 * 32 = 1536 halfs (3072 B << 16384 B)
    auto acc_u = op_u_mac.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

    for (uint vt = 0u; vt < n_vt; ++vt) {
        const uint v0 = vt * DB;
        float bv_loc[12];
        float local_mx_v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 12u; ++k) {
            const uint idx = k * 128u + lid;
            const uint p_idx = idx >> 5u;
            const uint d_loc = idx & 31u;
            float val = 0.0f;
            if (p_idx < m_eff) {
                const uint r = p_idx / HS;
                const uint j = p_idx - r * HS;
                const ulong v_off = ulong(t0 + r) * C + ulong(q_dim) + ulong(k_dim)
                                  + (ulong(h) * HS + j) * ulong(dv) + ulong(v0 + d_loc);
                val = sBeta[p_idx] * norm_qkv[v_off];
            }
            bv_loc[k] = val;
            local_mx_v = max(local_mx_v, fabs(val));
        }
        const float sg_mx_v = simd_max(local_mx_v);
        if (lane == 0u) sRed[sg] = sg_mx_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tg_mx_v = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));
        const float sc_U = (tg_mx_v == 0.0f) ? 0.0f
                         : ((tg_mx_v > 256.0f || (tg_mx_v > 1e-12f && tg_mx_v < 1e-2f)) ? (tg_mx_v * 0.0625f) : 1.0f);
        const float inv_sc_U = (sc_U > 0.0f && sc_U != 1.0f) ? (1.0f / sc_U) : 1.0f;
        if (lid == 0u) ws.meta[cid * 16ul + 1ul + ulong(vt)] = sc_U;

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 12u; ++k) {
            const uint idx = k * 128u + lid;
            sBV[idx] = half(bv_loc[k] * inv_sc_U);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg >= 1u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_u.get_capacity(); ++i) {
                if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
            }
            auto tV0 = TGMat(sBV + 0u * 512u, dextents<int32_t, 2>(32, 16));
            auto tV1 = TGMat(sBV + 1u * 512u, dextents<int32_t, 2>(32, 16));
            auto tV2 = TGMat(sBV + 2u * 512u, dextents<int32_t, 2>(32, 16));
            if (sg == 1u) {
                auto tA00 = TGMat(sBlk + 0u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA00, tV0, acc_u);
            } else if (sg == 2u) {
                auto tA10 = TGMat(sBlk + 1u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA11 = TGMat(sBlk + 2u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA10, tV0, acc_u);
                op_u_mac.run(tA11, tV1, acc_u);
            } else {
                auto tA20 = TGMat(sBlk + 3u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA21 = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA22 = TGMat(sBlk + 5u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA20, tV0, acc_u);
                op_u_mac.run(tA21, tV1, acc_u);
                op_u_mac.run(tA22, tV2, acc_u);
            }
            const uint b_blk = sg - 1u;
            device half *u_dst = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul + ulong(b_blk) * 512ul;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_u.get_capacity(); ++i) {
                if (!acc_u.is_valid_element(i)) continue;
                const auto idx = acc_u.get_multidimensional_index(i);
                const uint m_loc = uint(idx[1]);
                const uint d_loc = uint(idx[0]);
                const half uv = ((b_blk * 16u + m_loc) < m_eff)
                    ? half(clamp(acc_u[i], -65504.0f, 65504.0f))
                    : half(0.0f);
                u_dst[m_loc * DB + d_loc] = uv;
            }
        }
        if (vt + 1u < n_vt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Stage 2: Ultra-Lean Persistent-Register Chunkwise State Scan ----
// buf0: euler_ws, buf1: state_raw
// u0=T, u1=H, u2=dk(128), u3=dv, u4=hh(3), u5=read_slot, u6=nChunks
// grid = (H, dv / 32, 1), tg = (128, 1, 1) (4 SGs, 11,328 B TG SRAM, ONLY 2 NAX ops & 3 barriers/chunk!)
template <bool STATE_F16>
static inline void nc_m4_gdp_wy_scan_impl(
    device uchar *ws_raw,
    device uchar *state_raw,
    constant NCParams &p,
    threadgroup half *sS,
    threadgroup half *sWT,
    threadgroup float *sRed,
    uint2 tgp,
    uint lid)
{
    constexpr uint TB = 16u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;

    const uint T = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint read_slot = p.u[5];
    const uint nChunks = p.u[6];

    const uint h = tgp.x;
    const uint vt = tgp.y;
    const uint v0 = vt * DB;
    if (T == 0u || h >= H || dk != DK || hh != HS || (dv & (DB - 1u)) != 0u || dv > 128u || v0 >= dv || nChunks == 0u) return;

    const uint n_vt = dv >> 5u;
    const uint sg = lid >> 5u;
    const uint lane = lid & 31u;
    const ulong st_stride = ulong(H) * ulong(dv) * ulong(DK);
    const ulong N_tot = ulong(H) * ulong(nChunks);
    NCWyWsPtrs ws = nc_m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    using TGMat = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using DevMat = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto desc_wkq = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_state = matmul2d_descriptor(
        32, 128, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_wkq, execution_simdgroup> op_wkq;
    matmul2d<desc_state, execution_simdgroups<4>> op_state;

    // Persistent FP32 state S[32, 128] in cooperative-tensor registers across ALL chunks.
    auto acc_S = op_state.template get_destination_cooperative_tensor<TGMat, DevMat, float>();
    const ulong st_base = ulong(read_slot) * st_stride + (ulong(h) * ulong(dv) + ulong(v0)) * ulong(DK);

    float local_mx_s = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
        if (!acc_S.is_valid_element(i)) continue;
        const auto idx = acc_S.get_multidimensional_index(i);
        const ulong off = st_base + ulong(uint(idx[1])) * ulong(DK) + ulong(uint(idx[0]));
        const float sv = STATE_F16
            ? float(reinterpret_cast<const device half *>(state_raw)[off])
            : reinterpret_cast<const device float *>(state_raw)[off];
        acc_S[i] = sv;
        local_mx_s = max(local_mx_s, fabs(sv));
    }
    const float init_sg_mx = simd_max(local_mx_s);
    if (lane == 0u) sRed[sg] = init_sg_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS_tg = TGMat(sS, dextents<int32_t, 2>(128, 32));
    auto acc_wkq = op_wkq.template get_destination_cooperative_tensor<DevMat, TGMat, float>();

    for (uint c = 0u; c < nChunks; ++c) {
        const uint t0 = c * TB;
        if (t0 >= T) break;
        const uint tt = min(TB, T - t0);
        const uint m_eff = tt * HS;
        const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);

        // 1. Stage FP32 acc_S -> half sS[32, 128] with dynamic exponent-safe scale
        const float tg_mx_s = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));
        const float sc_S = (tg_mx_s == 0.0f) ? 0.0f
                         : ((tg_mx_s > 256.0f || (tg_mx_s > 1e-12f && tg_mx_s < 1e-2f)) ? (tg_mx_s * 0.0625f) : 1.0f);
        const float inv_sc_S = (sc_S > 0.0f && sc_S != 1.0f) ? (1.0f / sc_S) : 1.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (!acc_S.is_valid_element(i)) continue;
            const auto idx = acc_S.get_multidimensional_index(i);
            sS[uint(idx[1]) * DK + uint(idx[0])] = half(acc_S[i] * inv_sc_S);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1 (sS ready)

        // 2. NAX Op 1: [Wk_c; Gam_q*Q_c] @ S_cur^T directly from device WkQ_buf -> W_c & QS_c
        auto tWkQ_sg = DevMat(ws.wkq + cid * 8192ul + ulong(sg) * 2048ul, dextents<int32_t, 2>(128, 16));
        op_wkq.run(tWkQ_sg, tS_tg, acc_wkq);

        const float gend = ws.meta[cid * 16ul + 0ul];
        const float sc_U = ws.meta[cid * 16ul + 1ul + ulong(vt)];
        const float sc_W_raw = max(sc_U, sc_S);
        const float sc_W = (sc_W_raw > 0.0f) ? sc_W_raw : 1.0f;
        const float inv_sc_W = (sc_W != 1.0f) ? (1.0f / sc_W) : 1.0f;
        if (lid == 0u) ws.meta[cid * 16ul + 8ul + ulong(vt)] = sc_W;

        if (sg < 3u) {
            device half *uw_blk = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul + ulong(sg) * 512ul;
            threadgroup half *wt_blk = sWT + sg * 512u;
            const uint p_base = sg * 16u;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_wkq.get_capacity(); ++i) {
                if (!acc_wkq.is_valid_element(i)) continue;
                const auto idx = acc_wkq.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]);
                const uint m_loc = uint(idx[1]);
                half w_h = half(0.0f);
                if (p_base + m_loc < m_eff) {
                    const float u_val = float(uw_blk[m_loc * DB + d_loc]) * sc_U;
                    const float w_val = fma(-sc_S, acc_wkq[i], u_val);
                    w_h = half(clamp(w_val * inv_sc_W, -65504.0f, 65504.0f));
                }
                uw_blk[m_loc * DB + d_loc] = w_h; // overwrite U_c -> W_c in-place for Stage 3
                wt_blk[d_loc * 16u + m_loc] = w_h; // stage W^T in SRAM for Op 2
            }
        } else {
            device float *qs_dst = ws.qs + (cid * ulong(n_vt) + ulong(vt)) * 512ul;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < acc_wkq.get_capacity(); ++i) {
                if (!acc_wkq.is_valid_element(i)) continue;
                const auto idx = acc_wkq.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]);
                const uint t_loc = uint(idx[1]);
                qs_dst[t_loc * DB + d_loc] = (t_loc < tt) ? (acc_wkq[i] * sc_S) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2 (sWT ready)

        // 3. NAX Op 2: S_cur = Gamma_end * S_cur + sc_W * (W^T @ K_end) directly from device Kend_buf
        const float s_fac = gend * inv_sc_W;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (acc_S.is_valid_element(i)) acc_S[i] *= s_fac;
        }
        device half *kend_c = ws.kend + cid * 6144ul;
        #pragma clang loop unroll(full)
        for (uint b_blk = 0u; b_blk < 3u; ++b_blk) {
            auto tWT = TGMat(sWT + b_blk * 512u, dextents<int32_t, 2>(16, 32));
            auto tKend = DevMat(kend_c + ulong(b_blk) * 2048ul, dextents<int32_t, 2>(128, 16));
            op_state.run(tWT, tKend, acc_S);
        }

        float nxt_mx = 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (!acc_S.is_valid_element(i)) continue;
            const float sv = (sc_W != 1.0f) ? (acc_S[i] * sc_W) : acc_S[i];
            acc_S[i] = sv;
            nxt_mx = max(nxt_mx, fabs(sv));
        }
        const float nxt_sg_mx = simd_max(nxt_mx);
        if (lane == 0u) sRed[sg] = nxt_sg_mx;

        if (c + 1u < nChunks) threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3
    }

    // Store final persistent state S[32, 128] back to global state_raw
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
        if (!acc_S.is_valid_element(i)) continue;
        const auto idx = acc_S.get_multidimensional_index(i);
        const ulong off = st_base + ulong(uint(idx[1])) * ulong(DK) + ulong(uint(idx[0]));
        if (STATE_F16) {
            reinterpret_cast<device half *>(state_raw)[off] = half(clamp(acc_S[i], -65504.0f, 65504.0f));
        } else {
            reinterpret_cast<device float *>(state_raw)[off] = acc_S[i];
        }
    }
}

kernel void nc_m4_gdp_wy_scan(
    device uchar *ws_raw [[buffer(0)]],
    device uchar *state [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup half sS[32u * 128u];
    alignas(16) threadgroup half sWT[3u * 32u * 16u];
    alignas(16) threadgroup float sRed[16u];
    nc_m4_gdp_wy_scan_impl<false>(ws_raw, state, p, sS, sWT, sRed, tgp, lid);
}

kernel void nc_m4_gdp_wy_scan_f16(
    device uchar *ws_raw [[buffer(0)]],
    device uchar *state [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup half sS[32u * 128u];
    alignas(16) threadgroup half sWT[3u * 32u * 16u];
    alignas(16) threadgroup float sRed[16u];
    nc_m4_gdp_wy_scan_impl<true>(ws_raw, state, p, sS, sWT, sRed, tgp, lid);
}

// ---- Stage 3: 100% Parallel Output Projection Y_c = QS_c + sc_W * (QK_causal_c @ W_c) ----
// buf0: euler_ws, buf1: out (bfloat[T, H, dv])
// u0=T, u1=H, u2=dk(128), u3=dv, u4=hh(3), u5=nChunks
// grid = (H, nChunks, dv / 32), tg = (32, 1, 1) (1 SG, 0 B TG SRAM, 0 barriers!)
kernel void nc_m4_gdp_wy_out(
    device uchar *ws_raw [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]])
{
    constexpr uint TB = 16u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;

    const uint T = p.u[0];
    const uint H = p.u[1];
    const uint dk = p.u[2];
    const uint dv = p.u[3];
    const uint hh = p.u[4];
    const uint nChunks = p.u[5];

    const uint h = tgp.x;
    const uint c = tgp.y;
    const uint vt = tgp.z;
    const uint v0 = vt * DB;
    if (T == 0u || h >= H || c >= nChunks || dk != DK || hh != HS || (dv & (DB - 1u)) != 0u || dv > 128u || v0 >= dv) return;

    const uint t0 = c * TB;
    if (t0 >= T) return;
    const uint tt = min(TB, T - t0);
    const uint n_vt = dv >> 5u;

    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    NCWyWsPtrs ws = nc_m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    using DevMat = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc_y = matmul2d_descriptor(
        16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_y, execution_simdgroup> op_y;

    auto acc_Y = op_y.template get_destination_cooperative_tensor<DevMat, DevMat, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc_Y.get_capacity(); ++i) {
        if (acc_Y.is_valid_element(i)) acc_Y[i] = 0.0f;
    }

    device half *qk_c = ws.qk + cid * 768ul;
    device half *w_c = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul;
    #pragma clang loop unroll(full)
    for (uint b_blk = 0u; b_blk < 3u; ++b_blk) {
        auto tQK = DevMat(qk_c + ulong(b_blk) * 256ul, dextents<int32_t, 2>(16, 16));
        auto tW = DevMat(w_c + ulong(b_blk) * 512ul, dextents<int32_t, 2>(32, 16));
        op_y.run(tQK, tW, acc_Y);
    }

    const float sc_W = ws.meta[cid * 16ul + 8ul + ulong(vt)];
    const device float *qs_c = ws.qs + (cid * ulong(n_vt) + ulong(vt)) * 512ul;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < acc_Y.get_capacity(); ++i) {
        if (!acc_Y.is_valid_element(i)) continue;
        const auto idx = acc_Y.get_multidimensional_index(i);
        const uint d_loc = uint(idx[0]);
        const uint t_loc = uint(idx[1]);
        if (t_loc < tt) {
            const float yv = fma(sc_W, acc_Y[i], qs_c[t_loc * DB + d_loc]);
            out[(ulong(t0 + t_loc) * ulong(H) + ulong(h)) * ulong(dv) + ulong(v0 + d_loc)] = bfloat(yv);
        }
    }
}

// ---- CLS Stage-1 Telemetry Kernel (Metal 4.0) ----
// Exact 2-pass per-row softmax over vocab V -> 6 LE f32 (24 B/row):
//   out_stats[out_row_off + row] = (nll_bits, entropy_bits, p1, p2, p3, p4)
// buf0: logits (float[M, V]), buf1: targets (uint[>= target_off + M]),
// buf2: out_stats (float[>= (out_row_off + M) * 6])
// u0=M, u1=V, u2=target_off, u3=out_row_off
// grid = (M, 1, 1), tg = (256, 1, 1)
constant float NC_CLS_LOG2E = 1.4426950408889634f;

inline float4 nc_cls_top4_insert(float4 t, float v) {
    if (v > t.w) {
        if (v > t.z) {
            if (v > t.y) {
                if (v > t.x) {
                    t = float4(v, t.x, t.y, t.z);
                } else {
                    t = float4(t.x, v, t.y, t.z);
                }
            } else {
                t = float4(t.x, t.y, v, t.z);
            }
        } else {
            t = float4(t.x, t.y, t.z, v);
        }
    }
    return t;
}

inline float4 nc_cls_top4_merge(float4 a, float4 b) {
    float out[4];
    uint ia = 0u;
    uint ib = 0u;
    #pragma unroll
    for (uint idx = 0u; idx < 4u; ++idx) {
        float va = (ia == 0u) ? a.x : ((ia == 1u) ? a.y : ((ia == 2u) ? a.z : a.w));
        float vb = (ib == 0u) ? b.x : ((ib == 1u) ? b.y : ((ib == 2u) ? b.z : b.w));
        if (va >= vb) {
            out[idx] = va;
            ia++;
        } else {
            out[idx] = vb;
            ib++;
        }
    }
    return float4(out[0], out[1], out[2], out[3]);
}

inline float4 nc_cls_simd_top4_reduce(float4 t) {
    #pragma unroll
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        float4 other = float4(
            simd_shuffle_down(t.x, delta),
            simd_shuffle_down(t.y, delta),
            simd_shuffle_down(t.z, delta),
            simd_shuffle_down(t.w, delta)
        );
        t = nc_cls_top4_merge(t, other);
    }
    return t;
}

inline bool nc_cls_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

inline bool nc_cls_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

kernel void nc_cls_telemetry(
    const device float *logits [[buffer(0)]],
    const device uint *targets [[buffer(1)]],
    device float *out_stats [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    uint row = tgid;
    uint M = p.u[0];
    uint V = p.u[1];
    uint target_off = p.u[2];
    uint out_row_off = p.u[3];
    threadgroup float4 tg_top4[8];
    threadgroup uint tg_nan[8];
    threadgroup float tg_se[8];
    threadgroup float tg_sve[8];
    if (row >= M || V == 0u) return;

    uint simd = lid >> 5u;
    uint lane = lid & 31u;
    const device float *row_logits = logits + ulong(row) * ulong(V);

    // Pass 1: exact row max + tie-preserving top-4 + explicit bitwise NaN scan (fast-math safe).
    float4 top4 = float4(-INFINITY);
    uint local_nan = 0u;
    for (uint j = lid; j < V; j += 256u) {
        float v = row_logits[j];
        if (nc_cls_is_nan(v)) {
            local_nan = 1u;
        } else {
            top4 = nc_cls_top4_insert(top4, v);
        }
    }
    top4 = nc_cls_simd_top4_reduce(top4);
    local_nan = simd_max(local_nan);

    if (lane == 0u) {
        tg_top4[simd] = top4;
        tg_nan[simd] = local_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float4 sg = (lane < 8u) ? tg_top4[lane] : float4(-INFINITY);
        uint nv = (lane < 8u) ? tg_nan[lane] : 0u;
        #pragma unroll
        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            float4 other = float4(
                simd_shuffle_down(sg.x, delta),
                simd_shuffle_down(sg.y, delta),
                simd_shuffle_down(sg.z, delta),
                simd_shuffle_down(sg.w, delta)
            );
            sg = nc_cls_top4_merge(sg, other);
        }
        nv = simd_max(nv);
        if (lane == 0u) {
            tg_top4[0] = sg;
            tg_nan[0] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 global_top4 = tg_top4[0];
    float max_val = global_top4.x;
    if (tg_nan[0] != 0u || !nc_cls_is_finite(max_val)) {
        if (lid == 0u) {
            device float *out = out_stats + ulong(out_row_off + row) * 6ul;
            for (uint k = 0u; k < 6u; ++k) out[k] = 0.0f;
        }
        return;
    }

    // Pass 2: exact sum(exp(v - max)) and sum((v - max) * exp(v - max)) in FP32.
    float local_se = 0.0f;
    float local_sve = 0.0f;
    for (uint j = lid; j < V; j += 256u) {
        float diff = row_logits[j] - max_val;
        float e = metal::precise::exp(diff);
        local_se += e;
        if (e > 0.0f) local_sve += diff * e;
    }
    local_se = simd_sum(local_se);
    local_sve = simd_sum(local_sve);

    if (lane == 0u) {
        tg_se[simd] = local_se;
        tg_sve[simd] = local_sve;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float sum_exp = 0.0f;
        float sum_v_exp = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            sum_exp += tg_se[s];
            sum_v_exp += tg_sve[s];
        }
        bool ok = nc_cls_is_finite(sum_exp) && (sum_exp > 0.0f) && nc_cls_is_finite(sum_v_exp);
        float inv_se = ok ? (1.0f / sum_exp) : 0.0f;
        float log_se = ok ? metal::precise::log(sum_exp) : 0.0f;
        float h_raw = ok ? ((log_se - sum_v_exp * inv_se) * NC_CLS_LOG2E) : 0.0f;
        float h_bits = (ok && nc_cls_is_finite(h_raw)) ? max(0.0f, h_raw) : 0.0f;

        uint target = targets[target_off + row];
        float nll_bits = 0.0f;
        if (target < V && ok) {
            float tl = row_logits[target];
            if (nc_cls_is_finite(tl)) {
                float nll_raw = (max_val + log_se - tl) * NC_CLS_LOG2E;
                if (nc_cls_is_finite(nll_raw)) nll_bits = max(0.0f, nll_raw);
            }
        }

        float p1 = (nc_cls_is_finite(global_top4.x) && ok) ? (metal::precise::exp(global_top4.x - max_val) * inv_se) : 0.0f;
        float p2 = (nc_cls_is_finite(global_top4.y) && ok) ? (metal::precise::exp(global_top4.y - max_val) * inv_se) : 0.0f;
        float p3 = (nc_cls_is_finite(global_top4.z) && ok) ? (metal::precise::exp(global_top4.z - max_val) * inv_se) : 0.0f;
        float p4 = (nc_cls_is_finite(global_top4.w) && ok) ? (metal::precise::exp(global_top4.w - max_val) * inv_se) : 0.0f;

        device float *out = out_stats + ulong(out_row_off + row) * 6ul;
        out[0] = nll_bits;
        out[1] = h_bits;
        out[2] = nc_cls_is_finite(p1) ? p1 : 0.0f;
        out[3] = nc_cls_is_finite(p2) ? p2 : 0.0f;
        out[4] = nc_cls_is_finite(p3) ? p3 : 0.0f;
        out[5] = nc_cls_is_finite(p4) ? p4 : 0.0f;
    }
}
