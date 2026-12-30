#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd8_sum(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd4_sum(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline void t16_k64_store_bf4(device bfloat *x_t16, uint r, uint col, bfloat4 ob) {
    const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | (r >> 1);
    const uint64_t base = (uint64_t(vec_idx) << 3) | uint64_t(r & 1u);
    x_t16[base + 0u] = ob.x;
    x_t16[base + 2u] = ob.y;
    x_t16[base + 4u] = ob.z;
    x_t16[base + 6u] = ob.w;
}

struct MGParams {
    uint u[16];
};

inline uint mg_untag_pos(uint tagged) { return tagged & 0x00FFFFFFu; }

// Unified tile-planar linear descriptor (32 bytes):
//   wp:    [N/32, K/256, 32, 128B] (4096B/tile)
//   wso:   gs=256 -> [N/32, K/256, 32] half2{sc, sc*off}
//          gs=64  -> [N/32, K/256, 4, 32] half2{sc, sc*off}
//   flags: bit 0 = 1 if gs=64, 0 if gs=256
struct MGLinearDesc {
    device const uchar *wp;
    device const half2 *wso;
    uint64_t flags;
    uint N;
    uint K;
};

struct MGKvDesc {
    device bfloat *kc;
    device bfloat *vc;
    uint is_sliding;
    uint pad;
};

// ============================================================================
// 1. Metal 4.0 Direct Device-Tensor BF16 GEMM (0 TG mem, 0 barriers!)
//    Includes deterministic split_arrive_last (SAL) for draft kernel_projection!
// ============================================================================
template <int BM, int TN, int SG>
kernel void mg_m4_bf16_gemm_impl(
    device const bfloat *X [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device float        *Y [[buffer(2)]],
    constant MGParams   &p [[buffer(11)]],
    uint2 gid              [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint apply_softcap = p.u[3];
    const float mult = as_type<float>(p.u[4]);
    const float softcap = as_type<float>(p.u[5]);

    const int n0 = int(gid.x) * TN;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const int M_ext = ((M + BM - 1) / BM) * BM;
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        BM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + BM <= M) && (n0 + TN <= N);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        float v = acc[i];
        if (apply_softcap != 0u) {
            v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
        }
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = v;
    }
}

template [[host_name("mg_m4_bf16_gemm_m8")]]
kernel void mg_m4_bf16_gemm_impl<8, 32, 1>(
    device const bfloat *, device const bfloat *, device float *, constant MGParams &, uint2);

template [[host_name("mg_m4_bf16_gemm_m16")]]
kernel void mg_m4_bf16_gemm_impl<16, 64, 4>(
    device const bfloat *, device const bfloat *, device float *, constant MGParams &, uint2);

template [[host_name("mg_m4_bf16_gemm_m32")]]
kernel void mg_m4_bf16_gemm_impl<32, 64, 4>(
    device const bfloat *, device const bfloat *, device float *, constant MGParams &, uint2);

// Deterministic SAL Split-K BF16 GEMM for draft kernel_projection [1664, 6656] at M <= 8
kernel void mg_m4_bf16_gemm_sk_m8(
    device const bfloat           *X       [[buffer(0)]],
    device const bfloat           *W       [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint SK = p.u[8];
    const uint sk = gid.z;

    const int n0 = int(gid.x) * 32;
    const int m0 = int(gid.y) * 8;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const uint nBlk = uint(K) >> 6;
    const uint b_chunk = (nBlk + SK - 1u) / SK;
    const uint b_beg = min(sk * b_chunk, nBlk);
    const uint b_end = min(b_beg + b_chunk, nBlk);

    const int M_ext = (M < 8) ? 8 : M;
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)W, dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(
        8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    for (uint b = b_beg; b < b_end; ++b) {
        const int k0 = int(b << 6);
        auto mX = tX.slice(k0, m0);
        auto mW = tW.slice(k0, n0);
        op.run(mX, mW, acc);
    }

    if (SK == 1u) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            const int gn = n0 + idx[0];
            if (gm < M && gn < N) Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = acc[i];
        }
        return;
    }

    const uint n_tiles = (uint(N) + 31u) >> 5;
    const uint tile_id = gid.y * n_tiles + gid.x;
    constexpr uint64_t TILE_ELEMS = 256ull;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        const int gn = n0 + idx[0];
        if (gm < M && gn < N) {
            const uint64_t elem = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = sum;
        }
    }
}

// ============================================================================
// 2. Unified Tile-Planar C2c Q4 GEMM (gs=256) with Deterministic SAL
//    wp_tiled:  [N/32, K/256, 32, 128B] (4096B/tile, strides={1, 256})
//    wso_tiled: [N/32, K/256, 32] half2{sc, sc*off}
//    Supports SK==1 direct store AND SK>1 deterministic split_arrive_last + inline softcap!
// ============================================================================
template <int BM, int SG>
kernel void mg_m4_q4_gemm_sal_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso = d.wso + tidx * 32ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            auto mX = tX.slice(int(g << 8), m0);
            op.run(mX, tW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                const int ln = acc_g.get_multidimensional_index(i)[0];
                const float2 so = float2(tile_wso[ln]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        const bool inside_m = (m0 + BM <= M);
        if (inside_m) {
            for (uint g = g_beg; g < g_end; ++g) {
                const uint64_t tidx = nt_g_base + uint64_t(g);
                device const uchar *tile_wp = d.wp + tidx * 4096ull;
                device const half2 *tile_wso = d.wso + tidx * 32ull;
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                auto mX = tX.slice(int(g << 8), m0);
                op.run(mX, tW, acc_g);
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                    const float2 so = float2(tile_wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        } else {
            for (uint g = g_beg; g < g_end; ++g) {
                const uint64_t tidx = nt_g_base + uint64_t(g);
                device const uchar *tile_wp = d.wp + tidx * 4096ull;
                device const half2 *tile_wso = d.wso + tidx * 32ull;
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                auto mX = tX.slice(int(g << 8), m0);
                op.run(mX, tW, acc_g);
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                    const float2 so = float2(tile_wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            const int gn = n0 + idx[0];
            if (gm < M && gn < N) {
                float v = tot[i];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = v;
            }
        }
        return;
    }

    const uint n_tiles = uint(N) >> 5;
    const uint tile_id = gid.y * n_tiles + nt;
    constexpr uint64_t TILE_ELEMS = uint64_t(BM * 32);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        const int gn = n0 + idx[0];
        if (gm < M && gn < N) {
            const uint64_t elem = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = sum;
        }
    }
}

template [[host_name("mg_m4_q4_gemm_sal_m8_sg1")]]
kernel void mg_m4_q4_gemm_sal_impl<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gemm_sal_m8_sg2")]]
kernel void mg_m4_q4_gemm_sal_impl<8, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gemm_sal_m16")]]
kernel void mg_m4_q4_gemm_sal_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

// Prefill single Q4 GEMM on wp_tiled (SK=1, BM=32 or BM=64, TN=32, SG=4)
// p.u[7] = G_w (optional weight K-group stride for partial-K hybrid down_proj)
template <int BM>
kernel void mg_m4_q4_gemm_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = (BM * 32) / 128;
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);
    const bool inside_m = (m0 + BM <= M);

    if constexpr (BM == 64) {
        if (inside_m) {
            const auto idx0 = acc_g.get_multidimensional_index(uint16_t(0));
            const uint c0 = uint(idx0[0]);
            const uint r0 = uint(idx0[1]);
            device const float *xs = x_sum + uint64_t(m0 + int(r0)) * uint64_t(G);
            const uint g16 = G * 16u, g32 = G * 32u, g48 = G * 48u;
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                device const half2 *wso = d.wso + tidx * 32ull;
                const float2 s0 = float2(wso[c0 +  0u]), s1 = float2(wso[c0 +  1u]);
                const float2 s2 = float2(wso[c0 + 16u]), s3 = float2(wso[c0 + 17u]);
                const float x0 = xs[g], x1 = xs[g + g16], x2 = xs[g + g32], x3 = xs[g + g48];
                tot[ 0] = fma(s0.y, x0, fma(s0.x, acc_g[ 0], tot[ 0]));
                tot[ 1] = fma(s1.y, x0, fma(s1.x, acc_g[ 1], tot[ 1]));
                tot[ 2] = fma(s2.y, x0, fma(s2.x, acc_g[ 2], tot[ 2]));
                tot[ 3] = fma(s3.y, x0, fma(s3.x, acc_g[ 3], tot[ 3]));
                tot[ 4] = fma(s0.y, x1, fma(s0.x, acc_g[ 4], tot[ 4]));
                tot[ 5] = fma(s1.y, x1, fma(s1.x, acc_g[ 5], tot[ 5]));
                tot[ 6] = fma(s2.y, x1, fma(s2.x, acc_g[ 6], tot[ 6]));
                tot[ 7] = fma(s3.y, x1, fma(s3.x, acc_g[ 7], tot[ 7]));
                tot[ 8] = fma(s0.y, x2, fma(s0.x, acc_g[ 8], tot[ 8]));
                tot[ 9] = fma(s1.y, x2, fma(s1.x, acc_g[ 9], tot[ 9]));
                tot[10] = fma(s2.y, x2, fma(s2.x, acc_g[10], tot[10]));
                tot[11] = fma(s3.y, x2, fma(s3.x, acc_g[11], tot[11]));
                tot[12] = fma(s0.y, x3, fma(s0.x, acc_g[12], tot[12]));
                tot[13] = fma(s1.y, x3, fma(s1.x, acc_g[13], tot[13]));
                tot[14] = fma(s2.y, x3, fma(s2.x, acc_g[14], tot[14]));
                tot[15] = fma(s3.y, x3, fma(s3.x, acc_g[15], tot[15]));
            }
        } else {
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                device const half2 *wso = d.wso + tidx * 32ull;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                    const float2 so = float2(wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    } else if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float2 so = float2(wso[idx[0]]);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 so = float2(wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        float v = tot[i];
        if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = v;
    }
}

template [[host_name("mg_m4_q4_gemm_m32")]]
kernel void mg_m4_q4_gemm_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gemm_m64")]]
kernel void mg_m4_q4_gemm_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

// ============================================================================
// 3. Unified Tile-Planar Fused Multi-Projection Q4 GEMM (gs=256)
//    - Verify (M=2..8, M=9..16): Deterministic SAL writing directly to Y0..Y3!
//    - Prefill (M >= 17): m32 / m64 <BM, 32, 4>
// ============================================================================
template <int BM, int SG>
kernel void mg_m4_q4_multi_sal_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;

    const int m0 = int(gid.y) * BM;
    if (m0 >= M || sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    const uint t3 = (n_projs > 3u) ? (descs[desc_base + 3u].N >> 5) : 0u;
    const uint t_tot = t0 + t1 + t2 + t3;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; nt = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso = d.wso + tidx * 32ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            auto mX = tX.slice(int(g << 8), m0);
            op.run(mX, tW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                const int ln = acc_g.get_multidimensional_index(i)[0];
                const float2 so = float2(tile_wso[ln]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso = d.wso + tidx * 32ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            auto mX = tX.slice(int(g << 8), m0);
            op.run(mX, tW, acc_g);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 so = float2(tile_wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (gm < M) Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
        }
        return;
    }

    const uint tile_id = gid.y * t_tot + gid.x;
    constexpr uint64_t TILE_ELEMS = uint64_t(BM * 32);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) {
            const uint64_t elem = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = sum;
        }
    }
}

template [[host_name("mg_m4_q4_multi_sal_m8")]]
kernel void mg_m4_q4_multi_sal_impl<8, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_multi_sal_m16")]]
kernel void mg_m4_q4_multi_sal_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

// Prefill fused multi-projection on wp_tiled (<BM, 32, 4>, 0 TG barriers!)
template <int BM>
kernel void mg_m4_q4_multi_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    device const float        *x_sum [[buffer(6)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint gx = gid.x;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gx < t0) {
        proj_i = 0u; nt = gx; Y_ptr = Y0;
    } else if (gx < t0 + t1) {
        proj_i = 1u; nt = gx - t0; Y_ptr = Y1;
    } else if (gx < t0 + t1 + t2) {
        proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = (BM * 32) / 128;
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool inside_m = (m0 + BM <= M);

    if constexpr (BM == 64) {
        if (inside_m) {
            const auto idx0 = acc_g.get_multidimensional_index(uint16_t(0));
            const uint c0 = uint(idx0[0]);
            const uint r0 = uint(idx0[1]);
            device const float *xs = x_sum + uint64_t(m0 + int(r0)) * uint64_t(G);
            const uint g16 = G * 16u, g32 = G * 32u, g48 = G * 48u;
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                device const half2 *wso = d.wso + tidx * 32ull;
                const float2 s0 = float2(wso[c0 +  0u]), s1 = float2(wso[c0 +  1u]);
                const float2 s2 = float2(wso[c0 + 16u]), s3 = float2(wso[c0 + 17u]);
                const float x0 = xs[g], x1 = xs[g + g16], x2 = xs[g + g32], x3 = xs[g + g48];
                tot[ 0] = fma(s0.y, x0, fma(s0.x, acc_g[ 0], tot[ 0]));
                tot[ 1] = fma(s1.y, x0, fma(s1.x, acc_g[ 1], tot[ 1]));
                tot[ 2] = fma(s2.y, x0, fma(s2.x, acc_g[ 2], tot[ 2]));
                tot[ 3] = fma(s3.y, x0, fma(s3.x, acc_g[ 3], tot[ 3]));
                tot[ 4] = fma(s0.y, x1, fma(s0.x, acc_g[ 4], tot[ 4]));
                tot[ 5] = fma(s1.y, x1, fma(s1.x, acc_g[ 5], tot[ 5]));
                tot[ 6] = fma(s2.y, x1, fma(s2.x, acc_g[ 6], tot[ 6]));
                tot[ 7] = fma(s3.y, x1, fma(s3.x, acc_g[ 7], tot[ 7]));
                tot[ 8] = fma(s0.y, x2, fma(s0.x, acc_g[ 8], tot[ 8]));
                tot[ 9] = fma(s1.y, x2, fma(s1.x, acc_g[ 9], tot[ 9]));
                tot[10] = fma(s2.y, x2, fma(s2.x, acc_g[10], tot[10]));
                tot[11] = fma(s3.y, x2, fma(s3.x, acc_g[11], tot[11]));
                tot[12] = fma(s0.y, x3, fma(s0.x, acc_g[12], tot[12]));
                tot[13] = fma(s1.y, x3, fma(s1.x, acc_g[13], tot[13]));
                tot[14] = fma(s2.y, x3, fma(s2.x, acc_g[14], tot[14]));
                tot[15] = fma(s3.y, x3, fma(s3.x, acc_g[15], tot[15]));
            }
        } else {
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tW, acc_g);
                device const half2 *wso = d.wso + tidx * 32ull;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                    const float2 so = float2(wso[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    } else if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const float2 so = float2(wso[idx[0]]);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 so = float2(wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
    }
}

template [[host_name("mg_m4_q4_multi_m32")]]
kernel void mg_m4_q4_multi_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

template [[host_name("mg_m4_q4_multi_m64")]]
kernel void mg_m4_q4_multi_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

// ============================================================================
// 4. Unified Tile-Planar Fused MLP gate + up + SwiGLU (gs=256)
//    - Verify (M=2..8, M=9..16): 2-pass gu_sk -> mg_splitk_reduce_swiglu (emits inline x_sum!)
//    - Prefill (M >= 17): m32 / m64 <BM, 32, 4> reusing mX across gate & up!
// ============================================================================
template <int BM, int SG>
kernel void mg_m4_q4_gu_sk_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Part  [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint3 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint SK = p.u[4];
    const uint sk = gid.z;

    const int m0 = int(gid.y) * BM;
    if (m0 >= M || sk >= SK) return;

    const uint tN = uint(N) >> 5;
    const uint is_up = (gid.x >= tN) ? 1u : 0u;
    const uint nt = is_up ? (gid.x - tN) : gid.x;
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_base + is_up];
    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                const float2 so = float2(wso[acc_g.get_multidimensional_index(i)[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tW, acc_g);
            device const half2 *wso = d.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 so = float2(wso[idx[0]]);
                tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
            }
        }
    }

    const uint64_t plane = uint64_t(M) * uint64_t(N);
    const uint64_t out_off = (uint64_t(is_up) * uint64_t(SK) + uint64_t(sk)) * plane;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) Part[out_off + uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
    }
}

template [[host_name("mg_m4_q4_gu_sk_m8")]]
kernel void mg_m4_q4_gu_sk_impl<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

template [[host_name("mg_m4_q4_gu_sk_m16")]]
kernel void mg_m4_q4_gu_sk_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

// Prefill fused gate + up + SwiGLU on wp_tiled (<BM, 32, 4>, 0 TG mem, 0 barriers!)
template <int BM>
kernel void mg_m4_q4_gate_up_swiglu_pf_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    device const float        *x_sum    [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = (BM * 32) / 128;
    float tg[CAP], tu[CAP];
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    const bool inside_m = (m0 + BM <= M);

    if constexpr (BM == 64) {
        if (inside_m) {
            const auto idx0 = acc.get_multidimensional_index(uint16_t(0));
            const uint c0 = uint(idx0[0]);
            const uint r0 = uint(idx0[1]);
            device const float *xs = x_sum + uint64_t(m0 + int(r0)) * uint64_t(G);
            const uint g16 = G * 16u, g32 = G * 32u, g48 = G * 48u;
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                const float x0 = xs[g], x1 = xs[g + g16], x2 = xs[g + g32], x3 = xs[g + g48];
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                device const half2 *wsog = dg.wso + tidx * 32ull;
                const float2 s0 = float2(wsog[c0 +  0u]), s1 = float2(wsog[c0 +  1u]);
                const float2 s2 = float2(wsog[c0 + 16u]), s3 = float2(wsog[c0 + 17u]);
                tg[ 0] = fma(s0.y, x0, fma(s0.x, acc[ 0], tg[ 0]));
                tg[ 1] = fma(s1.y, x0, fma(s1.x, acc[ 1], tg[ 1]));
                tg[ 2] = fma(s2.y, x0, fma(s2.x, acc[ 2], tg[ 2]));
                tg[ 3] = fma(s3.y, x0, fma(s3.x, acc[ 3], tg[ 3]));
                tg[ 4] = fma(s0.y, x1, fma(s0.x, acc[ 4], tg[ 4]));
                tg[ 5] = fma(s1.y, x1, fma(s1.x, acc[ 5], tg[ 5]));
                tg[ 6] = fma(s2.y, x1, fma(s2.x, acc[ 6], tg[ 6]));
                tg[ 7] = fma(s3.y, x1, fma(s3.x, acc[ 7], tg[ 7]));
                tg[ 8] = fma(s0.y, x2, fma(s0.x, acc[ 8], tg[ 8]));
                tg[ 9] = fma(s1.y, x2, fma(s1.x, acc[ 9], tg[ 9]));
                tg[10] = fma(s2.y, x2, fma(s2.x, acc[10], tg[10]));
                tg[11] = fma(s3.y, x2, fma(s3.x, acc[11], tg[11]));
                tg[12] = fma(s0.y, x3, fma(s0.x, acc[12], tg[12]));
                tg[13] = fma(s1.y, x3, fma(s1.x, acc[13], tg[13]));
                tg[14] = fma(s2.y, x3, fma(s2.x, acc[14], tg[14]));
                tg[15] = fma(s3.y, x3, fma(s3.x, acc[15], tg[15]));
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                device const half2 *wsou = du.wso + tidx * 32ull;
                const float2 u0 = float2(wsou[c0 +  0u]), u1 = float2(wsou[c0 +  1u]);
                const float2 u2 = float2(wsou[c0 + 16u]), u3 = float2(wsou[c0 + 17u]);
                tu[ 0] = fma(u0.y, x0, fma(u0.x, acc[ 0], tu[ 0]));
                tu[ 1] = fma(u1.y, x0, fma(u1.x, acc[ 1], tu[ 1]));
                tu[ 2] = fma(u2.y, x0, fma(u2.x, acc[ 2], tu[ 2]));
                tu[ 3] = fma(u3.y, x0, fma(u3.x, acc[ 3], tu[ 3]));
                tu[ 4] = fma(u0.y, x1, fma(u0.x, acc[ 4], tu[ 4]));
                tu[ 5] = fma(u1.y, x1, fma(u1.x, acc[ 5], tu[ 5]));
                tu[ 6] = fma(u2.y, x1, fma(u2.x, acc[ 6], tu[ 6]));
                tu[ 7] = fma(u3.y, x1, fma(u3.x, acc[ 7], tu[ 7]));
                tu[ 8] = fma(u0.y, x2, fma(u0.x, acc[ 8], tu[ 8]));
                tu[ 9] = fma(u1.y, x2, fma(u1.x, acc[ 9], tu[ 9]));
                tu[10] = fma(u2.y, x2, fma(u2.x, acc[10], tu[10]));
                tu[11] = fma(u3.y, x2, fma(u3.x, acc[11], tu[11]));
                tu[12] = fma(u0.y, x3, fma(u0.x, acc[12], tu[12]));
                tu[13] = fma(u1.y, x3, fma(u1.x, acc[13], tu[13]));
                tu[14] = fma(u2.y, x3, fma(u2.x, acc[14], tu[14]));
                tu[15] = fma(u3.y, x3, fma(u3.x, acc[15], tu[15]));
            }
        } else {
            for (uint g = 0u; g < G; ++g) {
                const uint64_t tidx = nt_g + uint64_t(g);
                auto mX = tX.slice(int(g << 8), m0);
                auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWg, acc);
                device const half2 *wsog = dg.wso + tidx * 32ull;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                    const float2 sog = float2(wsog[idx[0]]);
                    tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
                }
                auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
                op.run(mX, tWu, acc);
                device const half2 *wsou = du.wso + tidx * 32ull;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc.is_valid_element(i)) continue;
                    auto idx = acc.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                    const float2 sou = float2(wsou[idx[0]]);
                    tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
                }
            }
        }
    } else if (inside_m) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWg, acc);
            device const half2 *wsog = dg.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                const float2 sog = float2(wsog[idx[0]]);
                tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
            }
            auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWu, acc);
            device const half2 *wsou = du.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const float xs = x_sum[uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g)];
                const float2 sou = float2(wsou[idx[0]]);
                tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            auto mX = tX.slice(int(g << 8), m0);
            auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWg, acc);
            device const half2 *wsog = dg.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 sog = float2(wsog[idx[0]]);
                tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
            }
            auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            op.run(mX, tWu, acc);
            device const half2 *wsou = du.wso + tidx * 32ull;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum[uint64_t(gm) * uint64_t(G) + uint64_t(g)] : 0.0f;
                const float2 sou = float2(wsou[idx[0]]);
                tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        const float gv = tg[i];
        out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] =
            bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * tu[i]);
    }
}

template [[host_name("mg_m4_q4_gate_up_swiglu_m32")]]
kernel void mg_m4_q4_gate_up_swiglu_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gate_up_swiglu_m64")]]
kernel void mg_m4_q4_gate_up_swiglu_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

// ============================================================================
// 5. Draft BF16 -> gs=64 Sub-Slice Kernels (gs64_sub on wp_tiled + [N/32, K/256, 4, 32] wso)
//    Winning layout from Step 2: tW.slice(s<<6, 0) + 4 x_sum64 sums per 256-group!
// ============================================================================
template <int BM, int SG>
kernel void mg_m4_q4_gs64_gemm_sal_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device const float            *x_sum64 [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const uint G64 = G << 2;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum64 + uint64_t((gm < M) ? gm : 0) * uint64_t(G64);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                const float xs = xs_row[(g << 2) + s];
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    const float2 so = float2(wso_s[acc_g.get_multidimensional_index(i)[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum64[uint64_t(gm) * uint64_t(G64) + uint64_t((g << 2) + s)] : 0.0f;
                    const float2 so = float2(wso_s[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (gm < M) {
                float v = tot[i];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = v;
            }
        }
        return;
    }

    const uint n_tiles = uint(N) >> 5;
    const uint tile_id = gid.y * n_tiles + nt;
    constexpr uint64_t TILE_ELEMS = uint64_t(BM * 32);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) {
            const uint64_t elem = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = sum;
        }
    }
}

template [[host_name("mg_m4_q4_gs64_gemm_sal_m8")]]
kernel void mg_m4_q4_gs64_gemm_sal_impl<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_gemm_sal_m16")]]
kernel void mg_m4_q4_gs64_gemm_sal_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_gemm_m32")]]
kernel void mg_m4_q4_gs64_gemm_sal_impl<32, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_gemm_m64")]]
kernel void mg_m4_q4_gs64_gemm_sal_impl<64, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint);

template <int BM, int SG>
kernel void mg_m4_q4_gs64_multi_sal_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum64 [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;

    const int m0 = int(gid.y) * BM;
    if (m0 >= M || sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    const uint t3 = (n_projs > 3u) ? (descs[desc_base + 3u].N >> 5) : 0u;
    const uint t_tot = t0 + t1 + t2 + t3;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; nt = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint G64 = G << 2;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum64 + uint64_t((gm < M) ? gm : 0) * uint64_t(G64);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                const float xs = xs_row[(g << 2) + s];
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    const float2 so = float2(wso_s[acc_g.get_multidimensional_index(i)[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum64[uint64_t(gm) * uint64_t(G64) + uint64_t((g << 2) + s)] : 0.0f;
                    const float2 so = float2(wso_s[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (gm < M) Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
        }
        return;
    }

    const uint tile_id = gid.y * t_tot + gid.x;
    constexpr uint64_t TILE_ELEMS = uint64_t(BM * 32);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) {
            const uint64_t elem = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = sum;
        }
    }
}

template [[host_name("mg_m4_q4_gs64_multi_sal_m8")]]
kernel void mg_m4_q4_gs64_multi_sal_impl<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_multi_sal_m16")]]
kernel void mg_m4_q4_gs64_multi_sal_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_multi_m32")]]
kernel void mg_m4_q4_gs64_multi_sal_impl<32, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

template [[host_name("mg_m4_q4_gs64_multi_m64")]]
kernel void mg_m4_q4_gs64_multi_sal_impl<64, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, device coherent(device) float *,
    device atomic_uint *, constant MGParams &, uint3, uint);

template <int BM, int SG>
kernel void mg_m4_q4_gs64_gu_sk_impl(
    device const bfloat       *X       [[buffer(0)]],
    device const MGLinearDesc *descs   [[buffer(1)]],
    device float              *Part    [[buffer(2)]],
    device const float        *x_sum64 [[buffer(3)]],
    constant MGParams         &p       [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];
    const uint SK = p.u[4];
    const uint sk = gid.z;

    const int m0 = int(gid.y) * BM;
    if (m0 >= M || sk >= SK) return;

    const uint tN = uint(N) >> 5;
    const uint is_up = (gid.x >= tN) ? 1u : 0u;
    const uint nt = is_up ? (gid.x - tN) : gid.x;
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_base + is_up];
    const uint G = uint(K) >> 8;
    const uint G64 = G << 2;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    // Metal 4 Apple10 NAX hardware allocates a 16-row cooperative tensor even for BM=8 (cols 16..31 live at i>=CAP/2).
    constexpr uint16_t CAP = ((BM < 16 ? 16 : BM) * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    if constexpr (BM == 8) {
        const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
        device const float *xs_row = x_sum64 + uint64_t((gm < M) ? gm : 0) * uint64_t(G64);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                const float xs = xs_row[(g << 2) + s];
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    const float2 so = float2(wso_s[acc_g.get_multidimensional_index(i)[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uchar *tile_wp = d.wp + tidx * 4096ull;
            device const half2 *tile_wso4 = d.wso + tidx * 128ull;
            auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                (device uchar *)tile_wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
                auto mW = tW.slice(int(s << 6), 0);
                op.run(mX, mW, acc_g);
                device const half2 *wso_s = tile_wso4 + s * 32u;
                for (uint16_t i = 0; i < cap; ++i) {
                    if (!acc_g.is_valid_element(i)) continue;
                    auto idx = acc_g.get_multidimensional_index(i);
                    const int gm = m0 + idx[1];
                    const float xs = (gm < M) ? x_sum64[uint64_t(gm) * uint64_t(G64) + uint64_t((g << 2) + s)] : 0.0f;
                    const float2 so = float2(wso_s[idx[0]]);
                    tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
                }
            }
        }
    }

    const uint64_t plane = uint64_t(M) * uint64_t(N);
    const uint64_t out_off = (uint64_t(is_up) * uint64_t(SK) + uint64_t(sk)) * plane;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) Part[out_off + uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
    }
}

template [[host_name("mg_m4_q4_gs64_gu_sk_m8")]]
kernel void mg_m4_q4_gs64_gu_sk_impl<8, 1>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

template [[host_name("mg_m4_q4_gs64_gu_sk_m16")]]
kernel void mg_m4_q4_gs64_gu_sk_impl<16, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

// Prefill fused gate + up + SwiGLU for gs=64 affine Q4 (wp_tiled + wso_gs64 [N/32, K/256, 4, 32])
template <int BM>
kernel void mg_m4_q4_gs64_gate_up_swiglu_pf_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    device const float        *x_sum64  [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const uint G64 = G << 2;
    const int M_ext = ((M + BM - 1) / BM) * BM;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = (BM * 32) / 128;
    float tg[CAP], tu[CAP];
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    for (uint g = 0u; g < G; ++g) {
        const uint64_t tidx = nt_g + uint64_t(g);
        auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        device const half2 *wsog4 = dg.wso + tidx * 128ull;
        device const half2 *wsou4 = du.wso + tidx * 128ull;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            auto mX = tX.slice(int((g << 8) + (s << 6)), m0);
            auto mWg = tWg.slice(int(s << 6), 0);
            op.run(mX, mWg, acc);
            device const half2 *wsog = wsog4 + s * 32u;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum64[uint64_t(gm) * uint64_t(G64) + uint64_t((g << 2) + s)] : 0.0f;
                const float2 sog = float2(wsog[idx[0]]);
                tg[i] = fma(sog.y, xs, fma(sog.x, acc[i], tg[i]));
            }
            auto mWu = tWu.slice(int(s << 6), 0);
            op.run(mX, mWu, acc);
            device const half2 *wsou = wsou4 + s * 32u;
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int gm = m0 + idx[1];
                const float xs = (gm < M) ? x_sum64[uint64_t(gm) * uint64_t(G64) + uint64_t((g << 2) + s)] : 0.0f;
                const float2 sou = float2(wsou[idx[0]]);
                tu[i] = fma(sou.y, xs, fma(sou.x, acc[i], tu[i]));
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (gm < M) {
            const float gv = tg[i];
            out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] =
                bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * tu[i]);
        }
    }
}

template [[host_name("mg_m4_q4_gs64_gate_up_swiglu_m32")]]
kernel void mg_m4_q4_gs64_gate_up_swiglu_pf_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gs64_gate_up_swiglu_m64")]]
kernel void mg_m4_q4_gs64_gate_up_swiglu_pf_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);


// ============================================================================
// 6. Climb 6 Part B: Register-Direct 8x8x8 MMA Q4 Kernels (CandC bf_u2_n64)
//    ZERO TG staging, ZERO K-loop barriers, exact unchanged wp_tiled uint2!
// ============================================================================
namespace sgmatrix {
struct Lane {
    ushort fm;
    ushort fn;
};

__attribute__((always_inline)) inline Lane lane_map(uint lane) {
    const uint qid = lane >> 2;
    Lane l;
    l.fm = ushort((qid & 4u) | ((lane >> 1) & 3u));
    l.fn = ushort(((qid & 2u) << 1) | ((lane & 1u) << 1));
    return l;
}

template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

template <typename T>
__attribute__((always_inline)) inline void mma_acc(thread float2 &c, vec<T, 2> a, vec<T, 2> b) {
    simdgroup_matrix<T, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C, D;
    te(A) = a;
    te(B) = b;
    te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = te(D);
}
} // namespace sgmatrix

__attribute__((always_inline)) inline uint4 quant_nibble_pairs(uint w) {
    return (uint4(w) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
}

__attribute__((always_inline)) inline bfloat2 unpack_pair_bf(uint pair_u32) {
    return as_type<bfloat2>(pair_u32 | 0x43004300u); // exact bfloat(128 + q)
}

// Register-direct K-loop on wp_tiled uint2 (64-K coalesced, gs=256 & gs=64)
template <uint NF, uint IS_GS64>
__attribute__((always_inline)) inline void run_reg_mma_kloop_u2(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 2u) ? (K >> 5) : ((IS_GS64 || xsum_s64 != 0u) ? (K >> 6) : G);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) acc[nf] = float2(0.0f);
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);

    device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(wp);
    device const uint2 *pW[NF];
    device const half2 *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u2 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr_nf[nf]);
    }

    uint2 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

    for (uint g = g0; g < g1; ++g) {
        if constexpr (IS_GS64 == 0u) {
            // Hoist x_sum (direct or 4-way/8-way sum) and wso loads ahead of 32 MMA instructions!
            float2 sum256;
            if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 s0 = a0 + b0;
                const float4 s1 = a1 + b1;
                sum256 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
            } else if (xsum_s64 != 0u) {
                const float4 v0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 v1 = reinterpret_cast<device const float4 *>(xs1)[g];
                sum256 = float2(((v0.x + v0.y) + v0.z) + v0.w, ((v1.x + v1.y) + v1.z) + v1.w);
            } else {
                sum256 = float2(xs0[g], xs1[g]);
            }
            float2 so_nf[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = float2(*pWso[nf]);
                pWso[nf] += 32u;
            }
            float2 dot_acc[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) dot_acc[nf] = float2(0.0f);

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        nxt[nf] = pW[nf][(sub + 1u) * 4u];
                    }
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        pW[nf] += 512u;
                        nxt[nf] = *pW[nf];
                    }
                }
                {
                    const vec<bfloat, 8> bq0 = xt[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.w), b0[3]);
                    }
                }
                {
                    const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.w), b1[3]);
                    }
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const float2 raw_dot = fma(-128.0f, sum256, dot_acc[nf]);
                acc[nf] = fma(sum256, so_nf[nf].y, fma(raw_dot, so_nf[nf].x, acc[nf]));
            }
        } else {
            float2 sums64[4];
            if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                sums64[0] = float2(a0.x + a0.y, a1.x + a1.y);
                sums64[1] = float2(a0.z + a0.w, a1.z + a1.w);
                sums64[2] = float2(b0.x + b0.y, b1.x + b1.y);
                sums64[3] = float2(b0.z + b0.w, b1.z + b1.w);
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                sums64[0] = float2(vx0.x, vx1.x);
                sums64[1] = float2(vx0.y, vx1.y);
                sums64[2] = float2(vx0.z, vx1.z);
                sums64[3] = float2(vx0.w, vx1.w);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        nxt[nf] = pW[nf][(sub + 1u) * 4u];
                    }
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        pW[nf] += 512u;
                        nxt[nf] = *pW[nf];
                    }
                }
                float2 so_nf[NF];
                float2 dot_acc[NF];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    so_nf[nf] = float2(pWso[nf][sub * 32u]);
                    dot_acc[nf] = float2(0.0f);
                }
                {
                    const vec<bfloat, 8> bq0 = xt[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.w), b0[3]);
                    }
                }
                {
                    const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.w), b1[3]);
                    }
                }
                const float2 sum64 = sums64[sub];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const float2 raw_dot = fma(-128.0f, sum64, dot_acc[nf]);
                    acc[nf] = fma(sum64, so_nf[nf].y, fma(raw_dot, so_nf[nf].x, acc[nf]));
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
        }
    }
}

template <uint NF, uint COLS_TG>
__attribute__((always_inline)) inline bool sal_reduce_f32(
    thread float2 (&acc)[NF],
    device coherent(device) float *PartSal,
    device atomic_uint            *locks,
    uint tile_id,
    uint SK,
    uint sk,
    uint tid,
    uint sg,
    uint fm,
    uint fn,
    threadgroup uint *arrival)
{
    (void)sg; (void)fm; (void)fn;
    if (SK <= 1u) return true;
    // Climb 8B: 100% coalesced float2 lane-order PartSal layout (128 threads * NF * float2 = COLS_TG * 8 floats)
    constexpr uint64_t TILE_V2 = 128ull * uint64_t(NF);
    device coherent(device) float2 *PartSal2 = reinterpret_cast<device coherent(device) float2 *>(PartSal);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_V2;
    const uint64_t my_base = tile_base + uint64_t(sk) * TILE_V2;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        PartSal2[my_base + uint64_t(nf) * 128ull + uint64_t(tid)] = acc[nf];
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
        }
        *arrival = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != SK - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        float2 tot = float2(0.0f);
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                if (s == sk) {
                    tot = tot + acc[nf];
                } else {
                    const uint64_t sb = tile_base + uint64_t(s) * TILE_V2;
                    tot = tot + PartSal2[sb + uint64_t(nf) * 128ull + uint64_t(tid)];
                }
            }
        }
        acc[nf] = tot;
    }
    return true;
}

// Single-projection CandC u2 n64/n32 (with exact softcap + mult for lm_head!)
template <uint IS_GS64, uint NF = 2u>
kernel void candC_single_sal_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint COLS_TG = NF * 32u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc);

    threadgroup uint arrival[1];
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival[0])) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

template [[host_name("candC_bf_u2_n64")]]
kernel void candC_single_sal_impl<0u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_u2_n64")]]
kernel void candC_single_sal_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_u2_n32")]]
kernel void candC_single_sal_impl<1u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

// Multi-projection CandC u2 n64/n32 (parameterized for IS_GS64 & NF; SK is in p.u[4]!)
template <uint IS_GS64, uint NF = 2u>
kernel void candC_multi_sal_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint COLS_TG = NF * 32u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u;
    uint local_n0 = 0u;
    uint acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) {
            pi = i;
            local_n0 = n_glob - acc_n;
            break;
        }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc);

    threadgroup uint arrival[1];
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival[0])) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc[nf].y;
        }
    }
}

template [[host_name("candC_bf_multi_u2_n64")]]
kernel void candC_multi_sal_impl<0u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_multi_u2_n64")]]
kernel void candC_multi_sal_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_multi_u2_n32")]]
kernel void candC_multi_sal_impl<1u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

// Pass-2 up_with_gate: inline SwiGLU + inline x_sum/x_sum64 + inline X_t16_B (buffer(10))!
// Automatically zeroes rows M..7 in BOTH X_t16_B and x_sum_out!
// Climb 8B: Skip dead Out_bf16 DRAM write (M<=8 down_proj reads X_t16_B exclusively, saving 18.2 MB/step!).
template <uint IS_GS64>
kernel void candC_up_swiglu_sal_impl(
    device const vec<bfloat, 8>   *X_t16     [[buffer(0)]],
    device const MGLinearDesc     *descs     [[buffer(1)]],
    device const float            *GateIn    [[buffer(2)]],
    device bfloat                 *Out_bf16  [[buffer(3)]],
    device float                  *x_sum_out [[buffer(4)]],
    device const float            *x_sum_in  [[buffer(5)]],
    device coherent(device) float *PartSal   [[buffer(6)]],
    device atomic_uint            *locks     [[buffer(7)]],
    device coherent(device) float *PartXs    [[buffer(8)]],
    device atomic_uint            *locks2    [[buffer(9)]],
    device bfloat2                *X_t16_out [[buffer(10)]],
    constant MGParams             &p         [[buffer(11)]],
    uint3 gid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint sg                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    (void)Out_bf16;
    constexpr uint NF = 2u;
    constexpr uint COLS_TG = 64u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum_in, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc);

    threadgroup uint arrival[1];
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival[0])) return;

    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            bfloat v0 = bfloat(0.0f);
            bfloat v1 = bfloat(0.0f);
            if (fn < M) {
                const uint64_t idx0 = uint64_t(fn) * uint64_t(N) + uint64_t(col);
                const float g = GateIn[idx0];
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc[nf].x);
                s0 += float(v0);
            }
            if (fn + 1u < M) {
                const uint64_t idx1 = uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col);
                const float g = GateIn[idx1];
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc[nf].y);
                s1 += float(v1);
            }
            // Write BOTH rows (fn, fn+1) as bfloat2 into X_t16_B (zeroes rows M..7 automatically!)
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
        }
    }

    s0 += simd_shuffle_xor(s0, 2u);
    s0 += simd_shuffle_xor(s0, 4u);
    s0 += simd_shuffle_xor(s0, 16u);
    s1 += simd_shuffle_xor(s1, 2u);
    s1 += simd_shuffle_xor(s1, 4u);
    s1 += simd_shuffle_xor(s1, 16u);

    threadgroup float sg_s[4][8];
    if (fm == 0u) {
        sg_s[sg][fn] = s0;
        sg_s[sg][fn + 1u] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Climb 8B: Always emit 64-col partial x_sum directly (0 PartXs, 0 locks2, 0 mem_device/seq_cst fences!)
    // Consumed directly by gs64 down_proj and summed via 1 float4 L1 load in gs256 down_proj (xsum_s64=1)!
    (void)PartXs;
    (void)locks2;
    const uint G64 = N >> 6;
    if (tid < 8u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G64) + uint64_t(gid.x)] = tot;
    }
}

template [[host_name("candC_bf_up_u2_n64")]]
kernel void candC_up_swiglu_sal_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device const float *,
    device bfloat *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *,
    device coherent(device) float *, device atomic_uint *,
    device bfloat2 *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_up_u2_n64")]]
kernel void candC_up_swiglu_sal_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device const float *,
    device bfloat *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *,
    device coherent(device) float *, device atomic_uint *,
    device bfloat2 *, constant MGParams &, uint3, uint, uint, uint);

// Climb 12: Single-pass Fused Gate + Up + SwiGLU + X_t16_B + 32-col x_sum (NF=1, COLS_TG=32, in-TG KS-way K-split!)
// 1 TG = 1 exact 4KB weight tile (624 TGs, KS=4 -> 9984 SGs, 8KB TG SRAM, 0 PartSal, 0 locks, 0 GateIn, 0 GPU barriers!)
template <uint IS_GS64, uint KS>
kernel void candC_gu_fused_n32_impl(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;

    const uint ks = sg >> 2;
    const uint sg_n = sg & 3u;
    const uint g0 = (ks * G) / KS;
    const uint g1 = ((ks + 1u) * G) / KS;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint nt = gid.x;
    const uint nr = sg_n * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);

    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
        device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
        device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
        device const half2 *pWsoG = d_g.wso + woff0;
        device const half2 *pWsoU = d_u.wso + woff0;
        uint2 cur_g = *pWg;
        uint2 cur_u = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

        for (uint g = g0; g < g1; ++g) {
            if constexpr (IS_GS64 == 0u) {
                const float2 sum256 = float2(xs0[g], xs1[g]);
                const float2 so_g = float2(*pWsoG); pWsoG += 32u;
                const float2 so_u = float2(*pWsoU); pWsoU += 32u;
                float2 dot_g = float2(0.0f);
                float2 dot_u = float2(0.0f);
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.w), b0[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.w), b0[3]);
                    }
                    {
                        const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.w), b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.w), b1[3]);
                    }
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt += 256u;
                const float2 rg = fma(-128.0f, sum256, dot_g);
                acc_g = fma(sum256, so_g.y, fma(rg, so_g.x, acc_g));
                const float2 ru = fma(-128.0f, sum256, dot_u);
                acc_u = fma(sum256, so_u.y, fma(ru, so_u.x, acc_u));
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float2 sums64[4] = {
                    float2(vx0.x, vx1.x), float2(vx0.y, vx1.y),
                    float2(vx0.z, vx1.z), float2(vx0.w, vx1.w)
                };
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    const float2 so_g = float2(pWsoG[sub * 32u]);
                    const float2 so_u = float2(pWsoU[sub * 32u]);
                    float2 dot_g = float2(0.0f);
                    float2 dot_u = float2(0.0f);
                    {
                        const vec<bfloat, 8> bq0 = xt[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.w), b0[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.w), b0[3]);
                    }
                    {
                        const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.w), b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.w), b1[3]);
                    }
                    const float2 sum64 = sums64[sub];
                    const float2 rg = fma(-128.0f, sum64, dot_g);
                    acc_g = fma(sum64, so_g.y, fma(rg, so_g.x, acc_g));
                    const float2 ru = fma(-128.0f, sum64, dot_u);
                    acc_u = fma(sum64, so_u.y, fma(ru, so_u.x, acc_u));
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt += 256u;
                pWsoG += 128u;
                pWsoU += 128u;
            }
        }
    }

    threadgroup float4 sRed[KS - 1u][128];
    const uint loc_tid = (sg_n << 5) | lane;
    if (ks > 0u) {
        sRed[ks - 1u][loc_tid] = float4(acc_g.x, acc_g.y, acc_u.x, acc_u.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_s[4][8];
    if (ks == 0u) {
        #pragma unroll
        for (uint k = 1u; k < KS; ++k) {
            const float4 rv = sRed[k - 1u][loc_tid];
            acc_g += rv.xy;
            acc_u += rv.zw;
        }
        float s0 = 0.0f, s1 = 0.0f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f);
            bfloat v1 = bfloat(0.0f);
            if (fn < M) {
                const float g = acc_g.x;
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = acc_g.y;
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.y);
                s1 = float(v1);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
        }

        s0 += simd_shuffle_xor(s0, 2u);
        s0 += simd_shuffle_xor(s0, 4u);
        s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u);
        s1 += simd_shuffle_xor(s1, 4u);
        s1 += simd_shuffle_xor(s1, 16u);

        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 8u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

template [[host_name("candC_bf_gu_fused_n32")]]
kernel void candC_gu_fused_n32_impl<0u, 4u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_gu_fused_n32")]]
kernel void candC_gu_fused_n32_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

// ============================================================================
// 6B. Climb 13B: 2-Slab CandC M=9..16 Register-MMA Q4 Kernels
//     Reads each Q4 weight ONCE from DRAM and unpacks ONCE across both 8-row X_t16 slabs!
// ============================================================================
template <uint NF, uint IS_GS64>
__attribute__((always_inline)) inline void run_reg_mma_kloop_u2_m16(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc0)[NF],
    thread float2 (&acc1)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 2u) ? (K >> 5) : ((IS_GS64 || xsum_s64 != 0u) ? (K >> 6) : G);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) { acc0[nf] = float2(0.0f); acc1[nf] = float2(0.0f); }
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);
    device const float *xs2 = x_sum + uint64_t(fn + 8u) * uint64_t(G_sum);
    device const float *xs3 = x_sum + uint64_t(fn + 9u) * uint64_t(G_sum);

    device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(wp);
    device const uint2 *pW[NF];
    device const half2 *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u2 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr_nf[nf]);
    }

    uint2 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
    device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

    for (uint g = g0; g < g1; ++g) {
        if constexpr (IS_GS64 == 0u) {
            float2 sum256_0, sum256_1;
            if (xsum_s64 == 2u) {
                const float4 s0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u] + reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 s1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u] + reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 s2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u] + reinterpret_cast<device const float4 *>(xs2)[g * 2u + 1u];
                const float4 s3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u] + reinterpret_cast<device const float4 *>(xs3)[g * 2u + 1u];
                sum256_0 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
                sum256_1 = float2(((s2.x + s2.y) + s2.z) + s2.w, ((s3.x + s3.y) + s3.z) + s3.w);
            } else if (xsum_s64 != 0u) {
                const float4 v0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 v1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 v2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 v3 = reinterpret_cast<device const float4 *>(xs3)[g];
                sum256_0 = float2(((v0.x + v0.y) + v0.z) + v0.w, ((v1.x + v1.y) + v1.z) + v1.w);
                sum256_1 = float2(((v2.x + v2.y) + v2.z) + v2.w, ((v3.x + v3.y) + v3.z) + v3.w);
            } else {
                sum256_0 = float2(xs0[g], xs1[g]);
                sum256_1 = float2(xs2[g], xs3[g]);
            }
            float2 so_nf[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = float2(*pWso[nf]);
                pWso[nf] += 32u;
            }
            float2 dot0[NF], dot1[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) { dot0[nf] = float2(0.0f); dot1[nf] = float2(0.0f); }

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                    const bfloat2 w0 = unpack_pair_bf(p0.x);
                    const bfloat2 w1 = unpack_pair_bf(p0.y);
                    const bfloat2 w2 = unpack_pair_bf(p0.z);
                    const bfloat2 w3 = unpack_pair_bf(p0.w);
                    {
                        const vec<bfloat, 8> bq = xt0[sub * 64u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                    }
                    {
                        const vec<bfloat, 8> bq = xt1[sub * 64u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                    }
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                    const bfloat2 w0 = unpack_pair_bf(p1.x);
                    const bfloat2 w1 = unpack_pair_bf(p1.y);
                    const bfloat2 w2 = unpack_pair_bf(p1.z);
                    const bfloat2 w3 = unpack_pair_bf(p1.w);
                    {
                        const vec<bfloat, 8> bq = xt0[sub * 64u + 32u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                    }
                    {
                        const vec<bfloat, 8> bq = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                    }
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt0 += 256u;
            xt1 += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const float2 r0 = fma(-128.0f, sum256_0, dot0[nf]);
                acc0[nf] = fma(sum256_0, so_nf[nf].y, fma(r0, so_nf[nf].x, acc0[nf]));
                const float2 r1 = fma(-128.0f, sum256_1, dot1[nf]);
                acc1[nf] = fma(sum256_1, so_nf[nf].y, fma(r1, so_nf[nf].x, acc1[nf]));
            }
        } else {
            float2 sums64_0[4], sums64_1[4];
            if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 a2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u];
                const float4 b2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u + 1u];
                const float4 a3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u];
                const float4 b3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u + 1u];
                sums64_0[0] = float2(a0.x + a0.y, a1.x + a1.y);
                sums64_0[1] = float2(a0.z + a0.w, a1.z + a1.w);
                sums64_0[2] = float2(b0.x + b0.y, b1.x + b1.y);
                sums64_0[3] = float2(b0.z + b0.w, b1.z + b1.w);
                sums64_1[0] = float2(a2.x + a2.y, a3.x + a3.y);
                sums64_1[1] = float2(a2.z + a2.w, a3.z + a3.w);
                sums64_1[2] = float2(b2.x + b2.y, b3.x + b3.y);
                sums64_1[3] = float2(b2.z + b2.w, b3.z + b3.w);
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
                sums64_0[0] = float2(vx0.x, vx1.x); sums64_0[1] = float2(vx0.y, vx1.y);
                sums64_0[2] = float2(vx0.z, vx1.z); sums64_0[3] = float2(vx0.w, vx1.w);
                sums64_1[0] = float2(vx2.x, vx3.x); sums64_1[1] = float2(vx2.y, vx3.y);
                sums64_1[2] = float2(vx2.z, vx3.z); sums64_1[3] = float2(vx2.w, vx3.w);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
                }
                float2 so_nf[NF], dot0[NF], dot1[NF];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    so_nf[nf] = float2(pWso[nf][sub * 32u]);
                    dot0[nf] = float2(0.0f);
                    dot1[nf] = float2(0.0f);
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                    const bfloat2 w0 = unpack_pair_bf(p0.x);
                    const bfloat2 w1 = unpack_pair_bf(p0.y);
                    const bfloat2 w2 = unpack_pair_bf(p0.z);
                    const bfloat2 w3 = unpack_pair_bf(p0.w);
                    {
                        const vec<bfloat, 8> bq = xt0[sub * 64u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                    }
                    {
                        const vec<bfloat, 8> bq = xt1[sub * 64u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                    }
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                    const bfloat2 w0 = unpack_pair_bf(p1.x);
                    const bfloat2 w1 = unpack_pair_bf(p1.y);
                    const bfloat2 w2 = unpack_pair_bf(p1.z);
                    const bfloat2 w3 = unpack_pair_bf(p1.w);
                    {
                        const vec<bfloat, 8> bq = xt0[sub * 64u + 32u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                    }
                    {
                        const vec<bfloat, 8> bq = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                    }
                }
                const float2 s64_0 = sums64_0[sub];
                const float2 s64_1 = sums64_1[sub];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const float2 r0 = fma(-128.0f, s64_0, dot0[nf]);
                    acc0[nf] = fma(s64_0, so_nf[nf].y, fma(r0, so_nf[nf].x, acc0[nf]));
                    const float2 r1 = fma(-128.0f, s64_1, dot1[nf]);
                    acc1[nf] = fma(s64_1, so_nf[nf].y, fma(r1, so_nf[nf].x, acc1[nf]));
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt0 += 256u;
            xt1 += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
        }
    }
}

template <uint NF>
__attribute__((always_inline)) inline bool sal_reduce_f32_m16(
    thread float2 (&acc0)[NF],
    thread float2 (&acc1)[NF],
    device coherent(device) float *PartSal,
    device atomic_uint            *locks,
    uint tile_id,
    uint SK,
    uint sk,
    uint tid,
    threadgroup uint *arrival)
{
    if (SK <= 1u) return true;
    constexpr uint64_t TILE_V2 = 256ull * uint64_t(NF);
    device coherent(device) float2 *PartSal2 = reinterpret_cast<device coherent(device) float2 *>(PartSal);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_V2;
    const uint64_t my_base = tile_base + uint64_t(sk) * TILE_V2;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        PartSal2[my_base + uint64_t(nf * 2u + 0u) * 128ull + uint64_t(tid)] = acc0[nf];
        PartSal2[my_base + uint64_t(nf * 2u + 1u) * 128ull + uint64_t(tid)] = acc1[nf];
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
        *arrival = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != SK - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        float2 tot0 = float2(0.0f);
        float2 tot1 = float2(0.0f);
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                if (s == sk) {
                    tot0 = tot0 + acc0[nf];
                    tot1 = tot1 + acc1[nf];
                } else {
                    const uint64_t sb = tile_base + uint64_t(s) * TILE_V2;
                    tot0 = tot0 + PartSal2[sb + uint64_t(nf * 2u + 0u) * 128ull + uint64_t(tid)];
                    tot1 = tot1 + PartSal2[sb + uint64_t(nf * 2u + 1u) * 128ull + uint64_t(tid)];
                }
            }
        }
        acc0[nf] = tot0;
        acc1[nf] = tot1;
    }
    return true;
}

template <uint IS_GS64>
kernel void candC_single_sal_m16_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_kloop_u2_m16<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc0[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc0[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 8u < M) {
                float v = acc1[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 9u < M) {
                float v = acc1[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

template [[host_name("candC_bf_m16_u2_n64")]]
kernel void candC_single_sal_m16_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_u2_n64")]]
kernel void candC_single_sal_m16_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template <uint IS_GS64>
kernel void candC_multi_sal_m16_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; local_n0 = n_glob - acc_n; break; }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_kloop_u2_m16<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc0[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc0[nf].y;
            if (fn + 8u < M) Y[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = acc1[nf].x;
            if (fn + 9u < M) Y[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = acc1[nf].y;
        }
    }
}

template [[host_name("candC_bf_m16_multi_u2_n64")]]
kernel void candC_multi_sal_m16_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_multi_u2_n64")]]
kernel void candC_multi_sal_m16_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template <uint IS_GS64, uint KS>
kernel void candC_gu_fused_n32_m16_impl(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;

    const uint ks = sg >> 2;
    const uint sg_n = sg & 3u;
    const uint g0 = (ks * G) / KS;
    const uint g1 = ((ks + 1u) * G) / KS;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nt = gid.x;
    const uint nr = sg_n * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g0 = float2(0.0f), acc_u0 = float2(0.0f);
    float2 acc_g1 = float2(0.0f), acc_u1 = float2(0.0f);

    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
        device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
        device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
        device const half2 *pWsoG = d_g.wso + woff0;
        device const half2 *pWsoU = d_u.wso + woff0;
        uint2 cur_g = *pWg;
        uint2 cur_u = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const float *xs2 = x_sum_in + uint64_t(fn + 8u) * uint64_t(G_sum);
        device const float *xs3 = x_sum_in + uint64_t(fn + 9u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
        device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

        for (uint g = g0; g < g1; ++g) {
            if constexpr (IS_GS64 == 0u) {
                const float2 sum256_0 = float2(xs0[g], xs1[g]);
                const float2 sum256_1 = float2(xs2[g], xs3[g]);
                const float2 so_g = float2(*pWsoG); pWsoG += 32u;
                const float2 so_u = float2(*pWsoU); pWsoU += 32u;
                float2 dg0 = float2(0.0f), du0 = float2(0.0f);
                float2 dg1 = float2(0.0f), du1 = float2(0.0f);
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        const bfloat2 wg0 = unpack_pair_bf(pg0.x);
                        const bfloat2 wg1 = unpack_pair_bf(pg0.y);
                        const bfloat2 wg2 = unpack_pair_bf(pg0.z);
                        const bfloat2 wg3 = unpack_pair_bf(pg0.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        const bfloat2 wu0 = unpack_pair_bf(pu0.x);
                        const bfloat2 wu1 = unpack_pair_bf(pu0.y);
                        const bfloat2 wu2 = unpack_pair_bf(pu0.z);
                        const bfloat2 wu3 = unpack_pair_bf(pu0.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        const bfloat2 wg0 = unpack_pair_bf(pg1.x);
                        const bfloat2 wg1 = unpack_pair_bf(pg1.y);
                        const bfloat2 wg2 = unpack_pair_bf(pg1.z);
                        const bfloat2 wg3 = unpack_pair_bf(pg1.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        const bfloat2 wu0 = unpack_pair_bf(pu1.x);
                        const bfloat2 wu1 = unpack_pair_bf(pu1.y);
                        const bfloat2 wu2 = unpack_pair_bf(pu1.z);
                        const bfloat2 wu3 = unpack_pair_bf(pu1.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt0 += 256u; xt1 += 256u;
                acc_g0 = fma(sum256_0, so_g.y, fma(fma(-128.0f, sum256_0, dg0), so_g.x, acc_g0));
                acc_u0 = fma(sum256_0, so_u.y, fma(fma(-128.0f, sum256_0, du0), so_u.x, acc_u0));
                acc_g1 = fma(sum256_1, so_g.y, fma(fma(-128.0f, sum256_1, dg1), so_g.x, acc_g1));
                acc_u1 = fma(sum256_1, so_u.y, fma(fma(-128.0f, sum256_1, du1), so_u.x, acc_u1));
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
                const float2 sums64_0[4] = { float2(vx0.x, vx1.x), float2(vx0.y, vx1.y), float2(vx0.z, vx1.z), float2(vx0.w, vx1.w) };
                const float2 sums64_1[4] = { float2(vx2.x, vx3.x), float2(vx2.y, vx3.y), float2(vx2.z, vx3.z), float2(vx2.w, vx3.w) };
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    const float2 so_g = float2(pWsoG[sub * 32u]);
                    const float2 so_u = float2(pWsoU[sub * 32u]);
                    float2 dg0 = float2(0.0f), du0 = float2(0.0f);
                    float2 dg1 = float2(0.0f), du1 = float2(0.0f);
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        const bfloat2 wg0 = unpack_pair_bf(pg0.x);
                        const bfloat2 wg1 = unpack_pair_bf(pg0.y);
                        const bfloat2 wg2 = unpack_pair_bf(pg0.z);
                        const bfloat2 wg3 = unpack_pair_bf(pg0.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        const bfloat2 wu0 = unpack_pair_bf(pu0.x);
                        const bfloat2 wu1 = unpack_pair_bf(pu0.y);
                        const bfloat2 wu2 = unpack_pair_bf(pu0.z);
                        const bfloat2 wu3 = unpack_pair_bf(pu0.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        const bfloat2 wg0 = unpack_pair_bf(pg1.x);
                        const bfloat2 wg1 = unpack_pair_bf(pg1.y);
                        const bfloat2 wg2 = unpack_pair_bf(pg1.z);
                        const bfloat2 wg3 = unpack_pair_bf(pg1.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        const bfloat2 wu0 = unpack_pair_bf(pu1.x);
                        const bfloat2 wu1 = unpack_pair_bf(pu1.y);
                        const bfloat2 wu2 = unpack_pair_bf(pu1.z);
                        const bfloat2 wu3 = unpack_pair_bf(pu1.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]);
                        sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    const float2 s64_0 = sums64_0[sub];
                    const float2 s64_1 = sums64_1[sub];
                    acc_g0 = fma(s64_0, so_g.y, fma(fma(-128.0f, s64_0, dg0), so_g.x, acc_g0));
                    acc_u0 = fma(s64_0, so_u.y, fma(fma(-128.0f, s64_0, du0), so_u.x, acc_u0));
                    acc_g1 = fma(s64_1, so_g.y, fma(fma(-128.0f, s64_1, dg1), so_g.x, acc_g1));
                    acc_u1 = fma(s64_1, so_u.y, fma(fma(-128.0f, s64_1, du1), so_u.x, acc_u1));
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt0 += 256u; xt1 += 256u;
                pWsoG += 128u; pWsoU += 128u;
            }
        }
    }

    threadgroup float sg_s[4][16];
    if constexpr (KS > 1u) {
        threadgroup float4 sRed0[KS - 1u][128];
        threadgroup float4 sRed1[KS - 1u][128];
        const uint loc_tid = (sg_n << 5) | lane;
        if (ks > 0u) {
            sRed0[ks - 1u][loc_tid] = float4(acc_g0.x, acc_g0.y, acc_u0.x, acc_u0.y);
            sRed1[ks - 1u][loc_tid] = float4(acc_g1.x, acc_g1.y, acc_u1.x, acc_u1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            #pragma unroll
            for (uint k = 1u; k < KS; ++k) {
                const float4 rv0 = sRed0[k - 1u][loc_tid];
                const float4 rv1 = sRed1[k - 1u][loc_tid];
                acc_g0 += rv0.xy; acc_u0 += rv0.zw;
                acc_g1 += rv1.xy; acc_u1 += rv1.zw;
            }
        }
    }
    if (ks == 0u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f), v1 = bfloat(0.0f), v2 = bfloat(0.0f), v3 = bfloat(0.0f);
            if (fn < M) {
                const float g = acc_g0.x;
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = acc_g0.y;
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.y);
                s1 = float(v1);
            }
            if (fn + 8u < M) {
                const float g = acc_g1.x;
                v2 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.x);
                s2 = float(v2);
            }
            if (fn + 9u < M) {
                const float g = acc_g1.y;
                v3 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.y);
                s3 = float(v3);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
            X_t16_out[((uint64_t(vec_idx) + uint64_t(N)) << 2) | uint64_t(col & 3u)] = bfloat2(v2, v3);
        }

        s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 16u);
        s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 16u);
        s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 16u);

        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
            sg_s[sg_n][fn + 8u] = s2;
            sg_s[sg_n][fn + 9u] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 16u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

template [[host_name("candC_bf_m16_gu_fused_n32")]]
kernel void candC_gu_fused_n32_m16_impl<0u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_gu_fused_n32")]]
kernel void candC_gu_fused_n32_m16_impl<1u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

// ============================================================================
// 7. Climb 6 Part B: Metal 4 MPP FlashAttention Winners
//    - Prefill GQA 16:1 (BQ=16, BK=32, half, inline gate + x_sum)
//    - Draft GQA 4:1 (BQ=32, BK=32, half, SAL + inline x_sum + inline X_t16_A)
// ============================================================================
// grid = (2, M, 1), tpg = (128, 1, 1)
kernel void cand_m4_attn_pf_gqa16_q16_k32_f16(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    constexpr int BQ = 16;
    constexpr int BK = 32;
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint kvh = gid.x;
    const uint m0 = (M > 0u) ? ((M - 1u) - gid.y) : gid.y;
    if (kvh >= 2u || gid.y >= M) return;

    const uint pos0 = base_pos + m0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;

    threadgroup half  sQ[BQ][128];
    threadgroup half  sK[BK][128];
    threadgroup half  sV[BK][128];
    threadgroup float sS[BQ][BK];
    threadgroup half  sP[BQ][BK];
    threadgroup float sM[BQ];
    threadgroup float sL[BQ];
    threadgroup float sAlpha[BQ];

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    for (uint r = tid >> 5; r < uint(BQ); r += 4u) {
        const uint d4 = tid & 31u;
        const uint qh = kvh * 16u + r;
        const uint64_t q_off4 = (uint64_t(m0) * 4096u + uint64_t(qh) * 128u) >> 2;
        const float4 qv = ((device const float4 *)Q)[q_off4 + d4] * scale_log2;
        sQ[r][d4 * 4u + 0u] = half(qv.x);
        sQ[r][d4 * 4u + 1u] = half(qv.y);
        sQ[r][d4 * 4u + 2u] = half(qv.z);
        sQ[r][d4 * 4u + 3u] = half(qv.w);
    }
    if (tid < uint(BQ)) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sQ[0][0], dextents<int32_t, 2>(128, BQ));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sK[0][0], dextents<int32_t, 2>(128, BK));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sP[0][0], dextents<int32_t, 2>(BK, BQ));
    auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sV[0][0], dextents<int32_t, 2>(128, BK));

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    const uint ld_r0 = tid >> 5;  // 0..3
    const uint ld_c4 = tid & 31u; // 0..31

    for (uint kp_blk = start0; kp_blk <= pos0; kp_blk += uint(BK)) {
        const uint blk_len = min(uint(BK), pos0 - kp_blk + 1u);

        for (uint k = ld_r0; k < uint(BK); k += 4u) {
            if (k < blk_len) {
                const uint kp = kp_blk + k;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 kv = float4(K4[off4 + ld_c4]);
                sK[k][ld_c4 * 4u + 0u] = half(kv.x);
                sK[k][ld_c4 * 4u + 1u] = half(kv.y);
                sK[k][ld_c4 * 4u + 2u] = half(kv.z);
                sK[k][ld_c4 * 4u + 3u] = half(kv.w);
                const float4 vv = float4(V4[off4 + ld_c4]);
                sV[k][ld_c4 * 4u + 0u] = half(vv.x);
                sV[k][ld_c4 * 4u + 1u] = half(vv.y);
                sV[k][ld_c4 * 4u + 2u] = half(vv.z);
                sV[k][ld_c4 * 4u + 3u] = half(vv.w);
            } else {
                sK[k][ld_c4 * 4u + 0u] = 0.0h;
                sK[k][ld_c4 * 4u + 1u] = 0.0h;
                sK[k][ld_c4 * 4u + 2u] = 0.0h;
                sK[k][ld_c4 * 4u + 3u] = 0.0h;
                sV[k][ld_c4 * 4u + 0u] = 0.0h;
                sV[k][ld_c4 * 4u + 1u] = 0.0h;
                sV[k][ld_c4 * 4u + 2u] = 0.0h;
                sV[k][ld_c4 * 4u + 3u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tK, accS);
        for (uint16_t i = 0; i < capS; ++i) {
            if (!accS.is_valid_element(i)) continue;
            auto idx = accS.get_multidimensional_index(i);
            sS[uint(idx[1])][uint(idx[0])] = accS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r = tid >> 3;      // 0..15
        const uint l = tid & 7u;      // 0..7 (8 lanes/row, 4 cols/lane)
        float vals[4];
        float rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint col = l * 4u + c;
            float sv = (col < blk_len) ? sS[r][col] : -INFINITY;
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const float pv = (vals[c] == -INFINITY) ? 0.0f : exp2(vals[c] - m_new);
            sP[r][l * 4u + c] = half(pv);
            psum += pv;
        }
        psum = simd8_sum(psum);
        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
        }
        op_pv.run(tP, tV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup bfloat *sOut_bf = reinterpret_cast<threadgroup bfloat *>(&sQ[0][0]);
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < capO; ++i) {
        if (!accO.is_valid_element(i)) continue;
        auto idx = accO.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint d = uint(idx[0]);
        const float li = sL[r];
        const float ov = (li > 0.0f) ? (accO[i] / li) : 0.0f;
        const uint64_t g_off = uint64_t(m0) * 4096ull + uint64_t(kvh * 16u + r) * 128ull + uint64_t(d);
        const float gv = Gate[g_off];
        const bfloat ob = bfloat(ov / (1.0f + exp2(-gv * l2e)));
        Out_bf16[g_off] = ob;
        sOut_bf[r * 128u + d] = ob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 4; // 0..7
    const uint l16 = tid & 15u;
    float s = 0.0f;
    const uint base_e = grp * 256u + l16 * 16u;
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
    const float gs = simd16_sum(s);
    if (l16 == 0u) x_sum[uint64_t(m0) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
}

// Climb 8A: Prefill GQA 16:1 MPP FlashAttention (BQ=16, BK=64, direct device-bfloat K/V!)
// Zero sK/sV TG memory (~10.2 KB total), zero K/V load barriers, 64-aligned blocks (zero sliding wrap!),
// ~1.87x faster than q16_k32_f16 at 4K/8K!
// grid = (2, M, 1), tpg = (128, 1, 1)
kernel void cand_m4_attn_pf_gqa16_q16_k64_dev(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    constexpr int BQ = 16;
    constexpr int BK = 64;
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint kvh = gid.x;
    const uint m0 = (M > 0u) ? ((M - 1u) - gid.y) : gid.y;
    if (kvh >= 2u || gid.y >= M) return;

    const uint pos0 = base_pos + m0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start_blk = start0 & ~63u;

    threadgroup bfloat sQ[BQ][128];
    threadgroup float  sS[BQ][BK];
    threadgroup bfloat sP[BQ][BK];
    threadgroup float  sM[BQ];
    threadgroup float  sL[BQ];
    threadgroup float  sAlpha[BQ];

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    for (uint r = tid >> 5; r < uint(BQ); r += 4u) {
        const uint d4 = tid & 31u;
        const uint qh = kvh * 16u + r;
        const uint64_t q_off4 = (uint64_t(m0) * 4096u + uint64_t(qh) * 128u) >> 2;
        const float4 qv = ((device const float4 *)Q)[q_off4 + d4] * scale_log2;
        sQ[r][d4 * 4u + 0u] = bfloat(qv.x);
        sQ[r][d4 * 4u + 1u] = bfloat(qv.y);
        sQ[r][d4 * 4u + 2u] = bfloat(qv.z);
        sQ[r][d4 * 4u + 3u] = bfloat(qv.w);
    }
    if (tid < uint(BQ)) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&sQ[0][0], dextents<int32_t, 2>(128, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&sP[0][0], dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});
    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    const uint r = tid >> 3;
    const uint l = tid & 7u;

    for (uint kp_blk = start_blk; kp_blk <= pos0; kp_blk += uint(BK)) {
        const uint slot0 = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t kv_off = uint64_t(slot0) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

        op_qk.run(tQ, tK, accS);
        for (uint16_t i = 0; i < capS; ++i) {
            if (!accS.is_valid_element(i)) continue;
            auto idx = accS.get_multidimensional_index(i);
            sS[uint(idx[1])][uint(idx[0])] = accS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vals[8];
        float rmax = -INFINITY;
        const bool full_blk = (kp_blk >= start0) && (kp_blk + 63u <= pos0);
        if (full_blk) {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float sv = sS[r][l * 8u + c];
                vals[c] = sv;
                rmax = max(rmax, sv);
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const uint col = l * 8u + c;
                const uint kp = kp_blk + col;
                const float sv = (kp >= start0 && kp <= pos0) ? sS[r][col] : -INFINITY;
                vals[c] = sv;
                rmax = max(rmax, sv);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const float pv = (vals[c] == -INFINITY) ? 0.0f : exp2(vals[c] - m_new);
            sP[r][l * 8u + c] = bfloat(pv);
            psum += pv;
        }
        psum = simd8_sum(psum);
        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
        }
        op_pv.run(tP, tV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup bfloat *sOut_bf = &sQ[0][0];
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < capO; ++i) {
        if (!accO.is_valid_element(i)) continue;
        auto idx = accO.get_multidimensional_index(i);
        const uint r2 = uint(idx[1]);
        const uint d = uint(idx[0]);
        const float li = sL[r2];
        const float ov = (li > 0.0f) ? (accO[i] / li) : 0.0f;
        const uint64_t g_off = uint64_t(m0) * 4096ull + uint64_t(kvh * 16u + r2) * 128ull + uint64_t(d);
        const float gv = Gate[g_off];
        const bfloat ob = bfloat(ov / (1.0f + exp2(-gv * l2e)));
        Out_bf16[g_off] = ob;
        sOut_bf[r2 * 128u + d] = ob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 4; // 0..7
    const uint l16 = tid & 15u;
    float s = 0.0f;
    const uint base_e = grp * 256u + l16 * 16u;
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
    const float gs = simd16_sum(s);
    if (l16 == 0u) x_sum[uint64_t(m0) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
}

// Climb 9A: 4-SG Page-Parallel Zero-sS MPP FlashAttention (BQ=16, BK_step=128/256, 2 barriers/step!)
// Each simdgroup runs execution_simdgroup matmul2d on its own 32/64-token page in QK with pure
// in-register softmax (0 KB sS, 0 QK->softmax barrier!), writes sP[16][4*PAGE_K], then owns 32
// output dims in 128/256-wide PV! Hits 17.84 TFLOPS (94.9% of Apple9 peak) @ 32K, <= 13 KB TG SRAM.
static inline float m4_pp_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    return max(v, simd_shuffle_xor(v, 8u));
}
static inline float m4_pp_row_sum(float v) {
    v += simd_shuffle_xor(v, 1u);
    return v + simd_shuffle_xor(v, 8u);
}

template <int PAGE_K>
struct M4AttnPpScratch {
    bfloat sQ[16][128];
    bfloat sP[16][PAGE_K * 4];
    float  sPageMax[4][16];
    float  sPageSum[4][16];
    float  sM[16];
    float  sL[16];
    float  sMNext[16];
    float  sAlpha[16];
};

template <int PAGE_K>
inline void m4_attn_pf_gqa16_pp_impl(
    threadgroup M4AttnPpScratch<PAGE_K> &sc,
    device const float  *Q,
    device const bfloat *K_cache,
    device const bfloat *V_cache,
    device const float  *Gate,
    device bfloat       *Out_bf16,
    device float        *x_sum,
    constant MGParams   &p,
    uint2 gid,
    uint tid)
{
    constexpr int BQ = 16;
    constexpr int STEP_K = PAGE_K * 4;
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint kvh = gid.x;
    const uint m0 = (M > 0u) ? ((M - 1u) - gid.y) : gid.y;
    if (kvh >= 2u || gid.y >= M) return;

    const uint pos0 = base_pos + m0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start_blk = start0 & ~uint(STEP_K - 1);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    for (uint r = sg; r < uint(BQ); r += 4u) {
        const uint qh = kvh * 16u + r;
        const uint64_t q_off4 = (uint64_t(m0) * 4096u + uint64_t(qh) * 128u) >> 2;
        const float4 qv = ((device const float4 *)Q)[q_off4 + lane] * scale_log2;
        sc.sQ[r][lane * 4u + 0u] = bfloat(qv.x);
        sc.sQ[r][lane * 4u + 1u] = bfloat(qv.y);
        sc.sQ[r][lane * 4u + 2u] = bfloat(qv.z);
        sc.sQ[r][lane * 4u + 3u] = bfloat(qv.w);
    }
    if (tid < uint(BQ)) { sc.sM[tid] = -INFINITY; sc.sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, PAGE_K, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 32, STEP_K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sQ[0][0], dextents<int32_t, 2>(128, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sP[0][0], dextents<int32_t, 2>(STEP_K, BQ));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});
    auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)V_cache, dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    const auto idx0 = accS.get_multidimensional_index(uint16_t(0));
    const uint lane_y = uint(idx0[1]) & 7u;
    const bool lane_x0 = (uint(idx0[0]) == 0u);

    for (uint kp_blk = start_blk; kp_blk <= pos0; kp_blk += uint(STEP_K)) {
        const uint kp_page = kp_blk + sg * uint(PAGE_K);
        const uint slot_page = (is_sliding != 0u) ? (kp_page & 4095u) : kp_page;
        const uint64_t k_off = uint64_t(slot_page) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + k_off), dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});

        op_qk.run(tQ, tK, accS);

        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        const bool full_page = (kp_page >= start0) && (kp_page + uint(PAGE_K - 1) <= pos0);
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                const uint row = uint(accS.get_multidimensional_index(i)[1]);
                if (row < 8u) rmax0 = max(rmax0, accS[i]);
                else          rmax1 = max(rmax1, accS[i]);
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint kp = kp_page + uint(idx[0]);
                const uint row = uint(idx[1]);
                const float sv = (kp >= start0 && kp <= pos0) ? accS[i] : -INFINITY;
                accS[i] = sv;
                if (row < 8u) rmax0 = max(rmax0, sv);
                else          rmax1 = max(rmax1, sv);
            }
        }
        const float pm0 = m4_pp_row_max(rmax0);
        const float pm1 = m4_pp_row_max(rmax1);
        if (lane_x0) {
            sc.sPageMax[sg][lane_y]      = pm0;
            sc.sPageMax[sg][lane_y + 8u] = pm1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float m_old0 = sc.sM[lane_y];
        const float m_old1 = sc.sM[lane_y + 8u];
        const float m_blk0 = max(max(sc.sPageMax[0][lane_y],      sc.sPageMax[1][lane_y]),
                                 max(sc.sPageMax[2][lane_y],      sc.sPageMax[3][lane_y]));
        const float m_blk1 = max(max(sc.sPageMax[0][lane_y + 8u], sc.sPageMax[1][lane_y + 8u]),
                                 max(sc.sPageMax[2][lane_y + 8u], sc.sPageMax[3][lane_y + 8u]));
        const float m_new0 = max(m_old0, m_blk0);
        const float m_new1 = max(m_old1, m_blk1);
        const float al0 = (m_old0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f
                          : (m_new0 == m_old0 ? 1.0f : fast::exp2(m_old0 - m_new0));
        const float al1 = (m_old1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f
                          : (m_new1 == m_old1 ? 1.0f : fast::exp2(m_old1 - m_new1));

        if (al0 != 1.0f || al1 != 1.0f) {
            for (uint16_t i = 0; i < capO; ++i) {
                const uint row = uint(accO.get_multidimensional_index(i)[1]);
                accO[i] *= (row < 8u) ? al0 : al1;
            }
        }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row = uint(idx[1]);
                const float pv = fast::exp2(accS[i] - ((row < 8u) ? m_new0 : m_new1));
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                if (row < 8u) rsum0 += pv;
                else          rsum1 += pv;
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]);
                const uint row = uint(idx[1]);
                const float sv = accS[i];
                const float pv = (sv == -INFINITY) ? 0.0f : fast::exp2(sv - ((row < 8u) ? m_new0 : m_new1));
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                if (row < 8u) rsum0 += pv;
                else          rsum1 += pv;
            }
        }
        const float ps0 = m4_pp_row_sum(rsum0);
        const float ps1 = m4_pp_row_sum(rsum1);
        if (lane_x0) {
            sc.sPageSum[sg][lane_y]      = ps0;
            sc.sPageSum[sg][lane_y + 8u] = ps1;
            if (sg == 0u) {
                sc.sMNext[lane_y]      = m_new0;
                sc.sMNext[lane_y + 8u] = m_new1;
                sc.sAlpha[lane_y]      = al0;
                sc.sAlpha[lane_y + 8u] = al1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(BQ)) {
            const float psum = sc.sPageSum[0][tid] + sc.sPageSum[1][tid]
                             + sc.sPageSum[2][tid] + sc.sPageSum[3][tid];
            sc.sM[tid] = sc.sMNext[tid];
            sc.sL[tid] = fma(sc.sL[tid], sc.sAlpha[tid], psum);
        }

        const uint slot_blk = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t v_off = uint64_t(slot_blk) * 256ull + uint64_t(kvh) * 128ull + uint64_t(sg) * 32ull;
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + v_off), dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});
        op_pv.run(tP, tV, accO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat *sOut_bf = &sc.sQ[0][0];
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < capO; ++i) {
        auto idx = accO.get_multidimensional_index(i);
        const uint r2 = uint(idx[1]);
        const uint d  = sg * 32u + uint(idx[0]);
        const float li = sc.sL[r2];
        const float ov = (li > 0.0f) ? (accO[i] / li) : 0.0f;
        const uint64_t g_off = uint64_t(m0) * 4096ull + uint64_t(kvh * 16u + r2) * 128ull + uint64_t(d);
        const bfloat ob = bfloat(ov / (1.0f + fast::exp2(-Gate[g_off] * l2e)));
        Out_bf16[g_off] = ob;
        sOut_bf[r2 * 128u + d] = ob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 4;
    const uint l16 = tid & 15u;
    float s = 0.0f;
    const uint base_e = grp * 256u + l16 * 16u;
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
    const float gs = simd16_sum(s);
    if (l16 == 0u) x_sum[uint64_t(m0) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
}

// grid = (2, M, 1), tpg = (128, 1, 1)
kernel void cand_m4_attn_pf_gqa16_pp_k128(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    threadgroup M4AttnPpScratch<32> sc;
    m4_attn_pf_gqa16_pp_impl<32>(sc, Q, K_cache, V_cache, Gate, Out_bf16, x_sum, p, gid, tid);
}

// grid = (2, M, 1), tpg = (128, 1, 1)
kernel void cand_m4_attn_pf_gqa16_pp_k256(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    threadgroup M4AttnPpScratch<64> sc;
    m4_attn_pf_gqa16_pp_impl<64>(sc, Q, K_cache, V_cache, Gate, Out_bf16, x_sum, p, gid, tid);
}

// Draft GQA 4:1 MPP FlashAttention (BQ=32, BK=32, half) + SAL + inline x_sum + inline X_t16_A!
// grid = (8, 1, num_splits), tpg = (128, 1, 1)
kernel void cand_m4_draft_attn_gqa4_q32_k32_sal(
    device const float            *Q        [[buffer(0)]],
    device const bfloat           *K_ring   [[buffer(1)]],
    device const bfloat           *V_ring   [[buffer(2)]],
    device const bfloat           *K_blk    [[buffer(3)]],
    device const bfloat           *V_blk    [[buffer(4)]],
    device bfloat                 *Out_bf16 [[buffer(5)]],
    device float                  *x_sum    [[buffer(6)]],
    device coherent(device) float *PartO    [[buffer(7)]],
    device coherent(device) float *PartML   [[buffer(8)]],
    device atomic_uint            *locks    [[buffer(9)]],
    device bfloat                 *x_t16    [[buffer(10)]],
    constant MGParams             &p        [[buffer(11)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    constexpr int BK = 32;
    const uint R = p.u[0]; // <= 8
    const uint anchor_pos = p.u[1];
    const uint ctx_len = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint num_splits = p.u[4];
    const uint no_t16 = p.u[5];
    const bool use_t16 = (no_t16 == 0u) && (R >= 2u && R <= 8u);
    const uint kvh = gid.x;
    const uint sp = gid.z;
    if (kvh >= 8u || sp >= num_splits) return;

    const uint start_min = (anchor_pos >= 2047u) ? (anchor_pos - 2047u) : 0u;
    const uint start_max = ((anchor_pos + R - 1u) >= 2047u) ? (anchor_pos + R - 1u - 2047u) : 0u;
    const uint ring_keys = (ctx_len > start_min) ? (ctx_len - start_min) : 0u;
    const uint total_keys = ring_keys + R;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    threadgroup half  sQ[32][128];
    threadgroup uint  sKV_raw[4096]; // 16 KB: aliases sK[32][128] + sV[32][128] during loop, sOut[32][128] for num_splits==1!
    threadgroup half  (*sK)[128] = reinterpret_cast<threadgroup half (*)[128]>(sKV_raw);
    threadgroup half  (*sV)[128] = reinterpret_cast<threadgroup half (*)[128]>(sKV_raw + 2048);
    threadgroup float sS[32][BK];
    threadgroup half  sP[32][BK];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    for (uint r = tid >> 5; r < 32u; r += 4u) {
        const uint d4 = tid & 31u;
        const uint tok_r = r >> 2;
        const uint ql = r & 3u;
        const uint qh = kvh * 4u + ql;
        if (tok_r < R) {
            const uint64_t q_off4 = (uint64_t(tok_r) * 4096u + uint64_t(qh) * 128u) >> 2;
            const float4 qv = ((device const float4 *)Q)[q_off4 + d4] * scale_log2;
            sQ[r][d4 * 4u + 0u] = half(qv.x); sQ[r][d4 * 4u + 1u] = half(qv.y);
            sQ[r][d4 * 4u + 2u] = half(qv.z); sQ[r][d4 * 4u + 3u] = half(qv.w);
        } else {
            sQ[r][d4 * 4u + 0u] = 0.0h; sQ[r][d4 * 4u + 1u] = 0.0h;
            sQ[r][d4 * 4u + 2u] = 0.0h; sQ[r][d4 * 4u + 3u] = 0.0h;
        }
    }
    if (tid < 32u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sQ[0][0], dextents<int32_t, 2>(128, 32));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sK[0][0], dextents<int32_t, 2>(128, BK));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sP[0][0], dextents<int32_t, 2>(BK, 32));
    auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sV[0][0], dextents<int32_t, 2>(128, BK));

    constexpr auto desc_qk = matmul2d_descriptor(32, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    device const bfloat4 *Kr4 = (device const bfloat4 *)K_ring;
    device const bfloat4 *Vr4 = (device const bfloat4 *)V_ring;
    device const bfloat4 *Kb4 = (device const bfloat4 *)K_blk;
    device const bfloat4 *Vb4 = (device const bfloat4 *)V_blk;
    const uint ld_r0 = tid >> 5;
    const uint ld_c4 = tid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += uint(BK)) {
        const uint blk_len = min(uint(BK), k_end - step_blk);
        for (uint k = ld_r0; k < uint(BK); k += 4u) {
            if (k < blk_len) {
                const uint step = step_blk + k;
                float4 kv, vv;
                if (step < ring_keys) {
                    const uint slot = (start_min + step) & 2047u;
                    const uint64_t off4 = (uint64_t(slot) * 1024u + uint64_t(kvh) * 128u) >> 2;
                    kv = float4(Kr4[off4 + ld_c4]);
                    vv = float4(Vr4[off4 + ld_c4]);
                } else {
                    const uint b = step - ring_keys;
                    const uint64_t off4 = (uint64_t(b) * 1024u + uint64_t(kvh) * 128u) >> 2;
                    kv = float4(Kb4[off4 + ld_c4]);
                    vv = float4(Vb4[off4 + ld_c4]);
                }
                sK[k][ld_c4 * 4u + 0u] = half(kv.x); sK[k][ld_c4 * 4u + 1u] = half(kv.y);
                sK[k][ld_c4 * 4u + 2u] = half(kv.z); sK[k][ld_c4 * 4u + 3u] = half(kv.w);
                sV[k][ld_c4 * 4u + 0u] = half(vv.x); sV[k][ld_c4 * 4u + 1u] = half(vv.y);
                sV[k][ld_c4 * 4u + 2u] = half(vv.z); sV[k][ld_c4 * 4u + 3u] = half(vv.w);
            } else {
                sK[k][ld_c4 * 4u + 0u] = 0.0h; sK[k][ld_c4 * 4u + 1u] = 0.0h;
                sK[k][ld_c4 * 4u + 2u] = 0.0h; sK[k][ld_c4 * 4u + 3u] = 0.0h;
                sV[k][ld_c4 * 4u + 0u] = 0.0h; sV[k][ld_c4 * 4u + 1u] = 0.0h;
                sV[k][ld_c4 * 4u + 2u] = 0.0h; sV[k][ld_c4 * 4u + 3u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tK, accS);
        for (uint16_t i = 0; i < capS; ++i) {
            if (!accS.is_valid_element(i)) continue;
            auto idx = accS.get_multidimensional_index(i);
            sS[uint(idx[1])][uint(idx[0])] = accS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (blk_len == uint(BK)) && (R == 8u) && ((start_min + step_blk) >= start_max);
        const uint r = tid >> 2;
        const uint l = tid & 3u;
        const uint tok_r = r >> 2;
        const uint q_pos = anchor_pos + tok_r;
        const uint r_start = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;

        float vals[8];
        float rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const uint col = l * 8u + c;
            float sv = sS[r][col];
            if (!full_blk) {
                const uint step = step_blk + col;
                bool ok = (col < blk_len) && (tok_r < R);
                if (ok && step < ring_keys) ok = ((start_min + step) >= r_start);
                if (!ok) sv = -INFINITY;
            }
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const float pv = (vals[c] == -INFINITY) ? 0.0f : exp2(vals[c] - m_new);
            sP[r][l * 8u + c] = half(pv);
            psum += pv;
        }
        psum = simd4_sum(psum);
        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
        }
        op_pv.run(tP, tV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ql = tid >> 5;
    const uint lane = tid & 31u;
    const uint qh = kvh * 4u + ql;
    const uint col_t16 = qh * 128u + lane * 4u;
    threadgroup float sg_s[4];

    if (num_splits == 1u) {
        threadgroup float (*sOut)[128] = reinterpret_cast<threadgroup float (*)[128]>(sKV_raw);
        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            auto idx = accO.get_multidimensional_index(i);
            sOut[uint(idx[1])][uint(idx[0])] = accO[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tok_r = 0u; tok_r < R; ++tok_r) {
            const uint r = tok_r * 4u + ql;
            const float l_sum = sL[r];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const float4 os = reinterpret_cast<threadgroup const float4 *>(&sOut[r][0])[lane];
            const bfloat4 ob = bfloat4(os * inv_l);
            if (use_t16) {
                t16_k64_store_bf4(x_t16, tok_r, col_t16, ob);
            } else {
                const uint64_t q_off4 = (uint64_t(tok_r) * 4096u + uint64_t(qh) * 128u) >> 2;
                ((device bfloat4 *)Out_bf16)[q_off4 + lane] = ob;
            }
            if (no_t16 != 2u) {
                const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
                if (gs64_mode != 0u) {
                    const float s64 = simd16_sum(elem_s);
                    if ((lane & 15u) == 0u) x_sum[uint64_t(tok_r) * 64u + uint64_t(qh * 2u + (lane >> 4))] = s64;
                } else {
                    const float hs = simd_sum(elem_s);
                    if (lane == 0u) sg_s[ql] = hs;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 2u) x_sum[uint64_t(tok_r) * 16u + uint64_t(kvh * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        if (use_t16 && R < 8u) {
            for (uint zr = R; zr < 8u; ++zr) {
                t16_k64_store_bf4(x_t16, zr, col_t16, bfloat4(0.0bf));
                if (gs64_mode != 0u) {
                    if ((lane & 15u) == 0u) x_sum[uint64_t(zr) * 64u + uint64_t(qh * 2u + (lane >> 4))] = 0.0f;
                } else {
                    if (tid < 2u) x_sum[uint64_t(zr) * 16u + uint64_t(kvh * 2u + tid)] = 0.0f;
                }
            }
        }
        return;
    }

    const uint64_t tile_sp = uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp);
    const uint64_t po_base = tile_sp * 4096ull;
    for (uint16_t i = 0; i < capO; ++i) {
        if (!accO.is_valid_element(i)) continue;
        auto idx = accO.get_multidimensional_index(i);
        PartO[po_base + uint64_t(idx[1]) * 128ull + uint64_t(idx[0])] = accO[i];
    }
    if (tid < 32u) {
        const uint64_t ml_b = tile_sp * 32ull + uint64_t(tid);
        PartML[ml_b * 2ull] = sM[tid];
        PartML[ml_b * 2ull + 1ull] = sL[tid];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[kvh], 1u, memory_order_relaxed);
        if (prev == num_splits - 1u) {
            atomic_store_explicit(&locks[kvh], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint tok_r = 0u; tok_r < R; ++tok_r) {
        const uint r = tok_r * 4u + ql;
        float m_max = -INFINITY;
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_i = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 32ull + uint64_t(r);
            const float mv = PartML[ml_i * 2ull];
            const float lv = PartML[ml_i * 2ull + 1ull];
            if (lv > 0.0f) m_max = max(m_max, mv);
        }
        float4 os = float4(0.0f);
        float l_sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < num_splits; ++s) {
                const uint64_t ml_i = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 32ull + uint64_t(r);
                const float mv = PartML[ml_i * 2ull];
                const float lv = PartML[ml_i * 2ull + 1ull];
                if (lv > 0.0f) {
                    const float w = exp2(mv - m_max);
                    const uint64_t sb = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 1024ull +
                                        uint64_t(r) * 32ull + uint64_t(lane);
                    os = os + reinterpret_cast<device coherent(device) float4 *>(PartO)[sb] * w;
                    l_sum = l_sum + lv * w;
                }
            }
        }
        const float4 o_norm = (l_sum > 0.0f) ? (os / l_sum) : float4(0.0f);
        const bfloat4 ob = bfloat4(o_norm);
        if (use_t16) {
            t16_k64_store_bf4(x_t16, tok_r, col_t16, ob);
        } else {
            const uint64_t q_off4 = (uint64_t(tok_r) * 4096u + uint64_t(qh) * 128u) >> 2;
            ((device bfloat4 *)Out_bf16)[q_off4 + lane] = ob;
        }
        if (no_t16 != 2u) {
            const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
            if (gs64_mode != 0u) {
                const float s64 = simd16_sum(elem_s);
                if ((lane & 15u) == 0u) x_sum[uint64_t(tok_r) * 64u + uint64_t(qh * 2u + (lane >> 4))] = s64;
            } else {
                const float hs = simd_sum(elem_s);
                if (lane == 0u) sg_s[ql] = hs;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 2u) x_sum[uint64_t(tok_r) * 16u + uint64_t(kvh * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (use_t16 && R < 8u) {
        for (uint zr = R; zr < 8u; ++zr) {
            t16_k64_store_bf4(x_t16, zr, col_t16, bfloat4(0.0bf));
            if (gs64_mode != 0u) {
                if ((lane & 15u) == 0u) x_sum[uint64_t(zr) * 64u + uint64_t(qh * 2u + (lane >> 4))] = 0.0f;
            } else {
                if (tid < 2u) x_sum[uint64_t(zr) * 16u + uint64_t(kvh * 2u + tid)] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 8. Climb 9B: Metal 4 MPP Split-K Tree-Verify Decode Attention (2x64 BK=64)
//    Zero-copy device bfloat Q_pk [2, M_pad, 16, 128] & direct device bfloat K/V!
//    2 barriers/block, ping-pong skip-rescale, vectorized float4/bfloat4 TG softmax,
//    coalesced float4 PartO staging, unified BK-aligned prefix + tree_msk tail!
//    - <64, 64>: 4 tokens x 16 Q heads (64 rows), grid=(2, ceilDiv(M, 4), nSp), tpg=256
//      (24.75 KB TG SRAM, 32 accO regs/thread; 2x64 beat 1x128 BK=32 by 2.0 ms/step @ 32K!)
//    Writes PartO/PartML in exact mg_attn_gqa16_merge_gate layout (supports nSp <= 128).
// ============================================================================
template <int MTILE, int BK>
kernel void cand_m4_attn_m8_16q_mpp_sk_impl(
    device const bfloat *Q_pk     [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *PartO    [[buffer(3)]],
    device float        *PartML   [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    constexpr uint M_ROWS = uint(MTILE) / 16u;
    constexpr uint LANES = 256u / uint(MTILE);
    constexpr uint COLS = uint(BK) / LANES;
    static_assert(COLS == 16u, "expect 16 cols/lane (4 x float4/bfloat4)");

    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];

    const uint kvh = gid.x;
    const uint m_base = gid.y * M_ROWS;
    const uint sp = gid.z;
    if (kvh >= 2u || m_base >= M || sp >= num_splits) return;
    const uint m_cnt = min(M_ROWS, M - m_base);

    uint min_start = 0xFFFFFFFFu;
    uint max_start = 0u;
    uint min_pos = 0xFFFFFFFFu;
    uint max_pos = 0u;
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        const uint gm = m_base + mi;
        const uint cp = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
        const uint st = (is_sliding != 0u && cp >= 2047u) ? (cp - 2047u) : 0u;
        min_start = min(min_start, st);
        max_start = max(max_start, st);
        min_pos = min(min_pos, cp);
        max_pos = max(max_pos, cp);
    }

    const uint max_key = (use_tree_mask != 0u) ? (base_pos + M - 1u) : max_pos;
    const uint first_blk = min_start / uint(BK);
    const uint last_blk = max_key / uint(BK);
    const uint n_blks = last_blk - first_blk + 1u;
    const uint blks_per_sp = (n_blks + num_splits - 1u) / num_splits;
    const uint blk_beg = first_blk + sp * blks_per_sp;
    const uint blk_end = min(blk_beg + blks_per_sp, first_blk + n_blks);

    if (blk_beg >= blk_end) {
        if (tid < uint(MTILE)) {
            const uint m_loc0 = tid >> 4;
            if (m_loc0 < m_cnt) {
                const uint qh0 = kvh * 16u + (tid & 15u);
                const uint64_t idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(num_splits) + uint64_t(sp);
                PartML[idx * 2ull] = -INFINITY;
                PartML[idx * 2ull + 1ull] = 0.0f;
            }
        }
        return;
    }

    threadgroup float  sS[MTILE][BK];
    threadgroup bfloat sP[MTILE][BK];
    threadgroup float  sM[MTILE];
    threadgroup float  sL[MTILE];
    threadgroup float  sAlpha[MTILE];
    threadgroup atomic_uint any_rescale[2];

    if (tid < uint(MTILE)) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_pad = (M + 3u) & ~3u;
    const uint64_t q_off = (uint64_t(kvh) * uint64_t(m_pad) + uint64_t(m_base)) * 16ull * 128ull;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(Q_pk + q_off), dextents<int32_t, 2>(128, MTILE), array<int32_t, 2>{1, 128});
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        &sS[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sP[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

    constexpr auto desc_qk = matmul2d_descriptor(
        MTILE, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        MTILE, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    const uint16_t capO = accO.get_capacity();
    const bool accO_full = (uint(capO) * 256u == uint(MTILE) * 128u);
    #pragma unroll
    for (uint16_t i = 0; i < capO; ++i) {
        if (accO_full || accO.is_valid_element(i)) accO[i] = 0.0f;
    }

    const uint r = tid / LANES;
    const uint l = tid % LANES;
    const uint m_loc = r >> 4;
    const bool active_row = (m_loc < m_cnt);
    const uint gm = active_row ? (m_base + m_loc) : 0u;
    const uint cp_r = active_row ? ((use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm)) : 0u;
    const uint st_r = (is_sliding != 0u && cp_r >= 2047u) ? (cp_r - 2047u) : 0u;
    const uint msk_r = (use_tree_mask != 0u && active_row) ? tree_msk[gm] : 0u;
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(&sS[r][l * COLS]);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(&sP[r][l * COLS]);

    uint cur_pp = 0u;
    for (uint blk = blk_beg; blk < blk_end; ++blk) {
        const uint kp_blk = blk * uint(BK);
        const uint slot0 = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t kv_off = uint64_t(slot0) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

        op_qk.run(tQ, tK, accS);
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (use_tree_mask != 0u)
            ? ((kp_blk >= max_start) && (kp_blk + uint(BK) <= base_pos))
            : ((kp_blk >= max_start) && (kp_blk + uint(BK) - 1u <= min_pos));

        float4 v0, v1, v2, v3;
        float rmax;
        if (full_blk) {
            v0 = sS4[0]; v1 = sS4[1]; v2 = sS4[2]; v3 = sS4[3];
            const float4 m01 = max(v0, v1);
            const float4 m23 = max(v2, v3);
            const float4 m03 = max(m01, m23);
            rmax = max(max(m03.x, m03.y), max(m03.z, m03.w));
        } else {
            float vals[16];
            rmax = -INFINITY;
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                const uint col = l * 16u + c;
                const uint kp = kp_blk + col;
                bool ok = active_row;
                if (ok) {
                    if (use_tree_mask == 0u) {
                        ok = (kp >= st_r) && (kp <= cp_r);
                    } else if (kp < base_pos) {
                        ok = (kp >= st_r);
                    } else if (kp < base_pos + M) {
                        ok = (((msk_r >> (kp - base_pos)) & 1u) != 0u);
                    } else {
                        ok = false;
                    }
                }
                const float sv = ok ? sS[r][col] : -INFINITY;
                vals[c] = sv;
                rmax = max(rmax, sv);
            }
            v0 = float4(vals[0], vals[1], vals[2], vals[3]);
            v1 = float4(vals[4], vals[5], vals[6], vals[7]);
            v2 = float4(vals[8], vals[9], vals[10], vals[11]);
            v3 = float4(vals[12], vals[13], vals[14], vals[15]);
        }

        if constexpr (LANES >= 4u) rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        if constexpr (LANES >= 2u) rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float4 p0, p1, p2, p3;
        if (full_blk) {
            p0 = exp2(v0 - m_new);
            p1 = exp2(v1 - m_new);
            p2 = exp2(v2 - m_new);
            p3 = exp2(v3 - m_new);
        } else if (m_new == -INFINITY) {
            p0 = float4(0.0f); p1 = float4(0.0f); p2 = float4(0.0f); p3 = float4(0.0f);
        } else {
            p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
            p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
            p2 = select(exp2(v2 - m_new), float4(0.0f), v2 == -INFINITY);
            p3 = select(exp2(v3 - m_new), float4(0.0f), v3 == -INFINITY);
        }
        sP4[0] = bfloat4(p0);
        sP4[1] = bfloat4(p1);
        sP4[2] = bfloat4(p2);
        sP4[3] = bfloat4(p3);
        const float4 ps4 = (p0 + p1) + (p2 + p3);
        float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
        if constexpr (LANES >= 4u) psum += simd_shuffle_xor(psum, 2u);
        if constexpr (LANES >= 2u) psum += simd_shuffle_xor(psum, 1u);

        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
            if (m_old != -INFINITY && m_new > m_old) {
                atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (!accO_full && !accO.is_valid_element(i)) continue;
                accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
            }
        }
        op_pv.run(tP, tV, accO);
        cur_pp ^= 1u;
    }

    // Coalesced float4 staging to PartO via 16 KB sS (32 rows x 128 floats per pass)
    threadgroup float *sOut = &sS[0][0];
    device float4 *Po4 = reinterpret_cast<device float4 *>(PartO);
    const uint wr_sg = tid >> 5;   // 0..7
    const uint wr_ln = tid & 31u;  // 0..31 (32 float4 = 128 floats/row)
    const uint active_rows = m_cnt * 16u;
    for (uint r_blk = 0u; r_blk < active_rows; r_blk += 32u) {
        const uint r_lim = min(r_blk + 32u, active_rows);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO_full && !accO.is_valid_element(i)) continue;
            auto idx2 = accO.get_multidimensional_index(i);
            const uint r2 = uint(idx2[1]);
            if (r2 >= r_blk && r2 < r_lim) {
                sOut[(r2 - r_blk) * 128u + uint(idx2[0])] = accO[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = r_blk + wr_sg; rr < r_lim; rr += 8u) {
            const uint m_loc2 = rr >> 4;
            const uint qh2 = kvh * 16u + (rr & 15u);
            const uint64_t p_idx = (uint64_t(m_base + m_loc2) * 32ull + uint64_t(qh2)) * uint64_t(num_splits) + uint64_t(sp);
            const uint so = (rr - r_blk) * 128u + wr_ln * 4u;
            Po4[p_idx * 32ull + uint64_t(wr_ln)] = float4(sOut[so], sOut[so + 1u], sOut[so + 2u], sOut[so + 3u]);
        }
    }
    if (tid < active_rows) {
        const uint m_loc0 = tid >> 4;
        const uint qh0 = kvh * 16u + (tid & 15u);
        const uint64_t p_idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(num_splits) + uint64_t(sp);
        PartML[p_idx * 2ull] = sM[tid];
        PartML[p_idx * 2ull + 1ull] = sL[tid];
    }
}

template [[host_name("cand_m4_attn_m4_16q_mpp_sk")]]
kernel void cand_m4_attn_m8_16q_mpp_sk_impl<64, 64>(
    device const bfloat *, device const bfloat *, device const bfloat *,
    device float *, device float *, device const uint *, device const uint *,
    constant MGParams &, uint3, uint);

// ============================================================================
// 9. Climb 10A: BQ=32 (2-token x 16-head) 4-SG Page-Parallel FlashAttention (pp32_k128)
//    Odd-M guarded on masks, Out_bf16, and x_sum (0 OOB writes!).
// ============================================================================
template <int PAGE_K>
struct M4AttnPp32Scratch {
    bfloat sQ[32][128];
    bfloat sP[32][PAGE_K * 4];
    float  sPageMax[4][32];
    float  sPageSum[4][32];
    float  sM[32];
    float  sL[32];
    float  sMNext[32];
    float  sAlpha[32];
};

template <int PAGE_K>
inline void m4_attn_pf_gqa16_pp32_impl(
    threadgroup M4AttnPp32Scratch<PAGE_K> &sc,
    device const float  *Q,
    device const bfloat *K_cache,
    device const bfloat *V_cache,
    device const float  *Gate,
    device bfloat       *Out_bf16,
    device float        *x_sum,
    constant MGParams   &p,
    uint2 gid,
    uint tid)
{
    constexpr int BQ = 32;
    constexpr int STEP_K = PAGE_K * 4;
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint kvh = gid.x;
    const uint m0 = gid.y * 2u;
    if (kvh >= 2u || m0 >= M) return;
    const uint m1 = m0 + 1u;
    const bool has_m1 = (m1 < M);

    const uint pos0 = base_pos + m0;
    const uint pos1 = has_m1 ? (base_pos + m1) : pos0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start1 = (has_m1 && is_sliding != 0u && pos1 >= 2047u) ? (pos1 - 2047u) : 0u;
    const uint start_blk = start0 & ~uint(STEP_K - 1);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    for (uint r = sg; r < uint(BQ); r += 4u) {
        const uint tok_i = r >> 4;
        const uint qh = kvh * 16u + (r & 15u);
        if (tok_i == 0u || has_m1) {
            const uint gm = m0 + tok_i;
            const uint64_t q_off4 = (uint64_t(gm) * 4096u + uint64_t(qh) * 128u) >> 2;
            const float4 qv = ((device const float4 *)Q)[q_off4 + lane] * scale_log2;
            sc.sQ[r][lane * 4u + 0u] = bfloat(qv.x);
            sc.sQ[r][lane * 4u + 1u] = bfloat(qv.y);
            sc.sQ[r][lane * 4u + 2u] = bfloat(qv.z);
            sc.sQ[r][lane * 4u + 3u] = bfloat(qv.w);
        } else {
            sc.sQ[r][lane * 4u + 0u] = bfloat(0.0f);
            sc.sQ[r][lane * 4u + 1u] = bfloat(0.0f);
            sc.sQ[r][lane * 4u + 2u] = bfloat(0.0f);
            sc.sQ[r][lane * 4u + 3u] = bfloat(0.0f);
        }
    }
    if (tid < uint(BQ)) { sc.sM[tid] = -INFINITY; sc.sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, PAGE_K, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 32, STEP_K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sQ[0][0], dextents<int32_t, 2>(128, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sP[0][0], dextents<int32_t, 2>(STEP_K, BQ));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});
    auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)V_cache, dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    const auto idx0 = accS.get_multidimensional_index(uint16_t(0));
    const uint lane_y = uint(idx0[1]) & 7u;
    const bool lane_x0 = (uint(idx0[0]) == 0u);

    for (uint kp_blk = start_blk; kp_blk <= pos1; kp_blk += uint(STEP_K)) {
        const uint kp_page = kp_blk + sg * uint(PAGE_K);
        const uint slot_page = (is_sliding != 0u) ? (kp_page & 4095u) : kp_page;
        const uint64_t k_off = uint64_t(slot_page) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + k_off), dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});
        op_qk.run(tQ, tK, accS);

        float rmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        const bool full_page = has_m1 && (kp_page >= start1) && (kp_page + uint(PAGE_K - 1) <= pos0);
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                const uint strip = uint(accS.get_multidimensional_index(i)[1]) >> 3;
                rmax[strip] = max(rmax[strip], accS[i]);
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint kp = kp_page + uint(idx[0]);
                const uint row = uint(idx[1]);
                const bool ok = (row < 16u) ? (kp >= start0 && kp <= pos0)
                                            : (has_m1 && kp >= start1 && kp <= pos1);
                const float sv = ok ? accS[i] : -INFINITY;
                accS[i] = sv;
                rmax[row >> 3] = max(rmax[row >> 3], sv);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const float pm = m4_pp_row_max(rmax[b]);
            if (lane_x0) sc.sPageMax[sg][lane_y + b * 8u] = pm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new[4], al[4];
        bool any_rescale = false;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint ridx = lane_y + b * 8u;
            const float mo = sc.sM[ridx];
            const float mb = max(max(sc.sPageMax[0][ridx], sc.sPageMax[1][ridx]),
                                 max(sc.sPageMax[2][ridx], sc.sPageMax[3][ridx]));
            const float mn = max(mo, mb);
            m_new[b] = mn;
            const float a = (mo == -INFINITY || mn == -INFINITY) ? 0.0f
                            : (mn == mo ? 1.0f : fast::exp2(mo - mn));
            al[b] = a;
            if (a != 1.0f) any_rescale = true;
        }
        if (any_rescale) {
            for (uint16_t i = 0; i < capO; ++i) {
                accO[i] *= al[uint(accO.get_multidimensional_index(i)[1]) >> 3];
            }
        }

        float rsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                const uint strip = row >> 3;
                const float pv = fast::exp2(accS[i] - m_new[strip]);
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                rsum[strip] += pv;
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                const uint strip = row >> 3;
                const float sv = accS[i];
                const float pv = (sv == -INFINITY) ? 0.0f : fast::exp2(sv - m_new[strip]);
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                rsum[strip] += pv;
            }
        }
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const float ps = m4_pp_row_sum(rsum[b]);
            if (lane_x0) sc.sPageSum[sg][lane_y + b * 8u] = ps;
        }
        if (tid < uint(BQ)) {
            const float mo = sc.sM[tid];
            const float mb = max(max(sc.sPageMax[0][tid], sc.sPageMax[1][tid]),
                                 max(sc.sPageMax[2][tid], sc.sPageMax[3][tid]));
            const float mn = max(mo, mb);
            sc.sMNext[tid] = mn;
            sc.sAlpha[tid] = (mo == -INFINITY || mn == -INFINITY) ? 0.0f
                             : (mn == mo ? 1.0f : fast::exp2(mo - mn));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(BQ)) {
            const float psum = sc.sPageSum[0][tid] + sc.sPageSum[1][tid]
                             + sc.sPageSum[2][tid] + sc.sPageSum[3][tid];
            sc.sM[tid] = sc.sMNext[tid];
            sc.sL[tid] = fma(sc.sL[tid], sc.sAlpha[tid], psum);
        }

        const uint slot_blk = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t v_off = uint64_t(slot_blk) * 256ull + uint64_t(kvh) * 128ull + uint64_t(sg) * 32ull;
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + v_off), dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});
        op_pv.run(tP, tV, accO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat *sOut_bf = &sc.sQ[0][0];
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < capO; ++i) {
        auto idx = accO.get_multidimensional_index(i);
        const uint r2 = uint(idx[1]);
        const uint tok_i = r2 >> 4;
        if (tok_i != 0u && !has_m1) continue;
        const uint d = sg * 32u + uint(idx[0]);
        const float li = sc.sL[r2];
        const float ov = (li > 0.0f) ? (accO[i] / li) : 0.0f;
        const uint gm = m0 + tok_i;
        const uint64_t g_off = uint64_t(gm) * 4096ull + uint64_t(kvh * 16u + (r2 & 15u)) * 128ull + uint64_t(d);
        const bfloat ob = bfloat(ov / (1.0f + fast::exp2(-Gate[g_off] * l2e)));
        Out_bf16[g_off] = ob;
        sOut_bf[r2 * 128u + d] = ob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 4;
    const uint l16 = tid & 15u;
    {
        float s = 0.0f;
        const uint base_e = grp * 256u + l16 * 16u;
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
        const float gs = simd16_sum(s);
        if (l16 == 0u) x_sum[uint64_t(m0) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
    }
    if (has_m1) {
        float s = 0.0f;
        const uint base_e = 2048u + grp * 256u + l16 * 16u;
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
        const float gs = simd16_sum(s);
        if (l16 == 0u) x_sum[uint64_t(m1) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
    }
}

kernel void cand_m4_attn_pf_gqa16_pp32_k128(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    threadgroup M4AttnPp32Scratch<32> sc;
    m4_attn_pf_gqa16_pp32_impl<32>(sc, Q, K_cache, V_cache, Gate, Out_bf16, x_sum, p, gid, tid);
}

// ============================================================================
// 10. Climb 10A: Fast Vectorized Prefill Non-GEMM Kernels
//     (bf16_group_sum_pf, qk_norm_rope_kv_pf, post_res_prenorm_pf)
// ============================================================================

// Fast 8-SG prefill BF16 group sum (gs=256): 8 groups/TG, 8x fewer TGs, full occupancy!
// grid = (ceilDiv(K/256, 8), M, 1), tpg = (256, 1, 1)
kernel void mg_m4_bf16_group_sum_pf(
    device const bfloat *X     [[buffer(0)]],
    device float        *x_sum [[buffer(1)]],
    constant MGParams   &p     [[buffer(11)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x * 8u + sg;
    const uint m = gid.y;
    if (m >= M || g >= G) return;

    device const bfloat4 *X4 = (device const bfloat4 *)X + (uint64_t(m) * uint64_t(K >> 2)) + uint64_t(g << 6);
    const float4 v0 = float4(X4[lane * 2u]);
    const float4 v1 = float4(X4[lane * 2u + 1u]);
    const float4 s4 = v0 + v1;
    const float tot = simd_sum((s4.x + s4.y) + (s4.z + s4.w));
    if (lane == 0u) {
        x_sum[uint64_t(m) * uint64_t(G) + uint64_t(g)] = tot;
    }
}

// Fast zero-barrier prefill Q/K Weightless Head RMSNorm + Q*3.87 + RoPE + KV Write
// grid = (17, M, 1), tpg = (32, 1, 1): float2/bfloat2 coalesced I/O, 0 TG mem, 0 barriers!
kernel void mg_m4_qk_norm_rope_kv_pf(
    device float        *Q       [[buffer(0)]],
    device const float  *K_in    [[buffer(1)]],
    device const float  *V_in    [[buffer(2)]],
    device bfloat       *K_cache [[buffer(3)]],
    device bfloat       *V_cache [[buffer(4)]],
    constant MGParams   &p       [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const float eps = as_type<float>(p.u[4]);
    const float q_scale = as_type<float>(p.u[5]);
    const float theta = as_type<float>(p.u[6]);
    const uint pair_id = gid.x;
    const uint m = gid.y;
    if (pair_id >= 17u || m >= M) return;

    const uint pos = base_pos + m;
    float2 cs2 = float2(1.0f);
    float2 sn2 = float2(0.0f);
    if (is_sliding != 0u) {
        const float neg_log2_t = -log2(theta) * (1.0f / 64.0f);
        const float fpos = float(pos);
        float c0, c1;
        const float s0 = sincos(fpos * exp2(neg_log2_t * float(lane * 2u)), c0);
        const float s1 = sincos(fpos * exp2(neg_log2_t * float(lane * 2u + 1u)), c1);
        cs2 = float2(c0, c1);
        sn2 = float2(s0, s1);
    }

    if (pair_id < 16u) {
        device float2 *Q2 = (device float2 *)Q;
        const uint64_t q_tok_off2 = uint64_t(m) * 2048ull;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint hid = (pair_id << 1) + sub;
            const uint64_t qoff2 = q_tok_off2 + uint64_t(hid) * 64ull;
            float2 a = Q2[qoff2 + lane];
            float2 b = Q2[qoff2 + lane + 32u];
            const float sq = simd_sum(fma(a.x, a.x, fma(a.y, a.y, fma(b.x, b.x, b.y * b.y))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps) * q_scale;
            a *= inv;
            b *= inv;
            if (is_sliding != 0u) {
                const float2 na = a * cs2 - b * sn2;
                const float2 nb = b * cs2 + a * sn2;
                a = na;
                b = nb;
            }
            Q2[qoff2 + lane]       = a;
            Q2[qoff2 + lane + 32u] = b;
        }
    } else {
        const uint slot = (is_sliding != 0u) ? (pos & 4095u) : pos;
        device const float2 *K2 = (device const float2 *)K_in;
        device const float2 *V2 = (device const float2 *)V_in;
        device bfloat2 *Kc2 = (device bfloat2 *)K_cache;
        device bfloat2 *Vc2 = (device bfloat2 *)V_cache;
        #pragma unroll
        for (uint kvh = 0u; kvh < 2u; ++kvh) {
            const uint64_t koff2 = uint64_t(m) * 128ull + uint64_t(kvh) * 64ull;
            const uint64_t dst2  = uint64_t(slot) * 128ull + uint64_t(kvh) * 64ull;
            float2 a = K2[koff2 + lane];
            float2 b = K2[koff2 + lane + 32u];
            const float sq = simd_sum(fma(a.x, a.x, fma(a.y, a.y, fma(b.x, b.x, b.y * b.y))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps);
            a *= inv;
            b *= inv;
            if (is_sliding != 0u) {
                const float2 na = a * cs2 - b * sn2;
                const float2 nb = b * cs2 + a * sn2;
                a = na;
                b = nb;
            }
            Kc2[dst2 + lane]       = bfloat2(a);
            Kc2[dst2 + lane + 32u] = bfloat2(b);
            Vc2[dst2 + lane]       = bfloat2(V2[koff2 + lane]);
            Vc2[dst2 + lane + 32u] = bfloat2(V2[koff2 + lane + 32u]);
        }
    }
}

// Fast 8-SG vectorized float4/bfloat4 Post-Norm + Residual Add (+ Trace) + Next Pre-Norm + Inline x_sum
// H == 6656 (26 groups of 256 elems = 26 * 64 float4s); each SG owns 3-4 full 256-elem groups ->
// inline simd_sum gives exact x_sum[m, g] with ZERO sg_gsum TG memory and ZERO 3rd TG barrier!
// grid = (M, 1, 1), tpg = (256, 1, 1)
kernel void mg_m4_post_res_prenorm_pf(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device bfloat       *x_t16     [[buffer(7)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    (void)x_t16;
    const uint M = p.u[0];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint res_scale_bits = p.u[11];
    const uint gs64_mode = p.u[12];
    const uint skip_xsum = p.u[13];
    if (gid >= M) return;

    const uint64_t r4 = uint64_t(gid) * 1664ull;
    device float4        *hr4 = (device float4 *)h + r4;
    device const float4  *xr4 = (device const float4 *)x_in + r4;
    device const bfloat4 *wp4 = (device const bfloat4 *)w_post;
    device const bfloat4 *wn4 = (device const bfloat4 *)w_next;
    device bfloat4       *ob4 = (device bfloat4 *)out_bf16 + r4;
    const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
    device bfloat4       *tr4 = (device bfloat4 *)trace_buf +
        (uint64_t(trace_row_off + gid) * 5ull + tr_slot_safe) * 1664ull;

    float4 reg0[4], reg1[4];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint g = sg + k * 8u;
        if (g < 26u) {
            const uint base4 = g * 64u + lane;
            const float4 v0 = xr4[base4];
            const float4 v1 = xr4[base4 + 32u];
            reg0[k] = v0;
            reg1[k] = v1;
            const float4 sq = fma(v0, v0, v1 * v1);
            sum_sq1 += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }

    threadgroup float sg_buf1[8];
    threadgroup float sg_buf2[8];
    const float s1 = simd_sum(sum_sq1);
    if (lane == 0u) sg_buf1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = simd8_sum(sg_buf1[lane & 7u]);
    const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
    const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

    float sum_sq2 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint g = sg + k * 8u;
        if (g < 26u) {
            const uint base4 = g * 64u + lane;
            float4 w0 = float4(wp4[base4]);
            float4 w1 = float4(wp4[base4 + 32u]);
            if (centered1 != 0u) { w0 += 1.0f; w1 += 1.0f; }
            const float4 hn0 = fma(reg0[k] * inv1, w0, hr4[base4]);
            const float4 hn1 = fma(reg1[k] * inv1, w1, hr4[base4 + 32u]);
            hr4[base4]       = hn0;
            hr4[base4 + 32u] = hn1;
            if (trace_slot < 5u) {
                tr4[base4]       = bfloat4(hn0);
                tr4[base4 + 32u] = bfloat4(hn1);
            } else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                device bfloat4 *tr_all4 = (device bfloat4 *)trace_buf;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        const uint64_t tb = (uint64_t(trace_row_off + gid) * 5ull + uint64_t(ts)) * 1664ull;
                        tr_all4[tb + base4]       = bfloat4(hn0);
                        tr_all4[tb + base4 + 32u] = bfloat4(hn1);
                    }
                }
            }
            reg0[k] = hn0;
            reg1[k] = hn1;
            const float4 sq = fma(hn0, hn0, hn1 * hn1);
            sum_sq2 += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }

    if (do_next != 0u) {
        const float s2 = simd_sum(sum_sq2);
        if (lane == 0u) sg_buf2[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot2 = simd8_sum(sg_buf2[lane & 7u]);
        const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);
        device float *xs_row = x_sum + uint64_t(gid) * (gs64_mode != 0u ? 104ull : 26ull);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint g = sg + k * 8u;
            if (g < 26u) {
                const uint base4 = g * 64u + lane;
                float4 w0 = float4(wn4[base4]);
                float4 w1 = float4(wn4[base4 + 32u]);
                if (centered2 != 0u) { w0 += 1.0f; w1 += 1.0f; }
                const bfloat4 o0 = bfloat4(reg0[k] * inv2 * w0);
                const bfloat4 o1 = bfloat4(reg1[k] * inv2 * w1);
                ob4[base4]       = o0;
                ob4[base4 + 32u] = o1;
                if (skip_xsum == 0u) {
                    if (gs64_mode != 0u) {
                        const float s0 = simd16_sum((float(o0.x) + float(o0.y)) + (float(o0.z) + float(o0.w)));
                        const float s1 = simd16_sum((float(o1.x) + float(o1.y)) + (float(o1.z) + float(o1.w)));
                        if ((lane & 15u) == 0u) {
                            const uint sub = lane >> 4;
                            xs_row[g * 4u + sub]      = s0;
                            xs_row[g * 4u + 2u + sub] = s1;
                        }
                    } else {
                        const float4 sf = float4(o0) + float4(o1);
                        const float gs = simd_sum((sf.x + sf.y) + (sf.z + sf.w));
                        if (lane == 0u) xs_row[g] = gs;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 11. Climb 12: Hybrid Exact-Attn (TG-Staged uint4b) + Staged-Half MLP GEMMs
//     - Attention (qkv_gate + o_proj): exact TG-staged double-buffered uint4b
//       (NSG=2, 32x32x256, 19.16 TF, 0 weight rounding error -> exact softmax!)
//     - MLP (2-pass FP32-gate SwiGLU + down_proj): shared-stage double-buffered
//       TG-half (NSG=2, 32x32x64, 19.31-19.61 TF, 0 bf16_group_sum, 0 rescale!)
// ============================================================================
// Fast half4 weight dequant into threadgroup half stage (exact single-round IEEE fma)
inline void m4_deq32_to_tg_half(uint4 packed, half sc, half off, threadgroup half *dst) {
    const uint ws[4] = {packed.x, packed.y, packed.z, packed.w};
    threadgroup half4 *d4 = reinterpret_cast<threadgroup half4 *>(dst);
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        d4[w * 2u + 0u] = fma(half4(half(u & 15u), half((u >> 4) & 15u), half((u >> 8) & 15u), half((u >> 12) & 15u)), sc, off);
        d4[w * 2u + 1u] = fma(half4(half((u >> 16) & 15u), half((u >> 20) & 15u), half((u >> 24) & 15u), half((u >> 28) & 15u)), sc, off);
    }
}

#define M4_STAGED_KLOOP(T_X, M0, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB) \
    do { \
        uint4 p_cur = *reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB) * 16ull); \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            const half2 so = (BASE_WSO)[uint64_t(g) * 32ull]; \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 4096ull + uint64_t(SUB) * 16ull; \
            const int kbase = int(g << 8); \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 32ull); \
            { auto sX0 = (T_X).template slice<64, 32>(kbase + 0, (M0)); (OP).run(sX0, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 64ull); \
            { auto sX1 = (T_X).template slice<64, 32>(kbase + 64, (M0)); (OP).run(sX1, (B1), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            p_cur = *reinterpret_cast<device const uint4 *>(gwp + 96ull); \
            { auto sX2 = (T_X).template slice<64, 32>(kbase + 128, (M0)); (OP).run(sX2, (B0), (ACC)); } \
            m4_deq32_to_tg_half(p_cur, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB) * 32u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (g + 1u < (G_CNT)) p_cur = *reinterpret_cast<device const uint4 *>(gwp + 4096ull); \
            { auto sX3 = (T_X).template slice<64, 32>(kbase + 192, (M0)); (OP).run(sX3, (B1), (ACC)); } \
        } \
    } while (0)

// Staged-Half Single Q4 GEMM (o_proj [p.u[8]=0: bf16 X] & down_proj [p.u[8]=1: fp16 X*0.125 -> *8.0f]!)
kernel void mg_m4_q4_staged_gemm_m64(
    device const ushort       *X_raw [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint x_is_f16_s8 = p.u[8];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const int M_ext = ((M + 63) / 64) * 64;
    const bool sg_active = (m0 < M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup half stage[2 * 32 * 64];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    if (x_is_f16_s8 != 0u) {
        auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)X_raw, dextents<int32_t, 2>(K, M_ext));
        auto a0 = tX.template slice<64, 32>(0, m0_safe);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        const uint16_t cap = acc.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        M4_STAGED_KLOOP(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        if (!sg_active) return;
        const bool inside_m = (m0 + 32 <= M);
        for (uint16_t i = 0; i < cap; ++i) {
            auto idx = acc.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (!inside_m && gm >= M) continue;
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i] * 8.0f;
        }
    } else {
        auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)X_raw, dextents<int32_t, 2>(K, M_ext));
        auto a0 = tX.template slice<64, 32>(0, m0_safe);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        const uint16_t cap = acc.get_capacity();
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
        M4_STAGED_KLOOP(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);
        if (!sg_active) return;
        const bool inside_m = (m0 + 32 <= M);
        for (uint16_t i = 0; i < cap; ++i) {
            auto idx = acc.get_multidimensional_index(i);
            const int gm = m0 + idx[1];
            if (!inside_m && gm >= M) continue;
            Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
        }
    }
}

// Staged-Half Multi-Projection Q4 GEMM (Q+K+V+Gate, BM_TG=64, BM_SG=32, NSG=2, BN=32, KS=64)
kernel void mg_m4_q4_staged_multi_m64(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint gx = gid.x;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i, nt;
    device float *Y_ptr;
    if (gx < t0) {
        proj_i = 0u; nt = gx; Y_ptr = Y0;
    } else if (gx < t0 + t1) {
        proj_i = 1u; nt = gx - t0; Y_ptr = Y1;
    } else if (gx < t0 + t1 + t2) {
        proj_i = 2u; nt = gx - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gx - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const int M_ext = ((M + 63) / 64) * 64;
    const bool sg_active = (m0 < M);

    threadgroup half stage[2 * 32 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const int m0_safe = sg_active ? m0 : m0_tg;
    auto a0 = tX.template slice<64, 32>(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    M4_STAGED_KLOOP(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

// 2-Pass MLP Pass 1: Staged-Half gate_proj reading FP16 X*0.125 (100% bit-identical to ANE input!) -> FP32 G_out (*8.0)
kernel void mg_m4_q4_staged_gate_m64(
    device const half         *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *G_out [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const int M_ext = ((M + 63) / 64) * 64;
    const bool sg_active = (m0 < M);

    threadgroup half stage[2 * 32 * 64];
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const int m0_safe = sg_active ? m0 : m0_tg;
    auto a0 = tX.template slice<64, 32>(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    M4_STAGED_KLOOP(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        G_out[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i] * 8.0f;
    }
}

// 2-Pass MLP Pass 2: Staged-Half up_proj reading FP16 X*0.125 -> SiLU(G_in) * (up*8.0) -> out_bf16!
kernel void mg_m4_q4_staged_up_swiglu_m64(
    device const half         *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device const float        *G_in     [[buffer(2)]],
    device bfloat             *out_bf16 [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * 64;
    const int m0 = m0_tg + int(sg) * 32;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const int M_ext = ((M + 63) / 64) * 64;
    const bool sg_active = (m0 < M);

    threadgroup half stage[2 * 32 * 64];
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const int m0_safe = sg_active ? m0 : m0_tg;
    auto a0 = tX.template slice<64, 32>(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 4096ull + uint64_t(row) * 128ull;
    device const half2 *base_wso = d.wso + nt_g * 32ull + uint64_t(row);

    M4_STAGED_KLOOP(tX, m0_safe, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub);

    if (!sg_active) return;
    const float l2e = 1.4426950408889634f;
    const bool inside_m = (m0 + 32 <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        const uint64_t off = uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0]);
        const float gv = G_in[off];
        out_bf16[off] = bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * (acc[i] * 8.0f));
    }
}
#undef M4_STAGED_KLOOP

// KV-head-outer (grid=(M, 2, 1)) Reversed-M Page-Parallel FlashAttention WITH inline x_sum!
template <int PAGE_K>
inline void m4_attn_pf_gqa16_pp_kvh_impl(
    threadgroup M4AttnPpScratch<PAGE_K> &sc,
    device const float  *Q,
    device const bfloat *K_cache,
    device const bfloat *V_cache,
    device const float  *Gate,
    device bfloat       *Out_bf16,
    device float        *x_sum,
    constant MGParams   &p,
    uint2 gid,
    uint tid)
{
    constexpr int BQ = 16;
    constexpr int STEP_K = PAGE_K * 4;
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint kvh = gid.y;
    const uint m0 = (M > 0u) ? ((M - 1u) - gid.x) : gid.x;
    if (kvh >= 2u || gid.x >= M) return;

    const uint pos0 = base_pos + m0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start_blk = start0 & ~uint(STEP_K - 1);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    for (uint r = sg; r < uint(BQ); r += 4u) {
        const uint qh = kvh * 16u + r;
        const uint64_t q_off4 = (uint64_t(m0) * 4096u + uint64_t(qh) * 128u) >> 2;
        const float4 qv = ((device const float4 *)Q)[q_off4 + lane] * scale_log2;
        sc.sQ[r][lane * 4u + 0u] = bfloat(qv.x);
        sc.sQ[r][lane * 4u + 1u] = bfloat(qv.y);
        sc.sQ[r][lane * 4u + 2u] = bfloat(qv.z);
        sc.sQ[r][lane * 4u + 3u] = bfloat(qv.w);
    }
    if (tid < uint(BQ)) { sc.sM[tid] = -INFINITY; sc.sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, PAGE_K, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 32, STEP_K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sQ[0][0], dextents<int32_t, 2>(128, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sc.sP[0][0], dextents<int32_t, 2>(STEP_K, BQ));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});
    auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)V_cache, dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    const auto idx0 = accS.get_multidimensional_index(uint16_t(0));
    const uint lane_y = uint(idx0[1]) & 7u;
    const bool lane_x0 = (uint(idx0[0]) == 0u);

    for (uint kp_blk = start_blk; kp_blk <= pos0; kp_blk += uint(STEP_K)) {
        const uint kp_page = kp_blk + sg * uint(PAGE_K);
        const uint slot_page = (is_sliding != 0u) ? (kp_page & 4095u) : kp_page;
        const uint64_t k_off = uint64_t(slot_page) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + k_off), dextents<int32_t, 2>(128, PAGE_K), array<int32_t, 2>{1, 256});
        op_qk.run(tQ, tK, accS);

        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        const bool full_page = (kp_page >= start0) && (kp_page + uint(PAGE_K - 1) <= pos0);
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                if (uint(accS.get_multidimensional_index(i)[1]) < 8u) rmax0 = max(rmax0, accS[i]);
                else rmax1 = max(rmax1, accS[i]);
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint kp = kp_page + uint(idx[0]);
                const float sv = (kp >= start0 && kp <= pos0) ? accS[i] : -INFINITY;
                accS[i] = sv;
                if (uint(idx[1]) < 8u) rmax0 = max(rmax0, sv);
                else rmax1 = max(rmax1, sv);
            }
        }
        const float pm0 = m4_pp_row_max(rmax0);
        const float pm1 = m4_pp_row_max(rmax1);
        if (lane_x0) {
            sc.sPageMax[sg][lane_y]      = pm0;
            sc.sPageMax[sg][lane_y + 8u] = pm1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float m_old0 = sc.sM[lane_y];
        const float m_old1 = sc.sM[lane_y + 8u];
        const float m_blk0 = max(max(sc.sPageMax[0][lane_y],      sc.sPageMax[1][lane_y]),
                                 max(sc.sPageMax[2][lane_y],      sc.sPageMax[3][lane_y]));
        const float m_blk1 = max(max(sc.sPageMax[0][lane_y + 8u], sc.sPageMax[1][lane_y + 8u]),
                                 max(sc.sPageMax[2][lane_y + 8u], sc.sPageMax[3][lane_y + 8u]));
        const float m_new0 = max(m_old0, m_blk0);
        const float m_new1 = max(m_old1, m_blk1);
        const float al0 = (m_old0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f
                          : (m_new0 == m_old0 ? 1.0f : fast::exp2(m_old0 - m_new0));
        const float al1 = (m_old1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f
                          : (m_new1 == m_old1 ? 1.0f : fast::exp2(m_old1 - m_new1));

        if (al0 != 1.0f || al1 != 1.0f) {
            for (uint16_t i = 0; i < capO; ++i) {
                accO[i] *= (uint(accO.get_multidimensional_index(i)[1]) < 8u) ? al0 : al1;
            }
        }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        if (full_page) {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                const float pv = fast::exp2(accS[i] - ((row < 8u) ? m_new0 : m_new1));
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                if (row < 8u) rsum0 += pv; else rsum1 += pv;
            }
        } else {
            for (uint16_t i = 0; i < capS; ++i) {
                auto idx = accS.get_multidimensional_index(i);
                const uint col = uint(idx[0]), row = uint(idx[1]);
                const float sv = accS[i];
                const float pv = (sv == -INFINITY) ? 0.0f : fast::exp2(sv - ((row < 8u) ? m_new0 : m_new1));
                sc.sP[row][sg * uint(PAGE_K) + col] = bfloat(pv);
                if (row < 8u) rsum0 += pv; else rsum1 += pv;
            }
        }
        const float ps0 = m4_pp_row_sum(rsum0);
        const float ps1 = m4_pp_row_sum(rsum1);
        if (lane_x0) {
            sc.sPageSum[sg][lane_y]      = ps0;
            sc.sPageSum[sg][lane_y + 8u] = ps1;
            if (sg == 0u) {
                sc.sMNext[lane_y]      = m_new0;
                sc.sMNext[lane_y + 8u] = m_new1;
                sc.sAlpha[lane_y]      = al0;
                sc.sAlpha[lane_y + 8u] = al1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(BQ)) {
            const float psum = sc.sPageSum[0][tid] + sc.sPageSum[1][tid]
                             + sc.sPageSum[2][tid] + sc.sPageSum[3][tid];
            sc.sM[tid] = sc.sMNext[tid];
            sc.sL[tid] = fma(sc.sL[tid], sc.sAlpha[tid], psum);
        }

        const uint slot_blk = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t v_off = uint64_t(slot_blk) * 256ull + uint64_t(kvh) * 128ull + uint64_t(sg) * 32ull;
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + v_off), dextents<int32_t, 2>(32, STEP_K), array<int32_t, 2>{1, 256});
        op_pv.run(tP, tV, accO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat *sOut_bf = &sc.sQ[0][0];
    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < capO; ++i) {
        auto idx = accO.get_multidimensional_index(i);
        const uint r2 = uint(idx[1]);
        const uint d  = sg * 32u + uint(idx[0]);
        const float li = sc.sL[r2];
        const float ov = (li > 0.0f) ? (accO[i] / li) : 0.0f;
        const uint64_t g_off = uint64_t(m0) * 4096ull + uint64_t(kvh * 16u + r2) * 128ull + uint64_t(d);
        const bfloat ob = bfloat(ov / (1.0f + fast::exp2(-Gate[g_off] * l2e)));
        Out_bf16[g_off] = ob;
        sOut_bf[r2 * 128u + d] = ob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint grp = tid >> 4;
    const uint l16 = tid & 15u;
    float s = 0.0f;
    const uint base_e = grp * 256u + l16 * 16u;
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) s += float(sOut_bf[base_e + c]);
    const float gs = simd16_sum(s);
    if (l16 == 0u) x_sum[uint64_t(m0) * 16ull + uint64_t(kvh * 8u + grp)] = gs;
}

kernel void cand_m4_attn_pf_gqa16_pp_k128_kvh(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    threadgroup M4AttnPpScratch<32> sc;
    m4_attn_pf_gqa16_pp_kvh_impl<32>(sc, Q, K_cache, V_cache, Gate, Out_bf16, x_sum, p, gid, tid);
}

kernel void cand_m4_attn_pf_gqa16_pp_k256_kvh(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    threadgroup M4AttnPpScratch<64> sc;
    m4_attn_pf_gqa16_pp_kvh_impl<64>(sc, Q, K_cache, V_cache, Gate, Out_bf16, x_sum, p, gid, tid);
}

// Coalesced 32x32 tiled transpose: x_tmp [M, H] fp16 -> ane_x [H, S] fp16 (zero-pads M..S-1, 0 BF16 loss!)
// grid = (ceilDiv(S, 32), ceilDiv(H, 32), 1), tpg = (256, 1, 1) -> 32x8 logical tile!
kernel void mg_m4_ane_write_x_tiled(
    device const half *x_tmp [[buffer(0)]],
    device half       *ane_x [[buffer(1)]],
    constant MGParams &p     [[buffer(11)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0], H = p.u[1], S = p.u[2];
    threadgroup half tile[32][33];
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint m0 = gid.x * 32u, h0 = gid.y * 32u;
    #pragma unroll
    for (uint r = ly; r < 32u; r += 8u) {
        const uint m = m0 + r;
        const uint h = h0 + lx;
        tile[r][lx] = (m < M && h < H) ? x_tmp[uint64_t(m) * uint64_t(H) + uint64_t(h)] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = ly; r < 32u; r += 8u) {
        const uint h = h0 + r;
        const uint s = m0 + lx;
        if (h < H && s < S) ane_x[uint64_t(h) * uint64_t(S) + uint64_t(s)] = tile[lx][r];
    }
}

// Coalesced 32x32 tiled join: y_f32 [M, H] += ane_y [H, S] fp16 * ane_out_scale (with isfinite guard)
// grid = (ceilDiv(M, 32), ceilDiv(H, 32), 1), tpg = (256, 1, 1) -> 32x8 logical tile!
kernel void mg_m4_ane_join_y_tiled(
    device float       *y_f32 [[buffer(0)]],
    device const half  *ane_y [[buffer(1)]],
    constant MGParams  &p     [[buffer(11)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0], H = p.u[1], S = p.u[2];
    const float sc = as_type<float>(p.u[3]);
    threadgroup half tile[32][33];
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint m0 = gid.x * 32u, h0 = gid.y * 32u;
    #pragma unroll
    for (uint r = ly; r < 32u; r += 8u) {
        const uint h = h0 + r;
        const uint s = m0 + lx;
        tile[r][lx] = (h < H && s < S) ? ane_y[uint64_t(h) * uint64_t(S) + uint64_t(s)] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = ly; r < 32u; r += 8u) {
        const uint m = m0 + r;
        const uint h = h0 + lx;
        if (m < M && h < H) {
            const float av = float(tile[lx][r]);
            if (isfinite(av)) {
                const uint64_t off = uint64_t(m) * uint64_t(H) + uint64_t(h);
                y_f32[off] = fma(av, sc, y_f32[off]);
            }
        }
    }
}

// Bit-exact Post-Norm + Residual Add (+ Trace) + Next Pre-Norm WITH inline x_sum AND coalesced half(yf*0.125) tmp!
// Matches mg_ane_post_res_prenorm_f32 FP32 arithmetic identically, enabling 3x faster tiled ANE transpose!
kernel void mg_m4_post_res_prenorm_ane_tmp(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device half         *ane_x_tmp [[buffer(7)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint write_ane_tmp = p.u[9];
    const float ane_in_scale = as_type<float>(p.u[10]);
    const uint res_scale_bits = p.u[11];
    if (gid >= M) return;

    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];

    const uint64_t r0 = uint64_t(gid) * 6656u;
    device float        *hr = h + r0;
    device const float  *xr = x_in + r0;
    device bfloat       *ob = out_bf16 + r0;
    const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
    device bfloat       *tr = trace_buf +
        (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 6656u;

    float reg[7];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const float v = xr[i * 1024u + tid];
        reg[i] = v;
        sum_sq1 = fma(v, v, sum_sq1);
    }
    if (tid < 512u) {
        const float v = xr[6144u + tid];
        reg[6] = v;
        sum_sq1 = fma(v, v, sum_sq1);
    }

    const float s1 = simd_sum(sum_sq1);
    if (simd_lane == 0u) sg_buf1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = simd_sum(sg_buf1[simd_lane]);
    const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
    const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

    float sum_sq2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint idx = i * 1024u + tid;
        float w1 = float(w_post[idx]);
        if (centered1 != 0u) w1 += 1.0f;
        const float hn = hr[idx] + reg[i] * inv1 * w1;
        hr[idx] = hn;
        if (trace_slot < 5u) tr[idx] = bfloat(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                }
            }
        }
        reg[i] = hn;
        sum_sq2 = fma(hn, hn, sum_sq2);
    }
    if (tid < 512u) {
        const uint idx = 6144u + tid;
        float w1 = float(w_post[idx]);
        if (centered1 != 0u) w1 += 1.0f;
        const float hn = hr[idx] + reg[6] * inv1 * w1;
        hr[idx] = hn;
        if (trace_slot < 5u) tr[idx] = bfloat(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                }
            }
        }
        reg[6] = hn;
        sum_sq2 = fma(hn, hn, sum_sq2);
    }

    if (do_next != 0u) {
        const float s2 = simd_sum(sum_sq2);
        if (simd_lane == 0u) sg_buf2[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot2 = simd_sum(sg_buf2[simd_lane]);
        const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);

        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx = i * 1024u + tid;
            float w2 = float(w_next[idx]);
            if (centered2 != 0u) w2 += 1.0f;
            const float yf = reg[i] * inv2 * w2;
            if (write_ane_tmp == 2u) {
                ob[idx] = bfloat(yf);
                ane_x_tmp[r0 + idx] = half(yf * ane_in_scale);
            } else if (write_ane_tmp != 0u) {
                ((device half *)ob)[idx] = half(yf * ane_in_scale);
            } else {
                ob[idx] = bfloat(yf);
            }
        }
        if (tid < 512u) {
            const uint idx = 6144u + tid;
            float w2 = float(w_next[idx]);
            if (centered2 != 0u) w2 += 1.0f;
            const float yf = reg[6] * inv2 * w2;
            if (write_ane_tmp == 2u) {
                ob[idx] = bfloat(yf);
                ane_x_tmp[r0 + idx] = half(yf * ane_in_scale);
            } else if (write_ane_tmp != 0u) {
                ((device half *)ob)[idx] = half(yf * ane_in_scale);
            } else {
                ob[idx] = bfloat(yf);
            }
        }
    }
}

// ============================================================================
// CLS Stage-1 Telemetry Kernel (2-pass exact per-row softmax over vocab V)
// Matches mk_cls_stage1_telemetry in src/mega/cls/cls.metal mathematically:
//   1 threadgroup (256 threads = 8 simdgroups) per row in 0..M-1.
//   Outputs 6 little-endian f32 (24 bytes) per row:
//     (nll_bits, entropy_bits, p1, p2, p3, p4)
//   Tie-preserving simd+TG top-4 merge, scalar lid, zero NaN propagation.
//   p.u[0] = M (rows), p.u[1] = V (vocab), p.u[2] = x_stride (0 => V),
//   p.u[3] = y_stride (0 => 6), p.u[4] = tgt_off, p.u[5] = out_row_off.
// ============================================================================
constant float MG_CLS_LOG2E = 1.4426950408889634f;

inline bool mg_cls_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

inline bool mg_cls_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

inline float4 mg_cls_top4_insert(float4 t, float v) {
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

inline float4 mg_cls_top4_merge(float4 a, float4 b) {
    float out[4];
    uint ia = 0u;
    uint ib = 0u;
    #pragma unroll
    for (uint idx = 0u; idx < 4u; ++idx) {
        const float va = (ia == 0u) ? a.x : ((ia == 1u) ? a.y : ((ia == 2u) ? a.z : a.w));
        const float vb = (ib == 0u) ? b.x : ((ib == 1u) ? b.y : ((ib == 2u) ? b.z : b.w));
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

inline float4 mg_cls_simd_top4_reduce(float4 t) {
    #pragma unroll
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        const float4 other = float4(
            simd_shuffle_down(t.x, delta),
            simd_shuffle_down(t.y, delta),
            simd_shuffle_down(t.z, delta),
            simd_shuffle_down(t.w, delta)
        );
        t = mg_cls_top4_merge(t, other);
    }
    return t;
}

kernel void mg_cls_telemetry(
    device const float *logits    [[buffer(0)]],
    device const uint  *targets   [[buffer(1)]],
    device float       *out_stats [[buffer(2)]],
    constant MGParams  &p         [[buffer(11)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]],
    uint simd                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    const uint M = p.u[0];
    const uint V = p.u[1];
    threadgroup float4 tg_top4[8];
    threadgroup uint tg_nan[8];
    threadgroup float tg_se[8];
    threadgroup float tg_sve[8];
    if (row >= M || V == 0u) return;

    const uint x_stride = (p.u[2] != 0u) ? p.u[2] : V;
    const uint y_stride = (p.u[3] != 0u) ? p.u[3] : 6u;
    const uint tgt_off = p.u[4];
    const uint out_row_off = p.u[5];
    device const float *row_logits = logits + uint64_t(row) * uint64_t(x_stride);
    device float *out = out_stats + uint64_t(out_row_off + row) * uint64_t(y_stride);

    // Pass 1: exact row max + tie-preserving top-4 logit values + IEEE NaN check.
    float4 top4 = float4(-INFINITY);
    uint local_nan = 0u;
    for (uint j = lid; j < V; j += 256u) {
        const float v = row_logits[j];
        if (mg_cls_is_nan(v)) {
            local_nan = 1u;
        } else {
            top4 = mg_cls_top4_insert(top4, v);
        }
    }
    top4 = mg_cls_simd_top4_reduce(top4);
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
            const float4 other = float4(
                simd_shuffle_down(sg.x, delta),
                simd_shuffle_down(sg.y, delta),
                simd_shuffle_down(sg.z, delta),
                simd_shuffle_down(sg.w, delta)
            );
            sg = mg_cls_top4_merge(sg, other);
        }
        nv = simd_max(nv);
        if (lane == 0u) {
            tg_top4[0] = sg;
            tg_nan[0] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 global_top4 = tg_top4[0];
    const float max_val = global_top4.x;
    if (tg_nan[0] != 0u || !mg_cls_is_finite(max_val)) {
        if (lid == 0u) {
            for (uint k = 0u; k < 6u; ++k) out[k] = 0.0f;
        }
        return;
    }

    // Pass 2: exact sum(exp(v - max)) and sum((v - max) * exp(v - max)) in FP32.
    float local_se = 0.0f;
    float local_sve = 0.0f;
    for (uint j = lid; j < V; j += 256u) {
        const float diff = row_logits[j] - max_val;
        const float e = metal::precise::exp(diff);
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
        const bool valid = mg_cls_is_finite(sum_exp) && (sum_exp > 0.0f) && mg_cls_is_finite(sum_v_exp);
        const float inv_se = valid ? (1.0f / sum_exp) : 0.0f;
        const float log_se = valid ? metal::precise::log(sum_exp) : 0.0f;
        float h_bits = valid ? metal::max(0.0f, (log_se - sum_v_exp * inv_se) * MG_CLS_LOG2E) : 0.0f;
        if (!mg_cls_is_finite(h_bits)) h_bits = 0.0f;

        const uint target = targets[tgt_off + row];
        float nll_bits = 0.0f;
        if (valid && target < V) {
            const float tl = row_logits[target];
            if (mg_cls_is_finite(tl)) {
                const float raw_nll = metal::max(0.0f, (max_val + log_se - tl) * MG_CLS_LOG2E);
                if (mg_cls_is_finite(raw_nll)) nll_bits = raw_nll;
            }
        }

        const float p1 = (valid && mg_cls_is_finite(global_top4.x)) ? (metal::precise::exp(global_top4.x - max_val) * inv_se) : 0.0f;
        const float p2 = (valid && mg_cls_is_finite(global_top4.y)) ? (metal::precise::exp(global_top4.y - max_val) * inv_se) : 0.0f;
        const float p3 = (valid && mg_cls_is_finite(global_top4.z)) ? (metal::precise::exp(global_top4.z - max_val) * inv_se) : 0.0f;
        const float p4 = (valid && mg_cls_is_finite(global_top4.w)) ? (metal::precise::exp(global_top4.w - max_val) * inv_se) : 0.0f;

        out[0] = nll_bits;
        out[1] = h_bits;
        out[2] = mg_cls_is_finite(p1) ? p1 : 0.0f;
        out[3] = mg_cls_is_finite(p2) ? p2 : 0.0f;
        out[4] = mg_cls_is_finite(p3) ? p3 : 0.0f;
        out[5] = mg_cls_is_finite(p4) ? p4 : 0.0f;
    }
}

// ============================================================================
// 12. Native INT8 (MLX-8bit, gs=64, flags=2) Metal 4 Kernels
//     wp_tiled: [N/32, K/256, 32, 256] uchar (XOR-centered signed char: code ^ 0x80u)
//     wso_gs64: [N/32, K/256, 4, 32] uint (lo16 = exact BF16 sc, hi16 = exact BF16 bi)
//     Exact math: w = float(q_i8) * sc + fma(128.0f, sc, bi); 0 TG SRAM, 0 K-loop barriers!
// ============================================================================
__attribute__((always_inline)) inline float2 mg_m4_unpack_bf16_sc_mid(uint u) {
    const float sc = as_type<float>((u & 0xFFFFu) << 16);
    const float bi = as_type<float>(u & 0xFFFF0000u);
    return float2(sc, fma(128.0f, sc, bi));
}

__attribute__((always_inline)) inline void q8_mma_8cols(
    thread float2 &dot_acc, uint lo4_u, uint hi4_u, vec<bfloat, 8> bq)
{
    const bfloat4 blo = bfloat4(float4(as_type<char4>(lo4_u)));
    const bfloat4 bhi = bfloat4(float4(as_type<char4>(hi4_u)));
    thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
    sgmatrix::mma_acc<bfloat>(dot_acc, bfloat2(blo.x, bhi.x), b[0]);
    sgmatrix::mma_acc<bfloat>(dot_acc, bfloat2(blo.y, bhi.y), b[1]);
    sgmatrix::mma_acc<bfloat>(dot_acc, bfloat2(blo.z, bhi.z), b[2]);
    sgmatrix::mma_acc<bfloat>(dot_acc, bfloat2(blo.w, bhi.w), b[3]);
}

// Register-direct INT8 gs=64 K-loop on wp_tiled uint4 (128-bit coalesced loads, M<=8)
template <uint NF>
__attribute__((always_inline)) inline void run_reg_mma_q8_gs64_kloop_u4(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 2u) ? (K >> 5) : (K >> 6);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) acc[nf] = float2(0.0f);
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);

    device const uint4 *wp_u4  = reinterpret_cast<device const uint4 *>(wp);
    device const uint  *wso_u32 = reinterpret_cast<device const uint *>(wso);
    device const uint4 *pW[NF];
    device const uint  *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u4 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso_u32 + tidx0 * 128ull + uint64_t(nr_nf[nf]);
    }

    uint4 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

    for (uint g = g0; g < g1; ++g) {
        float2 sums64[4];
        if (xsum_s64 == 2u) {
            const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
            const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
            const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
            const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
            sums64[0] = float2(a0.x + a0.y, a1.x + a1.y);
            sums64[1] = float2(a0.z + a0.w, a1.z + a1.w);
            sums64[2] = float2(b0.x + b0.y, b1.x + b1.y);
            sums64[3] = float2(b0.z + b0.w, b1.z + b1.w);
        } else {
            const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
            const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
            sums64[0] = float2(vx0.x, vx1.x);
            sums64[1] = float2(vx0.y, vx1.y);
            sums64[2] = float2(vx0.z, vx1.z);
            sums64[3] = float2(vx0.w, vx1.w);
        }
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const bool more = (sub < 3u) || (g + 1u < g1);
            if (sub < 3u) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
            } else if (g + 1u < g1) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
            }
            float2 so_nf[NF];
            float2 dot_acc[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = mg_m4_unpack_bf16_sc_mid(pWso[nf][sub * 32u]);
                dot_acc[nf] = float2(0.0f);
            }
            {
                const vec<bfloat, 8> bq0 = xt[sub * 64u];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) q8_mma_8cols(dot_acc[nf], cur[nf].x, cur[nf].y, bq0);
            }
            {
                const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) q8_mma_8cols(dot_acc[nf], cur[nf].z, cur[nf].w, bq1);
            }
            const float2 sum64 = sums64[sub];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                acc[nf] = fma(sum64, so_nf[nf].y, fma(dot_acc[nf], so_nf[nf].x, acc[nf]));
            }
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
            }
        }
        xt += 256u;
        #pragma unroll
        for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
    }
}

// Register-direct INT8 gs=64 2-slab K-loop (M=9..16, reads each INT8 weight ONCE across both 8-row slabs)
template <uint NF>
__attribute__((always_inline)) inline void run_reg_mma_q8_gs64_kloop_u4_m16(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc0)[NF],
    thread float2 (&acc1)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 2u) ? (K >> 5) : (K >> 6);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) { acc0[nf] = float2(0.0f); acc1[nf] = float2(0.0f); }
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);
    device const float *xs2 = x_sum + uint64_t(fn + 8u) * uint64_t(G_sum);
    device const float *xs3 = x_sum + uint64_t(fn + 9u) * uint64_t(G_sum);

    device const uint4 *wp_u4  = reinterpret_cast<device const uint4 *>(wp);
    device const uint  *wso_u32 = reinterpret_cast<device const uint *>(wso);
    device const uint4 *pW[NF];
    device const uint  *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u4 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso_u32 + tidx0 * 128ull + uint64_t(nr_nf[nf]);
    }

    uint4 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
    device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

    for (uint g = g0; g < g1; ++g) {
        float2 sums64_0[4], sums64_1[4];
        if (xsum_s64 == 2u) {
            const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
            const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
            const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
            const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
            const float4 a2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u];
            const float4 b2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u + 1u];
            const float4 a3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u];
            const float4 b3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u + 1u];
            sums64_0[0] = float2(a0.x + a0.y, a1.x + a1.y);
            sums64_0[1] = float2(a0.z + a0.w, a1.z + a1.w);
            sums64_0[2] = float2(b0.x + b0.y, b1.x + b1.y);
            sums64_0[3] = float2(b0.z + b0.w, b1.z + b1.w);
            sums64_1[0] = float2(a2.x + a2.y, a3.x + a3.y);
            sums64_1[1] = float2(a2.z + a2.w, a3.z + a3.w);
            sums64_1[2] = float2(b2.x + b2.y, b3.x + b3.y);
            sums64_1[3] = float2(b2.z + b2.w, b3.z + b3.w);
        } else {
            const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
            const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
            const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
            const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
            sums64_0[0] = float2(vx0.x, vx1.x); sums64_0[1] = float2(vx0.y, vx1.y);
            sums64_0[2] = float2(vx0.z, vx1.z); sums64_0[3] = float2(vx0.w, vx1.w);
            sums64_1[0] = float2(vx2.x, vx3.x); sums64_1[1] = float2(vx2.y, vx3.y);
            sums64_1[2] = float2(vx2.z, vx3.z); sums64_1[3] = float2(vx2.w, vx3.w);
        }
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const bool more = (sub < 3u) || (g + 1u < g1);
            if (sub < 3u) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
            } else if (g + 1u < g1) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
            }
            float2 so_nf[NF], dot0[NF], dot1[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = mg_m4_unpack_bf16_sc_mid(pWso[nf][sub * 32u]);
                dot0[nf] = float2(0.0f);
                dot1[nf] = float2(0.0f);
            }
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const bfloat4 blo = bfloat4(float4(as_type<char4>(cur[nf].x)));
                const bfloat4 bhi = bfloat4(float4(as_type<char4>(cur[nf].y)));
                const bfloat2 w0 = bfloat2(blo.x, bhi.x), w1 = bfloat2(blo.y, bhi.y);
                const bfloat2 w2 = bfloat2(blo.z, bhi.z), w3 = bfloat2(blo.w, bhi.w);
                {
                    const vec<bfloat, 8> bq = xt0[sub * 64u];
                    thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                }
                {
                    const vec<bfloat, 8> bq = xt1[sub * 64u];
                    thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                }
            }
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const bfloat4 blo = bfloat4(float4(as_type<char4>(cur[nf].z)));
                const bfloat4 bhi = bfloat4(float4(as_type<char4>(cur[nf].w)));
                const bfloat2 w0 = bfloat2(blo.x, bhi.x), w1 = bfloat2(blo.y, bhi.y);
                const bfloat2 w2 = bfloat2(blo.z, bhi.z), w3 = bfloat2(blo.w, bhi.w);
                {
                    const vec<bfloat, 8> bq = xt0[sub * 64u + 32u];
                    thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b[3]);
                }
                {
                    const vec<bfloat, 8> bq = xt1[sub * 64u + 32u];
                    thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b[0]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b[1]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b[2]);
                    sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b[3]);
                }
            }
            const float2 s64_0 = sums64_0[sub];
            const float2 s64_1 = sums64_1[sub];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                acc0[nf] = fma(s64_0, so_nf[nf].y, fma(dot0[nf], so_nf[nf].x, acc0[nf]));
                acc1[nf] = fma(s64_1, so_nf[nf].y, fma(dot1[nf], so_nf[nf].x, acc1[nf]));
            }
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
            }
        }
        xt0 += 256u;
        xt1 += 256u;
        #pragma unroll
        for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
    }
}

kernel void mg_m4_q8_gs64_candC_m8(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 2u;
    constexpr uint COLS_TG = 64u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_q8_gs64_kloop_u4<NF>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc);

    threadgroup uint arrival[1];
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival[0])) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

kernel void mg_m4_q8_gs64_candC_m16(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_q8_gs64_kloop_u4_m16<NF>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc0[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc0[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 8u < M) {
                float v = acc1[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 9u < M) {
                float v = acc1[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

kernel void mg_m4_q8_gs64_multi_m8(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 2u;
    constexpr uint COLS_TG = 64u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; local_n0 = n_glob - acc_n; break; }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_q8_gs64_kloop_u4<NF>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc);

    threadgroup uint arrival[1];
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival[0])) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc[nf].y;
        }
    }
}

kernel void mg_m4_q8_gs64_multi_m16(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; local_n0 = n_glob - acc_n; break; }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_q8_gs64_kloop_u4_m16<NF>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc0[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc0[nf].y;
            if (fn + 8u < M) Y[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = acc1[nf].x;
            if (fn + 9u < M) Y[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = acc1[nf].y;
        }
    }
}

// Single-pass fused Gate + Up + SwiGLU + X_t16_B + 32-col x_sum (INT8 gs=64, M<=8, KS=2, tx=256)
kernel void mg_m4_q8_gs64_gu_candC_m8(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint KS = 2u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = K >> 6;

    const uint ks = sg >> 2;
    const uint sg_n = sg & 3u;
    const uint g0 = (ks * G) / KS;
    const uint g1 = ((ks + 1u) * G) / KS;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nt = gid.x;
    const uint nr = sg_n * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);

    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * 128ull + uint64_t(nr);
        device const uint4 *pWg = reinterpret_cast<device const uint4 *>(d_g.wp) + off0;
        device const uint4 *pWu = reinterpret_cast<device const uint4 *>(d_u.wp) + off0;
        device const uint  *pWsoG = reinterpret_cast<device const uint *>(d_g.wso) + woff0;
        device const uint  *pWsoU = reinterpret_cast<device const uint *>(d_u.wso) + woff0;
        uint4 cur_g = *pWg;
        uint4 cur_u = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

        for (uint g = g0; g < g1; ++g) {
            const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
            const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
            const float2 sums64[4] = {
                float2(vx0.x, vx1.x), float2(vx0.y, vx1.y),
                float2(vx0.z, vx1.z), float2(vx0.w, vx1.w)
            };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                uint4 nxt_g, nxt_u;
                if (sub < 3u) {
                    nxt_g = pWg[(sub + 1u) * 4u];
                    nxt_u = pWu[(sub + 1u) * 4u];
                } else if (g + 1u < g1) {
                    pWg += 512u; nxt_g = *pWg;
                    pWu += 512u; nxt_u = *pWu;
                }
                const float2 so_g = mg_m4_unpack_bf16_sc_mid(pWsoG[sub * 32u]);
                const float2 so_u = mg_m4_unpack_bf16_sc_mid(pWsoU[sub * 32u]);
                float2 dot_g = float2(0.0f);
                float2 dot_u = float2(0.0f);
                {
                    const vec<bfloat, 8> bq0 = xt[sub * 64u];
                    q8_mma_8cols(dot_g, cur_g.x, cur_g.y, bq0);
                    q8_mma_8cols(dot_u, cur_u.x, cur_u.y, bq0);
                }
                {
                    const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                    q8_mma_8cols(dot_g, cur_g.z, cur_g.w, bq1);
                    q8_mma_8cols(dot_u, cur_u.z, cur_u.w, bq1);
                }
                const float2 sum64 = sums64[sub];
                acc_g = fma(sum64, so_g.y, fma(dot_g, so_g.x, acc_g));
                acc_u = fma(sum64, so_u.y, fma(dot_u, so_u.x, acc_u));
                if (more) { cur_g = nxt_g; cur_u = nxt_u; }
            }
            xt += 256u;
            pWsoG += 128u;
            pWsoU += 128u;
        }
    }

    threadgroup float4 sRed[KS - 1u][128];
    const uint loc_tid = (sg_n << 5) | lane;
    if (ks > 0u) {
        sRed[ks - 1u][loc_tid] = float4(acc_g.x, acc_g.y, acc_u.x, acc_u.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_s[4][8];
    if (ks == 0u) {
        const float4 rv = sRed[0][loc_tid];
        acc_g += rv.xy;
        acc_u += rv.zw;
        float s0 = 0.0f, s1 = 0.0f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f), v1 = bfloat(0.0f);
            if (fn < M) {
                const float g = acc_g.x;
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = acc_g.y;
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.y);
                s1 = float(v1);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
        }
        s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 16u);
        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 8u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

// Single-pass fused Gate + Up + SwiGLU + X_t16_B + 32-col x_sum (INT8 gs=64, M=9..16, KS=1, tx=128)
kernel void mg_m4_q8_gs64_gu_candC_m16(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = K >> 6;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nt = gid.x;
    const uint nr = sg * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g0 = float2(0.0f), acc_u0 = float2(0.0f);
    float2 acc_g1 = float2(0.0f), acc_u1 = float2(0.0f);

    const uint64_t tidx0 = uint64_t(nt) * uint64_t(G);
    const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    const uint64_t woff0 = tidx0 * 128ull + uint64_t(nr);
    device const uint4 *pWg = reinterpret_cast<device const uint4 *>(d_g.wp) + off0;
    device const uint4 *pWu = reinterpret_cast<device const uint4 *>(d_u.wp) + off0;
    device const uint  *pWsoG = reinterpret_cast<device const uint *>(d_g.wso) + woff0;
    device const uint  *pWsoU = reinterpret_cast<device const uint *>(d_u.wso) + woff0;
    uint4 cur_g = *pWg;
    uint4 cur_u = *pWu;

    device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
    device const float *xs2 = x_sum_in + uint64_t(fn + 8u) * uint64_t(G_sum);
    device const float *xs3 = x_sum_in + uint64_t(fn + 9u) * uint64_t(G_sum);
    device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(fm * 4u + c);
    device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

    for (uint g = 0u; g < G; ++g) {
        const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
        const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
        const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
        const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
        const float2 sums64_0[4] = { float2(vx0.x, vx1.x), float2(vx0.y, vx1.y), float2(vx0.z, vx1.z), float2(vx0.w, vx1.w) };
        const float2 sums64_1[4] = { float2(vx2.x, vx3.x), float2(vx2.y, vx3.y), float2(vx2.z, vx3.z), float2(vx2.w, vx3.w) };
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const bool more = (sub < 3u) || (g + 1u < G);
            uint4 nxt_g, nxt_u;
            if (sub < 3u) {
                nxt_g = pWg[(sub + 1u) * 4u];
                nxt_u = pWu[(sub + 1u) * 4u];
            } else if (g + 1u < G) {
                pWg += 512u; nxt_g = *pWg;
                pWu += 512u; nxt_u = *pWu;
            }
            const float2 so_g = mg_m4_unpack_bf16_sc_mid(pWsoG[sub * 32u]);
            const float2 so_u = mg_m4_unpack_bf16_sc_mid(pWsoU[sub * 32u]);
            float2 dg0 = float2(0.0f), du0 = float2(0.0f);
            float2 dg1 = float2(0.0f), du1 = float2(0.0f);
            {
                const vec<bfloat, 8> bq = xt0[sub * 64u];
                q8_mma_8cols(dg0, cur_g.x, cur_g.y, bq);
                q8_mma_8cols(du0, cur_u.x, cur_u.y, bq);
            }
            {
                const vec<bfloat, 8> bq = xt1[sub * 64u];
                q8_mma_8cols(dg1, cur_g.x, cur_g.y, bq);
                q8_mma_8cols(du1, cur_u.x, cur_u.y, bq);
            }
            {
                const vec<bfloat, 8> bq = xt0[sub * 64u + 32u];
                q8_mma_8cols(dg0, cur_g.z, cur_g.w, bq);
                q8_mma_8cols(du0, cur_u.z, cur_u.w, bq);
            }
            {
                const vec<bfloat, 8> bq = xt1[sub * 64u + 32u];
                q8_mma_8cols(dg1, cur_g.z, cur_g.w, bq);
                q8_mma_8cols(du1, cur_u.z, cur_u.w, bq);
            }
            const float2 s64_0 = sums64_0[sub];
            const float2 s64_1 = sums64_1[sub];
            acc_g0 = fma(s64_0, so_g.y, fma(dg0, so_g.x, acc_g0));
            acc_u0 = fma(s64_0, so_u.y, fma(du0, so_u.x, acc_u0));
            acc_g1 = fma(s64_1, so_g.y, fma(dg1, so_g.x, acc_g1));
            acc_u1 = fma(s64_1, so_u.y, fma(du1, so_u.x, acc_u1));
            if (more) { cur_g = nxt_g; cur_u = nxt_u; }
        }
        xt0 += 256u; xt1 += 256u;
        pWsoG += 128u; pWsoU += 128u;
    }

    threadgroup float sg_s[4][16];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (col < N) {
        bfloat v0 = bfloat(0.0f), v1 = bfloat(0.0f), v2 = bfloat(0.0f), v3 = bfloat(0.0f);
        if (fn < M) {
            const float g = acc_g0.x;
            v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.x);
            s0 = float(v0);
        }
        if (fn + 1u < M) {
            const float g = acc_g0.y;
            v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.y);
            s1 = float(v1);
        }
        if (fn + 8u < M) {
            const float g = acc_g1.x;
            v2 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.x);
            s2 = float(v2);
        }
        if (fn + 9u < M) {
            const float g = acc_g1.y;
            v3 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.y);
            s3 = float(v3);
        }
        const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
        X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
        X_t16_out[((uint64_t(vec_idx) + uint64_t(N)) << 2) | uint64_t(col & 3u)] = bfloat2(v2, v3);
    }

    s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 16u);
    s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 16u);
    s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 16u);
    s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 16u);

    if (fm == 0u) {
        sg_s[sg][fn] = s0;
        sg_s[sg][fn + 1u] = s1;
        sg_s[sg][fn + 8u] = s2;
        sg_s[sg][fn + 9u] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 16u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

// Portable Double-Buffered TG-Staged BF16 x INT8 (gs=64) Prefill Kernels (Apple9 M3/M4 + Apple10 M5!)
// 2 SGs (tx=64), 8 KB TG SRAM (stage[2][32][64] bfloat), 0 x_sum, exact gs=64 FP32->BF16 weight staging!
// BM_SG=16 -> BM_TG=32; BM_SG=32 -> BM_TG=64.
__attribute__((always_inline)) inline void m4_deq32_q8_to_tg_bf(
    uint4 p0, uint4 p1, float sc, float mid, threadgroup bfloat *dst)
{
    threadgroup bfloat4 *d4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
    d4[0] = bfloat4(fma(float4(as_type<char4>(p0.x)), sc, mid));
    d4[1] = bfloat4(fma(float4(as_type<char4>(p0.y)), sc, mid));
    d4[2] = bfloat4(fma(float4(as_type<char4>(p0.z)), sc, mid));
    d4[3] = bfloat4(fma(float4(as_type<char4>(p0.w)), sc, mid));
    d4[4] = bfloat4(fma(float4(as_type<char4>(p1.x)), sc, mid));
    d4[5] = bfloat4(fma(float4(as_type<char4>(p1.y)), sc, mid));
    d4[6] = bfloat4(fma(float4(as_type<char4>(p1.z)), sc, mid));
    d4[7] = bfloat4(fma(float4(as_type<char4>(p1.w)), sc, mid));
}

#define M4_Q8_STAGED_KLOOP(T_X, M0, BM_SG, BASE_WP, BASE_WSO, G_CNT, STAGE, B0, B1, OP, ACC, ROW, SUB2) \
    do { \
        device const uint4 *p_init = reinterpret_cast<device const uint4 *>((BASE_WP) + uint64_t(SUB2) * 32ull); \
        uint4 q0 = p_init[0], q1 = p_init[1]; \
        for (uint g = 0u; g < (G_CNT); ++g) { \
            device const uchar *gwp = (BASE_WP) + uint64_t(g) * 8192ull + uint64_t(SUB2) * 32ull; \
            device const uint *gwso = (BASE_WSO) + uint64_t(g) * 128ull; \
            const int kbase = int(g << 8); \
            { \
                const float2 so = mg_m4_unpack_bf16_sc_mid(gwso[0u]); \
                m4_deq32_q8_to_tg_bf(q0, q1, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB2) * 32u); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                device const uint4 *pn = reinterpret_cast<device const uint4 *>(gwp + 64ull); \
                q0 = pn[0]; q1 = pn[1]; \
                auto sX0 = (T_X).template slice<64, BM_SG>(kbase + 0, (M0)); \
                (OP).run(sX0, (B0), (ACC)); \
            } \
            { \
                const float2 so = mg_m4_unpack_bf16_sc_mid(gwso[32u]); \
                m4_deq32_q8_to_tg_bf(q0, q1, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB2) * 32u); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                device const uint4 *pn = reinterpret_cast<device const uint4 *>(gwp + 128ull); \
                q0 = pn[0]; q1 = pn[1]; \
                auto sX1 = (T_X).template slice<64, BM_SG>(kbase + 64, (M0)); \
                (OP).run(sX1, (B1), (ACC)); \
            } \
            { \
                const float2 so = mg_m4_unpack_bf16_sc_mid(gwso[64u]); \
                m4_deq32_q8_to_tg_bf(q0, q1, so.x, so.y, (STAGE) + (ROW) * 64u + (SUB2) * 32u); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                device const uint4 *pn = reinterpret_cast<device const uint4 *>(gwp + 192ull); \
                q0 = pn[0]; q1 = pn[1]; \
                auto sX2 = (T_X).template slice<64, BM_SG>(kbase + 128, (M0)); \
                (OP).run(sX2, (B0), (ACC)); \
            } \
            { \
                const float2 so = mg_m4_unpack_bf16_sc_mid(gwso[96u]); \
                m4_deq32_q8_to_tg_bf(q0, q1, so.x, so.y, (STAGE) + 2048u + (ROW) * 64u + (SUB2) * 32u); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                if (g + 1u < (G_CNT)) { \
                    device const uint4 *pn = reinterpret_cast<device const uint4 *>(gwp + 8192ull); \
                    q0 = pn[0]; q1 = pn[1]; \
                } \
                auto sX3 = (T_X).template slice<64, BM_SG>(kbase + 192, (M0)); \
                (OP).run(sX3, (B1), (ACC)); \
            } \
        } \
    } while (0)

template <int BM_SG>
kernel void mg_m4_q8_gs64_prefill_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM_TG = BM_SG * 2;
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * BM_TG;
    const int m0 = m0_tg + int(sg) * BM_SG;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : G;
    const int M_ext = ((M + BM_TG - 1) / BM_TG) * BM_TG;
    const bool sg_active = (m0 < M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup bfloat stage[2 * 32 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM_SG, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tX.template slice<64, BM_SG>(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub2 = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_w);
    device const uchar *base_wp = d.wp + nt_g * 8192ull + uint64_t(row) * 256ull;
    device const uint *base_wso = reinterpret_cast<device const uint *>(d.wso) + nt_g * 128ull + uint64_t(row);

    M4_Q8_STAGED_KLOOP(tX, m0_safe, BM_SG, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub2);

    if (!sg_active) return;
    const bool inside_m = (m0 + BM_SG <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        float v = acc[i];
        if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = v;
    }
}

template [[host_name("mg_m4_q8_gs64_prefill_m32")]]
kernel void mg_m4_q8_gs64_prefill_impl<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_m4_q8_gs64_prefill_m64")]]
kernel void mg_m4_q8_gs64_prefill_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, constant MGParams &, uint2, uint, uint);

template <int BM_SG>
kernel void mg_m4_q8_gs64_multi_prefill_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM_TG = BM_SG * 2;
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const int m0_tg = int(gid.y) * BM_TG;
    const int m0 = m0_tg + int(sg) * BM_SG;
    if (m0_tg >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i, nt;
    device float *Y_ptr;
    if (gid.x < t0) { proj_i = 0u; nt = gid.x; Y_ptr = Y0; }
    else if (gid.x < t0 + t1) { proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1; }
    else if (gid.x < t0 + t1 + t2) { proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(nt) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const int M_ext = ((M + BM_TG - 1) / BM_TG) * BM_TG;
    const bool sg_active = (m0 < M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup bfloat stage[2 * 32 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM_SG, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tX.template slice<64, BM_SG>(0, m0_safe);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint row = tid >> 1;
    const uint sub2 = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wp = d.wp + nt_g * 8192ull + uint64_t(row) * 256ull;
    device const uint *base_wso = reinterpret_cast<device const uint *>(d.wso) + nt_g * 128ull + uint64_t(row);

    M4_Q8_STAGED_KLOOP(tX, m0_safe, BM_SG, base_wp, base_wso, G, stage, b0, b1, op, acc, row, sub2);

    if (!sg_active) return;
    const bool inside_m = (m0 + BM_SG <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = acc[i];
    }
}

template [[host_name("mg_m4_q8_gs64_multi_prefill_m32")]]
kernel void mg_m4_q8_gs64_multi_prefill_impl<16>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    constant MGParams &, uint2, uint, uint);

template [[host_name("mg_m4_q8_gs64_multi_prefill_m64")]]
kernel void mg_m4_q8_gs64_multi_prefill_impl<32>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    constant MGParams &, uint2, uint, uint);

// Fused Gate + Up + SwiGLU Portable TG-Staged BF16 x INT8 (gs=64) Prefill (tx=64, 8 KB TG SRAM, 0 x_sum!)
template <int BM_SG>
kernel void mg_m4_q8_gs64_gu_prefill_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM_TG = BM_SG * 2;
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint desc_base = p.u[3];

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0_tg = int(gid.y) * BM_TG;
    const int m0 = m0_tg + int(sg) * BM_SG;
    if (m0_tg >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;
    const int M_ext = ((M + BM_TG - 1) / BM_TG) * BM_TG;
    const bool sg_active = (m0 < M);
    const int m0_safe = sg_active ? m0 : m0_tg;

    threadgroup bfloat stage[2 * 32 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt0(stage, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> bt1(stage + 2048, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
    auto b0 = bt0.template slice<64, 32>(0, 0);
    auto b1 = bt1.template slice<64, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM_SG, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tX.template slice<64, BM_SG>(0, m0_safe);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma unroll
    for (uint16_t i = 0; i < cap; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    const uint row = tid >> 1;
    const uint sub2 = tid & 1u;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uchar *base_wpg = dg.wp + nt_g * 8192ull + uint64_t(row) * 256ull;
    device const uchar *base_wpu = du.wp + nt_g * 8192ull + uint64_t(row) * 256ull;
    device const uint *base_wsog = reinterpret_cast<device const uint *>(dg.wso) + nt_g * 128ull + uint64_t(row);
    device const uint *base_wsou = reinterpret_cast<device const uint *>(du.wso) + nt_g * 128ull + uint64_t(row);

    for (uint g = 0u; g < G; ++g) {
        device const uchar *gwpg = base_wpg + uint64_t(g) * 8192ull + uint64_t(sub2) * 32ull;
        device const uchar *gwpu = base_wpu + uint64_t(g) * 8192ull + uint64_t(sub2) * 32ull;
        device const uint *gwsog = base_wsog + uint64_t(g) * 128ull;
        device const uint *gwsou = base_wsou + uint64_t(g) * 128ull;
        const int kbase = int(g << 8);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            device const uint4 *pg = reinterpret_cast<device const uint4 *>(gwpg + uint64_t(s) * 64ull);
            device const uint4 *pu = reinterpret_cast<device const uint4 *>(gwpu + uint64_t(s) * 64ull);
            const float2 sog = mg_m4_unpack_bf16_sc_mid(gwsog[s * 32u]);
            const float2 sou = mg_m4_unpack_bf16_sc_mid(gwsou[s * 32u]);
            m4_deq32_q8_to_tg_bf(pg[0], pg[1], sog.x, sog.y, stage + row * 64u + sub2 * 32u);
            m4_deq32_q8_to_tg_bf(pu[0], pu[1], sou.x, sou.y, stage + 2048u + row * 64u + sub2 * 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sX = tX.template slice<64, BM_SG>(kbase + int(s << 6), m0_safe);
            op.run(sX, b0, acc_g);
            op.run(sX, b1, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_active) return;
    const float l2e = 1.4426950408889634f;
    const bool inside_m = (m0 + BM_SG <= M);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gm = m0 + idx[1];
        if (!inside_m && gm >= M) continue;
        const float gv = acc_g[i];
        out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] =
            bfloat((gv / (1.0f + fast::exp2(-gv * l2e))) * acc_u[i]);
    }
}

template [[host_name("mg_m4_q8_gs64_gu_prefill_m32")]]
kernel void mg_m4_q8_gs64_gu_prefill_impl<16>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_m4_q8_gs64_gu_prefill_m64")]]
kernel void mg_m4_q8_gs64_gu_prefill_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, constant MGParams &, uint2, uint, uint);
#undef M4_Q8_STAGED_KLOOP

// ============================================================================
// 15. Apple10 / M5 NAX Double-Buffered TG-Staged BN=64 GEMM Suite
//     - Reads device bfloat X directly (ZERO x_sum, ZERO X_t16!)
//     - Unified template across QMODE: 0=gs256 Q4, 1=gs64 Q4, 2=gs64 Q8
//     - 2D GROUP_M=8 L2 swizzle, 16 KiB double-buffered TG half stage
//     - Deterministic SAL Split-K for M<=32 (16x64, 32x64), direct for M>32 (64x64, 128x64)
//     - Fused Gate+Up+SwiGLU for M<=64, 2-pass Up+SwiGLU for M>64
// ============================================================================

inline void mg_m5_swizzle(uint tgid, uint m_tiles, uint n_tiles, thread uint &tm, thread uint &tn) {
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

__attribute__((always_inline)) inline void mg_m5_unpack_q4_8(
    uint vw, half sc, half off, thread half4 &lo, thread half4 &hi)
{
    const half4 q0 = half4(
        half(vw & 0xfu), half((vw >> 4u) & 0xfu),
        half((vw >> 8u) & 0xfu), half((vw >> 12u) & 0xfu));
    const half4 q1 = half4(
        half((vw >> 16u) & 0xfu), half((vw >> 20u) & 0xfu),
        half((vw >> 24u) & 0xfu), half((vw >> 28u) & 0xfu));
    lo = fma(q0, sc, off);
    hi = fma(q1, sc, off);
}

__attribute__((always_inline)) inline half4 mg_m5_unpack_q8_4(uint vw, float sc, float mid) {
    return half4(fma(float4(as_type<char4>(vw)), sc, mid));
}

template <uint QMODE, uint NSG>
__attribute__((always_inline)) inline void mg_m5_load_w64(
    device const uchar *wp,
    device const half2 *wso,
    uint G_w,
    uint n0,
    uint N,
    uint kt,
    uint lid,
    threadgroup half *Ws)
{
    constexpr uint ELEMS = (NSG == 8u) ? 16u : 32u;
    const uint wr = (NSG == 8u) ? (lid >> 2) : (lid >> 1);
    const uint wc = (NSG == 8u) ? (lid & 3u) : (lid & 1u);
    const uint gn = min(n0 + wr, N - 1u);
    const uint nt = gn >> 5;
    const uint r  = gn & 31u;
    const uint g  = kt >> 2;
    const uint sub = kt & 3u;
    const uint64_t tidx = uint64_t(nt) * uint64_t(G_w) + uint64_t(g);
    threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(Ws + wr * 64u + wc * ELEMS);

    if constexpr (QMODE == 2u) {
        const uint wso_u = reinterpret_cast<device const uint *>(wso)[tidx * 128ull + uint64_t(sub) * 32ull + uint64_t(r)];
        const float2 so = mg_m4_unpack_bf16_sc_mid(wso_u);
        device const uchar *wptr = wp + tidx * 8192ull + uint64_t(r) * 256ull + uint64_t(sub) * 64ull + uint64_t(wc) * uint64_t(ELEMS);
        if constexpr (NSG == 8u) {
            const uint4 pk = *reinterpret_cast<device const uint4 *>(wptr);
            wd[0] = mg_m5_unpack_q8_4(pk.x, so.x, so.y);
            wd[1] = mg_m5_unpack_q8_4(pk.y, so.x, so.y);
            wd[2] = mg_m5_unpack_q8_4(pk.z, so.x, so.y);
            wd[3] = mg_m5_unpack_q8_4(pk.w, so.x, so.y);
        } else {
            device const uint4 *p4 = reinterpret_cast<device const uint4 *>(wptr);
            const uint4 p0 = p4[0];
            const uint4 p1 = p4[1];
            wd[0] = mg_m5_unpack_q8_4(p0.x, so.x, so.y);
            wd[1] = mg_m5_unpack_q8_4(p0.y, so.x, so.y);
            wd[2] = mg_m5_unpack_q8_4(p0.z, so.x, so.y);
            wd[3] = mg_m5_unpack_q8_4(p0.w, so.x, so.y);
            wd[4] = mg_m5_unpack_q8_4(p1.x, so.x, so.y);
            wd[5] = mg_m5_unpack_q8_4(p1.y, so.x, so.y);
            wd[6] = mg_m5_unpack_q8_4(p1.z, so.x, so.y);
            wd[7] = mg_m5_unpack_q8_4(p1.w, so.x, so.y);
        }
    } else {
        const half2 so = (QMODE == 1u)
            ? wso[tidx * 128ull + uint64_t(sub) * 32ull + uint64_t(r)]
            : wso[tidx * 32ull + uint64_t(r)];
        const half sc = so.x;
        const half off = so.y;
        device const uchar *wptr = wp + tidx * 4096ull + uint64_t(r) * 128ull + uint64_t(sub) * 32ull + uint64_t(wc) * uint64_t(ELEMS >> 1);
        if constexpr (NSG == 8u) {
            const uint2 pk = *reinterpret_cast<device const uint2 *>(wptr);
            half4 lo0, hi0, lo1, hi1;
            mg_m5_unpack_q4_8(pk.x, sc, off, lo0, hi0);
            mg_m5_unpack_q4_8(pk.y, sc, off, lo1, hi1);
            wd[0] = lo0; wd[1] = hi0;
            wd[2] = lo1; wd[3] = hi1;
        } else {
            const uint4 pk = *reinterpret_cast<device const uint4 *>(wptr);
            half4 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            mg_m5_unpack_q4_8(pk.x, sc, off, lo0, hi0);
            mg_m5_unpack_q4_8(pk.y, sc, off, lo1, hi1);
            mg_m5_unpack_q4_8(pk.z, sc, off, lo2, hi2);
            mg_m5_unpack_q4_8(pk.w, sc, off, lo3, hi3);
            wd[0] = lo0; wd[1] = hi0;
            wd[2] = lo1; wd[3] = hi1;
            wd[4] = lo2; wd[5] = hi2;
            wd[6] = lo3; wd[7] = hi3;
        }
    }
}

// ---- Family A: Single GEMM (Split-K SAL for BM=16/32, Direct Prefill for BM=64/128) ----
template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_single_sk_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = (SK > 1u) ? (tgid / mn_tiles) : 0u;
    const uint tile_id = (SK > 1u) ? (tgid - sk * mn_tiles) : tgid;
    uint tm = 0u, tn = 0u;
    mg_m5_swizzle(tile_id, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint n_kt = K >> 6;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : (K >> 8);
    const uint kt_per = (SK > 1u) ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = (SK > 1u) ? (sk * kt_per) : 0u;
    const uint kt1 = (SK > 1u) ? min(kt0 + kt_per, n_kt) : n_kt;

    alignas(16) threadgroup half Ws0[64 * 64], Ws1[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (kt0 < kt1) {
        mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt0, lid, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kt_count = kt1 - kt0;
        for (uint i = 0u; i < kt_count; ++i) {
            const uint kt = kt0 + i;
            if (i + 1u < kt_count) {
                mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt + 1u, lid, (((i + 1u) & 1u) == 0u) ? Ws0 : Ws1);
            }
            auto sX = tX.slice(int(kt << 6), 0);
            if ((i & 1u) == 0u) op.run(sX, tWs0, acc);
            else                op.run(sX, tWs1, acc);
            if (i + 1u < kt_count) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    if (SK == 1u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint row = m0 + uint(idx[1]);
            if (inside || (row < M && col < N)) {
                float v = acc[i];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(row) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = uint64_t(BM) * 64ull;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 64ull + uint64_t(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            const uint64_t elem = uint64_t(idx[1]) * 64ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(row) * uint64_t(N) + uint64_t(col)] = sum;
        }
    }
}

template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_single_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint n_kt = K >> 6;
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : (K >> 8);

    alignas(16) threadgroup half Ws0[64 * 64], Ws1[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, 0u, lid, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kt = 0u; kt < n_kt; ++kt) {
        if (kt + 1u < n_kt) {
            mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt + 1u, lid, (((kt + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        }
        auto sX = tX.slice(int(kt << 6), 0);
        if ((kt & 1u) == 0u) op.run(sX, tWs0, acc);
        else                 op.run(sX, tWs1, acc);
        if (kt + 1u < n_kt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            float v = acc[i];
            if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(row) * uint64_t(N) + uint64_t(col)] = v;
        }
    }
}

// ---- Family B: Multi-Projection GEMM (QKV+Gate / Draft QKV / Draft KV Commit) ----
template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_multi_sk_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device coherent(device) float *PartSal [[buffer(6)]],
    device atomic_uint            *locks   [[buffer(7)]],
    constant MGParams             &p       [[buffer(11)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    if (M == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint t0 = (descs[desc_base + 0u].N + 63u) >> 6;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 63u) >> 6) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 63u) >> 6) : 0u;
    const uint t3 = (n_projs > 3u) ? ((descs[desc_base + 3u].N + 63u) >> 6) : 0u;
    const uint n_tiles = t0 + t1 + t2 + t3;
    const uint m_tiles = (M + BM - 1u) / BM;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = (SK > 1u) ? (tgid / mn_tiles) : 0u;
    const uint tile_id = (SK > 1u) ? (tgid - sk * mn_tiles) : tgid;
    uint tm = 0u, tn_g = 0u;
    mg_m5_swizzle(tile_id, m_tiles, n_tiles, tm, tn_g);

    uint proj_i, tn_loc;
    device float *Y_ptr;
    if (tn_g < t0) { proj_i = 0u; tn_loc = tn_g; Y_ptr = Y0; }
    else if (tn_g < t0 + t1) { proj_i = 1u; tn_loc = tn_g - t0; Y_ptr = Y1; }
    else if (tn_g < t0 + t1 + t2) { proj_i = 2u; tn_loc = tn_g - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; tn_loc = tn_g - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint m0 = tm * BM;
    const uint n0 = tn_loc * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint n_kt = K >> 6;
    const uint G_w = K >> 8;
    const uint kt_per = (SK > 1u) ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = (SK > 1u) ? (sk * kt_per) : 0u;
    const uint kt1 = (SK > 1u) ? min(kt0 + kt_per, n_kt) : n_kt;

    alignas(16) threadgroup half Ws0[64 * 64], Ws1[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (kt0 < kt1) {
        mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt0, lid, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kt_count = kt1 - kt0;
        for (uint i = 0u; i < kt_count; ++i) {
            const uint kt = kt0 + i;
            if (i + 1u < kt_count) {
                mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt + 1u, lid, (((i + 1u) & 1u) == 0u) ? Ws0 : Ws1);
            }
            auto sX = tX.slice(int(kt << 6), 0);
            if ((i & 1u) == 0u) op.run(sX, tWs0, acc);
            else                op.run(sX, tWs1, acc);
            if (i + 1u < kt_count) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    if (SK == 1u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint row = m0 + uint(idx[1]);
            if (inside || (row < M && col < N)) {
                Y_ptr[uint64_t(row) * uint64_t(N) + uint64_t(col)] = acc[i];
            }
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = uint64_t(BM) * 64ull;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        PartSal[my_off + uint64_t(idx[1]) * 64ull + uint64_t(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            const uint64_t elem = uint64_t(idx[1]) * 64ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + elem];
                }
            }
            Y_ptr[uint64_t(row) * uint64_t(N) + uint64_t(col)] = sum;
        }
    }
}

template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_multi_pf_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lid                         [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    if (M == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint t0 = (descs[desc_base + 0u].N + 63u) >> 6;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 63u) >> 6) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 63u) >> 6) : 0u;
    const uint t3 = (n_projs > 3u) ? ((descs[desc_base + 3u].N + 63u) >> 6) : 0u;
    const uint n_tiles = t0 + t1 + t2 + t3;
    const uint m_tiles = (M + BM - 1u) / BM;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn_g = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, tm, tn_g);

    uint proj_i, tn_loc;
    device float *Y_ptr;
    if (tn_g < t0) { proj_i = 0u; tn_loc = tn_g; Y_ptr = Y0; }
    else if (tn_g < t0 + t1) { proj_i = 1u; tn_loc = tn_g - t0; Y_ptr = Y1; }
    else if (tn_g < t0 + t1 + t2) { proj_i = 2u; tn_loc = tn_g - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; tn_loc = tn_g - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint m0 = tm * BM;
    const uint n0 = tn_loc * 64u;
    if (m0 >= M || n0 >= N) return;

    const uint n_kt = K >> 6;
    const uint G_w = K >> 8;

    alignas(16) threadgroup half Ws0[64 * 64], Ws1[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, 0u, lid, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kt = 0u; kt < n_kt; ++kt) {
        if (kt + 1u < n_kt) {
            mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt + 1u, lid, (((kt + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        }
        auto sX = tX.slice(int(kt << 6), 0);
        if ((kt & 1u) == 0u) op.run(sX, tWs0, acc);
        else                 op.run(sX, tWs1, acc);
        if (kt + 1u < n_kt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            Y_ptr[uint64_t(row) * uint64_t(N) + uint64_t(col)] = acc[i];
        }
    }
}

// ---- Family C: Fused Gate + Up + SwiGLU (BM=16 SAL SK, BM=32/64 Direct) ----
template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_gu_sk_impl(
    device const bfloat           *X        [[buffer(0)]],
    device const MGLinearDesc     *descs    [[buffer(1)]],
    device bfloat                 *out_bf16 [[buffer(2)]],
    device coherent(device) float *PartSal  [[buffer(3)]],
    device atomic_uint            *locks    [[buffer(4)]],
    constant MGParams             &p        [[buffer(11)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6;
    const uint mn_tiles = m_tiles * n_tiles;
    if (tgid >= mn_tiles * SK) return;

    const uint sk = (SK > 1u) ? (tgid / mn_tiles) : 0u;
    const uint tile_id = (SK > 1u) ? (tgid - sk * mn_tiles) : tgid;
    uint tm = 0u, tn = 0u;
    mg_m5_swizzle(tile_id, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint n_kt = K >> 6;
    const uint G_w = K >> 8;
    const uint kt_per = (SK > 1u) ? ((n_kt + SK - 1u) / SK) : n_kt;
    const uint kt0 = (SK > 1u) ? (sk * kt_per) : 0u;
    const uint kt1 = (SK > 1u) ? min(kt0 + kt_per, n_kt) : n_kt;

    alignas(16) threadgroup half WsG[64 * 64], WsU[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWsG = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WsG, dextents<int32_t, 2>(64, 64));
    auto tWsU = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WsU, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWsG), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWsU), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    for (uint kt = kt0; kt < kt1; ++kt) {
        mg_m5_load_w64<QMODE, NSG>(dg.wp, dg.wso, G_w, n0, N, kt, lid, WsG);
        mg_m5_load_w64<QMODE, NSG>(du.wp, du.wso, G_w, n0, N, kt, lid, WsU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int(kt << 6), 0);
        op.run(sX, tWsG, acc_g);
        op.run(sX, tWsU, acc_u);
        if (kt + 1u < kt1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float l2e = 1.4426950408889634f;
    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    if (SK == 1u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const auto idx = acc_g.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint row = m0 + uint(idx[1]);
            if (inside || (row < M && col < N)) {
                const float gv = acc_g[i];
                out_bf16[uint64_t(row) * uint64_t(N) + uint64_t(col)] =
                    bfloat((gv / (1.0f + exp2(-gv * l2e))) * acc_u[i]);
            }
        }
        return;
    }

    constexpr uint64_t HALF_ELEMS = uint64_t(BM) * 64ull;
    constexpr uint64_t SHARD_ELEMS = HALF_ELEMS * 2ull;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * SHARD_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * SHARD_ELEMS;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint64_t elem = uint64_t(idx[1]) * 64ull + uint64_t(idx[0]);
        PartSal[my_off + elem] = acc_g[i];
        PartSal[my_off + HALF_ELEMS + elem] = acc_u[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            const uint64_t elem = uint64_t(idx[1]) * 64ull + uint64_t(idx[0]);
            float sum_g = 0.0f;
            float sum_u = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    const uint64_t sb = tile_base + uint64_t(s) * SHARD_ELEMS + elem;
                    sum_g = sum_g + PartSal[sb];
                    sum_u = sum_u + PartSal[sb + HALF_ELEMS];
                }
            }
            out_bf16[uint64_t(row) * uint64_t(N) + uint64_t(col)] =
                bfloat((sum_g / (1.0f + exp2(-sum_g * l2e))) * sum_u);
        }
    }
}

template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_gu_pf_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint n_kt = K >> 6;
    const uint G_w = K >> 8;

    alignas(16) threadgroup half WsG[64 * 64], WsU[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWsG = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WsG, dextents<int32_t, 2>(64, 64));
    auto tWsU = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(WsU, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWsG), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWsU), float>();
    const uint16_t cap = acc_g.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    for (uint kt = 0u; kt < n_kt; ++kt) {
        mg_m5_load_w64<QMODE, NSG>(dg.wp, dg.wso, G_w, n0, N, kt, lid, WsG);
        mg_m5_load_w64<QMODE, NSG>(du.wp, du.wso, G_w, n0, N, kt, lid, WsU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice(int(kt << 6), 0);
        op.run(sX, tWsG, acc_g);
        op.run(sX, tWsU, acc_u);
        if (kt + 1u < n_kt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float l2e = 1.4426950408889634f;
    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            const float gv = acc_g[i];
            out_bf16[uint64_t(row) * uint64_t(N) + uint64_t(col)] =
                bfloat((gv / (1.0f + exp2(-gv * l2e))) * acc_u[i]);
        }
    }
}

// ---- Family D: 2-Pass Prefill Up + SwiGLU (reads FP32 G_in from Family A Pass 1) ----
template <uint QMODE, uint BM, uint NSG>
kernel void mg_m5_nax_up_swiglu_impl(
    device const bfloat       *X        [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device const float        *G_in     [[buffer(2)]],
    device bfloat             *out_bf16 [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    if (M == 0u || N == 0u || K == 0u || (K & 63u) != 0u) return;

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + 63u) >> 6;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm = 0u, tn = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, tm, tn);
    const uint m0 = tm * BM;
    const uint n0 = tn * 64u;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint n_kt = K >> 6;
    const uint G_w = K >> 8;

    alignas(16) threadgroup half Ws0[64 * 64], Ws1[64 * 64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X + uint64_t(m0) * uint64_t(K), dextents<int32_t, 2>(int(K), int(M - m0)));
    auto tWs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws0, dextents<int32_t, 2>(64, 64));
    auto tWs1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ws1, dextents<int32_t, 2>(64, 64));

    constexpr auto mdesc = matmul2d_descriptor(
        int(BM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<NSG>> op;
    auto tx0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tWs0), float>();
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, 0u, lid, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kt = 0u; kt < n_kt; ++kt) {
        if (kt + 1u < n_kt) {
            mg_m5_load_w64<QMODE, NSG>(d.wp, d.wso, G_w, n0, N, kt + 1u, lid, (((kt + 1u) & 1u) == 0u) ? Ws0 : Ws1);
        }
        auto sX = tX.slice(int(kt << 6), 0);
        if ((kt & 1u) == 0u) op.run(sX, tWs0, acc);
        else                 op.run(sX, tWs1, acc);
        if (kt + 1u < n_kt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float l2e = 1.4426950408889634f;
    const bool inside = (m0 + BM <= M) && (n0 + 64u <= N);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint col = n0 + uint(idx[0]);
        const uint row = m0 + uint(idx[1]);
        if (inside || (row < M && col < N)) {
            const uint64_t off = uint64_t(row) * uint64_t(N) + uint64_t(col);
            const float gv = G_in[off];
            out_bf16[off] = bfloat((gv / (1.0f + exp2(-gv * l2e))) * acc[i]);
        }
    }
}

// Explicit Apple10 M5 NAX kernel instantiations (39 PSOs across Q4 gs256, Q4 gs64, Q8 gs64)
#define MG_M5_INST_QMODE(NAME, QM) \
    template [[host_name("mg_m5_nax_" NAME "_m16_sk")]] \
    kernel void mg_m5_nax_single_sk_impl<QM, 16u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_m32_sk")]] \
    kernel void mg_m5_nax_single_sk_impl<QM, 32u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_m64")]] \
    kernel void mg_m5_nax_single_pf_impl<QM, 64u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_m128")]] \
    kernel void mg_m5_nax_single_pf_impl<QM, 128u, 8u>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_multi_m16_sk")]] \
    kernel void mg_m5_nax_multi_sk_impl<QM, 16u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_multi_m32_sk")]] \
    kernel void mg_m5_nax_multi_sk_impl<QM, 32u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_multi_m64")]] \
    kernel void mg_m5_nax_multi_pf_impl<QM, 64u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_multi_m128")]] \
    kernel void mg_m5_nax_multi_pf_impl<QM, 128u, 8u>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_gu_m16_sk")]] \
    kernel void mg_m5_nax_gu_sk_impl<QM, 16u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device bfloat *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_gu_m32")]] \
    kernel void mg_m5_nax_gu_pf_impl<QM, 32u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device bfloat *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_gu_m64")]] \
    kernel void mg_m5_nax_gu_pf_impl<QM, 64u, 8u>( \
        device const bfloat *, device const MGLinearDesc *, device bfloat *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_up_swiglu_m64")]] \
    kernel void mg_m5_nax_up_swiglu_impl<QM, 64u, 4u>( \
        device const bfloat *, device const MGLinearDesc *, device const float *, device bfloat *, \
        constant MGParams &, uint, uint); \
    template [[host_name("mg_m5_nax_" NAME "_up_swiglu_m128")]] \
    kernel void mg_m5_nax_up_swiglu_impl<QM, 128u, 8u>( \
        device const bfloat *, device const MGLinearDesc *, device const float *, device bfloat *, \
        constant MGParams &, uint, uint);

MG_M5_INST_QMODE("q4_g256", 0u)
MG_M5_INST_QMODE("q4_g64",  1u)
MG_M5_INST_QMODE("q8_g64",  2u)
#undef MG_M5_INST_QMODE

// ============================================================================
// 13. PR 2: Batched Metal 4.0 MPP Attention Kernels (O(1) Dispatches for B=1..64)
//     Uses shared batch_meta (eng[363]):
//       [0..511]:     target lane_meta[64][8] = {rowOff, mB, basePos, kvLane, packQ, nSp_sl, nSp_gl, attnMode}
//       [1024..1535]: draft  draft_meta[64][8] = {lane, anchorTok, anchorPos, ctxLen, histPack, nSp, 0, 0}
// ============================================================================

// 13.1 Batched Long-Context M=2..8 MPP Split-K Attention (2x64 BK=64)
// grid = (2, nAct * maxQ4, nSp_max), tpg = (256, 1, 1)
kernel void cand_m4_attn_m4_16q_mpp_sk_batched(
    device const bfloat   *Q_pk_all   [[buffer(0)]],
    device const MGKvDesc *kv_descs   [[buffer(1)]],
    device float          *PartO_all  [[buffer(2)]],
    device float          *PartML_all [[buffer(3)]],
    device const uint     *pos_all    [[buffer(4)]],
    device const uint     *msk_all    [[buffer(5)]],
    device const uint     *batch_meta [[buffer(6)]],
    constant MGParams     &p          [[buffer(11)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]])
{
    constexpr int MTILE = 64;
    constexpr int BK = 64;
    constexpr uint M_ROWS = uint(MTILE) / 16u;
    constexpr uint LANES = 256u / uint(MTILE);
    constexpr uint COLS = uint(BK) / LANES;
    static_assert(COLS == 16u, "expect 16 cols/lane");

    const uint nAct = p.u[0];
    const uint step_idx = p.u[1];
    const uint n_steps = p.u[2];
    const uint max_q4 = p.u[3];
    const uint use_tree_mask = p.u[4];
    const uint use_pos_buf = p.u[5];
    const uint partO_f32_stride = p.u[6];
    const uint partML_f32_stride = p.u[7];

    const uint kvh = gid.x;
    const uint slot = gid.y / max_q4;
    const uint q4 = gid.y % max_q4;
    const uint sp = gid.z;
    if (kvh >= 2u || slot >= nAct) return;

    const uint attn_mode = batch_meta[slot * 8u + 7u];
    if (attn_mode != 2u) return;

    const uint M = batch_meta[slot * 8u + 1u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint m_base = q4 * M_ROWS;
    if (m_base >= M) return;

    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint num_splits = batch_meta[slot * 8u + ((is_sliding != 0u) ? 5u : 6u)];
    if (sp >= num_splits) return;

    const uint m_cnt = min(M_ROWS, M - m_base);
    device const bfloat *Q_pk = Q_pk_all + uint64_t(kv_lane) * 65536ull;
    device const bfloat *K_cache = kd.kc;
    device const bfloat *V_cache = kd.vc;
    device float *PartO = PartO_all + uint64_t(kv_lane) * uint64_t(partO_f32_stride);
    device float *PartML = PartML_all + uint64_t(kv_lane) * uint64_t(partML_f32_stride);
    device const uint *pos_buf = pos_all + uint64_t(kv_lane) * 16ull;
    device const uint *tree_msk = msk_all + uint64_t(kv_lane) * 16ull;

    uint min_start = 0xFFFFFFFFu;
    uint max_start = 0u;
    uint min_pos = 0xFFFFFFFFu;
    uint max_pos = 0u;
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        const uint gm = m_base + mi;
        const uint cp = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
        const uint st = (is_sliding != 0u && cp >= 2047u) ? (cp - 2047u) : 0u;
        min_start = min(min_start, st);
        max_start = max(max_start, st);
        min_pos = min(min_pos, cp);
        max_pos = max(max_pos, cp);
    }

    const uint max_key = (use_tree_mask != 0u) ? (base_pos + M - 1u) : max_pos;
    const uint first_blk = min_start / uint(BK);
    const uint last_blk = max_key / uint(BK);
    const uint n_blks = last_blk - first_blk + 1u;
    const uint blks_per_sp = (n_blks + num_splits - 1u) / num_splits;
    const uint blk_beg = first_blk + sp * blks_per_sp;
    const uint blk_end = min(blk_beg + blks_per_sp, first_blk + n_blks);

    if (blk_beg >= blk_end) {
        if (lid < uint(MTILE)) {
            const uint m_loc0 = lid >> 4;
            if (m_loc0 < m_cnt) {
                const uint qh0 = kvh * 16u + (lid & 15u);
                const uint64_t idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(num_splits) + uint64_t(sp);
                PartML[idx * 2ull] = -INFINITY;
                PartML[idx * 2ull + 1ull] = 0.0f;
            }
        }
        return;
    }

    threadgroup float  sS[MTILE][BK];
    threadgroup bfloat sP[MTILE][BK];
    threadgroup float  sM[MTILE];
    threadgroup float  sL[MTILE];
    threadgroup float  sAlpha[MTILE];
    threadgroup atomic_uint any_rescale[2];

    if (lid < uint(MTILE)) {
        sM[lid] = -INFINITY;
        sL[lid] = 0.0f;
        sAlpha[lid] = 0.0f;
    }
    if (lid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_pad = (M + 3u) & ~3u;
    const uint64_t q_off = (uint64_t(kvh) * uint64_t(m_pad) + uint64_t(m_base)) * 16ull * 128ull;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(Q_pk + q_off), dextents<int32_t, 2>(128, MTILE), array<int32_t, 2>{1, 128});
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        &sS[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sP[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

    constexpr auto desc_qk = matmul2d_descriptor(
        MTILE, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        MTILE, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    const uint16_t capO = accO.get_capacity();
    const bool accO_full = (uint(capO) * 256u == uint(MTILE) * 128u);
    #pragma unroll
    for (uint16_t i = 0; i < capO; ++i) {
        if (accO_full || accO.is_valid_element(i)) accO[i] = 0.0f;
    }

    const uint r = lid / LANES;
    const uint l = lid % LANES;
    const uint m_loc = r >> 4;
    const bool active_row = (m_loc < m_cnt);
    const uint gm = active_row ? (m_base + m_loc) : 0u;
    const uint cp_r = active_row ? ((use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm)) : 0u;
    const uint st_r = (is_sliding != 0u && cp_r >= 2047u) ? (cp_r - 2047u) : 0u;
    const uint msk_r = (use_tree_mask != 0u && active_row) ? tree_msk[gm] : 0u;
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(&sS[r][l * COLS]);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(&sP[r][l * COLS]);

    uint cur_pp = 0u;
    for (uint blk = blk_beg; blk < blk_end; ++blk) {
        const uint kp_blk = blk * uint(BK);
        const uint kv_slot0 = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t kv_off = uint64_t(kv_slot0) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

        op_qk.run(tQ, tK, accS);
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (use_tree_mask != 0u)
            ? ((kp_blk >= max_start) && (kp_blk + uint(BK) <= base_pos))
            : ((kp_blk >= max_start) && (kp_blk + uint(BK) - 1u <= min_pos));

        float4 v0, v1, v2, v3;
        float rmax;
        if (full_blk) {
            v0 = sS4[0]; v1 = sS4[1]; v2 = sS4[2]; v3 = sS4[3];
            const float4 m01 = max(v0, v1);
            const float4 m23 = max(v2, v3);
            const float4 m03 = max(m01, m23);
            rmax = max(max(m03.x, m03.y), max(m03.z, m03.w));
        } else {
            float vals[16];
            rmax = -INFINITY;
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                const uint col = l * 16u + c;
                const uint kp = kp_blk + col;
                bool ok = active_row;
                if (ok) {
                    if (use_tree_mask == 0u) {
                        ok = (kp >= st_r) && (kp <= cp_r);
                    } else if (kp < base_pos) {
                        ok = (kp >= st_r);
                    } else if (kp < base_pos + M) {
                        ok = (((msk_r >> (kp - base_pos)) & 1u) != 0u);
                    } else {
                        ok = false;
                    }
                }
                const float sv = ok ? sS[r][col] : -INFINITY;
                vals[c] = sv;
                rmax = max(rmax, sv);
            }
            v0 = float4(vals[0], vals[1], vals[2], vals[3]);
            v1 = float4(vals[4], vals[5], vals[6], vals[7]);
            v2 = float4(vals[8], vals[9], vals[10], vals[11]);
            v3 = float4(vals[12], vals[13], vals[14], vals[15]);
        }

        if constexpr (LANES >= 4u) rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        if constexpr (LANES >= 2u) rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float4 p0, p1, p2, p3;
        if (full_blk) {
            p0 = exp2(v0 - m_new);
            p1 = exp2(v1 - m_new);
            p2 = exp2(v2 - m_new);
            p3 = exp2(v3 - m_new);
        } else if (m_new == -INFINITY) {
            p0 = float4(0.0f); p1 = float4(0.0f); p2 = float4(0.0f); p3 = float4(0.0f);
        } else {
            p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
            p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
            p2 = select(exp2(v2 - m_new), float4(0.0f), v2 == -INFINITY);
            p3 = select(exp2(v3 - m_new), float4(0.0f), v3 == -INFINITY);
        }
        sP4[0] = bfloat4(p0);
        sP4[1] = bfloat4(p1);
        sP4[2] = bfloat4(p2);
        sP4[3] = bfloat4(p3);
        const float4 ps4 = (p0 + p1) + (p2 + p3);
        float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
        if constexpr (LANES >= 4u) psum += simd_shuffle_xor(psum, 2u);
        if constexpr (LANES >= 2u) psum += simd_shuffle_xor(psum, 1u);

        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
            if (m_old != -INFINITY && m_new > m_old) {
                atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
            }
        }
        if (lid == 0u) {
            atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (!accO_full && !accO.is_valid_element(i)) continue;
                accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
            }
        }
        op_pv.run(tP, tV, accO);
        cur_pp ^= 1u;
    }

    threadgroup float *sOut = &sS[0][0];
    device float4 *Po4 = reinterpret_cast<device float4 *>(PartO);
    const uint wr_sg = lid >> 5;
    const uint wr_ln = lid & 31u;
    const uint active_rows = m_cnt * 16u;
    for (uint r_blk = 0u; r_blk < active_rows; r_blk += 32u) {
        const uint r_lim = min(r_blk + 32u, active_rows);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO_full && !accO.is_valid_element(i)) continue;
            auto idx2 = accO.get_multidimensional_index(i);
            const uint r2 = uint(idx2[1]);
            if (r2 >= r_blk && r2 < r_lim) {
                sOut[(r2 - r_blk) * 128u + uint(idx2[0])] = accO[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = r_blk + wr_sg; rr < r_lim; rr += 8u) {
            const uint m_loc2 = rr >> 4;
            const uint qh2 = kvh * 16u + (rr & 15u);
            const uint64_t p_idx = (uint64_t(m_base + m_loc2) * 32ull + uint64_t(qh2)) * uint64_t(num_splits) + uint64_t(sp);
            const uint so = (rr - r_blk) * 128u + wr_ln * 4u;
            Po4[p_idx * 32ull + uint64_t(wr_ln)] = float4(sOut[so], sOut[so + 1u], sOut[so + 2u], sOut[so + 3u]);
        }
    }
    if (lid < active_rows) {
        const uint m_loc0 = lid >> 4;
        const uint qh0 = kvh * 16u + (lid & 15u);
        const uint64_t p_idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(num_splits) + uint64_t(sp);
        PartML[p_idx * 2ull] = sM[lid];
        PartML[p_idx * 2ull + 1ull] = sL[lid];
    }
}

// 13.2 Batched Draft GQA 4:1 MPP FlashAttention (BQ=32, BK=32, half) + SAL
// grid = (8, nAct, nSp_max), tpg = (128, 1, 1)
kernel void cand_m4_draft_attn_gqa4_batched(
    device const float            *Q_all      [[buffer(0)]],
    device const bfloat           *K_ring_all [[buffer(1)]],
    device const bfloat           *V_ring_all [[buffer(2)]],
    device const bfloat           *K_blk_all  [[buffer(3)]],
    device const bfloat           *V_blk_all  [[buffer(4)]],
    device bfloat                 *Out_all    [[buffer(5)]],
    device float                  *x_sum_all  [[buffer(6)]],
    device coherent(device) float *PartO_all  [[buffer(7)]],
    device coherent(device) float *PartML_all [[buffer(8)]],
    device atomic_uint            *locks      [[buffer(9)]],
    device const uint             *batch_meta [[buffer(10)]],
    constant MGParams             &p          [[buffer(11)]],
    uint3 gid                                 [[threadgroup_position_in_grid]],
    uint lid                                  [[thread_index_in_threadgroup]])
{
    constexpr int BK = 32;
    const uint R = p.u[0];
    const uint nAct = p.u[1];
    const uint gs64_mode = p.u[2];
    const uint skip_xsum = p.u[3];
    const uint partO_f32_stride = p.u[4];
    const uint partML_f32_stride = p.u[5];

    const uint kvh = gid.x;
    const uint k_slot = gid.y;
    const uint sp = gid.z;
    if (kvh >= 8u || k_slot >= nAct) return;

    const uint lane = batch_meta[1024u + k_slot * 8u + 0u];
    const uint anchor_pos = batch_meta[1024u + k_slot * 8u + 2u];
    const uint ctx_len = batch_meta[1024u + k_slot * 8u + 3u];
    const uint num_splits = batch_meta[1024u + k_slot * 8u + 5u];
    if (sp >= num_splits) return;

    const uint row_off = k_slot * R;
    device const float *Q = Q_all + uint64_t(row_off) * 4096ull;
    device const bfloat *K_ring = K_ring_all + uint64_t(lane) * 2097152ull;
    device const bfloat *V_ring = V_ring_all + uint64_t(lane) * 2097152ull;
    device const bfloat *K_blk = K_blk_all + uint64_t(row_off) * 1024ull;
    device const bfloat *V_blk = V_blk_all + uint64_t(row_off) * 1024ull;
    device bfloat *Out_bf16 = Out_all + uint64_t(row_off) * 4096ull;
    device float *x_sum = x_sum_all + uint64_t(row_off) * uint64_t((gs64_mode != 0u) ? 64u : 16u);
    device coherent(device) float *PartO = PartO_all + uint64_t(k_slot) * uint64_t(partO_f32_stride);
    device coherent(device) float *PartML = PartML_all + uint64_t(k_slot) * uint64_t(partML_f32_stride);

    const uint start_min = (anchor_pos >= 2047u) ? (anchor_pos - 2047u) : 0u;
    const uint start_max = ((anchor_pos + R - 1u) >= 2047u) ? (anchor_pos + R - 1u - 2047u) : 0u;
    const uint ring_keys = (ctx_len > start_min) ? (ctx_len - start_min) : 0u;
    const uint total_keys = ring_keys + R;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    threadgroup half  sQ[32][128];
    threadgroup uint  sKV_raw[4096];
    threadgroup half  (*sK)[128] = reinterpret_cast<threadgroup half (*)[128]>(sKV_raw);
    threadgroup half  (*sV)[128] = reinterpret_cast<threadgroup half (*)[128]>(sKV_raw + 2048);
    threadgroup float sS[32][BK];
    threadgroup half  sP[32][BK];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    for (uint r = lid >> 5; r < 32u; r += 4u) {
        const uint d4 = lid & 31u;
        const uint tok_r = r >> 2;
        const uint ql = r & 3u;
        const uint qh = kvh * 4u + ql;
        if (tok_r < R) {
            const uint64_t q_off4 = (uint64_t(tok_r) * 4096ull + uint64_t(qh) * 128ull) >> 2;
            const float4 qv = ((device const float4 *)Q)[q_off4 + d4] * scale_log2;
            sQ[r][d4 * 4u + 0u] = half(qv.x); sQ[r][d4 * 4u + 1u] = half(qv.y);
            sQ[r][d4 * 4u + 2u] = half(qv.z); sQ[r][d4 * 4u + 3u] = half(qv.w);
        } else {
            sQ[r][d4 * 4u + 0u] = 0.0h; sQ[r][d4 * 4u + 1u] = 0.0h;
            sQ[r][d4 * 4u + 2u] = 0.0h; sQ[r][d4 * 4u + 3u] = 0.0h;
        }
    }
    if (lid < 32u) { sM[lid] = -INFINITY; sL[lid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sQ[0][0], dextents<int32_t, 2>(128, 32));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sK[0][0], dextents<int32_t, 2>(128, BK));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sP[0][0], dextents<int32_t, 2>(BK, 32));
    auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sV[0][0], dextents<int32_t, 2>(128, BK));

    constexpr auto desc_qk = matmul2d_descriptor(32, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    const uint16_t capS = accS.get_capacity();
    const uint16_t capO = accO.get_capacity();
    for (uint16_t i = 0; i < capO; ++i) accO[i] = 0.0f;

    device const bfloat4 *Kr4 = (device const bfloat4 *)K_ring;
    device const bfloat4 *Vr4 = (device const bfloat4 *)V_ring;
    device const bfloat4 *Kb4 = (device const bfloat4 *)K_blk;
    device const bfloat4 *Vb4 = (device const bfloat4 *)V_blk;
    const uint ld_r0 = lid >> 5;
    const uint ld_c4 = lid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += uint(BK)) {
        const uint blk_len = min(uint(BK), k_end - step_blk);
        for (uint k = ld_r0; k < uint(BK); k += 4u) {
            if (k < blk_len) {
                const uint step = step_blk + k;
                float4 kv, vv;
                if (step < ring_keys) {
                    const uint kv_slot = (start_min + step) & 2047u;
                    const uint64_t off4 = (uint64_t(kv_slot) * 1024ull + uint64_t(kvh) * 128ull) >> 2;
                    kv = float4(Kr4[off4 + ld_c4]);
                    vv = float4(Vr4[off4 + ld_c4]);
                } else {
                    const uint b = step - ring_keys;
                    const uint64_t off4 = (uint64_t(b) * 1024ull + uint64_t(kvh) * 128ull) >> 2;
                    kv = float4(Kb4[off4 + ld_c4]);
                    vv = float4(Vb4[off4 + ld_c4]);
                }
                sK[k][ld_c4 * 4u + 0u] = half(kv.x); sK[k][ld_c4 * 4u + 1u] = half(kv.y);
                sK[k][ld_c4 * 4u + 2u] = half(kv.z); sK[k][ld_c4 * 4u + 3u] = half(kv.w);
                sV[k][ld_c4 * 4u + 0u] = half(vv.x); sV[k][ld_c4 * 4u + 1u] = half(vv.y);
                sV[k][ld_c4 * 4u + 2u] = half(vv.z); sV[k][ld_c4 * 4u + 3u] = half(vv.w);
            } else {
                sK[k][ld_c4 * 4u + 0u] = 0.0h; sK[k][ld_c4 * 4u + 1u] = 0.0h;
                sK[k][ld_c4 * 4u + 2u] = 0.0h; sK[k][ld_c4 * 4u + 3u] = 0.0h;
                sV[k][ld_c4 * 4u + 0u] = 0.0h; sV[k][ld_c4 * 4u + 1u] = 0.0h;
                sV[k][ld_c4 * 4u + 2u] = 0.0h; sV[k][ld_c4 * 4u + 3u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tK, accS);
        for (uint16_t i = 0; i < capS; ++i) {
            if (!accS.is_valid_element(i)) continue;
            auto idx = accS.get_multidimensional_index(i);
            sS[uint(idx[1])][uint(idx[0])] = accS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (blk_len == uint(BK)) && (R == 8u) && ((start_min + step_blk) >= start_max);
        const uint r = lid >> 2;
        const uint l = lid & 3u;
        const uint tok_r = r >> 2;
        const uint q_pos = anchor_pos + tok_r;
        const uint r_start = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;

        float vals[8];
        float rmax = -INFINITY;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const uint col = l * 8u + c;
            float sv = sS[r][col];
            if (!full_blk) {
                const uint step = step_blk + col;
                bool ok = (col < blk_len) && (tok_r < R);
                if (ok && step < ring_keys) ok = ((start_min + step) >= r_start);
                if (!ok) sv = -INFINITY;
            }
            vals[c] = sv;
            rmax = max(rmax, sv);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const float pv = (vals[c] == -INFINITY) ? 0.0f : exp2(vals[c] - m_new);
            sP[r][l * 8u + c] = half(pv);
            psum += pv;
        }
        psum = simd4_sum(psum);
        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
        }
        op_pv.run(tP, tV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ql = lid >> 5;
    const uint slane = lid & 31u;
    const uint qh = kvh * 4u + ql;
    threadgroup float sg_s[4];

    if (num_splits == 1u) {
        threadgroup float (*sOut)[128] = reinterpret_cast<threadgroup float (*)[128]>(sKV_raw);
        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO.is_valid_element(i)) continue;
            auto idx = accO.get_multidimensional_index(i);
            sOut[uint(idx[1])][uint(idx[0])] = accO[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tok_r = 0u; tok_r < R; ++tok_r) {
            const uint r = tok_r * 4u + ql;
            const float l_sum = sL[r];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const float4 os = reinterpret_cast<threadgroup const float4 *>(&sOut[r][0])[slane];
            const bfloat4 ob = bfloat4(os * inv_l);
            const uint64_t q_off4 = (uint64_t(tok_r) * 4096ull + uint64_t(qh) * 128ull) >> 2;
            ((device bfloat4 *)Out_bf16)[q_off4 + slane] = ob;
            if (skip_xsum == 0u) {
                const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
                if (gs64_mode != 0u) {
                    const float s64 = simd16_sum(elem_s);
                    if ((slane & 15u) == 0u) x_sum[uint64_t(tok_r) * 64ull + uint64_t(qh * 2u + (slane >> 4))] = s64;
                } else {
                    const float hs = simd_sum(elem_s);
                    if (slane == 0u) sg_s[ql] = hs;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lid < 2u) x_sum[uint64_t(tok_r) * 16ull + uint64_t(kvh * 2u + lid)] = sg_s[lid * 2u] + sg_s[lid * 2u + 1u];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        return;
    }

    const uint64_t tile_sp = uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp);
    const uint64_t po_base = tile_sp * 4096ull;
    for (uint16_t i = 0; i < capO; ++i) {
        if (!accO.is_valid_element(i)) continue;
        auto idx = accO.get_multidimensional_index(i);
        PartO[po_base + uint64_t(idx[1]) * 128ull + uint64_t(idx[0])] = accO[i];
    }
    if (lid < 32u) {
        const uint64_t ml_b = tile_sp * 32ull + uint64_t(lid);
        PartML[ml_b * 2ull] = sM[lid];
        PartML[ml_b * 2ull + 1ull] = sL[lid];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint lock_idx = k_slot * 8u + kvh;
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
        if (prev == num_splits - 1u) {
            atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint tok_r = 0u; tok_r < R; ++tok_r) {
        const uint r = tok_r * 4u + ql;
        float m_max = -INFINITY;
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_i = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 32ull + uint64_t(r);
            const float mv = PartML[ml_i * 2ull];
            const float lv = PartML[ml_i * 2ull + 1ull];
            if (lv > 0.0f) m_max = max(m_max, mv);
        }
        float4 os = float4(0.0f);
        float l_sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < num_splits; ++s) {
                const uint64_t ml_i = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 32ull + uint64_t(r);
                const float mv = PartML[ml_i * 2ull];
                const float lv = PartML[ml_i * 2ull + 1ull];
                if (lv > 0.0f) {
                    const float w = exp2(mv - m_max);
                    const uint64_t sb = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 1024ull +
                                        uint64_t(r) * 32ull + uint64_t(slane);
                    os = os + reinterpret_cast<device coherent(device) float4 *>(PartO)[sb] * w;
                    l_sum = l_sum + lv * w;
                }
            }
        }
        const float4 o_norm = (l_sum > 0.0f) ? (os / l_sum) : float4(0.0f);
        const bfloat4 ob = bfloat4(o_norm);
        const uint64_t q_off4 = (uint64_t(tok_r) * 4096ull + uint64_t(qh) * 128ull) >> 2;
        ((device bfloat4 *)Out_bf16)[q_off4 + slane] = ob;
        if (skip_xsum == 0u) {
            const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
            if (gs64_mode != 0u) {
                const float s64 = simd16_sum(elem_s);
                if ((slane & 15u) == 0u) x_sum[uint64_t(tok_r) * 64ull + uint64_t(qh * 2u + (slane >> 4))] = s64;
            } else {
                const float hs = simd_sum(elem_s);
                if (slane == 0u) sg_s[ql] = hs;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lid < 2u) x_sum[uint64_t(tok_r) * 16ull + uint64_t(kvh * 2u + lid)] = sg_s[lid * 2u] + sg_s[lid * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 16. PR 5 Track C: Hoisted Zero-TG Direct uint4b_format NAX (gs=256 Q4, M=5..8)
//     Reads linear device bfloat X + x_sum (ZERO X_t16, ZERO TG weight staging!)
//     - Single (SG=1 for o/down, SG=2 for lm_head), Multi (SG=1), Fused GU (SG=1 + inline 32-col x_sum!)
// ============================================================================
template <uint SG>
kernel void mg_m5_ztg2_g256_single_impl(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s32 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint n0 = nt * 32u;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint G_xs = (xsum_s32 == 2u) ? (K >> 5) : G;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(int(K), int(M)));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = (16u * 32u) / (SG * 32u);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0u; i < cap; ++i) tot[i] = 0.0f;

    const uint gm = uint(acc_g.get_multidimensional_index(uint16_t(0))[1]);
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0u) * uint64_t(G_xs);

    for (uint g = g_beg; g < g_end; ++g) {
        const uint64_t tidx = nt_g + uint64_t(g);
        auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        auto mX = tX.slice(int(g << 8), 0);
        op.run(mX, tW, acc_g);
        float xs;
        if (xsum_s32 == 2u) {
            const float4 a = reinterpret_cast<device const float4 *>(xs_row)[g * 2u];
            const float4 b = reinterpret_cast<device const float4 *>(xs_row)[g * 2u + 1u];
            xs = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
        } else {
            xs = xs_row[g];
        }
        device const half2 *wso_s = d.wso + tidx * 32ull;
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const float2 so = float2(wso_s[uint(acc_g.get_multidimensional_index(i)[0])]);
            tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const auto idx = acc_g.get_multidimensional_index(i);
            const uint row = uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < M && col < N) {
                float v = tot[i];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(row) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = 8ull * 32ull;
    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        if (uint(idx[1]) < 8u) PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint row = uint(idx[1]), col = n0 + uint(idx[0]);
        if (row < M && col < N) {
            const uint64_t e = uint64_t(row) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + e];
            }
            if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(row) * uint64_t(N) + uint64_t(col)] = sum;
        }
    }
}

template [[host_name("mg_m5_ztg2_g256_sg1")]]
kernel void mg_m5_ztg2_g256_single_impl<1u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint);

template [[host_name("mg_m5_ztg2_g256_sg2")]]
kernel void mg_m5_ztg2_g256_single_impl<2u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint);

kernel void mg_m5_ztg2_g256_multi_sg1(
    device const bfloat           *X       [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device const float            *x_sum   [[buffer(6)]],
    device coherent(device) float *PartSal [[buffer(7)]],
    device atomic_uint            *locks   [[buffer(8)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    if (sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;
    uint proj_i, nt;
    device float *Y_ptr;
    if (gid.x < t0) { proj_i = 0u; nt = gid.x; Y_ptr = Y0; }
    else if (gid.x < t0 + t1) { proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1; }
    else if (gid.x < t0 + t1 + t2) { proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint n0 = nt * 32u;
    if (n0 >= N) return;

    const uint G = K >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(int(K), int(M)));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = 16u;
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0u; i < cap; ++i) tot[i] = 0.0f;

    const uint gm = uint(acc_g.get_multidimensional_index(uint16_t(0))[1]);
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0u) * uint64_t(G);

    for (uint g = g_beg; g < g_end; ++g) {
        const uint64_t tidx = nt_g + uint64_t(g);
        auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(d.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        auto mX = tX.slice(int(g << 8), 0);
        op.run(mX, tW, acc_g);
        const float xs = xs_row[g];
        device const half2 *wso_s = d.wso + tidx * 32ull;
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const float2 so = float2(wso_s[uint(acc_g.get_multidimensional_index(i)[0])]);
            tot[i] = fma(so.y, xs, fma(so.x, acc_g[i], tot[i]));
        }
    }

    if (SK == 1u) {
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            const auto idx = acc_g.get_multidimensional_index(i);
            const uint row = uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < M && col < N) Y_ptr[uint64_t(row) * uint64_t(N) + uint64_t(col)] = tot[i];
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = 8ull * 32ull;
    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        if (uint(idx[1]) < 8u) PartSal[my_off + uint64_t(idx[1]) * 32ull + uint64_t(idx[0])] = tot[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint row = uint(idx[1]), col = n0 + uint(idx[0]);
        if (row < M && col < N) {
            const uint64_t e = uint64_t(row) * 32ull + uint64_t(idx[0]);
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + e];
            }
            Y_ptr[uint64_t(row) * uint64_t(N) + uint64_t(col)] = sum;
        }
    }
}

// Hoisted Zero-TG Direct uint4b_format Fused Gate+Up+SwiGLU + inline 32-col x_sum_out (SG=1, SK=4)
kernel void mg_m5_ztg2_g256_gu_sg1(
    device const bfloat           *X         [[buffer(0)]],
    device const MGLinearDesc     *descs     [[buffer(1)]],
    device bfloat                 *out_bf16  [[buffer(2)]],
    device const float            *x_sum_in  [[buffer(3)]],
    device coherent(device) float *PartSal   [[buffer(4)]],
    device atomic_uint            *locks     [[buffer(5)]],
    device float                  *x_sum_out [[buffer(6)]],
    constant MGParams             &p         [[buffer(11)]],
    uint2 gid                                [[threadgroup_position_in_grid]],
    uint lid                                 [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint n0 = nt * 32u;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(int(K), int(M)));
    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;
    auto mX0 = tX.slice(0, 0);
    auto tW0 = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
    auto acc_tmp = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(tW0), float>();
    constexpr uint16_t CAP = 16u;
    float tot_g[CAP], tot_u[CAP];
    const uint16_t cap = acc_tmp.get_capacity();
    for (uint16_t i = 0u; i < cap; ++i) { tot_g[i] = 0.0f; tot_u[i] = 0.0f; }

    const uint gm = uint(acc_tmp.get_multidimensional_index(uint16_t(0))[1]);
    device const float *xs_row = x_sum_in + uint64_t((gm < M) ? gm : 0u) * uint64_t(G);

    for (uint g = g_beg; g < g_end; ++g) {
        const uint64_t tidx = nt_g + uint64_t(g);
        auto mX = tX.slice(int(g << 8), 0);
        const float xs = xs_row[g];
        auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(dg.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        op.run(mX, tWg, acc_tmp);
        device const half2 *wsog = dg.wso + tidx * 32ull;
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_tmp.is_valid_element(i)) continue;
            const float2 so = float2(wsog[uint(acc_tmp.get_multidimensional_index(i)[0])]);
            tot_g[i] = fma(so.y, xs, fma(so.x, acc_tmp[i], tot_g[i]));
        }
        auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
            (device uchar *)(du.wp + tidx * 4096ull), dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
        op.run(mX, tWu, acc_tmp);
        device const half2 *wsou = du.wso + tidx * 32ull;
        for (uint16_t i = 0u; i < cap; ++i) {
            if (!acc_tmp.is_valid_element(i)) continue;
            const float2 so = float2(wsou[uint(acc_tmp.get_multidimensional_index(i)[0])]);
            tot_u[i] = fma(so.y, xs, fma(so.x, acc_tmp[i], tot_u[i]));
        }
    }

    const float l2e = 1.4426950408889634f;
    if (SK == 1u) {
        for (uint r = 0u; r < M; ++r) {
            float rs = 0.0f;
            for (uint16_t i = 0u; i < cap; ++i) {
                if (!acc_tmp.is_valid_element(i)) continue;
                const auto idx = acc_tmp.get_multidimensional_index(i);
                if (uint(idx[1]) == r) {
                    const uint col = n0 + uint(idx[0]);
                    if (col < N) {
                        const float gv = tot_g[i];
                        const bfloat bv = bfloat((gv / (1.0f + exp2(-gv * l2e))) * tot_u[i]);
                        out_bf16[uint64_t(r) * uint64_t(N) + uint64_t(col)] = bv;
                        rs += float(bv);
                    }
                }
            }
            const float rtot = simd_sum(rs);
            if (lid == 0u) x_sum_out[uint64_t(r) * uint64_t(N >> 5) + uint64_t(nt)] = rtot;
        }
        return;
    }

    constexpr uint64_t HALF_E = 8ull * 32ull;
    constexpr uint64_t SHARD_E = HALF_E * 2ull;
    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * SHARD_E;
    const uint64_t my_off = tile_base + uint64_t(sk) * SHARD_E;
    for (uint16_t i = 0u; i < cap; ++i) {
        if (!acc_tmp.is_valid_element(i)) continue;
        const auto idx = acc_tmp.get_multidimensional_index(i);
        if (uint(idx[1]) < 8u) {
            const uint64_t e = uint64_t(idx[1]) * 32ull + uint64_t(idx[0]);
            PartSal[my_off + e] = tot_g[i];
            PartSal[my_off + HALF_E + e] = tot_u[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const uint col = n0 + lid;
    for (uint r = 0u; r < M; ++r) {
        float sg_s = 0.0f, su_s = 0.0f;
        if (col < N) {
            const uint64_t e = uint64_t(r) * 32ull + uint64_t(lid);
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    const uint64_t b = tile_base + uint64_t(s) * SHARD_E + e;
                    sg_s = sg_s + PartSal[b];
                    su_s = su_s + PartSal[b + HALF_E];
                }
            }
        }
        const bfloat bv = (col < N) ? bfloat((sg_s / (1.0f + exp2(-sg_s * l2e))) * su_s) : bfloat(0.0f);
        if (col < N) out_bf16[uint64_t(r) * uint64_t(N) + uint64_t(col)] = bv;
        const float rtot = simd_sum(float(bv));
        if (lid == 0u) x_sum_out[uint64_t(r) * uint64_t(N >> 5) + uint64_t(nt)] = rtot;
    }
}

// ============================================================================
// 17. PR 5 Track D: Opt-In --w8a8 Apple10 INT8 NAX (int8_t x int8_t -> int32_t)
//     Zero TG SRAM, zero barriers, zero weight repack/XOR (consumes wp_tiled Q8 directly!)
//     Supports partial-K G_w (p.u[7]) for hybrid ANE down_proj.
// ============================================================================
__attribute__((always_inline)) static inline void mg_m5_w8a8_sg_gemm(
    MGLinearDesc d,
    device const signed char *qa,
    device const float *sa,
    device const short *ra,
    uint M, uint K, uint G_w, uint sa_stride,
    uint tok_sg, uint n_sg, uint fm, uint fn, uint cx,
    thread float (&out_acc)[16])
{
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

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) out_acc[e] = 0.0f;

    const uint nt = n_sg >> 5u;
    const uint r0 = (n_sg & 31u) + fm;
    const uint r1 = r0 + 8u;
    const uint G = K >> 8u;

    device const signed char *qa_base[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint m_eff = min(tok_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, M - 1u);
        qa_base[q] = qa + uint64_t(m_eff) * uint64_t(K) + uint64_t(cx) * 16ull;
    }

    const bool cap_al4 = (sa_stride & 3u) == 0u;
    const bool h0_vec_ok = cap_al4 && (tok_sg + 16u <= M);
    const bool h1_vec_ok = cap_al4 && (tok_sg + 32u <= M);
    device const uint *wso_u32 = reinterpret_cast<device const uint *>(d.wso);

    for (uint g = 0u; g < G; ++g) {
        const uint64_t tidx = uint64_t(nt) * uint64_t(G_w) + uint64_t(g);
        device const uchar *w_tile = d.wp + tidx * 8192ull + uint64_t(cx) * 16ull;
        device const uint *wso_tile = wso_u32 + tidx * 128ull;

        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint g64 = (g << 2u) + sub;
            const uint64_t g64_byte = uint64_t(g64) * 64ull;
            device const uchar *w_sub = w_tile + uint64_t(sub) * 64ull;
            const uint4 wg[2] = {
                *reinterpret_cast<device const uint4 *>(w_sub + uint64_t(r0) * 256ull),
                *reinterpret_cast<device const uint4 *>(w_sub + uint64_t(r1) * 256ull)
            };

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint64_t qt_off = g64_byte + uint64_t(t) * 4ull;
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < 4u; ++q) {
                    const uint a_word = *reinterpret_cast<device const uint *>(qa_base[q] + qt_off);
                    const char4 quad = as_type<char4>(a_word);
                    const uint base = q * 4u;
                    ct_b[base + 0u] = quad.x;
                    ct_b[base + 1u] = quad.y;
                    ct_b[base + 2u] = quad.z;
                    ct_b[base + 3u] = quad.w;
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    const char4 quad = as_type<char4>(wg[r][t]);
                    ct_a[r * 4u + 0u] = quad.x;
                    ct_a[r * 4u + 1u] = quad.y;
                    ct_a[r * 4u + 2u] = quad.z;
                    ct_a[r * 4u + 3u] = quad.w;
                }
                if (t == 0u) op_mul.run(ct_a, ct_b, ct_c);
                else         op_mac.run(ct_a, ct_b, ct_c);
            }

            device const uint *wso_sub = wso_tile + uint64_t(sub) * 32ull;
            const float2 so0 = mg_m4_unpack_bf16_sc_mid(wso_sub[r0]);
            const float2 so1 = mg_m4_unpack_bf16_sc_mid(wso_sub[r1]);

            const uint64_t g_meta = uint64_t(g64) * uint64_t(sa_stride);
            device const float *srow = sa + g_meta;
            device const short *rrow = ra + g_meta;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                const uint t0 = tok_sg + h * 16u + fn;
                const bool vec_ok = (h == 0u) ? h0_vec_ok : h1_vec_ok;
                float4 sv, rv;
                if (vec_ok) {
                    sv = *reinterpret_cast<device const float4 *>(srow + t0);
                    const short4 r4 = *reinterpret_cast<device const short4 *>(rrow + t0);
                    rv = float4(float(r4.x), float(r4.y), float(r4.z), float(r4.w));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const bool valid = (t0 + c) < M;
                        sv[c] = valid ? srow[t0 + c] : 0.0f;
                        rv[c] = valid ? float(rrow[t0 + c]) : 0.0f;
                    }
                }
                const uint base = h * 8u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const float s_g = sv[c];
                    const float rg = rv[c];
                    out_acc[base + c]      = fma(s_g, fma(so0.x, float(ct_c[base + c]),      so0.y * rg), out_acc[base + c]);
                    out_acc[base + 4u + c] = fma(s_g, fma(so1.x, float(ct_c[base + 4u + c]), so1.y * rg), out_acc[base + 4u + c]);
                }
            }
        }
    }
}

template <uint BM_TOK, uint WM, uint WN>
kernel void mg_m5_w8a8_single_impl(
    device const signed char  *qa    [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y     [[buffer(2)]],
    device const float        *sa    [[buffer(3)]],
    device const short        *ra    [[buffer(4)]],
    constant MGParams         &p     [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    constexpr uint BN_OUT = WN * 16u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint sa_stride = p.u[4];
    const uint G_w = (p.u[7] != 0u) ? p.u[7] : (K >> 8u);
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || sa_stride < M) return;

    const uint m_tiles = (M + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (N + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    uint m_tile = 0u, n_tile = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, m_tile, n_tile);
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = n_tile * BN_OUT + sg_n * 16u;
    if (tok_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint cx = fn >> 2u;

    float out_acc[16];
    mg_m5_w8a8_sg_gemm(descs[desc_idx], qa, sa, ra, M, K, G_w, sa_stride, tok_sg, n_sg, fm, fn, cx, out_acc);

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < M && out_idx < N) {
            Y[uint64_t(tok_idx) * uint64_t(N) + uint64_t(out_idx)] = out_acc[e];
        }
    }
}

template <uint BM_TOK, uint WM, uint WN>
kernel void mg_m5_w8a8_multi_impl(
    device const signed char  *qa    [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    device const float        *sa    [[buffer(6)]],
    device const short        *ra    [[buffer(7)]],
    constant MGParams         &p     [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    constexpr uint BN_OUT = WN * 16u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint sa_stride = p.u[4];
    if (M == 0u || K == 0u || (K & 255u) != 0u || sa_stride < M) return;

    const uint t0 = (descs[desc_base + 0u].N + 63u) >> 6u;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 63u) >> 6u) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 63u) >> 6u) : 0u;
    const uint t3 = (n_projs > 3u) ? ((descs[desc_base + 3u].N + 63u) >> 6u) : 0u;
    const uint n_tiles = t0 + t1 + t2 + t3;
    const uint m_tiles = (M + BM_TOK - 1u) / BM_TOK;
    if (tgid >= m_tiles * n_tiles) return;

    uint m_tile = 0u, tn_g = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, m_tile, tn_g);

    uint proj_i, tn_loc;
    device float *Y_ptr;
    if (tn_g < t0) { proj_i = 0u; tn_loc = tn_g; Y_ptr = Y0; }
    else if (tn_g < t0 + t1) { proj_i = 1u; tn_loc = tn_g - t0; Y_ptr = Y1; }
    else if (tn_g < t0 + t1 + t2) { proj_i = 2u; tn_loc = tn_g - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; tn_loc = tn_g - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = tn_loc * BN_OUT + sg_n * 16u;
    if (tok_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint cx = fn >> 2u;

    float out_acc[16];
    mg_m5_w8a8_sg_gemm(d, qa, sa, ra, M, K, K >> 8u, sa_stride, tok_sg, n_sg, fm, fn, cx, out_acc);

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < M && out_idx < N) {
            Y_ptr[uint64_t(tok_idx) * uint64_t(N) + uint64_t(out_idx)] = out_acc[e];
        }
    }
}

template <uint BM_TOK, uint WM, uint WN>
kernel void mg_m5_w8a8_up_swiglu_impl(
    device const signed char  *qa       [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device const float        *G_in     [[buffer(2)]],
    device bfloat             *out_bf16 [[buffer(3)]],
    device const float        *sa       [[buffer(4)]],
    device const short        *ra       [[buffer(5)]],
    constant MGParams         &p        [[buffer(11)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    constexpr uint BN_OUT = WN * 16u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint sa_stride = p.u[4];
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || sa_stride < M) return;

    const uint m_tiles = (M + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (N + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    uint m_tile = 0u, n_tile = 0u;
    mg_m5_swizzle(tgid, m_tiles, n_tiles, m_tile, n_tile);
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = n_tile * BN_OUT + sg_n * 16u;
    if (tok_sg >= M || n_sg >= N) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint cx = fn >> 2u;

    float out_acc[16];
    mg_m5_w8a8_sg_gemm(descs[desc_idx], qa, sa, ra, M, K, K >> 8u, sa_stride, tok_sg, n_sg, fm, fn, cx, out_acc);

    const float l2e = 1.4426950408889634f;
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < M && out_idx < N) {
            const uint64_t off = uint64_t(tok_idx) * uint64_t(N) + uint64_t(out_idx);
            const float gv = G_in[off];
            out_bf16[off] = bfloat((gv / (1.0f + exp2(-gv * l2e))) * out_acc[e]);
        }
    }
}

template [[host_name("mg_m5_w8a8_32x64")]]
kernel void mg_m5_w8a8_single_impl<32u, 1u, 4u>(
    device const signed char *, device const MGLinearDesc *, device float *,
    device const float *, device const short *, constant MGParams &, uint, uint, uint);

template [[host_name("mg_m5_w8a8_64x64")]]
kernel void mg_m5_w8a8_single_impl<64u, 2u, 4u>(
    device const signed char *, device const MGLinearDesc *, device float *,
    device const float *, device const short *, constant MGParams &, uint, uint, uint);

template [[host_name("mg_m5_w8a8_multi_32x64")]]
kernel void mg_m5_w8a8_multi_impl<32u, 1u, 4u>(
    device const signed char *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device const short *, constant MGParams &, uint, uint, uint);

template [[host_name("mg_m5_w8a8_multi_64x64")]]
kernel void mg_m5_w8a8_multi_impl<64u, 2u, 4u>(
    device const signed char *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device const short *, constant MGParams &, uint, uint, uint);

template [[host_name("mg_m5_w8a8_up_swiglu_32x64")]]
kernel void mg_m5_w8a8_up_swiglu_impl<32u, 1u, 4u>(
    device const signed char *, device const MGLinearDesc *,
    device const float *, device bfloat *, device const float *, device const short *,
    constant MGParams &, uint, uint, uint);

template [[host_name("mg_m5_w8a8_up_swiglu_64x64")]]
kernel void mg_m5_w8a8_up_swiglu_impl<64u, 2u, 4u>(
    device const signed char *, device const MGLinearDesc *,
    device const float *, device bfloat *, device const float *, device const short *,
    constant MGParams &, uint, uint, uint);

// ============================================================================
// 15. PR 6b: Shared-Prefix Cascade Stage 1 MPP/NAX Attention (Portable MSL 4.0/4.1)
//     MTILE = 64 (4 query rows x 16 Q-heads) x BK = 64, 8 SGs (256 threads).
//     Reads shared prefix KV blocks ONCE per tile across 4 lanes x 16 Q-heads (64x reuse!).
//     Sliding 4096-slot ring % 64 == 0 => zero intra-block wrap-around for ANY prefix P!
// grid = (2, ceilDiv(tileM, 4), S_pfx), tpg = (256, 1, 1)
// ============================================================================
kernel void mg_m4_cascade_prefix_nax(
    device const bfloat   *Q_pk         [[buffer(0)]],
    device const MGKvDesc *pfx_kv_descs [[buffer(1)]],
    device float          *PartO        [[buffer(2)]],
    device float          *PartML       [[buffer(3)]],
    device const uint     *pos_all      [[buffer(4)]],
    device const uint     *batch_meta   [[buffer(5)]],
    constant MGParams     &p            [[buffer(11)]],
    uint3 gid                           [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]])
{
    constexpr int MTILE = 64;
    constexpr int BK = 64;
    constexpr uint M_ROWS = uint(MTILE) / 16u;
    constexpr uint LANES = 256u / uint(MTILE);
    constexpr uint COLS = uint(BK) / LANES;
    static_assert(COLS == 16u, "expect 16 cols/lane");

    const uint totalM = p.u[0];
    const uint row_start = p.u[1];
    const uint tileM = p.u[2];
    const uint step_idx = p.u[3];
    const uint S_pfx = p.u[4];
    const uint use_pos_buf = p.u[5];

    const uint kvh = gid.x;
    const uint q4 = gid.y;
    const uint sp = gid.z;
    const uint m_base = q4 * M_ROWS;
    if (kvh >= 2u || m_base >= tileM || sp >= S_pfx) return;

    const uint m_cnt = min(M_ROWS, tileM - m_base);
    const MGKvDesc pkd = pfx_kv_descs[step_idx];
    const uint is_sliding = pkd.is_sliding;
    device const bfloat *K_cache = pkd.kc;
    device const bfloat *V_cache = pkd.vc;

    uint min_start = 0xFFFFFFFFu;
    uint max_start = 0u;
    uint min_pfx = 0xFFFFFFFFu;
    uint max_pfx = 0u;
    bool all_have_pfx = (m_cnt == M_ROWS);
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        const uint gr = row_start + m_base + mi;
        const uint pk = batch_meta[4096u + gr];
        const uint slot = pk >> 16;
        const uint local_m = pk & 0xFFFFu;
        const uint base_pos = batch_meta[slot * 8u + 2u];
        const uint kv_lane = batch_meta[slot * 8u + 3u];
        const uint pfx_i = batch_meta[3072u + kv_lane];
        const uint cp_i = (use_pos_buf != 0u) ? mg_untag_pos(pos_all[kv_lane * 16u + local_m]) : (base_pos + local_m);
        const uint st_i = (is_sliding != 0u && cp_i >= 2047u) ? (cp_i - 2047u) : 0u;
        if (pfx_i > 0u && st_i < pfx_i) {
            min_start = min(min_start, st_i);
            max_start = max(max_start, st_i);
            min_pfx = min(min_pfx, pfx_i);
            max_pfx = max(max_pfx, pfx_i);
        } else {
            all_have_pfx = false;
        }
    }

    if (min_start >= max_pfx) {
        if (lid < uint(MTILE)) {
            const uint m_loc0 = lid >> 4;
            if (m_loc0 < m_cnt) {
                const uint qh0 = kvh * 16u + (lid & 15u);
                const uint64_t idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(S_pfx) + uint64_t(sp);
                PartML[idx * 2ull] = -INFINITY;
                PartML[idx * 2ull + 1ull] = 0.0f;
            }
        }
        return;
    }

    const uint first_blk = min_start / uint(BK);
    const uint last_blk = (max_pfx - 1u) / uint(BK);
    const uint n_blks = last_blk - first_blk + 1u;
    const uint blks_per_sp = (n_blks + S_pfx - 1u) / S_pfx;
    const uint blk_beg = first_blk + sp * blks_per_sp;
    const uint blk_end = min(blk_beg + blks_per_sp, first_blk + n_blks);

    if (blk_beg >= blk_end) {
        if (lid < uint(MTILE)) {
            const uint m_loc0 = lid >> 4;
            if (m_loc0 < m_cnt) {
                const uint qh0 = kvh * 16u + (lid & 15u);
                const uint64_t idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(S_pfx) + uint64_t(sp);
                PartML[idx * 2ull] = -INFINITY;
                PartML[idx * 2ull + 1ull] = 0.0f;
            }
        }
        return;
    }

    threadgroup float  sS[MTILE][BK];
    threadgroup bfloat sP[MTILE][BK];
    threadgroup float  sM[MTILE];
    threadgroup float  sL[MTILE];
    threadgroup float  sAlpha[MTILE];
    threadgroup atomic_uint any_rescale[2];

    if (lid < uint(MTILE)) {
        sM[lid] = -INFINITY;
        sL[lid] = 0.0f;
        sAlpha[lid] = 0.0f;
    }
    if (lid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint padM = (totalM + 3u) & ~3u;
    const uint64_t q_off = (uint64_t(kvh) * uint64_t(padM) + uint64_t(row_start + m_base)) * 16ull * 128ull;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(Q_pk + q_off), dextents<int32_t, 2>(128, MTILE), array<int32_t, 2>{1, 128});
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        &sS[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &sP[0][0], dextents<int32_t, 2>(BK, MTILE));
    auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)K_cache, dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

    constexpr auto desc_qk = matmul2d_descriptor(
        MTILE, BK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        MTILE, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto accS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto accO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();
    const uint16_t capO = accO.get_capacity();
    const bool accO_full = (uint(capO) * 256u == uint(MTILE) * 128u);
    #pragma unroll
    for (uint16_t i = 0; i < capO; ++i) {
        if (accO_full || accO.is_valid_element(i)) accO[i] = 0.0f;
    }

    const uint r = lid / LANES;
    const uint l = lid % LANES;
    const uint m_loc = r >> 4;
    const bool active_row = (m_loc < m_cnt);
    uint pfx_r = 0u;
    uint st_r = 0u;
    if (active_row) {
        const uint gr = row_start + m_base + m_loc;
        const uint pk = batch_meta[4096u + gr];
        const uint slot = pk >> 16;
        const uint local_m = pk & 0xFFFFu;
        const uint base_pos = batch_meta[slot * 8u + 2u];
        const uint kv_lane = batch_meta[slot * 8u + 3u];
        pfx_r = batch_meta[3072u + kv_lane];
        const uint cp_r = (use_pos_buf != 0u) ? mg_untag_pos(pos_all[kv_lane * 16u + local_m]) : (base_pos + local_m);
        st_r = (is_sliding != 0u && cp_r >= 2047u) ? (cp_r - 2047u) : 0u;
    }
    threadgroup const float4 *sS4 = reinterpret_cast<threadgroup const float4 *>(&sS[r][l * COLS]);
    threadgroup bfloat4 *sP4 = reinterpret_cast<threadgroup bfloat4 *>(&sP[r][l * COLS]);

    uint cur_pp = 0u;
    for (uint blk = blk_beg; blk < blk_end; ++blk) {
        const uint kp_blk = blk * uint(BK);
        const uint kv_slot0 = (is_sliding != 0u) ? (kp_blk & 4095u) : kp_blk;
        const uint64_t kv_off = uint64_t(kv_slot0) * 256ull + uint64_t(kvh) * 128ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(K_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat *)(V_cache + kv_off), dextents<int32_t, 2>(128, BK), array<int32_t, 2>{1, 256});

        op_qk.run(tQ, tK, accS);
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = all_have_pfx && (kp_blk >= max_start) && (kp_blk + uint(BK) <= min_pfx);

        float4 v0, v1, v2, v3;
        float rmax;
        if (full_blk) {
            v0 = sS4[0]; v1 = sS4[1]; v2 = sS4[2]; v3 = sS4[3];
            const float4 m01 = max(v0, v1);
            const float4 m23 = max(v2, v3);
            const float4 m03 = max(m01, m23);
            rmax = max(max(m03.x, m03.y), max(m03.z, m03.w));
        } else {
            float vals[16];
            rmax = -INFINITY;
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                const uint col = l * 16u + c;
                const uint kp = kp_blk + col;
                const bool ok = active_row && (pfx_r > 0u) && (kp >= st_r) && (kp < pfx_r);
                const float sv = ok ? sS[r][col] : -INFINITY;
                vals[c] = sv;
                rmax = max(rmax, sv);
            }
            v0 = float4(vals[0], vals[1], vals[2], vals[3]);
            v1 = float4(vals[4], vals[5], vals[6], vals[7]);
            v2 = float4(vals[8], vals[9], vals[10], vals[11]);
            v3 = float4(vals[12], vals[13], vals[14], vals[15]);
        }

        if constexpr (LANES >= 4u) rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        if constexpr (LANES >= 2u) rmax = max(rmax, simd_shuffle_xor(rmax, 1u));

        const float m_old = sM[r];
        const float m_new = max(m_old, rmax);
        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2(m_old - m_new);
        float4 p0, p1, p2, p3;
        if (full_blk) {
            p0 = exp2(v0 - m_new);
            p1 = exp2(v1 - m_new);
            p2 = exp2(v2 - m_new);
            p3 = exp2(v3 - m_new);
        } else if (m_new == -INFINITY) {
            p0 = float4(0.0f); p1 = float4(0.0f); p2 = float4(0.0f); p3 = float4(0.0f);
        } else {
            p0 = select(exp2(v0 - m_new), float4(0.0f), v0 == -INFINITY);
            p1 = select(exp2(v1 - m_new), float4(0.0f), v1 == -INFINITY);
            p2 = select(exp2(v2 - m_new), float4(0.0f), v2 == -INFINITY);
            p3 = select(exp2(v3 - m_new), float4(0.0f), v3 == -INFINITY);
        }
        sP4[0] = bfloat4(p0);
        sP4[1] = bfloat4(p1);
        sP4[2] = bfloat4(p2);
        sP4[3] = bfloat4(p3);
        const float4 ps4 = (p0 + p1) + (p2 + p3);
        float psum = (ps4.x + ps4.y) + (ps4.z + ps4.w);
        if constexpr (LANES >= 4u) psum += simd_shuffle_xor(psum, 2u);
        if constexpr (LANES >= 2u) psum += simd_shuffle_xor(psum, 1u);

        if (l == 0u) {
            sM[r] = m_new;
            sL[r] = fma(sL[r], alpha, psum);
            sAlpha[r] = alpha;
            if (m_old != -INFINITY && m_new > m_old) {
                atomic_store_explicit(&any_rescale[cur_pp], 1u, memory_order_relaxed);
            }
        }
        if (lid == 0u) {
            atomic_store_explicit(&any_rescale[cur_pp ^ 1u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&any_rescale[cur_pp], memory_order_relaxed) != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < capO; ++i) {
                if (!accO_full && !accO.is_valid_element(i)) continue;
                accO[i] *= sAlpha[accO.get_multidimensional_index(i)[1]];
            }
        }
        op_pv.run(tP, tV, accO);
        cur_pp ^= 1u;
    }

    threadgroup float *sOut = &sS[0][0];
    device float4 *Po4 = reinterpret_cast<device float4 *>(PartO);
    const uint wr_sg = lid >> 5;
    const uint wr_ln = lid & 31u;
    const uint active_rows = m_cnt * 16u;
    for (uint r_blk = 0u; r_blk < active_rows; r_blk += 32u) {
        const uint r_lim = min(r_blk + 32u, active_rows);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < capO; ++i) {
            if (!accO_full && !accO.is_valid_element(i)) continue;
            auto idx2 = accO.get_multidimensional_index(i);
            const uint r2 = uint(idx2[1]);
            if (r2 >= r_blk && r2 < r_lim) {
                sOut[(r2 - r_blk) * 128u + uint(idx2[0])] = accO[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = r_blk + wr_sg; rr < r_lim; rr += 8u) {
            const uint m_loc2 = rr >> 4;
            const uint qh2 = kvh * 16u + (rr & 15u);
            const uint64_t p_idx = (uint64_t(m_base + m_loc2) * 32ull + uint64_t(qh2)) * uint64_t(S_pfx) + uint64_t(sp);
            const uint so = (rr - r_blk) * 128u + wr_ln * 4u;
            Po4[p_idx * 32ull + uint64_t(wr_ln)] = float4(sOut[so], sOut[so + 1u], sOut[so + 2u], sOut[so + 3u]);
        }
    }
    if (lid < active_rows) {
        const uint m_loc0 = lid >> 4;
        const uint qh0 = kvh * 16u + (lid & 15u);
        const uint64_t p_idx = (uint64_t(m_base + m_loc0) * 32ull + uint64_t(qh0)) * uint64_t(S_pfx) + uint64_t(sp);
        PartML[p_idx * 2ull] = sM[lid];
        PartML[p_idx * 2ull + 1ull] = sL[lid];
    }
}
