#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MGParams {
    uint u[16];
};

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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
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

    if (inside_m) {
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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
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

// Prefill fused multi-projection on wp_tiled (<BM, 32, 4>)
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

    const int m0 = int(gid.y) * BM;
    if (m0 >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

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

    if (inside_m) {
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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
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

// Prefill fused gate + up + SwiGLU on wp_tiled (<BM, 32, 4>)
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

    if (inside_m) {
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
            bfloat((gv / (1.0f + exp2(-gv * l2e))) * tu[i]);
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
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;

    const uint nt = gid.x;
    const int n0 = int(nt) * 32;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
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
            if (gm < M) Y[uint64_t(gm) * uint64_t(N) + uint64_t(n0 + idx[0])] = tot[i];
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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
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
    constexpr uint16_t CAP = (BM * 32) / (SG * 32);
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
