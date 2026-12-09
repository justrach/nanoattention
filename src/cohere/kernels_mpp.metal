// MSL 4.0 MetalPerformancePrimitives (MPP) encoder GEMMs + load-time FP16 unpack
// Appended dynamically after `kernels.metal` only when NANO_COHERE_MPP=1 (macOS 26+).
// `kernels.metal` remains 100% pure Metal 3 for Apple7+ iOS compatibility.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Unpack [M, K] row-major Q8_0 (g=32 or g=64) weights from `wbuf` to row-major `half[M, K]`
// in `fp16_buf` at byte offset `p.w2`. Dispatched with `m * (n >> 5)` threads.
kernel void co_unpack_q8_to_fp16(const device uchar *wbuf [[buffer(0)]],
                                 device uchar *fp16_buf [[buffer(1)]],
                                 constant CK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint G = p.n >> 5u;
    const ulong total_g = ulong(p.m) * G;
    if (ulong(gid) >= total_g) return;
    const uint row = gid / G;
    const uint g = gid % G;
    const uint src_gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint src_G = p.n >> src_gshift;
    const uint src_g = (p.group_size == 32u) ? g : (g >> 1u);

    const float sc = float(reinterpret_cast<const device half *>(wbuf + p.s)[ulong(row) * src_G + src_g]);
    const float bi = float(reinterpret_cast<const device half *>(wbuf + p.b)[ulong(row) * src_G + src_g]);
    const device packed_uchar4 *c4 = reinterpret_cast<const device packed_uchar4 *>(
        wbuf + p.w + ulong(row) * p.n + ulong(g) * 32u);
    device half4 *dst4 = reinterpret_cast<device half4 *>(
        fp16_buf + p.w2 + (ulong(row) * p.n + ulong(g) * 32u) * 2u);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        dst4[i] = half4(fma(float4(c4[i]), sc, bi));
    }
}

template <int TM, int TN, int NSG>
kernel void co_mpp_gemm_res(const device uchar *fp16_buf [[buffer(0)]],
                            device float *arena [[buffer(1)]],
                            const device uchar *wbuf [[buffer(2)]],
                            constant CK &p [[buffer(8)]],
                            uint tg_lin [[threadgroup_position_in_grid]]) {
    const uint n_tiles = (p.m + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    const int M = int(p.rows);
    const int N = int(p.m);
    const int K = int(p.n);

    const device half *X = reinterpret_cast<const device half *>(arena + p.x);
    const device half *W = reinterpret_cast<const device half *>(fp16_buf + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    device float *R = arena + p.y;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    const bool has_bias = (p.flags & CO_BIAS) != 0u;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= N || m >= M)) continue;
        float y = acc[i];
        if (has_bias) y += bias[n];
        R[ulong(m) * p.ys + ulong(n)] += p.scale * y;
    }
}

template <int TM, int TN, int NSG>
kernel void co_mpp_gemm_swiglu(const device uchar *fp16_buf [[buffer(0)]],
                               device float *arena [[buffer(1)]],
                               const device uchar *wbuf [[buffer(2)]],
                               constant CK &p [[buffer(8)]],
                               uint tg_lin [[threadgroup_position_in_grid]]) {
    const uint n_tiles = (p.m + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    const int M = int(p.rows);
    const int N = int(p.m);
    const int K = int(p.n);

    const device half *X = reinterpret_cast<const device half *>(arena + p.x);
    const device half *W = reinterpret_cast<const device half *>(fp16_buf + p.w);
    const device float *bg = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *bu = reinterpret_cast<const device float *>(wbuf + p.bias2);
    device half *Y = reinterpret_cast<device half *>(arena + p.y);

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(K, 2 * N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mWg = tW.slice(0, n0);
    auto mWu = tW.slice(0, n0 + N);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWu), float>();
    op.run(mX, mWg, acc);
    op.run(mX, mWu, acc2);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    const bool has_bias = (p.flags & CO_BIAS) != 0u;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= N || m >= M)) continue;
        float a = acc[i];
        float b = acc2[i];
        if (has_bias) {
            a += bg[n];
            b += bu[n];
        }
        Y[ulong(m) * p.ys + ulong(n)] = half(co_silu(a) * b);
    }
}

template <int TM, int TN, int NSG>
kernel void co_mpp_gemm_glu(const device uchar *fp16_buf [[buffer(0)]],
                            device float *arena [[buffer(1)]],
                            const device uchar *wbuf [[buffer(2)]],
                            constant CK &p [[buffer(8)]],
                            uint tg_lin [[threadgroup_position_in_grid]]) {
    const uint n_tiles = (p.m + uint(TN) - 1u) / uint(TN);
    const int m0 = int((tg_lin / n_tiles) * uint(TM));
    const int n0 = int((tg_lin % n_tiles) * uint(TN));
    const int M = int(p.rows);
    const int N = int(p.m);
    const int K = int(p.n);

    const device half *X = reinterpret_cast<const device half *>(arena + p.x);
    const device half *W = reinterpret_cast<const device half *>(fp16_buf + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    device half *Y = reinterpret_cast<device half *>(arena + p.y);

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(K, 2 * N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mWa = tW.slice(0, n0);
    auto mWb = tW.slice(0, n0 + N);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWa), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mWb), float>();
    op.run(mX, mWa, acc);
    op.run(mX, mWb, acc2);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    const bool has_bias = (p.flags & CO_BIAS) != 0u;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= N || m >= M)) continue;
        float a = acc[i];
        float b = acc2[i];
        if (has_bias) {
            a += bias[n];
            b += bias[n + N];
        }
        Y[ulong(m) * p.ys + ulong(n)] = half(a * co_sigmoid(b));
    }
}

template <int TM, int TN, int NSG>
kernel void co_mpp_gemm_qkv(const device uchar *fp16_buf [[buffer(0)]],
                            device float *arena [[buffer(1)]],
                            const device uchar *wbuf [[buffer(2)]],
                            constant CK &p [[buffer(8)]],
                            uint tg_lin [[threadgroup_position_in_grid]]) {
    (void)wbuf;
    const uint m_tiles = (p.rows + uint(TM) - 1u) / uint(TM);
    const uint n_tiles = (p.m + uint(TN) - 1u) / uint(TN);
    const uint mn_tiles = m_tiles * n_tiles;
    const uint which = tg_lin / mn_tiles;
    const uint rem = tg_lin % mn_tiles;
    const int m0 = int((rem / n_tiles) * uint(TM));
    const int n0 = int((rem % n_tiles) * uint(TN));
    const int M = int(p.rows);
    const int N = int(p.m);
    const int K = int(p.n);

    const device half *X = reinterpret_cast<const device half *>(arena + p.x);
    const device half *W = reinterpret_cast<const device half *>(fp16_buf + p.w);
    device half *Y = reinterpret_cast<device half *>(arena + (which == 0u ? p.y : (which == 1u ? p.y2 : p.y3)));

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)W, dextents<int32_t, 2>(K, 3 * N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, int(which) * N + n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= M) && (n0 + TN <= N);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= N || m >= M)) continue;
        Y[ulong(m) * p.ys + ulong(n)] = half(acc[i]);
    }
}

#define CO_MPP_INST(TM, TN, NSG, SUF) \
    template [[host_name("co_mpp_gemm_res_" SUF)]] \
    kernel void co_mpp_gemm_res<TM, TN, NSG>(const device uchar *, device float *, const device uchar *, constant CK &, uint); \
    template [[host_name("co_mpp_gemm_swiglu_" SUF)]] \
    kernel void co_mpp_gemm_swiglu<TM, TN, NSG>(const device uchar *, device float *, const device uchar *, constant CK &, uint); \
    template [[host_name("co_mpp_gemm_glu_" SUF)]] \
    kernel void co_mpp_gemm_glu<TM, TN, NSG>(const device uchar *, device float *, const device uchar *, constant CK &, uint); \
    template [[host_name("co_mpp_gemm_qkv_" SUF)]] \
    kernel void co_mpp_gemm_qkv<TM, TN, NSG>(const device uchar *, device float *, const device uchar *, constant CK &, uint);

CO_MPP_INST(8, 32, 1, "8x32_1")
CO_MPP_INST(8, 32, 2, "8x32_2")
CO_MPP_INST(16, 32, 1, "16x32_1")
CO_MPP_INST(16, 32, 2, "16x32_2")
CO_MPP_INST(16, 64, 2, "16x64_2")
CO_MPP_INST(32, 64, 4, "32x64_4")
CO_MPP_INST(64, 64, 4, "64x64_4")
