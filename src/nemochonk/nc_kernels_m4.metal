#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NCParams {
    uint u[16];
};

inline float clamped_relu2_bf16(float x, float clamp_scale) {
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

template [[host_name("nc_m4_gemm_bf16_16x64")]]
kernel void nc_m4_gemm_bf16_impl<16, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

template [[host_name("nc_m4_gemm_bf16_32x64")]]
kernel void nc_m4_gemm_bf16_impl<32, 64, 4>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint);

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
