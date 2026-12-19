#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MGParams {
    uint u[16];
};

struct MGLinearDesc {
    device const uint2 *wp;
    device const half  *ws;
    device const half  *wo;
    uint N;
    uint K;
};

// ============================================================================
// 1. Metal 4.0 Direct Device-Tensor BF16 GEMM (0 TG mem, 0 barriers!)
//    Climb 4: BM=8 uses TN=32, SG=1 (2x TGs on draft kernel_projection N=1664!)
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

    const int M_ext = (M < BM) ? BM : M;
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

// Split-K BF16 GEMM for draft kernel_projection [1664, 6656] at M <= 8 (SK=4 -> 208 TGs on 60 cores!)
kernel void mg_m4_bf16_gemm_sk_m8(
    device const bfloat *X    [[buffer(0)]],
    device const bfloat *W    [[buffer(1)]],
    device float        *Part [[buffer(2)]],
    constant MGParams   &p    [[buffer(11)]],
    uint3 gid                 [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int N = int(p.u[1]);
    const int K = int(p.u[2]);
    const uint SK = p.u[8];
    const uint sk = gid.z;

    const int n0 = int(gid.x) * 32;
    const int m0 = int(gid.y) * 8;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const uint nBlk = uint(K) >> 6; // K is multiple of 64 (6656 = 104 * 64)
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
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint b = b_beg; b < b_end; ++b) {
        const int k0 = int(b << 6);
        auto mX = tX.slice(k0, m0);
        auto mW = tW.slice(k0, n0);
        op.run(mX, mW, acc);
    }

    const uint64_t sk_off = uint64_t(sk) * uint64_t(M) * uint64_t(N);
    const bool inside = (m0 + 8 <= M) && (n0 + 32 <= N);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        Part[sk_off + uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = acc[i];
    }
}

// ============================================================================
// 2. Metal 4.0 Native C2c Q4 GEMM: device bfloat X x device uint4b_format W -> float
//    Climb 4:
//    - m8: <8, 32, 1> with single-m hoisted xs_row & padded M_ext>=8 (M=7 fast!)
//    - m16/m32/m64: hoisted inside fast path outside the G loop (17.0 TFLOPS!)
// ============================================================================
kernel void mg_m4_q4_gemm_m8(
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

    const int n0 = int(gid.x) * 32;
    const int m0 = int(gid.y) * 8;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const int M_ext = (M < 8) ? 8 : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[8];
    for (uint16_t i = 0; i < 8; ++i) tot[i] = 0.0f;

    const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
    const bool inside_n = (n0 + 32 <= N);

    if (inside_n) {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                if (gn < N) {
                    const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                    tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
                }
            }
        }
    }

    if (gm < M) {
        const uint64_t row_off = uint64_t(gm) * uint64_t(N);
        for (uint16_t i = 0; i < 8; ++i) {
            const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
            if (inside_n || gn < N) {
                float v = tot[i];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[row_off + uint64_t(gn)] = v;
            }
        }
    }
}

template <int BM, int TN, int SG>
kernel void mg_m4_q4_gemm_c2c_impl(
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

    const int n0 = int(gid.x) * TN;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, TN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    constexpr uint16_t CAP = (BM >= 64) ? 64 : 32;
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const bool inside = (m0 + BM <= M) && (n0 + TN <= N);

    if (inside) {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const uint64_t ng = uint64_t(n0 + idx[0]) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gn = n0 + idx[0];
                const int gm = m0 + idx[1];
                if (gm >= M || gn >= N) continue;
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        float v = tot[i];
        if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = v;
    }
}

template [[host_name("mg_m4_q4_gemm_m16")]]
kernel void mg_m4_q4_gemm_c2c_impl<16, 32, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gemm_m32")]]
kernel void mg_m4_q4_gemm_c2c_impl<32, 64, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gemm_m64")]]
kernel void mg_m4_q4_gemm_c2c_impl<64, 64, 4>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2);

// ============================================================================
// 3. Metal 4.0 Split-K C2c Q4 GEMM (for M=2..16 down_proj / o_proj / lm_head / draft fc)
//    Climb 4: sk_m8 upgraded to <8, 32, 1> with single-m hoisted xs_row + padded M_ext>=8!
//    grid = (ceilDiv(N, 32), ceilDiv(M, 8), SK), tpg = (32, 1, 1)
// ============================================================================
kernel void mg_m4_q4_gemm_sk_m8(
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
    const uint desc_idx = p.u[3];
    const uint SK = p.u[8];
    const uint sk = gid.z;

    const int n0 = int(gid.x) * 32;
    const int m0 = int(gid.y) * 8;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < 8) ? 8 : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[8];
    for (uint16_t i = 0; i < 8; ++i) tot[i] = 0.0f;

    const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
    const bool inside_n = (n0 + 32 <= N);

    if (inside_n) {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                if (gn < N) {
                    const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                    tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
                }
            }
        }
    }

    if (gm < M) {
        const uint64_t sk_off = uint64_t(sk) * uint64_t(M) * uint64_t(N);
        const uint64_t row_off = sk_off + uint64_t(gm) * uint64_t(N);
        for (uint16_t i = 0; i < 8; ++i) {
            const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
            if (inside_n || gn < N) Part[row_off + uint64_t(gn)] = tot[i];
        }
    }
}

template <int BM, int TN, int SG>
kernel void mg_m4_q4_gemm_sk_impl(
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
    const uint desc_idx = p.u[3];
    const uint SK = p.u[8];
    const uint sk = gid.z;

    const int n0 = int(gid.x) * TN;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < BM) ? BM : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, TN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<SG>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[32];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const bool inside = (m0 + BM <= M) && (n0 + TN <= N);

    for (uint g = g_beg; g < g_end; ++g) {
        const int k0 = int(g << 8);
        auto mX = tX.slice(k0, m0);
        auto mW = tW.slice(k0, n0);
        op.run(mX, mW, acc_g);

        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gn = n0 + idx[0];
            const int gm = m0 + idx[1];
            if (!inside && (gm >= M || gn >= N)) continue;
            const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
            const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
            tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
        }
    }

    const uint64_t sk_off = uint64_t(sk) * uint64_t(M) * uint64_t(N);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        Part[sk_off + uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = tot[i];
    }
}

template [[host_name("mg_m4_q4_gemm_sk_m16")]]
kernel void mg_m4_q4_gemm_sk_impl<16, 32, 2>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

// ============================================================================
// 4. Metal 4.0 Native C2c Fused Multi-Projection Q4 GEMM
//    - SK=1 prefill: m32 (BM=32, TN=64, SG=4), m64 (BM=64, TN=64, SG=4)
//    - Split-K verify: sk_m8 (<8, 32, 1> hoisted xs!), sk_m16 (<16, 32, 2>)
// ============================================================================
template <int BM>
kernel void mg_m4_q4_multi_c2c_impl(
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

    const uint t0 = (descs[desc_base + 0u].N + 63u) >> 6;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 63u) >> 6) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 63u) >> 6) : 0u;

    uint proj_i;
    uint tile_x;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; tile_x = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; tile_x = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; tile_x = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(tile_x) * 64;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    constexpr uint16_t CAP = (BM >= 64) ? 64 : 32;
    float tot[CAP];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const bool inside = (m0 + BM <= M) && (n0 + 64 <= N);

    if (inside) {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const uint64_t ng = uint64_t(n0 + idx[0]) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!acc_g.is_valid_element(i)) continue;
                auto idx = acc_g.get_multidimensional_index(i);
                const int gn = n0 + idx[0];
                const int gm = m0 + idx[1];
                if (gm >= M || gn >= N) continue;
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
            }
        }
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        Y_ptr[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = tot[i];
    }
}

template [[host_name("mg_m4_q4_multi_m32")]]
kernel void mg_m4_q4_multi_c2c_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

template [[host_name("mg_m4_q4_multi_m64")]]
kernel void mg_m4_q4_multi_c2c_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, device const float *, constant MGParams &, uint2);

// Climb 4: Split-K Multi-Projection C2c <8, 32, 1> with single-m hoisted xs_row!
kernel void mg_m4_q4_multi_sk_m8(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Part  [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint3 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = p.u[4];
    const uint sk = gid.z;

    const int m0 = int(gid.y) * 8;
    if (m0 >= M || sk >= SK) return;

    const uint n0_sz = descs[desc_base + 0u].N;
    const uint n1_sz = (n_projs > 1u) ? descs[desc_base + 1u].N : 0u;
    const uint n2_sz = (n_projs > 2u) ? descs[desc_base + 2u].N : 0u;
    const uint n3_sz = (n_projs > 3u) ? descs[desc_base + 3u].N : 0u;
    const uint N_tot = n0_sz + n1_sz + n2_sz + n3_sz;

    const uint t0 = (n0_sz + 31u) >> 5;
    const uint t1 = (n1_sz + 31u) >> 5;
    const uint t2 = (n2_sz + 31u) >> 5;

    uint proj_i;
    uint tile_x;
    uint col_off;
    if (gid.x < t0) {
        proj_i = 0u; tile_x = gid.x; col_off = 0u;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; tile_x = gid.x - t0; col_off = n0_sz;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid.x - t0 - t1; col_off = n0_sz + n1_sz;
    } else {
        proj_i = 3u; tile_x = gid.x - t0 - t1 - t2; col_off = n0_sz + n1_sz + n2_sz;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(tile_x) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < 8) ? 8 : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[8];
    for (uint16_t i = 0; i < 8; ++i) tot[i] = 0.0f;

    const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
    const bool inside_n = (n0 + 32 <= N);

    if (inside_n) {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                if (gn < N) {
                    const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                    tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
                }
            }
        }
    }

    if (gm < M) {
        const uint64_t sk_off = uint64_t(sk) * uint64_t(M) * uint64_t(N_tot);
        const uint64_t row_off = sk_off + uint64_t(gm) * uint64_t(N_tot);
        for (uint16_t i = 0; i < 8; ++i) {
            const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
            if (inside_n || gn < N) Part[row_off + uint64_t(col_off + uint(gn))] = tot[i];
        }
    }
}

template <int BM>
kernel void mg_m4_q4_multi_sk_impl(
    device const bfloat       *X     [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Part  [[buffer(2)]],
    device const float        *x_sum [[buffer(3)]],
    constant MGParams         &p     [[buffer(11)]],
    uint3 gid                        [[threadgroup_position_in_grid]])
{
    const int M = int(p.u[0]);
    const int K = int(p.u[1]);
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = p.u[4];
    const uint sk = gid.z;

    const int m0 = int(gid.y) * BM;
    if (m0 >= M || sk >= SK) return;

    const uint n0_sz = descs[desc_base + 0u].N;
    const uint n1_sz = (n_projs > 1u) ? descs[desc_base + 1u].N : 0u;
    const uint n2_sz = (n_projs > 2u) ? descs[desc_base + 2u].N : 0u;
    const uint n3_sz = (n_projs > 3u) ? descs[desc_base + 3u].N : 0u;
    const uint N_tot = n0_sz + n1_sz + n2_sz + n3_sz;

    const uint t0 = (n0_sz + 31u) >> 5;
    const uint t1 = (n1_sz + 31u) >> 5;
    const uint t2 = (n2_sz + 31u) >> 5;

    uint proj_i;
    uint tile_x;
    uint col_off;
    if (gid.x < t0) {
        proj_i = 0u; tile_x = gid.x; col_off = 0u;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; tile_x = gid.x - t0; col_off = n0_sz;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid.x - t0 - t1; col_off = n0_sz + n1_sz;
    } else {
        proj_i = 3u; tile_x = gid.x - t0 - t1 - t2; col_off = n0_sz + n1_sz + n2_sz;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const int N = int(d.N);
    const int n0 = int(tile_x) * 32;
    if (n0 >= N) return;

    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < BM) ? BM : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<2>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[32];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const bool inside = (m0 + BM <= M) && (n0 + 32 <= N);

    for (uint g = g_beg; g < g_end; ++g) {
        const int k0 = int(g << 8);
        auto mX = tX.slice(k0, m0);
        auto mW = tW.slice(k0, n0);
        op.run(mX, mW, acc_g);

        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gn = n0 + idx[0];
            const int gm = m0 + idx[1];
            if (!inside && (gm >= M || gn >= N)) continue;
            const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
            const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
            tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
        }
    }

    const uint64_t sk_off = uint64_t(sk) * uint64_t(M) * uint64_t(N_tot);
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        Part[sk_off + uint64_t(gm) * uint64_t(N_tot) + uint64_t(col_off + uint(gn))] = tot[i];
    }
}

template [[host_name("mg_m4_q4_multi_sk_m16")]]
kernel void mg_m4_q4_multi_sk_impl<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);

// ============================================================================
// 5. Metal 4.0 Native C2c Fused MLP gate + up + SwiGLU -> bfloat
//    - Prefill (M >= 17): m32, m64 with hoisted inside fast path + exp2() SwiGLU
//    - Verify (M=2..8): gu_sk_m8 (<8, 32, 1> hoisted xs_row, SK=8 -> 353 GB/s!)
//    - Verify (M=9..16): gu_sk_m16 (<16, 32, 2>)
// ============================================================================
template <int BM>
kernel void mg_m4_q4_gate_up_swiglu_c2c_impl(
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

    const int n0 = int(gid.x) * 64;
    const int m0 = int(gid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = uint(K) >> 8;

    auto tX  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M));
    auto tWg = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)dg.wp, dextents<int32_t, 2>(K, N));
    auto tWu = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)du.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<4>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tWg.slice(0, n0);
    auto ag = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    auto au = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    constexpr uint16_t CAP = (BM >= 64) ? 64 : 32;
    float tg[CAP];
    float tu[CAP];
    const uint16_t cap = ag.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) { tg[i] = 0.0f; tu[i] = 0.0f; }

    const bool inside = (m0 + BM <= M) && (n0 + 64 <= N);

    if (inside) {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mWg = tWg.slice(k0, n0);
            auto mWu = tWu.slice(k0, n0);
            op.run(mX, mWg, ag);
            op.run(mX, mWu, au);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!ag.is_valid_element(i)) continue;
                auto idx = ag.get_multidimensional_index(i);
                const uint64_t ng = uint64_t(n0 + idx[0]) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(m0 + idx[1]) * uint64_t(G) + uint64_t(g);
                const float xs = x_sum[mg];
                tg[i] = fma(float(dg.ws[ng]), fma(float(dg.wo[ng]), xs, ag[i]), tg[i]);
                tu[i] = fma(float(du.ws[ng]), fma(float(du.wo[ng]), xs, au[i]), tu[i]);
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mWg = tWg.slice(k0, n0);
            auto mWu = tWu.slice(k0, n0);
            op.run(mX, mWg, ag);
            op.run(mX, mWu, au);
            for (uint16_t i = 0; i < cap; ++i) {
                if (!ag.is_valid_element(i)) continue;
                auto idx = ag.get_multidimensional_index(i);
                const int gn = n0 + idx[0];
                const int gm = m0 + idx[1];
                if (gm >= M || gn >= N) continue;
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
                const float xs = x_sum[mg];
                tg[i] = fma(float(dg.ws[ng]), fma(float(dg.wo[ng]), xs, ag[i]), tg[i]);
                tu[i] = fma(float(du.ws[ng]), fma(float(du.wo[ng]), xs, au[i]), tu[i]);
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!ag.is_valid_element(i)) continue;
        auto idx = ag.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        const float gv = tg[i];
        out_bf16[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = bfloat((gv / (1.0f + exp2(-gv * l2e))) * tu[i]);
    }
}

template [[host_name("mg_m4_q4_gate_up_swiglu_m32")]]
kernel void mg_m4_q4_gate_up_swiglu_c2c_impl<32>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

template [[host_name("mg_m4_q4_gate_up_swiglu_m64")]]
kernel void mg_m4_q4_gate_up_swiglu_c2c_impl<64>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2);

// Climb 4: Split-K dual-matrix gate+up <8, 32, 1> with single-m hoisted xs_row!
kernel void mg_m4_q4_gu_sk_m8(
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

    const int m0 = int(gid.y) * 8;
    if (m0 >= M || sk >= SK) return;

    const uint tN = (uint(N) + 31u) >> 5;
    const uint is_up = (gid.x >= tN) ? 1u : 0u;
    const uint tile_x = is_up ? (gid.x - tN) : gid.x;
    const int n0 = int(tile_x) * 32;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_base + is_up];
    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < 8) ? 8 : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<1>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[8];
    for (uint16_t i = 0; i < 8; ++i) tot[i] = 0.0f;

    const int gm = m0 + acc_g.get_multidimensional_index(uint16_t(0))[1];
    device const float *xs_row = x_sum + uint64_t((gm < M) ? gm : 0) * uint64_t(G);
    const bool inside_n = (n0 + 32 <= N);

    if (inside_n) {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const int k0 = int(g << 8);
            auto mX = tX.slice(k0, m0);
            auto mW = tW.slice(k0, n0);
            op.run(mX, mW, acc_g);
            const float xs = xs_row[g];
            for (uint16_t i = 0; i < 8; ++i) {
                const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
                if (gn < N) {
                    const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
                    tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), xs, acc_g[i]), tot[i]);
                }
            }
        }
    }

    if (gm < M) {
        const uint64_t plane = uint64_t(M) * uint64_t(N);
        const uint64_t out_off = (uint64_t(is_up) * uint64_t(SK) + uint64_t(sk)) * plane;
        const uint64_t row_off = out_off + uint64_t(gm) * uint64_t(N);
        for (uint16_t i = 0; i < 8; ++i) {
            const int gn = n0 + acc_g.get_multidimensional_index(i)[0];
            if (inside_n || gn < N) Part[row_off + uint64_t(gn)] = tot[i];
        }
    }
}

template <int BM>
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

    const uint tN = (uint(N) + 31u) >> 5;
    const uint is_up = (gid.x >= tN) ? 1u : 0u;
    const uint tile_x = is_up ? (gid.x - tN) : gid.x;
    const int n0 = int(tile_x) * 32;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_base + is_up];
    const uint G = uint(K) >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const int M_ext = (M < BM) ? BM : M;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)X, dextents<int32_t, 2>(K, M_ext));
    auto tW = tensor<device metal::uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)d.wp, dextents<int32_t, 2>(K, N));

    constexpr auto mdesc = matmul2d_descriptor(
        BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<2>> op;

    auto mX0 = tX.slice(0, m0);
    auto mW0 = tW.slice(0, n0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(mX0), decltype(mW0), float>();
    float tot[32];
    const uint16_t cap = acc_g.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) tot[i] = 0.0f;

    const bool inside = (m0 + BM <= M) && (n0 + 32 <= N);

    for (uint g = g_beg; g < g_end; ++g) {
        const int k0 = int(g << 8);
        auto mX = tX.slice(k0, m0);
        auto mW = tW.slice(k0, n0);
        op.run(mX, mW, acc_g);

        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const int gn = n0 + idx[0];
            const int gm = m0 + idx[1];
            if (!inside && (gm >= M || gn >= N)) continue;
            const uint64_t ng = uint64_t(gn) * uint64_t(G) + uint64_t(g);
            const uint64_t mg = uint64_t(gm) * uint64_t(G) + uint64_t(g);
            tot[i] = fma(float(d.ws[ng]), fma(float(d.wo[ng]), x_sum[mg], acc_g[i]), tot[i]);
        }
    }

    const uint64_t plane = uint64_t(M) * uint64_t(N);
    const uint64_t out_off = (uint64_t(is_up) * uint64_t(SK) + uint64_t(sk)) * plane;
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const int gn = n0 + idx[0];
        const int gm = m0 + idx[1];
        if (!inside && (gm >= M || gn >= N)) continue;
        Part[out_off + uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = tot[i];
    }
}

template [[host_name("mg_m4_q4_gu_sk_m16")]]
kernel void mg_m4_q4_gu_sk_impl<16>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3);
