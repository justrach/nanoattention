// MSL 4.0 MetalPerformancePrimitives (MPP) kernels for Nemotron/Mistral Large 5.
// Appended dynamically after `src/mega/gpu.zig`'s `source` when MPP is enabled (macOS 26+).
// Keep pure Metal 3 kernels in the base source for Apple7+ iOS compatibility.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

kernel void mk_nemo_mpp_noop(device float *out [[buffer(0)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) out[0] = 1.0f;
}

// ---- Step 0B: M5 Ultra MSL 4.0 matmul2d ABI probe kernels -------------------
//
// `matmul2d_descriptor` ctor order (SDK MacOSX27.2 MPPTensorOpsMatMul2d.h):
//   matmul2d_descriptor(int m, int n, int k = dynamic_extent,
//                       bool transpose_left = false,
//                       bool transpose_right = false,
//                       bool relaxed_precision = false,
//                       mode matmul_mode = mode::multiply)
//
// Coordinate convention: `get_multidimensional_index(i)` returns (col, row),
// matching `dextents<int32_t, 2>(cols, rows)` and `static_slice<cols, rows>(c0, r0)`.

template <bool RELAXED>
static inline void nemo_mpp_bf16_ct_impl(const device bfloat *A,
                                         const device bfloat *B,
                                         device float *C,
                                         uint K) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    for (uint kk = 0u; kk < K; kk += 32u) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_a.get_capacity(); ++i) {
            if (!ct_a.is_valid_element(i)) continue;
            auto idx = ct_a.get_multidimensional_index(i);
            const uint k = kk + uint(idx[0]);
            const uint m = uint(idx[1]);
            ct_a[i] = A[m * K + k];
        }
        #pragma unroll
        for (uint16_t i = 0; i < ct_b.get_capacity(); ++i) {
            if (!ct_b.is_valid_element(i)) continue;
            auto idx = ct_b.get_multidimensional_index(i);
            // Physical storage coord: NT (transpose_right=true) B is [N, K] row-major,
            // so idx[0] = k (fast/col dim), idx[1] = n (slow/row dim).
            const uint k = kk + uint(idx[0]);
            const uint n = uint(idx[1]);
            ct_b[i] = B[n * K + k];
        }
        op.run(ct_a, ct_b, ct_c);
    }

    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        C[uint(idx[1]) * 32u + uint(idx[0])] = ct_c[i];
    }
}

// Path A: bfloat x bfloat -> float via cooperative_tensor manual load/store (zero tensor_inline).
// Buffers: A[16, K] bf16, B[32, K] bf16 (NT), C[16, 32] f32. Dispatch: grid=32, tg=32.
// p.k = K (multiple of 32); p.flags & 1 selects relaxed_precision.
kernel void mk_nemo_mpp_probe_bf16_ct(const device bfloat *A [[buffer(0)]],
                                      const device bfloat *B [[buffer(1)]],
                                      device float *C [[buffer(2)]],
                                      constant MKNemo &p [[buffer(8)]]) {
    if ((p.flags & 1u) != 0u) {
        nemo_mpp_bf16_ct_impl<true>(A, B, C, p.k);
    } else {
        nemo_mpp_bf16_ct_impl<false>(A, B, C, p.k);
    }
}

// Path B1: threadgroup bfloat As[64][40], Bs[64][40] with tensor_inline + execution_simdgroups<4>.
// Buffers: A[64, K] bf16, B[64, K] bf16 (NT), C[64, 64] f32. Dispatch: grid=128, tg=128.
// Writes sentinel 999.0bf into padding cols 32..39 to prove stride=40 is honored without reading pad.
kernel void mk_nemo_mpp_probe_bf16_tg_inline_sg4(const device bfloat *A [[buffer(0)]],
                                                 const device bfloat *B [[buffer(1)]],
                                                 device float *C [[buffer(2)]],
                                                 constant MKNemo &p [[buffer(8)]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat As[64][40];
    threadgroup bfloat Bs[64][40];
    const uint K = p.k;

    auto tAs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &As[0][0], dextents<int32_t, 2>(40, 64));
    auto tBs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Bs[0][0], dextents<int32_t, 2>(40, 64));
    auto mA = tAs.slice(0, 0);
    auto mB = tBs.slice(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    for (uint kk = 0u; kk < K; kk += 32u) {
        for (uint e = tid; e < 64u * 40u; e += 128u) {
            const uint r = e / 40u;
            const uint c = e % 40u;
            if (c < 32u) {
                As[r][c] = A[r * K + kk + c];
                Bs[r][c] = B[r * K + kk + c];
            } else {
                As[r][c] = bfloat(999.0f);
                Bs[r][c] = bfloat(999.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, mB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        C[uint(idx[1]) * 64u + uint(idx[0])] = ct_c[i];
    }
}

// Path B2: same threadgroup bfloat As[64][40], Bs[64][40] with tensor_inline + 4x execution_simdgroup (32x32x32).
// Dispatch: grid=128, tg=128.
kernel void mk_nemo_mpp_probe_bf16_tg_inline_4xsg1(const device bfloat *A [[buffer(0)]],
                                                   const device bfloat *B [[buffer(1)]],
                                                   device float *C [[buffer(2)]],
                                                   constant MKNemo &p [[buffer(8)]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat As[64][40];
    threadgroup bfloat Bs[64][40];
    const uint K = p.k;
    const int m0 = int((sg >> 1u) * 32u);
    const int n0 = int((sg & 1u) * 32u);

    auto tAs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &As[0][0], dextents<int32_t, 2>(40, 64));
    auto tBs = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Bs[0][0], dextents<int32_t, 2>(40, 64));
    auto mA = tAs.slice(0, m0);
    auto mB = tBs.slice(0, n0);

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    for (uint kk = 0u; kk < K; kk += 32u) {
        for (uint e = tid; e < 64u * 40u; e += 128u) {
            const uint r = e / 40u;
            const uint c = e % 40u;
            if (c < 32u) {
                As[r][c] = A[r * K + kk + c];
                Bs[r][c] = B[r * K + kk + c];
            } else {
                As[r][c] = bfloat(999.0f);
                Bs[r][c] = bfloat(999.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, mB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        C[uint(m0 + idx[1]) * 64u + uint(n0 + idx[0])] = ct_c[i];
    }
}

template <int M, int N, int K, bool TA, bool TB, typename TA_t, typename TB_t, typename TC_t, typename Scope>
static inline void nemo_mpp_dump_layout(device int *out, uint lane, uint max_lanes, uint max_slots) {
    constexpr auto desc = matmul2d_descriptor(
        M, N, K, TA, TB, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, Scope> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<TA_t, TB_t, TC_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<TA_t, TB_t, TC_t>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, TC_t>();

    const uint cap_a = uint(ct_a.get_capacity());
    for (uint i = 0u; i < cap_a && i < max_slots; ++i) {
        auto idx = ct_a.get_multidimensional_index(uint16_t(i));
        const uint base = ((0u * max_lanes + lane) * max_slots + i) * 4u;
        out[base + 0u] = ct_a.is_valid_element(uint16_t(i)) ? 1 : 0;
        out[base + 1u] = int(idx[0]);
        out[base + 2u] = int(idx[1]);
        out[base + 3u] = int(cap_a);
    }
    const uint cap_b = uint(ct_b.get_capacity());
    for (uint i = 0u; i < cap_b && i < max_slots; ++i) {
        auto idx = ct_b.get_multidimensional_index(uint16_t(i));
        const uint base = ((1u * max_lanes + lane) * max_slots + i) * 4u;
        out[base + 0u] = ct_b.is_valid_element(uint16_t(i)) ? 1 : 0;
        out[base + 1u] = int(idx[0]);
        out[base + 2u] = int(idx[1]);
        out[base + 3u] = int(cap_b);
    }
    const uint cap_c = uint(ct_c.get_capacity());
    for (uint i = 0u; i < cap_c && i < max_slots; ++i) {
        auto idx = ct_c.get_multidimensional_index(uint16_t(i));
        const uint base = ((2u * max_lanes + lane) * max_slots + i) * 4u;
        out[base + 0u] = ct_c.is_valid_element(uint16_t(i)) ? 1 : 0;
        out[base + 1u] = int(idx[0]);
        out[base + 2u] = int(idx[1]);
        out[base + 3u] = int(cap_c);
    }
}

// Dumps cooperative_tensor (valid, idx0, idx1, capacity) for execution_simdgroup.
// p.flags: 0=(16,32,32) NT bf16, 1=(16,32,16) NT bf16, 2=(32,32,32) NT bf16, 3=(16,32,32) NN h*bf16.
// Dispatch: grid=32, tg=32. Output buffer size: 3 * 32 * 64 * 4 ints.
kernel void mk_nemo_mpp_probe_layout(device int *out [[buffer(0)]],
                                     constant MKNemo &p [[buffer(8)]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    switch (p.flags) {
        case 0u: nemo_mpp_dump_layout<16, 32, 32, false, true, bfloat, bfloat, float, execution_simdgroup>(out, lane, 32u, 64u); break;
        case 1u: nemo_mpp_dump_layout<16, 32, 16, false, true, bfloat, bfloat, float, execution_simdgroup>(out, lane, 32u, 64u); break;
        case 2u: nemo_mpp_dump_layout<32, 32, 32, false, true, bfloat, bfloat, float, execution_simdgroup>(out, lane, 32u, 64u); break;
        case 3u: nemo_mpp_dump_layout<16, 32, 32, false, false, half, bfloat, float, execution_simdgroup>(out, lane, 32u, 64u); break;
        default: break;
    }
}

// Dumps destination cooperative_tensor (valid, idx0, idx1, capacity) for execution_simdgroups<4> (64,64,32) NT bf16.
// Note: get_left/right_input_cooperative_tensor static_assert against execution_simdgroups<N> for N > 1
// ("Input cooperative tensors require a single SIMD group" in MPPTensorOpsMatMul2dImpl.h:5264,5363).
// Dispatch: grid=128, tg=128. Output buffer size: 3 * 128 * 64 * 4 ints (roles 0,1 stay -1).
kernel void mk_nemo_mpp_probe_layout_sg4(device int *out [[buffer(0)]],
                                         constant MKNemo &p [[buffer(8)]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    (void)p;
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tA_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using tB_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    auto ct_c = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
    const uint cap_c = uint(ct_c.get_capacity());
    for (uint i = 0u; i < cap_c && i < 64u; ++i) {
        auto idx = ct_c.get_multidimensional_index(uint16_t(i));
        const uint base = ((2u * 128u + tid) * 64u + i) * 4u;
        out[base + 0u] = ct_c.is_valid_element(uint16_t(i)) ? 1 : 0;
        out[base + 1u] = int(idx[0]);
        out[base + 2u] = int(idx[1]);
        out[base + 3u] = int(cap_c);
    }
}

template <bool RELAXED>
static inline void nemo_mpp_half_bf16_accum_impl(device float *out) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, false, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    // Test 1: K=128 (4 tiles of 32). k=0 gives 448.0, k=1..127 each give 0.5h * 0.125bf = 0.0625.
    // Exact FP32 sum = 448.0 + 127 * 0.0625 = 455.9375.
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }
    for (uint kk = 0u; kk < 128u; kk += 32u) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_a.get_capacity(); ++i) {
            if (!ct_a.is_valid_element(i)) continue;
            auto idx = ct_a.get_multidimensional_index(i);
            const uint k = kk + uint(idx[0]);
            const uint m = uint(idx[1]);
            ct_a[i] = (m == 0u) ? ((k == 0u) ? half(448.0h) : half(0.5h)) : half(0.0h);
        }
        #pragma unroll
        for (uint16_t i = 0; i < ct_b.get_capacity(); ++i) {
            if (!ct_b.is_valid_element(i)) continue;
            auto idx = ct_b.get_multidimensional_index(i);
            const uint n = uint(idx[0]);
            const uint k = kk + uint(idx[1]);
            ct_b[i] = (n == 0u) ? ((k == 0u) ? bfloat(1.0f) : bfloat(0.125f)) : bfloat(0.0f);
        }
        op.run(ct_a, ct_b, ct_c);
    }
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        if (uint(idx[0]) == 0u && uint(idx[1]) == 0u) out[0] = ct_c[i];
    }

    // Test 2: Sequential accumulation across 128 separate op.run calls (most hostile for FP16 accum):
    // call 0 adds 448.0, calls 1..127 each add 0.0625 (< 0.5 ULP of 448.0 in FP16 = 0.125).
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }
    for (uint step = 0u; step < 128u; ++step) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_a.get_capacity(); ++i) {
            if (!ct_a.is_valid_element(i)) continue;
            auto idx = ct_a.get_multidimensional_index(i);
            const bool hit = (uint(idx[1]) == 0u && uint(idx[0]) == 0u);
            ct_a[i] = hit ? ((step == 0u) ? half(448.0h) : half(0.5h)) : half(0.0h);
        }
        #pragma unroll
        for (uint16_t i = 0; i < ct_b.get_capacity(); ++i) {
            if (!ct_b.is_valid_element(i)) continue;
            auto idx = ct_b.get_multidimensional_index(i);
            const bool hit = (uint(idx[0]) == 0u && uint(idx[1]) == 0u);
            ct_b[i] = hit ? ((step == 0u) ? bfloat(1.0f) : bfloat(0.125f)) : bfloat(0.0f);
        }
        op.run(ct_a, ct_b, ct_c);
    }
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        if (uint(idx[0]) == 0u && uint(idx[1]) == 0u) out[1] = ct_c[i];
    }

    // Test 3: Preload ct_c with 448.0f directly, then 127 separate op.run calls adding 0.0625.
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 448.0f;
    }
    #pragma unroll
    for (uint16_t i = 0; i < ct_a.get_capacity(); ++i) {
        if (!ct_a.is_valid_element(i)) continue;
        auto idx = ct_a.get_multidimensional_index(i);
        ct_a[i] = (uint(idx[1]) == 0u && uint(idx[0]) == 0u) ? half(0.5h) : half(0.0h);
    }
    #pragma unroll
    for (uint16_t i = 0; i < ct_b.get_capacity(); ++i) {
        if (!ct_b.is_valid_element(i)) continue;
        auto idx = ct_b.get_multidimensional_index(i);
        ct_b[i] = (uint(idx[0]) == 0u && uint(idx[1]) == 0u) ? bfloat(0.125f) : bfloat(0.0f);
    }
    for (uint step = 0u; step < 127u; ++step) {
        op.run(ct_a, ct_b, ct_c);
    }
    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        if (uint(idx[0]) == 0u && uint(idx[1]) == 0u) out[2] = ct_c[i];
    }
}

// Hostile RIGEL §4 #2 check: half x bfloat -> float accumulator must preserve 448.0 + 127*0.0625 = 455.9375 exact.
// Dispatch: grid=32, tg=32. p.flags & 1 selects relaxed_precision. Writes out[0..2].
kernel void mk_nemo_mpp_probe_half_bf16_accum(device float *out [[buffer(0)]],
                                              constant MKNemo &p [[buffer(8)]]) {
    if ((p.flags & 1u) != 0u) {
        nemo_mpp_half_bf16_accum_impl<true>(out);
    } else {
        nemo_mpp_half_bf16_accum_impl<false>(out);
    }
}

// ---- Wave 3.0: M5 Ultra MSL 4.0 INT8 (int8_t x int8_t -> int32_t) ABI probe ----

template <int M, int N, int K_TILE, bool USE_MUL_FIRST, typename TA_t, typename TB_t, typename TC_t>
static inline void nemo_mpp_i8_ct_impl(const device TA_t *A,
                                       const device TB_t *B,
                                       device TC_t *C,
                                       uint K) {
    constexpr auto desc_mac = matmul2d_descriptor(
        M, N, K_TILE, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        M, N, K_TILE, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mac, execution_simdgroup> op_mac;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    auto ct_a = op_mac.template get_left_input_cooperative_tensor<TA_t, TB_t, TC_t>();
    auto ct_b = op_mac.template get_right_input_cooperative_tensor<TA_t, TB_t, TC_t>();
    auto ct_c = op_mac.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, TC_t>();

    if constexpr (!USE_MUL_FIRST) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            if (ct_c.is_valid_element(i)) ct_c[i] = TC_t(0);
        }
    }

    for (uint kk = 0u; kk < K; kk += uint(K_TILE)) {
        #pragma unroll
        for (uint16_t i = 0; i < ct_a.get_capacity(); ++i) {
            if (!ct_a.is_valid_element(i)) continue;
            auto idx = ct_a.get_multidimensional_index(i);
            ct_a[i] = A[uint(idx[1]) * K + kk + uint(idx[0])];
        }
        #pragma unroll
        for (uint16_t i = 0; i < ct_b.get_capacity(); ++i) {
            if (!ct_b.is_valid_element(i)) continue;
            auto idx = ct_b.get_multidimensional_index(i);
            // NT (transpose_right=true): B is [N, K] row-major, idx[0]=k, idx[1]=n.
            ct_b[i] = B[uint(idx[1]) * K + kk + uint(idx[0])];
        }
        if constexpr (USE_MUL_FIRST) {
            if (kk == 0u) op_mul.run(ct_a, ct_b, ct_c);
            else op_mac.run(ct_a, ct_b, ct_c);
        } else {
            op_mac.run(ct_a, ct_b, ct_c);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        C[uint(idx[1]) * uint(N) + uint(idx[0])] = ct_c[i];
    }
}

// oMLX-style packed uint32 -> char4 + 0x80808080u centering on (16, 32, 16) NT.
// A contains raw unsigned uint8_t bytes [16, K]; B contains signed int8_t bytes [32, K].
// Computes acc[m, n] = sum_k (int8_t(A_u8[m, k] ^ 0x80) * B_i8[n, k]).
static inline void nemo_mpp_i8_ct_packed_q8_center_impl(const device int8_t *A_raw,
                                                        const device int8_t *B_raw,
                                                        device int32_t *C,
                                                        uint K,
                                                        uint lane) {
    constexpr auto desc_mac = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mac, execution_simdgroup> op_mac;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    auto ct_a = op_mac.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_mac.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = op_mac.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    // BaseNAXFrag::get_coord()
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint kk = 0u; kk < K; kk += 16u) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint m = fm + r * 8u;
            const uint word = *reinterpret_cast<const device uint32_t *>(A_raw + m * K + kk + fn);
            const char4 quad = as_type<char4>(word ^ 0x80808080u);
            ct_a[r * 4u + 0u] = quad.x;
            ct_a[r * 4u + 1u] = quad.y;
            ct_a[r * 4u + 2u] = quad.z;
            ct_a[r * 4u + 3u] = quad.w;
        }
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint n = fm + (q & 1u) * 8u + (q >> 1u) * 16u;
            const uint word = *reinterpret_cast<const device uint32_t *>(B_raw + n * K + kk + fn);
            const char4 quad = as_type<char4>(word);
            const uint base = (q >> 1u) * 8u + (q & 1u) * 4u;
            ct_b[base + 0u] = quad.x;
            ct_b[base + 1u] = quad.y;
            ct_b[base + 2u] = quad.z;
            ct_b[base + 3u] = quad.w;
        }
        if (kk == 0u) op_mul.run(ct_a, ct_b, ct_c);
        else op_mac.run(ct_a, ct_b, ct_c);
    }

    #pragma unroll
    for (uint16_t e = 0; e < 16; ++e) {
        const uint h = uint(e) >> 3u;
        const uint r = (uint(e) & 7u) >> 2u;
        const uint c = uint(e) & 3u;
        C[(fm + r * 8u) * 32u + (h * 16u + fn + c)] = ct_c[e];
    }
}

// Buffers: A[M, K] i8 (or raw u8 for flag 4), B[32, K] i8 (NT), C[M, 32] i32.
// Dispatch: grid=32, tg=32. p.k = K (multiple of 32).
// p.flags:
//   0 = (16,32,16) NT int8_t/int32_t mode::multiply + multiply_accumulate
//   1 = (16,32,16) NT int8_t/int32_t zero-init + multiply_accumulate
//   2 = (16,32,32) NT int8_t/int32_t zero-init + multiply_accumulate
//   3 = (32,32,32) NT int8_t/int32_t zero-init + multiply_accumulate
//   4 = (16,32,16) NT packed uint32->char4 + 0x80808080u centering
//   5 = (16,32,16) NT signed char/int mode::multiply + multiply_accumulate
//       (NOTE: plain `char` FAILS static_assert in MPPTensorOpsMatMul2dImpl.h:4385
//        because MSL treats `char` as distinct from `signed char` / `int8_t`!)
//   6 = write type identity flags into C[0..2]
kernel void mk_nemo_mpp_probe_i8_ct(const device int8_t *A [[buffer(0)]],
                                    const device int8_t *B [[buffer(1)]],
                                    device int32_t *C [[buffer(2)]],
                                    constant MKNemo &p [[buffer(8)]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    switch (p.flags) {
        case 0u: nemo_mpp_i8_ct_impl<16, 32, 16, true,  int8_t, int8_t, int32_t>(A, B, C, p.k); break;
        case 1u: nemo_mpp_i8_ct_impl<16, 32, 16, false, int8_t, int8_t, int32_t>(A, B, C, p.k); break;
        case 2u: nemo_mpp_i8_ct_impl<16, 32, 32, false, int8_t, int8_t, int32_t>(A, B, C, p.k); break;
        case 3u: nemo_mpp_i8_ct_impl<32, 32, 32, false, int8_t, int8_t, int32_t>(A, B, C, p.k); break;
        case 4u: nemo_mpp_i8_ct_packed_q8_center_impl(A, B, C, p.k, lane); break;
        case 5u:
            nemo_mpp_i8_ct_impl<16, 32, 16, true, signed char, signed char, int>(
                reinterpret_cast<const device signed char *>(A),
                reinterpret_cast<const device signed char *>(B),
                reinterpret_cast<device int *>(C), p.k);
            break;
        case 6u:
            if (lane == 0u) {
                C[0] = metal::is_same_v<char, int8_t> ? 1 : 0;
                C[1] = metal::is_same_v<signed char, int8_t> ? 1 : 0;
                C[2] = metal::is_same_v<int, int32_t> ? 1 : 0;
            }
            break;
        default: break;
    }
}

// Dumps cooperative_tensor (valid, idx0, idx1, capacity) for INT8 execution_simdgroup.
// p.flags: 0=(16,32,16) NT i8, 1=(16,32,32) NT i8, 2=(32,32,32) NT i8.
// Dispatch: grid=32, tg=32. Output buffer size: 3 * 32 * 64 * 4 ints.
kernel void mk_nemo_mpp_probe_i8_layout(device int *out [[buffer(0)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    switch (p.flags) {
        case 0u: nemo_mpp_dump_layout<16, 32, 16, false, true, int8_t, int8_t, int32_t, execution_simdgroup>(out, lane, 32u, 64u); break;
        case 1u: nemo_mpp_dump_layout<16, 32, 32, false, true, int8_t, int8_t, int32_t, execution_simdgroup>(out, lane, 32u, 64u); break;
        case 2u: nemo_mpp_dump_layout<32, 32, 32, false, true, int8_t, int8_t, int32_t, execution_simdgroup>(out, lane, 32u, 64u); break;
        default: break;
    }
}

// ---- Wave B: MSL 4.1 feature query & native FP4 E2M1 + UE8M0 blockwise probe ----
// Writes bitmask to out[0]:
//   bit 0 = __HAVE_METAL_FP4_E2M1_FORMAT_TYPE__
//   bit 1 = __HAVE_TENSOR_MULTIPLANE__
//   bit 2 = __METAL_VERSION__ >= 410
// out[1] = __METAL_VERSION__
kernel void mk_nemo_mpp_features(device uint *out [[buffer(0)]],
                                 constant MKNemo &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]]) {
    (void)p;
    if (gid != 0u) return;
    uint mask = 0u;
#if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
    mask |= 1u;
#endif
#if defined(__HAVE_TENSOR_MULTIPLANE__)
    mask |= 2u;
#endif
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
    mask |= 4u;
#endif
    out[0] = mask;
#if defined(__METAL_VERSION__)
    out[1] = uint(__METAL_VERSION__);
#else
    out[1] = 0u;
#endif
}

#if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) && defined(__HAVE_TENSOR_MULTIPLANE__)
template <int BM, int BN, int NSG>
static inline void nemo_mpp_fp4_e2m1_matmul_impl(device half *A,
                                                 device uchar *B_fp4,
                                                 device uchar *B_scales,
                                                 device float *C,
                                                 uint M, uint N, uint K,
                                                 uint tgid) {
    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;
    using CTensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;

    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) return;
    const uint n_tiles = (N + uint(BN) - 1u) / uint(BN);
    const uint m0 = (tgid / n_tiles) * uint(BM);
    const uint n0 = (tgid % n_tiles) * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const int bm_eff = int(min(uint(BM), M - m0));
    const int bn_eff = int(min(uint(BN), N - n0));
    // Strides in elements: row-major [M, K] and [N, K] map to Metal tensor extents (K, M) and (K, N).
    ATensor tA(A + ulong(m0) * ulong(K), metal::dextents<int, 2>(int(K), bm_eff));
    const ulong b_row_off = ulong(n0) * ulong(K / 2u);
    const ulong s_row_off = ulong(n0) * ulong(K / 32u);
    BTensor tB(B_fp4 + b_row_off, metal::dextents<int, 2>(int(K), bn_eff),
               ScaleTag(B_scales + s_row_off));
    CTensor tC(C + ulong(m0) * ulong(N) + ulong(n0),
               metal::dextents<int, 2>(bn_eff, bm_eff),
               metal::array<int, 2>{1, int(N)});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    op.run(tA, tB, tC);
}

// Buffers: [0=A_half, 1=B_fp4_e2m1, 2=B_ue8m0, 3=C_f32, 8=MKNemo]
// p.rows=M, p.m=N, p.n=K, p.x_off/y_off/z_off=byte offsets into A/B/S.
// p.flags: 0=(64,64,4sg), 1=(32,64,4sg), 2=(16,64,4sg), 3=(64,64,2sg)
kernel void mk_nemo_mpp_probe_fp4_e2m1(device uchar *A_bytes [[buffer(0)]],
                                       device uchar *B_bytes [[buffer(1)]],
                                       device uchar *S_bytes [[buffer(2)]],
                                       device float *C [[buffer(3)]],
                                       constant MKNemo &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]]) {
    device half *A = reinterpret_cast<device half *>(A_bytes + ulong(p.x_off));
    device uchar *B = B_bytes + ulong(p.y_off);
    device uchar *S = S_bytes + ulong(p.z_off);
    switch (p.flags) {
        case 0u: nemo_mpp_fp4_e2m1_matmul_impl<64, 64, 4>(A, B, S, C, p.rows, p.m, p.n, tgid); break;
        case 1u: nemo_mpp_fp4_e2m1_matmul_impl<32, 64, 4>(A, B, S, C, p.rows, p.m, p.n, tgid); break;
        case 2u: nemo_mpp_fp4_e2m1_matmul_impl<16, 64, 4>(A, B, S, C, p.rows, p.m, p.n, tgid); break;
        case 3u: nemo_mpp_fp4_e2m1_matmul_impl<64, 64, 2>(A, B, S, C, p.rows, p.m, p.n, tgid); break;
        default: break;
    }
}
#endif
