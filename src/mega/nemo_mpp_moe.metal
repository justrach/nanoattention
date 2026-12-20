// MSL 4.0 MPP Zero-TG Direct-CT grouped MXFP4 MoE prefill kernels for M5 Ultra NAX.
// Concatenated after nemo_mpp.metal inside gpu.nemo_mpp_source (zero headers or namespace imports).
// Reuses MKNemo, NemoPtr, nemo_e8m0_scale, nemo_clamped_relu2_val from gpu.source
// and mpp::tensor_ops from nemo_mpp.metal.
//
// Schedule: Zero-TG SRAM (0 B), zero barriers.
// BN=64, BK=32 (exact 1:1 match with MXFP4 gs=32 scale byte; supports K % 32 == 0).
//   BM=16: WM=1, WN=2 -> 2 SGs (group=64),  1acc 16x32/SG
//   BM=32: WM=1, WN=2 -> 2 SGs (group=64),  2acc 32x32/SG
//   BM=64: WM=2, WN=2 -> 4 SGs (group=128), 2acc 32x32/SG
// Up uses GX_UP=32 tile-on-x swizzle when total_tiles >= 64 (8K A/B: 0=5594, 2=5614, 4=5633, 32=5665 tok/s).
// Down uses linear GX=0 (keeps each expert tile's mid_bf16 hot in L2).
// Live-verified applegpu_g17d execution_simdgroup cooperative-tensor ABI (16, 32, 32) NT:
//   qid = lane >> 2; fm = (qid & 4) | ((lane >> 1) & 3); fn = ((qid & 2) | (lane & 1)) * 4;
//   fcol = 2 * fn permutes K identically across ct_a and ct_b:
//     8 contiguous bf16s in ct_a = one 16B uint4 at k0 + fcol;
//     8 contiguous MXFP4 nibbles in ct_b = one 4B uint at (k0 >> 1) + fn.

static constant float kE2M1_div4[16] = {
     0.0f,  0.125f,  0.25f,  0.375f,  0.5f,  0.75f,  1.0f,  1.5f,
    -0.0f, -0.125f, -0.25f, -0.375f, -0.5f, -0.75f, -1.0f, -1.5f
};

template <uint WAl>
static inline uint nemo_mpp_moe_load_u32(device const uchar *p) {
    if constexpr (WAl == 0u) {
        return *reinterpret_cast<device const uint *>(p);
    } else if constexpr (WAl == 2u) {
        const uint lo = uint(*reinterpret_cast<device const ushort *>(p));
        const uint hi = uint(*reinterpret_cast<device const ushort *>(p + 2u));
        return lo | (hi << 16u);
    } else {
        return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
    }
}

// Normal-safe FP16 encoding for E2M1/4 (avoids subnormal 0x0200 for n=1,9 under fast-math FTZ):
//   mag=0 -> 0x0000 (0.0h), mag=1 -> 0x3000 (0.125h), mag=2..7 -> 0x3400..0x3E00 (0.25h..1.5h).
// Unlike `as_type<half4>(((n & 7) << 9) | ((n & 8) << 12)) * half(4096.0h)`, zero subnormals and no mul.
static inline float4 nemo_mpp_moe_e2m1_div4_twiddle(uint cw16) {
    const uint4 n(cw16 & 15u, (cw16 >> 4u) & 15u, (cw16 >> 8u) & 15u, (cw16 >> 12u) & 15u);
    const uint4 mag = n & 7u;
    const uint4 sgn = (n & 8u) << 12u;
    const uint4 bits = select((mag << 9u) + 0x3000u, mag * 0x3000u, mag <= 1u) | sgn;
    return float4(as_type<half4>(ushort4(bits)));
}

static inline float4 nemo_mpp_moe_decode4_div4(uint cw16) {
    constexpr bool kUseFp16Twiddle = false; // A/B knob: true uses subnormal-free FP16 bit-twiddle
    if constexpr (kUseFp16Twiddle) {
        return nemo_mpp_moe_e2m1_div4_twiddle(cw16);
    } else {
        return float4(kE2M1_div4[cw16 & 15u],
                      kE2M1_div4[(cw16 >> 4u) & 15u],
                      kE2M1_div4[(cw16 >> 8u) & 15u],
                      kE2M1_div4[(cw16 >> 12u) & 15u]);
    }
}

static inline void nemo_mpp_moe_unpack8_fast(uint cw, uint e, thread bfloat4 &lo, thread bfloat4 &hi) {
    const float s4 = as_type<float>((e + 2u) << 23u);
    const float4 v0 = nemo_mpp_moe_decode4_div4(cw);
    const float4 v1 = nemo_mpp_moe_decode4_div4(cw >> 16u);
    lo = bfloat4(v0 * s4);
    hi = bfloat4(v1 * s4);
}

static inline void nemo_mpp_moe_unpack8_guarded(uint cw, uint e, thread bfloat4 &lo, thread bfloat4 &hi) {
    const float4 v0 = nemo_mpp_moe_decode4_div4(cw);
    const float4 v1 = nemo_mpp_moe_decode4_div4(cw >> 16u);
    if (e < 253u) {
        const float s4 = as_type<float>((e + 2u) << 23u);
        lo = bfloat4(v0 * s4);
        hi = bfloat4(v1 * s4);
    } else {
        const float s = nemo_e8m0_scale(e);
        lo = bfloat4((v0 * 4.0f) * s);
        hi = bfloat4((v1 * 4.0f) * s);
    }
}

// Fast clamped ReLU^2 -> bfloat matching nemo_clamped_relu2_val rounding order and t > 10 clamp;
// skips bfloat(v), mul/inv_limit, tanh, and second round when !(v > 0.0f) (including NaN).
static inline bfloat nemo_mpp_clamped_relu2_bf16(float v, float limit, float inv_limit, bool round_bf16) {
    if (!(v > 0.0f)) return bfloat(0.0f);
    float z = round_bf16 ? float(bfloat(v)) : v;
    if (limit > 0.0f) {
        const float t = z * inv_limit;
        const float tv = (t > 10.0f) ? 1.0f : tanh(t);
        z = limit * tv;
        if (round_bf16) z = float(bfloat(z));
    }
    return bfloat(z * z);
}

template <typename CT_B>
static inline void nemo_mpp_moe_unpack_b(thread CT_B &ct_b,
                                         uint cw0, uint cw1, uint cw2, uint cw3,
                                         uint e0, uint e1, uint e2, uint e3) {
    bfloat4 b0l, b0h, b1l, b1h, b2l, b2h, b3l, b3h;
    if (max(max(e0, e1), max(e2, e3)) < 253u) {
        nemo_mpp_moe_unpack8_fast(cw0, e0, b0l, b0h);
        nemo_mpp_moe_unpack8_fast(cw1, e1, b1l, b1h);
        nemo_mpp_moe_unpack8_fast(cw2, e2, b2l, b2h);
        nemo_mpp_moe_unpack8_fast(cw3, e3, b3l, b3h);
    } else {
        nemo_mpp_moe_unpack8_guarded(cw0, e0, b0l, b0h);
        nemo_mpp_moe_unpack8_guarded(cw1, e1, b1l, b1h);
        nemo_mpp_moe_unpack8_guarded(cw2, e2, b2l, b2h);
        nemo_mpp_moe_unpack8_guarded(cw3, e3, b3l, b3h);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        ct_b[j]       = b0l[j];
        ct_b[4u + j]  = b1l[j];
        ct_b[8u + j]  = b2l[j];
        ct_b[12u + j] = b3l[j];
        ct_b[16u + j] = b0h[j];
        ct_b[20u + j] = b1h[j];
        ct_b[24u + j] = b2h[j];
        ct_b[28u + j] = b3h[j];
    }
}

template <bool IsUp, bool OutHalf = false, typename CT_C>
static inline void nemo_mpp_moe_store_tile(thread CT_C &c,
                                           device bfloat *out_mid,
                                           device float *out_y,
                                           constant MKNemo &p,
                                           uint row_start,
                                           uint tile_rows,
                                           uint n_base,
                                           uint n_sg,
                                           uint m_base,
                                           uint fm,
                                           uint fn,
                                           bool n_vec,
                                           bool round_bf16,
                                           float limit,
                                           float inv_limit) {
    const ulong N_u = ulong(p.m);
    if constexpr (IsUp) {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 2u; ++tn) {
            const uint n_out0 = n_base + n_sg + tn * 16u + fn;
            if (n_out0 >= p.m) continue;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint m_loc = m_base + fm + i * 8u;
                if (m_loc < tile_rows) {
                    const uint elem0 = tn * 8u + i * 4u;
                    if constexpr (OutHalf) {
                        device half *dst = reinterpret_cast<device half *>(out_mid) + ulong(row_start + m_loc) * N_u + n_out0;
                        if (n_vec && n_out0 + 3u < p.m) {
                            const bfloat4 bv(
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 0u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 1u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 2u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 3u], limit, inv_limit, round_bf16));
                            *reinterpret_cast<device half4 *>(dst) = half4(min(float4(bv), float4(65504.0f)));
                        } else {
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < 4u; ++j) {
                                if (n_out0 + j < p.m) {
                                    dst[j] = half(min(float(nemo_mpp_clamped_relu2_bf16(c[elem0 + j], limit, inv_limit, round_bf16)), 65504.0f));
                                }
                            }
                        }
                    } else {
                        device bfloat *dst = out_mid + ulong(row_start + m_loc) * N_u + n_out0;
                        if (n_vec && n_out0 + 3u < p.m) {
                            *reinterpret_cast<device bfloat4 *>(dst) = bfloat4(
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 0u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 1u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 2u], limit, inv_limit, round_bf16),
                                nemo_mpp_clamped_relu2_bf16(c[elem0 + 3u], limit, inv_limit, round_bf16));
                        } else {
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < 4u; ++j) {
                                if (n_out0 + j < p.m) {
                                    dst[j] = nemo_mpp_clamped_relu2_bf16(c[elem0 + j], limit, inv_limit, round_bf16);
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 2u; ++tn) {
            const uint n_out0 = n_base + n_sg + tn * 16u + fn;
            if (n_out0 >= p.m) continue;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint m_loc = m_base + fm + i * 8u;
                if (m_loc < tile_rows) {
                    device float *dst = out_y + ulong(row_start + m_loc) * N_u + n_out0;
                    const uint elem0 = tn * 8u + i * 4u;
                    if (n_vec && n_out0 + 3u < p.m) {
                        *reinterpret_cast<device float4 *>(dst) = float4(
                            c[elem0 + 0u], c[elem0 + 1u], c[elem0 + 2u], c[elem0 + 3u]);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j) {
                            if (n_out0 + j < p.m) dst[j] = c[elem0 + j];
                        }
                    }
                }
            }
        }
    }
}

template <typename CT_A>
static inline void nemo_mpp_moe_load_a_fcol(thread CT_A &ct_a,
                                            device const bfloat *a0,
                                            device const bfloat *a1,
                                            bool a0_ok,
                                            bool a1_ok,
                                            uint k_off) {
    const uint4 v0 = a0_ok ? *reinterpret_cast<device const uint4 *>(a0 + k_off) : uint4(0u);
    const uint4 v1 = a1_ok ? *reinterpret_cast<device const uint4 *>(a1 + k_off) : uint4(0u);
    const bfloat4 lo0 = as_type<bfloat4>(v0.xy), hi0 = as_type<bfloat4>(v0.zw);
    const bfloat4 lo1 = as_type<bfloat4>(v1.xy), hi1 = as_type<bfloat4>(v1.zw);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        ct_a[j]       = lo0[j];
        ct_a[4u + j]  = lo1[j];
        ct_a[8u + j]  = hi0[j];
        ct_a[12u + j] = hi1[j];
    }
}

template <bool IsUp, uint WAl, bool OutHalf = false>
static inline void nemo_mpp_moe_grouped_impl_1m(device const bfloat *a_bf16,
                                                device const NemoPtr *weight_ptrs,
                                                device const NemoPtr *scale_ptrs,
                                                device const uint *row_map,
                                                device bfloat *out_mid,
                                                device float *out_y,
                                                constant MKNemo &p,
                                                uint row_start,
                                                uint eid,
                                                uint tile_rows,
                                                uint n_base,
                                                uint n_sg,
                                                uint m_base,
                                                uint lane) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) c0[e] = 0.0f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;

    const bool a0_ok = (m_base + fm < tile_rows);
    const bool a1_ok = (m_base + fm + 8u < tile_rows);
    const ulong K_u = ulong(p.n);
    device const bfloat *a0 = nullptr;
    device const bfloat *a1 = nullptr;
    if constexpr (IsUp) {
        a0 = a0_ok ? (a_bf16 + ulong(row_map[row_start + m_base + fm]) * K_u + fcol) : nullptr;
        a1 = a1_ok ? (a_bf16 + ulong(row_map[row_start + m_base + fm + 8u]) * K_u + fcol) : nullptr;
    } else {
        a0 = a0_ok ? (a_bf16 + ulong(row_start + m_base + fm) * K_u + fcol) : nullptr;
        a1 = a1_ok ? (a_bf16 + ulong(row_start + m_base + fm + 8u) * K_u + fcol) : nullptr;
    }

    const uint n_r0 = n_base + n_sg + fm;
    const bool b0_ok = (n_r0 + 0u < p.m);
    const bool b1_ok = (n_r0 + 8u < p.m);
    const bool b2_ok = (n_r0 + 16u < p.m);
    const bool b3_ok = (n_r0 + 24u < p.m);
    const ulong row_w_stride = ulong(p.n >> 1u);
    const ulong row_s_stride = ulong(p.n >> 5u);
    const ulong w_stride8 = row_w_stride << 3u;
    const ulong s_stride8 = row_s_stride << 3u;
    const ulong row_w_off = ulong(n_r0) * row_w_stride + ulong(fn);
    const ulong row_s_off = ulong(n_r0) * row_s_stride;
    device const uchar *w_base = weight_ptrs[eid].p;
    device const uchar *s_base = scale_ptrs[eid].p;

    const uint n_k32 = p.n >> 5u;
    for (uint kb = 0u; kb < n_k32; ++kb) {
        const uint k_off = kb << 5u;
        const ulong wo = row_w_off + (ulong(kb) << 4u);
        const ulong so = row_s_off + ulong(kb);

        const uint cw0 = b0_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo) : 0u;
        const uint cw1 = b1_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8) : 0u;
        const uint cw2 = b2_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8 * 2ul) : 0u;
        const uint cw3 = b3_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8 * 3ul) : 0u;
        const uint e0  = b0_ok ? uint(s_base[so]) : 127u;
        const uint e1  = b1_ok ? uint(s_base[so + s_stride8]) : 127u;
        const uint e2  = b2_ok ? uint(s_base[so + s_stride8 * 2ul]) : 127u;
        const uint e3  = b3_ok ? uint(s_base[so + s_stride8 * 3ul]) : 127u;

        nemo_mpp_moe_load_a_fcol(ct_a, a0, a1, a0_ok, a1_ok, k_off);
        nemo_mpp_moe_unpack_b(ct_b, cw0, cw1, cw2, cw3, e0, e1, e2, e3);
        op.run(ct_a, ct_b, c0);
    }

    const bool n_vec = ((p.m & 3u) == 0u);
    const bool round_bf16 = (p.flags & 1u) != 0u;
    const float limit = p.aux0;
    const float inv_limit = (IsUp && limit > 0.0f) ? (1.0f / limit) : 0.0f;
    nemo_mpp_moe_store_tile<IsUp, OutHalf>(
        c0, out_mid, out_y, p, row_start, tile_rows, n_base, n_sg, m_base, fm, fn,
        n_vec, round_bf16, limit, inv_limit);
}

template <bool IsUp, uint WAl, bool OutHalf = false>
static inline void nemo_mpp_moe_grouped_impl_2m(device const bfloat *a_bf16,
                                                device const NemoPtr *weight_ptrs,
                                                device const NemoPtr *scale_ptrs,
                                                device const uint *row_map,
                                                device bfloat *out_mid,
                                                device float *out_y,
                                                constant MKNemo &p,
                                                uint row_start,
                                                uint eid,
                                                uint tile_rows,
                                                uint n_base,
                                                uint n_sg,
                                                uint m_base,
                                                uint lane) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        c0[e] = 0.0f;
        c1[e] = 0.0f;
    }

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = fn << 1u;

    const bool has_m1 = (m_base + 16u < tile_rows);
    const bool a0_ok = (m_base + fm < tile_rows);
    const bool a1_ok = (m_base + fm + 8u < tile_rows);
    const bool a2_ok = has_m1 && (m_base + 16u + fm < tile_rows);
    const bool a3_ok = has_m1 && (m_base + 24u + fm < tile_rows);
    const ulong K_u = ulong(p.n);
    device const bfloat *a0 = nullptr;
    device const bfloat *a1 = nullptr;
    device const bfloat *a2 = nullptr;
    device const bfloat *a3 = nullptr;
    if constexpr (IsUp) {
        a0 = a0_ok ? (a_bf16 + ulong(row_map[row_start + m_base + fm]) * K_u + fcol) : nullptr;
        a1 = a1_ok ? (a_bf16 + ulong(row_map[row_start + m_base + fm + 8u]) * K_u + fcol) : nullptr;
        a2 = a2_ok ? (a_bf16 + ulong(row_map[row_start + m_base + 16u + fm]) * K_u + fcol) : nullptr;
        a3 = a3_ok ? (a_bf16 + ulong(row_map[row_start + m_base + 24u + fm]) * K_u + fcol) : nullptr;
    } else {
        a0 = a0_ok ? (a_bf16 + ulong(row_start + m_base + fm) * K_u + fcol) : nullptr;
        a1 = a1_ok ? (a_bf16 + ulong(row_start + m_base + fm + 8u) * K_u + fcol) : nullptr;
        a2 = a2_ok ? (a_bf16 + ulong(row_start + m_base + 16u + fm) * K_u + fcol) : nullptr;
        a3 = a3_ok ? (a_bf16 + ulong(row_start + m_base + 24u + fm) * K_u + fcol) : nullptr;
    }

    const uint n_r0 = n_base + n_sg + fm;
    const bool b0_ok = (n_r0 + 0u < p.m);
    const bool b1_ok = (n_r0 + 8u < p.m);
    const bool b2_ok = (n_r0 + 16u < p.m);
    const bool b3_ok = (n_r0 + 24u < p.m);
    const ulong row_w_stride = ulong(p.n >> 1u);
    const ulong row_s_stride = ulong(p.n >> 5u);
    const ulong w_stride8 = row_w_stride << 3u;
    const ulong s_stride8 = row_s_stride << 3u;
    const ulong row_w_off = ulong(n_r0) * row_w_stride + ulong(fn);
    const ulong row_s_off = ulong(n_r0) * row_s_stride;
    device const uchar *w_base = weight_ptrs[eid].p;
    device const uchar *s_base = scale_ptrs[eid].p;

    const uint n_k32 = p.n >> 5u;
    for (uint kb = 0u; kb < n_k32; ++kb) {
        const uint k_off = kb << 5u;
        const ulong wo = row_w_off + (ulong(kb) << 4u);
        const ulong so = row_s_off + ulong(kb);

        const uint cw0 = b0_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo) : 0u;
        const uint cw1 = b1_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8) : 0u;
        const uint cw2 = b2_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8 * 2ul) : 0u;
        const uint cw3 = b3_ok ? nemo_mpp_moe_load_u32<WAl>(w_base + wo + w_stride8 * 3ul) : 0u;
        const uint e0  = b0_ok ? uint(s_base[so]) : 127u;
        const uint e1  = b1_ok ? uint(s_base[so + s_stride8]) : 127u;
        const uint e2  = b2_ok ? uint(s_base[so + s_stride8 * 2ul]) : 127u;
        const uint e3  = b3_ok ? uint(s_base[so + s_stride8 * 3ul]) : 127u;

        nemo_mpp_moe_load_a_fcol(ct_a, a0, a1, a0_ok, a1_ok, k_off);
        nemo_mpp_moe_unpack_b(ct_b, cw0, cw1, cw2, cw3, e0, e1, e2, e3);
        op.run(ct_a, ct_b, c0);
        if (has_m1) {
            nemo_mpp_moe_load_a_fcol(ct_a, a2, a3, a2_ok, a3_ok, k_off);
            op.run(ct_a, ct_b, c1);
        }
    }

    const bool n_vec = ((p.m & 3u) == 0u);
    const bool round_bf16 = (p.flags & 1u) != 0u;
    const float limit = p.aux0;
    const float inv_limit = (IsUp && limit > 0.0f) ? (1.0f / limit) : 0.0f;
    nemo_mpp_moe_store_tile<IsUp, OutHalf>(
        c0, out_mid, out_y, p, row_start, tile_rows, n_base, n_sg, m_base, fm, fn,
        n_vec, round_bf16, limit, inv_limit);
    if (has_m1) {
        nemo_mpp_moe_store_tile<IsUp, OutHalf>(
            c1, out_mid, out_y, p, row_start, tile_rows, n_base, n_sg, m_base + 16u, fm, fn,
            n_vec, round_bf16, limit, inv_limit);
    }
}

template <bool IsUp, uint BM, bool OutHalf = false>
static inline void nemo_mpp_moe_grouped(device const bfloat *a_bf16,
                                        device const NemoPtr *weight_ptrs,
                                        device const NemoPtr *scale_ptrs,
                                        device const ulong *weight_vas,
                                        device const uint *meta,
                                        device const uint *row_map,
                                        device bfloat *out_mid,
                                        device float *out_y,
                                        constant MKNemo &p,
                                        uint tgid,
                                        uint sg,
                                        uint lane) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u || p.k == 0u || p.k > 2048u || (p.n & 31u) != 0u) return;
    const uint total_tiles = meta[0];
    const uint n_tiles = (p.m + 63u) >> 6u;
    if (ulong(tgid) >= ulong(total_tiles) * ulong(n_tiles)) return;

    // Up-projection tile-on-x swizzle width (locked to 32 after 8K A/B sweep; kUseFp16Twiddle=false).
    constexpr uint GX_UP = 32u;
    uint tile_id;
    uint n_tile;
    if constexpr (IsUp && GX_UP > 0u) {
        if (total_tiles >= 64u) {
            const uint chunk_elems = GX_UP * n_tiles;
            const uint chunk = tgid / chunk_elems;
            const uint rem_tg = tgid % chunk_elems;
            const uint chunk_base = chunk * GX_UP;
            const uint chunk_tiles = min(GX_UP, total_tiles - chunk_base);
            n_tile = rem_tg / chunk_tiles;
            tile_id = chunk_base + (rem_tg % chunk_tiles);
        } else {
            tile_id = tgid / n_tiles;
            n_tile = tgid % n_tiles;
        }
    } else {
        tile_id = tgid / n_tiles;
        n_tile = tgid % n_tiles;
    }

    const uint tile_base = (4u + 2u * p.k + 3u) & ~3u;
    const uint row_start = meta[tile_base + 4u * tile_id + 0u];
    const uint eid = meta[tile_base + 4u * tile_id + 1u];
    const uint tile_rows = min(meta[tile_base + 4u * tile_id + 2u], BM);
    if (tile_rows == 0u || eid >= p.k) return;

    constexpr uint M_PER_SG = (BM >= 32u) ? 32u : 16u;
    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint n_base = n_tile * 64u;
    const uint n_sg = sg_n * 32u;
    const uint m_base = sg_m * M_PER_SG;
    if (m_base >= tile_rows || n_base + n_sg >= p.m) return;

    const uint w_al = uint(weight_vas[eid] & 3ul);
    if constexpr (BM >= 32u) {
        if (w_al == 0u) {
            nemo_mpp_moe_grouped_impl_2m<IsUp, 0u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        } else if (w_al == 2u) {
            nemo_mpp_moe_grouped_impl_2m<IsUp, 2u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        } else {
            nemo_mpp_moe_grouped_impl_2m<IsUp, 1u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        }
    } else {
        if (w_al == 0u) {
            nemo_mpp_moe_grouped_impl_1m<IsUp, 0u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        } else if (w_al == 2u) {
            nemo_mpp_moe_grouped_impl_1m<IsUp, 2u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        } else {
            nemo_mpp_moe_grouped_impl_1m<IsUp, 1u, OutHalf>(
                a_bf16, weight_ptrs, scale_ptrs, row_map, out_mid, out_y, p,
                row_start, eid, tile_rows, n_base, n_sg, m_base, lane);
        }
    }
}

// ---- Grouped MXFP4 up + clamped ReLU^2 -> mid_bf16 (Zero-TG NAX) -----------
// Indirect dispatch (byte offset 0), BN=64, BK=32, GX_UP=2 swizzle when total_tiles >= 64.
// Buffers: [0=x_bf16, 1=weight_ptrs, 2=scale_ptrs, 3=weight_vas, 4=meta, 5=row_map, 6=mid_bf16, 8=MKNemo].

// BM=64, group=128 (4 SGs, 2acc 32x32/SG)
kernel void mk_nemo_mxfp4_up_grouped_nax(device const bfloat *x_bf16 [[buffer(0)]],
                                         device const NemoPtr *weight_ptrs [[buffer(1)]],
                                         device const NemoPtr *scale_ptrs [[buffer(2)]],
                                         device const ulong *weight_vas [[buffer(3)]],
                                         device const uint *meta [[buffer(4)]],
                                         device const uint *row_map [[buffer(5)]],
                                         device bfloat *mid_bf16 [[buffer(6)]],
                                         constant MKNemo &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<true, 64u>(
        x_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, row_map, mid_bf16, nullptr, p, tgid, sg, lane);
}

// BM=32, group=64 (2 SGs, 2acc 32x32/SG)
kernel void mk_nemo_mxfp4_up_grouped_nax_bm32(device const bfloat *x_bf16 [[buffer(0)]],
                                              device const NemoPtr *weight_ptrs [[buffer(1)]],
                                              device const NemoPtr *scale_ptrs [[buffer(2)]],
                                              device const ulong *weight_vas [[buffer(3)]],
                                              device const uint *meta [[buffer(4)]],
                                              device const uint *row_map [[buffer(5)]],
                                              device bfloat *mid_bf16 [[buffer(6)]],
                                              constant MKNemo &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<true, 32u>(
        x_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, row_map, mid_bf16, nullptr, p, tgid, sg, lane);
}

// BM=16, group=64 (2 SGs, 1acc 16x32/SG)
kernel void mk_nemo_mxfp4_up_grouped_nax_bm16(device const bfloat *x_bf16 [[buffer(0)]],
                                              device const NemoPtr *weight_ptrs [[buffer(1)]],
                                              device const NemoPtr *scale_ptrs [[buffer(2)]],
                                              device const ulong *weight_vas [[buffer(3)]],
                                              device const uint *meta [[buffer(4)]],
                                              device const uint *row_map [[buffer(5)]],
                                              device bfloat *mid_bf16 [[buffer(6)]],
                                              constant MKNemo &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<true, 16u>(
        x_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, row_map, mid_bf16, nullptr, p, tgid, sg, lane);
}

// ---- Grouped MXFP4 down -> y_sorted FP32 (Zero-TG NAX) ---------------------
// Indirect dispatch (byte offset 16), BN=64, BK=32, linear GX=0.
// Buffers: [0=mid_bf16, 1=weight_ptrs, 2=scale_ptrs, 3=weight_vas, 4=meta, 5=y_sorted, 8=MKNemo].

// BM=64, group=128 (4 SGs, 2acc 32x32/SG)
kernel void mk_nemo_mxfp4_down_grouped_nax(device const bfloat *mid_bf16 [[buffer(0)]],
                                           device const NemoPtr *weight_ptrs [[buffer(1)]],
                                           device const NemoPtr *scale_ptrs [[buffer(2)]],
                                           device const ulong *weight_vas [[buffer(3)]],
                                           device const uint *meta [[buffer(4)]],
                                           device float *y_sorted [[buffer(5)]],
                                           constant MKNemo &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<false, 64u>(
        mid_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, nullptr, nullptr, y_sorted, p, tgid, sg, lane);
}

// BM=32, group=64 (2 SGs, 2acc 32x32/SG)
kernel void mk_nemo_mxfp4_down_grouped_nax_bm32(device const bfloat *mid_bf16 [[buffer(0)]],
                                                device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                device const ulong *weight_vas [[buffer(3)]],
                                                device const uint *meta [[buffer(4)]],
                                                device float *y_sorted [[buffer(5)]],
                                                constant MKNemo &p [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<false, 32u>(
        mid_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, nullptr, nullptr, y_sorted, p, tgid, sg, lane);
}

// BM=16, group=64 (2 SGs, 1acc 16x32/SG)
kernel void mk_nemo_mxfp4_down_grouped_nax_bm16(device const bfloat *mid_bf16 [[buffer(0)]],
                                                device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                device const ulong *weight_vas [[buffer(3)]],
                                                device const uint *meta [[buffer(4)]],
                                                device float *y_sorted [[buffer(5)]],
                                                constant MKNemo &p [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<false, 16u>(
        mid_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, nullptr, nullptr, y_sorted, p, tgid, sg, lane);
}

// ---- Grouped MXFP4 up + clamped ReLU^2 -> mid_half (Zero-TG NAX, half4 out) -
// Same buffers and launch geometry as mk_nemo_mxfp4_up_grouped_nax*; feeds FP4 w2 (BM<=32).
kernel void mk_nemo_mxfp4_up_grouped_nax_f16_bm32(device const bfloat *x_bf16 [[buffer(0)]],
                                                  device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                  device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                  device const ulong *weight_vas [[buffer(3)]],
                                                  device const uint *meta [[buffer(4)]],
                                                  device const uint *row_map [[buffer(5)]],
                                                  device bfloat *mid_out [[buffer(6)]],
                                                  constant MKNemo &p [[buffer(8)]],
                                                  uint tgid [[threadgroup_position_in_grid]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<true, 32u, true>(
        x_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, row_map, mid_out, nullptr, p, tgid, sg, lane);
}

kernel void mk_nemo_mxfp4_up_grouped_nax_f16_bm16(device const bfloat *x_bf16 [[buffer(0)]],
                                                  device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                  device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                  device const ulong *weight_vas [[buffer(3)]],
                                                  device const uint *meta [[buffer(4)]],
                                                  device const uint *row_map [[buffer(5)]],
                                                  device bfloat *mid_out [[buffer(6)]],
                                                  constant MKNemo &p [[buffer(8)]],
                                                  uint tgid [[threadgroup_position_in_grid]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_moe_grouped<true, 16u, true>(
        x_bf16, weight_ptrs, scale_ptrs, weight_vas, meta, row_map, mid_out, nullptr, p, tgid, sg, lane);
}

#if defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) && defined(__HAVE_TENSOR_MULTIPLANE__)
// ---- Native MSL 4.1 FP4 E2M1 + UE8M0 block-scaled grouped MoE w2 NAX --------
// Requires 16B-aligned weight and scale GPUVAs for every expert (checked on host).
// All NSG simdgroups execute op.run together; only threadgroup-uniform early returns are allowed.
template <uint BM, uint BN, uint NSG>
static inline void nemo_mpp_moe_fp4_down(device const half *mid_half,
                                         device const NemoPtr *weight_ptrs,
                                         device const NemoPtr *scale_ptrs,
                                         device const uint *meta,
                                         device float *out_y,
                                         constant MKNemo &p,
                                         uint tgid) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u || p.k == 0u || p.k > 2048u || (p.n & 31u) != 0u) return;
    const uint total_tiles = meta[0];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    if (ulong(tgid) >= ulong(total_tiles) * ulong(n_tiles)) return;

    const uint tile_id = tgid / n_tiles;
    const uint n_tile = tgid % n_tiles;
    const uint tile_base = (4u + 2u * p.k + 3u) & ~3u;
    const uint row_start = meta[tile_base + 4u * tile_id + 0u];
    const uint eid = meta[tile_base + 4u * tile_id + 1u];
    const uint tile_rows = min(meta[tile_base + 4u * tile_id + 2u], BM);
    const uint n_base = n_tile * BN;
    if (tile_rows == 0u || eid >= p.k || n_base >= p.m) return;

    using ScaleTag = metal::tensor_blockwise<metal::tensor_plane_scales,
                                             device metal::metal_fp8_ue8m0_format,
                                             32, 1>;
    using ATensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
    using BTensor = metal::tensor<device metal::metal_fp4_e2m1_format,
                                  metal::dextents<int, 2>, metal::tensor_inline, ScaleTag>;
    using CTensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;
    const int bm_eff = int(tile_rows);
    const int bn_eff = int(min(BN, p.m - n_base));
    ATensor tA(const_cast<device half *>(mid_half) + ulong(row_start) * ulong(p.n),
               metal::dextents<int, 2>(int(p.n), bm_eff));
    device uchar *w_base = const_cast<device uchar *>(weight_ptrs[eid].p);
    device uchar *s_base = const_cast<device uchar *>(scale_ptrs[eid].p);
    BTensor tB(w_base + ulong(n_base) * ulong(p.n >> 1u),
               metal::dextents<int, 2>(int(p.n), bn_eff),
               ScaleTag(s_base + ulong(n_base) * ulong(p.n >> 5u)));
    CTensor tC(out_y + ulong(row_start) * ulong(p.m) + ulong(n_base),
               metal::dextents<int, 2>(bn_eff, bm_eff),
               metal::array<int, 2>{1, int(p.m)});
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    op.run(tA, tB, tC);
}

// Down buffers: [0=mid_half, 1=weight_ptrs, 2=scale_ptrs, 3=meta, 4=y_sorted, 8=MKNemo].
// Locked to BN=128, 4 simdgroups (group=128) for BM<=32 after oQ4e-mtp A/B sweep.
kernel void mk_nemo_mxfp4_down_grouped_fp4_bm32(device const half *mid_half [[buffer(0)]],
                                                device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                device const uint *meta [[buffer(3)]],
                                                device float *y_sorted [[buffer(4)]],
                                                constant MKNemo &p [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]]) {
    nemo_mpp_moe_fp4_down<32u, 128u, 4u>(mid_half, weight_ptrs, scale_ptrs, meta, y_sorted, p, tgid);
}

kernel void mk_nemo_mxfp4_down_grouped_fp4_bm16(device const half *mid_half [[buffer(0)]],
                                                device const NemoPtr *weight_ptrs [[buffer(1)]],
                                                device const NemoPtr *scale_ptrs [[buffer(2)]],
                                                device const uint *meta [[buffer(3)]],
                                                device float *y_sorted [[buffer(4)]],
                                                constant MKNemo &p [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]]) {
    nemo_mpp_moe_fp4_down<16u, 128u, 4u>(mid_half, weight_ptrs, scale_ptrs, meta, y_sorted, p, tgid);
}
#endif
