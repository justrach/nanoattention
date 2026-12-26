// MSL 4.0 MPP (NAX) Q8 g=64 and BF16 linear prefill kernels for Mistral 5 / Nemotron.
// Concatenated after `nemo_mpp.metal` inside `gpu.nemo_mpp_source` (do NOT add #include or using).
// Relies on `kernels.metal` (MK, MK_ROUND_OUT, mk_load, mk_bf16, m1_ld_bf16_al2),
// `nemo_decode.metal` (nemo_load16_ptr), and `nemo_mpp.metal` (metal_tensor, MPP, tensor_ops).
//
// Tile geometry (proven in Step 0B on applegpu_g17d, 4x execution_simdgroup, group = 128):
//   64x64: As[64][40] + Bs[64][40] = 10 KiB TG SRAM (3 TGs/core on M5 Ultra), 32x32x32 per sg.
//   32x64: As[32][40] + Bs[64][40] = 7.5 KiB TG SRAM (4 TGs/core on M5 Ultra), 16x32x32 per sg.
// All kernels linearize the 2D tile grid and apply GROUP_M=8 L2/SLC swizzling when m_tiles >= 4.

static inline void nemo_mpp_swizzle_tile(uint tgid, uint m_tiles, uint n_tiles,
                                         thread uint &tm, thread uint &tn) {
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

template <bool Bf16Fast>
static inline float nemo_mpp_ld_sb(device const uchar *base, ulong off, uint dt, ulong idx) {
    if (Bf16Fast) return m1_ld_bf16_al2(base + off + idx * 2ul);
    return mk_load(base, off, dt, idx);
}

// Cooperatively stages As[BM][32] as bfloat (stride=40) with zero-padding for gr >= p.rows.
// bfloat(v) uses IEEE-754 round-to-nearest-even, matching MK_ROUND_BF16.
template <uint BM, bool XAl4>
static inline void nemo_mpp_stage_a(threadgroup bfloat (&As)[BM][40],
                                    device const float *arena, constant MK &p,
                                    uint m_base, uint k_off, uint tid) {
    constexpr uint VEC_CNT = (BM * 32u) / 4u; // 512 (BM=64) or 256 (BM=32)
    #pragma clang loop unroll(full)
    for (uint base = 0u; base < VEC_CNT; base += 128u) {
        const uint idx4 = base + tid;
        const uint r = idx4 >> 3u;
        const uint c = (idx4 & 7u) << 2u;
        const uint gr = m_base + r;
        threadgroup bfloat4 *ad = reinterpret_cast<threadgroup bfloat4 *>(&As[r][c]);
        if (gr < p.rows) {
            device const float *xp = arena + p.x + ulong(p.row0 + gr) * p.xs + ulong(k_off + c);
            if (XAl4) {
                *ad = bfloat4(*reinterpret_cast<const device float4 *>(xp));
            } else {
                *ad = bfloat4(float4(xp[0], xp[1], xp[2], xp[3]));
            }
        } else {
            *ad = bfloat4(bfloat(0.0f));
        }
    }
}

// Unpacks 16 affine Q8 uchar codes (uint4) into 16 bfloat values via exact FP16 0x6400 trick.
static inline void nemo_mpp_dequant_q8_16(threadgroup bfloat *dst, uint4 cw, float sc, float bi) {
    threadgroup bfloat4 *bd = reinterpret_cast<threadgroup bfloat4 *>(dst);
    const uint ww[4] = {cw.x, cw.y, cw.z, cw.w};
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint u = ww[q];
        const half2 ev = as_type<half2>((u & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        const half2 od = as_type<half2>(((u >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        bd[q] = bfloat4(fma(float4(ev.x, od.x, ev.y, od.y), sc, bi));
    }
}

// ---- Q8 affine g=64 NAX prefill (BM in {32, 64}, BN=64, paired-group BK=64 via 2x32) ----

template <uint BM, bool Bf16Fast, bool XAl4>
static inline void nemo_mpp_q8_g64_nax_impl(device const uchar *wb, device const uchar *sb,
                                            device const uchar *bb, device float *arena,
                                            constant MK &p,
                                            threadgroup bfloat (&As)[BM][40],
                                            threadgroup bfloat (&Bs)[64][40],
                                            uint tgid, uint tid, uint sg) {
    const uint m_tiles = (p.rows + BM - 1u) / BM;
    const uint n_tiles = (p.m + 63u) / 64u;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm, tn;
    nemo_mpp_swizzle_tile(tgid, m_tiles, n_tiles, tm, tn);
    const uint m_base = tm * BM;
    const uint n_base = tn * 64u;

    auto tAs = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        &As[0][0], metal::dextents<int32_t, 2>(40, int32_t(BM)));
    auto tBs = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        &Bs[0][0], metal::dextents<int32_t, 2>(40, 64));

    constexpr int SG_M = (BM == 64u) ? 32 : 16;
    const int m0 = int((sg >> 1u) * uint(SG_M));
    const int n0 = int((sg & 1u) * 32u);
    auto mA = tAs.slice(0, m0);
    auto mB = tBs.slice(0, n0);

    constexpr auto desc = matmul2d_descriptor(
        SG_M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    const uint n_loc = tid >> 1u;          // 0..63
    const uint k_half = (tid & 1u) << 4u;  // 0 or 16
    const uint gn = n_base + n_loc;
    const bool b_valid = (gn < p.m);
    const ulong groups = ulong(p.n >> 6u);
    const ulong sb_row = ulong(gn) * groups;
    const ulong w_row = p.w + ulong(gn) * ulong(p.n);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        const ulong sb_idx = sb_row + ulong(k0 >> 6u);
        const float sc = b_valid ? nemo_mpp_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, sb_idx) : 0.0f;
        const float bi = b_valid ? nemo_mpp_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, sb_idx) : 0.0f;

        #pragma clang loop unroll(full)
        for (uint k_sub = 0u; k_sub < 2u; ++k_sub) {
            const uint k_off = k0 + k_sub * 32u;
            nemo_mpp_stage_a<BM, XAl4>(As, arena, p, m_base, k_off, tid);

            if (b_valid) {
                const uint4 cw = *reinterpret_cast<const device uint4 *>(wb + w_row + ulong(k_off + k_half));
                nemo_mpp_dequant_q8_16(&Bs[n_loc][k_half], cw, sc, bi);
            } else {
                threadgroup bfloat4 *bd = reinterpret_cast<threadgroup bfloat4 *>(&Bs[n_loc][k_half]);
                bd[0] = bfloat4(bfloat(0.0f));
                bd[1] = bfloat4(bfloat(0.0f));
                bd[2] = bfloat4(bfloat(0.0f));
                bd[3] = bfloat4(bfloat(0.0f));
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(mA, mB, ct_c);
            if (k_sub == 0u || k0 + 64u < p.n) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        const uint m_idx = m_base + uint(m0 + idx[1]);
        const uint n_idx = n_base + uint(n0 + idx[0]);
        if (m_idx < p.rows && n_idx < p.m) {
            const float val = ct_c[i];
            arena[p.y + ulong(p.row0 + m_idx) * p.ys + n_idx] = round_out ? mk_bf16(val) : val;
        }
    }
}

template <uint BM>
static inline void nemo_mpp_q8_g64_nax_dispatch(device const uchar *wb, device const uchar *sb,
                                                device const uchar *bb, device float *arena,
                                                constant MK &p,
                                                threadgroup bfloat (&As)[BM][40],
                                                threadgroup bfloat (&Bs)[64][40],
                                                uint tgid, uint tid, uint sg) {
    if (p.rows == 0u || p.m == 0u || p.n == 0u || (p.n & 63u) != 0u || p.group != 64u ||
        (p.w & 15ul) != 0ul || p.sdtype > 2u || p.bdtype > 2u) {
        return;
    }
    const bool bf16_fast = (p.sdtype == 2u) && (p.bdtype == 2u) && (((p.s | p.b) & 1ul) == 0ul);
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (bf16_fast) {
        if (x_al4) nemo_mpp_q8_g64_nax_impl<BM, true, true>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
        else       nemo_mpp_q8_g64_nax_impl<BM, true, false>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
    } else {
        if (x_al4) nemo_mpp_q8_g64_nax_impl<BM, false, true>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
        else       nemo_mpp_q8_g64_nax_impl<BM, false, false>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
    }
}

// Buffers: [0=wb, 1=sb, 2=bb, 3=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128.
// Preconditions: group == 64, n % 64 == 0, p.w % 16 == 0, sdtype/bdtype in {0,1,2}.
kernel void mk_nemo_q8_g64_nax_64x64_al16(device const uchar *wb [[buffer(0)]],
                                          device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]],
                                          device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat As[64][40];
    alignas(16) threadgroup bfloat Bs[64][40];
    nemo_mpp_q8_g64_nax_dispatch<64u>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
}

// Buffers: [0=wb, 1=sb, 2=bb, 3=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128.
// Target range: 16 <= rows <= 48. Preconditions match mk_nemo_q8_g64_nax_64x64_al16.
kernel void mk_nemo_q8_g64_nax_32x64_al16(device const uchar *wb [[buffer(0)]],
                                          device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]],
                                          device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat As[32][40];
    alignas(16) threadgroup bfloat Bs[64][40];
    nemo_mpp_q8_g64_nax_dispatch<32u>(wb, sb, bb, arena, p, As, Bs, tgid, tid, sg);
}

// ---- W8A8 INT8 NAX Q8 affine g=64 prefill (zero TG SRAM, zero barriers) ----
// Live-verified M5 Ultra (applegpu_g17d) (16, 32, 16) NT int8_t x int8_t -> int32_t ABI:
//   Weights are left (1x16 or 2x16 output rows/SG), activations qa are right (32 tokens/SG).
//   Unsigned Q8 weight bytes are centered in registers via ^ 0x80808080u (q - 128).
//   Both wg and qa load at g*64 + cx*16 (identical K permutation).
//   ACT_MODE=1: out += sa * (sw * (acc_i32 + 128*ra) + bw * ra); |acc_i32| + |128*ra| < 2^24 (exact FP32).
//   NOTE: plain `char` fails static_assert in MPP; cooperative tensors strictly use int8_t / int32_t.
//   Uses `#pragma clang loop unroll(full)` (Metal clang fails to unroll inner loops under `#pragma unroll`).

template <bool Bf16Fast>
static inline float nemo_mpp_ld_sb_hoisted(device const uchar *base, ulong off, uint dt,
                                           device const uchar *ptr, ulong row_idx, ulong g) {
    if (Bf16Fast) return m1_ld_bf16_al2(ptr + g * 2ul);
    return mk_load(base, off, dt, row_idx + g);
}

// Low-register 1x(16x32)/SG variant (WM=1,WN=4 -> 128 thr for 32x64; WM=2,WN=4 -> 256 thr for 64x64).
// Streams qa uint per t and sa/ra per half h to avoid the 150-reg occupancy cliff.
template <uint BM_TOK, uint WM, uint WN, bool Bf16Fast>
static inline void nemo_mpp_q8_a8_nax_1acc_impl(device const uchar *wb, device const uchar *sb,
                                                device const uchar *bb, device const signed char *qa,
                                                device const float *sa, device const short *ra,
                                                device float *arena, constant MK &p,
                                                uint tgid, uint sg, uint lane) {
    static_assert(WN == 4u && (WM == 1u || WM == 2u), "unsupported 1acc Q8A8 SG grid");
    constexpr uint BN_OUT = WN * 16u;
    const uint m_tiles = (p.rows + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (p.m + BN_OUT - 1u) / BN_OUT;
    if (tgid >= m_tiles * n_tiles) return;

    // Linear (n_tiles, m_tiles) grid (beat GROUP_M=8 swizzle on wide N in M5 Ultra sweeps).
    const uint n_tile = tgid % n_tiles;
    const uint m_tile = tgid / n_tiles;
    const uint sg_m = (WM == 1u) ? 0u : (sg >> 2u);
    const uint sg_n = (WM == 1u) ? sg : (sg & 3u);
    const uint tok_sg = m_tile * BM_TOK + sg_m * 32u;
    const uint n_sg = n_tile * BN_OUT + sg_n * 16u;
    if (tok_sg >= p.rows || n_sg >= p.m) return;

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

    const uint groups = p.n >> 6u;
    const uint n_eff0 = min(n_sg + fm, p.m - 1u);
    const uint n_eff1 = min(n_sg + fm + 8u, p.m - 1u);
    device const uchar *w_base0 = wb + p.w + ulong(n_eff0) * ulong(p.n) + ulong(cx) * 16ul;
    device const uchar *w_base1 = wb + p.w + ulong(n_eff1) * ulong(p.n) + ulong(cx) * 16ul;
    const ulong sb_row0 = ulong(n_eff0) * ulong(groups);
    const ulong sb_row1 = ulong(n_eff1) * ulong(groups);
    device const uchar *s0 = Bf16Fast ? (sb + p.s + sb_row0 * 2ul) : nullptr;
    device const uchar *s1 = Bf16Fast ? (sb + p.s + sb_row1 * 2ul) : nullptr;
    device const uchar *b0 = Bf16Fast ? (bb + p.b + sb_row0 * 2ul) : nullptr;
    device const uchar *b1 = Bf16Fast ? (bb + p.b + sb_row1 * 2ul) : nullptr;

    device const signed char *qa_base[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint m_eff = min(tok_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, p.rows - 1u);
        qa_base[q] = qa + ulong(m_eff) * ulong(p.n) + ulong(cx) * 16ul;
    }

    const bool cap_al4 = (p.capacity & 3u) == 0u;
    const bool h0_vec_ok = cap_al4 && (tok_sg + 16u <= p.rows);
    const bool h1_vec_ok = cap_al4 && (tok_sg + 32u <= p.rows);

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

        const ulong gu = ulong(g);
        const float sw0 = nemo_mpp_ld_sb_hoisted<Bf16Fast>(sb, p.s, p.sdtype, s0, sb_row0, gu);
        const float sw1 = nemo_mpp_ld_sb_hoisted<Bf16Fast>(sb, p.s, p.sdtype, s1, sb_row1, gu);
        const float bw0 = nemo_mpp_ld_sb_hoisted<Bf16Fast>(bb, p.b, p.bdtype, b0, sb_row0, gu);
        const float bw1 = nemo_mpp_ld_sb_hoisted<Bf16Fast>(bb, p.b, p.bdtype, b1, sb_row1, gu);
        const float corr0 = fma(128.0f, sw0, bw0);
        const float corr1 = fma(128.0f, sw1, bw1);

        const ulong g_meta = gu * ulong(p.capacity);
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
                    const bool valid = (t0 + c) < p.rows;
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

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 16u; ++e) {
        const uint h = e >> 3u;
        const uint r = (e & 7u) >> 2u;
        const uint c = e & 3u;
        const uint tok_idx = tok_sg + h * 16u + fn + c;
        const uint out_idx = n_sg + fm + r * 8u;
        if (tok_idx < p.rows && out_idx < p.m) {
            const float val = out_acc[e];
            arena[p.y + ulong(p.row0 + tok_idx) * p.ys + out_idx] = round_out ? mk_bf16(val) : val;
        }
    }
}

// 2x(16x32)/SG variant (NSG=4, group=128 for 64x64; Wave 3.5A 120.6 TOPS baseline with hoisted s/b + linear grid).
template <uint BM_TOK, uint NSG, bool Bf16Fast>
static inline void nemo_mpp_q8_a8_nax_2acc_impl(device const uchar *wb, device const uchar *sb,
                                                device const uchar *bb, device const signed char *qa,
                                                device const float *sa, device const short *ra,
                                                device float *arena, constant MK &p,
                                                uint tgid, uint sg, uint lane) {
    const uint m_tiles = (p.rows + BM_TOK - 1u) / BM_TOK;
    const uint n_tiles = (p.m + 63u) / 64u;
    if (tgid >= m_tiles * n_tiles) return;

    const uint tn = tgid % n_tiles;
    const uint tm = tgid / n_tiles;
    const uint tok_sg = tm * BM_TOK + ((NSG == 4u) ? ((sg >> 1u) * 32u) : 0u);
    const uint n_sg = tn * 64u + ((NSG == 4u) ? (sg & 1u) : sg) * 32u;
    if (tok_sg >= p.rows || n_sg >= p.m) return;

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
    auto acc0 = op_mac.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    auto acc1 = op_mac.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float out_acc[2][16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 16u; ++e) out_acc[i][e] = 0.0f;
    }

    const uint groups = p.n >> 6u;
    device const uchar *w_base[4];
    device const signed char *qa_base[4];
    ulong sb_row[4];
    device const uchar *s_ptrs[4];
    device const uchar *b_ptrs[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_eff = min(n_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, p.m - 1u);
        const uint m_eff = min(tok_sg + (q >> 1u) * 16u + fm + (q & 1u) * 8u, p.rows - 1u);
        w_base[q] = wb + p.w + ulong(n_eff) * ulong(p.n) + ulong(cx) * 16ul;
        qa_base[q] = qa + ulong(m_eff) * ulong(p.n) + ulong(cx) * 16ul;
        sb_row[q] = ulong(n_eff) * ulong(groups);
        s_ptrs[q] = Bf16Fast ? (sb + p.s + sb_row[q] * 2ul) : nullptr;
        b_ptrs[q] = Bf16Fast ? (bb + p.b + sb_row[q] * 2ul) : nullptr;
    }

    const bool cap_al4 = (p.capacity & 3u) == 0u;
    const bool h_vec_ok[2] = {
        cap_al4 && (tok_sg + 16u <= p.rows),
        cap_al4 && (tok_sg + 32u <= p.rows)
    };
    const uint t0_base[2] = {tok_sg + fn, tok_sg + 16u + fn};

    for (uint g = 0u; g < groups; ++g) {
        const ulong g_byte = ulong(g) * 64ul;
        uint4 wg[4];
        uint4 ag[4];
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            wg[q] = *reinterpret_cast<const device uint4 *>(w_base[q] + g_byte);
            ag[q] = *reinterpret_cast<const device uint4 *>(qa_base[q] + g_byte);
        }

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const char4 quad = as_type<char4>(ag[q][t]);
                const uint base = q * 4u;
                ct_b[base + 0u] = quad.x;
                ct_b[base + 1u] = quad.y;
                ct_b[base + 2u] = quad.z;
                ct_b[base + 3u] = quad.w;
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    const char4 quad = as_type<char4>(wg[i * 2u + r][t] ^ 0x80808080u);
                    ct_a[r * 4u + 0u] = quad.x;
                    ct_a[r * 4u + 1u] = quad.y;
                    ct_a[r * 4u + 2u] = quad.z;
                    ct_a[r * 4u + 3u] = quad.w;
                }
                if (t == 0u) {
                    if (i == 0u) op_mul.run(ct_a, ct_b, acc0);
                    else         op_mul.run(ct_a, ct_b, acc1);
                } else {
                    if (i == 0u) op_mac.run(ct_a, ct_b, acc0);
                    else         op_mac.run(ct_a, ct_b, acc1);
                }
            }
        }

        const ulong gu = ulong(g);
        const ulong g_meta = gu * ulong(p.capacity);
        device const short *rrow = ra + g_meta;
        device const float *srow = sa + g_meta;
        float r_g[2][4];
        float r_c[2][4];
        float s_g[2][4];
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            const uint t0 = t0_base[h];
            if (h_vec_ok[h]) {
                const short4 rv = *reinterpret_cast<const device short4 *>(rrow + t0);
                const float4 sv = *reinterpret_cast<const device float4 *>(srow + t0);
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    r_g[h][c] = float(rv[c]);
                    s_g[h][c] = sv[c];
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const bool valid = (t0 + c) < p.rows;
                    r_g[h][c] = valid ? float(rrow[t0 + c]) : 0.0f;
                    s_g[h][c] = valid ? srow[t0 + c] : 0.0f;
                }
            }
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) r_c[h][c] = 128.0f * r_g[h][c];
        }

        float swv[2][2];
        float bwv[2][2];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint idx = i * 2u + r;
                swv[i][r] = nemo_mpp_ld_sb_hoisted<Bf16Fast>(sb, p.s, p.sdtype, s_ptrs[idx], sb_row[idx], gu);
                bwv[i][r] = nemo_mpp_ld_sb_hoisted<Bf16Fast>(bb, p.b, p.bdtype, b_ptrs[idx], sb_row[idx], gu);
            }
        }

        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 16u; ++e) {
            const uint h = e >> 3u;
            const uint r = (e & 7u) >> 2u;
            const uint c = e & 3u;
            const float sgv = s_g[h][c];
            const float rg = r_g[h][c];
            const float rc = r_c[h][c];
            out_acc[0][e] = fma(sgv, fma(swv[0][r], float(acc0[e]) + rc, bwv[0][r] * rg), out_acc[0][e]);
            out_acc[1][e] = fma(sgv, fma(swv[1][r], float(acc1[e]) + rc, bwv[1][r] * rg), out_acc[1][e]);
        }
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 16u; ++e) {
            const uint h = e >> 3u;
            const uint r = (e & 7u) >> 2u;
            const uint c = e & 3u;
            const uint tok_idx = tok_sg + h * 16u + fn + c;
            const uint out_idx = n_sg + i * 16u + fm + r * 8u;
            if (tok_idx < p.rows && out_idx < p.m) {
                const float val = out_acc[i][e];
                arena[p.y + ulong(p.row0 + tok_idx) * p.ys + out_idx] = round_out ? mk_bf16(val) : val;
            }
        }
    }
}

template <uint BM_TOK, uint WM, uint WN>
static inline void nemo_mpp_q8_a8_nax_dispatch_1acc(device const uchar *wb, device const uchar *sb,
                                                    device const uchar *bb, device const signed char *qa,
                                                    device const float *sa, device const short *ra,
                                                    device float *arena, constant MK &p,
                                                    uint tgid, uint sg, uint lane) {
    if (p.rows == 0u || p.m == 0u || p.n == 0u || (p.n & 63u) != 0u || p.group != 64u ||
        (p.w & 15ul) != 0ul || p.capacity < p.rows || p.sdtype > 2u || p.bdtype > 2u) {
        return;
    }
    const bool bf16_fast = (p.sdtype == 2u) && (p.bdtype == 2u) && (((p.s | p.b) & 1ul) == 0ul);
    if (bf16_fast) nemo_mpp_q8_a8_nax_1acc_impl<BM_TOK, WM, WN, true>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
    else           nemo_mpp_q8_a8_nax_1acc_impl<BM_TOK, WM, WN, false>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
}

template <uint BM_TOK, uint NSG>
static inline void nemo_mpp_q8_a8_nax_dispatch_2acc(device const uchar *wb, device const uchar *sb,
                                                    device const uchar *bb, device const signed char *qa,
                                                    device const float *sa, device const short *ra,
                                                    device float *arena, constant MK &p,
                                                    uint tgid, uint sg, uint lane) {
    if (p.rows == 0u || p.m == 0u || p.n == 0u || (p.n & 63u) != 0u || p.group != 64u ||
        (p.w & 15ul) != 0ul || p.capacity < p.rows || p.sdtype > 2u || p.bdtype > 2u) {
        return;
    }
    const bool bf16_fast = (p.sdtype == 2u) && (p.bdtype == 2u) && (((p.s | p.b) & 1ul) == 0ul);
    if (bf16_fast) nemo_mpp_q8_a8_nax_2acc_impl<BM_TOK, NSG, true>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
    else           nemo_mpp_q8_a8_nax_2acc_impl<BM_TOK, NSG, false>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
}

// Buffers: [0=wb, 1=sb, 2=bb, 3=qa, 4=sa, 5=ra, 6=arena, 8=MK].
// Grid: m_tiles * n_tiles * 128, group: 128 (4 SGs, WM=1, WN=4; m_tiles = (rows+31)/32, n_tiles = (m+63)/64).
// Preconditions: group == 64, n % 64 == 0, p.w % 16 == 0, capacity >= rows, sdtype/bdtype in {0,1,2}.
kernel void mk_nemo_q8_a8_nax_32x64_al16(device const uchar *wb [[buffer(0)]],
                                         device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]],
                                         device const signed char *qa [[buffer(3)]],
                                         device const float *sa [[buffer(4)]],
                                         device const short *ra [[buffer(5)]],
                                         device float *arena [[buffer(6)]],
                                         constant MK &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_q8_a8_nax_dispatch_1acc<32u, 1u, 4u>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
}

// Buffers: [0=wb, 1=sb, 2=bb, 3=qa, 4=sa, 5=ra, 6=arena, 8=MK].
// Grid: m_tiles * n_tiles * 256, group: 256 (8 SGs, WM=2, WN=4; m_tiles = (rows+63)/64, n_tiles = (m+63)/64).
// Preconditions match mk_nemo_q8_a8_nax_32x64_al16.
kernel void mk_nemo_q8_a8_nax_64x64_al16(device const uchar *wb [[buffer(0)]],
                                         device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]],
                                         device const signed char *qa [[buffer(3)]],
                                         device const float *sa [[buffer(4)]],
                                         device const short *ra [[buffer(5)]],
                                         device float *arena [[buffer(6)]],
                                         constant MK &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_q8_a8_nax_dispatch_1acc<64u, 2u, 4u>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
}

// Buffers: [0=wb, 1=sb, 2=bb, 3=qa, 4=sa, 5=ra, 6=arena, 8=MK].
// Grid: m_tiles * n_tiles * 128, group: 128 (4 SGs, 2x(16x32)/SG; m_tiles = (rows+63)/64, n_tiles = (m+63)/64).
// Preconditions match mk_nemo_q8_a8_nax_32x64_al16.
kernel void mk_nemo_q8_a8_nax_64x64_2acc_al16(device const uchar *wb [[buffer(0)]],
                                              device const uchar *sb [[buffer(1)]],
                                              device const uchar *bb [[buffer(2)]],
                                              device const signed char *qa [[buffer(3)]],
                                              device const float *sa [[buffer(4)]],
                                              device const short *ra [[buffer(5)]],
                                              device float *arena [[buffer(6)]],
                                              constant MK &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_q8_a8_nax_dispatch_2acc<64u, 4u>(wb, sb, bb, qa, sa, ra, arena, p, tgid, sg, lane);
}

// ---- Zero-TG direct cooperative-tensor BF16 NAX prefill (0 B TG SRAM, 0 barriers) ----
// Uses fcol = 2*fn K-bijection proven in nemo_mpp_dsa.metal:
//   32x32 (NSG=1): desc (32, 32, 32) NT, group = 32  (skinny N <= 192).
//   64x64 (NSG=4): desc (32, 32, 32) NT, group = 128 (N > 192, rows > 48).
//   32x64 (NSG=4): desc (16, 32, 32) NT, group = 128 (N > 192, 16 <= rows <= 48).

template <bool XAl4>
static inline void nemo_mpp_bf16_ld8_a(device const float *arena, ulong off,
                                       thread bfloat4 &a0, thread bfloat4 &a1) {
    if (XAl4) {
        a0 = bfloat4(*reinterpret_cast<const device float4 *>(arena + off));
        a1 = bfloat4(*reinterpret_cast<const device float4 *>(arena + off + 4ul));
    } else {
        device const float *ap = arena + off;
        a0 = bfloat4(float4(ap[0], ap[1], ap[2], ap[3]));
        a1 = bfloat4(float4(ap[4], ap[5], ap[6], ap[7]));
    }
}

template <bool Al16>
static inline void nemo_mpp_bf16_ld8_b(device const uchar *bp, uint rem,
                                       thread bfloat4 &b0, thread bfloat4 &b1) {
    const uint4 raw = Al16 ? *reinterpret_cast<const device uint4 *>(bp)
                           : nemo_load16_ptr(bp, rem);
    b0 = as_type<bfloat4>(uint2(raw.x, raw.y));
    b1 = as_type<bfloat4>(uint2(raw.z, raw.w));
}

template <bool Al16, bool XAl4, uint BM, uint BN, uint NSG>
static inline void nemo_mpp_bf16_z_impl(device const uchar *wb, device float *arena,
                                        constant MK &p,
                                        uint tgid, uint sg, uint lane) {
    constexpr uint SG_M = (NSG == 1u) ? BM : (BM / 2u);
    constexpr uint SG_N = (NSG == 1u) ? BN : (BN / 2u);
    static_assert(SG_N == 32u && (SG_M == 16u || SG_M == 32u), "unsupported BF16 SG tile");
    constexpr uint MB_CNT = (SG_M == 32u) ? 2u : 1u;

    const uint m_tiles = (p.rows + BM - 1u) / BM;
    const uint n_tiles = (p.m + BN - 1u) / BN;
    if (tgid >= m_tiles * n_tiles) return;

    uint tm, tn;
    nemo_mpp_swizzle_tile(tgid, m_tiles, n_tiles, tm, tn);
    const uint m_sg = tm * BM + ((NSG == 1u) ? 0u : ((sg >> 1u) * SG_M));
    const uint n_sg = tn * BN + ((NSG == 1u) ? 0u : ((sg & 1u) * SG_N));
    if (m_sg >= p.rows || n_sg >= p.m) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint fcol = 2u * fn;

    constexpr auto desc = matmul2d_descriptor(
        int(SG_M), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    // Row byte stride p.n * 2 is a multiple of 64B (p.n % 32 == 0), so rem = p.w & 15 is invariant.
    const uint rem = uint(p.w & 15ul);
    ulong a_row[MB_CNT * 2u];
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_CNT; ++mb) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint mr = min(m_sg + mb * 16u + fm + r * 8u, p.rows - 1u);
            a_row[mb * 2u + r] = ulong(p.x) + ulong(p.row0 + mr) * ulong(p.xs) + ulong(fcol);
        }
    }
    device const uchar *b_row[4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint nr = min(n_sg + (r >> 1u) * 16u + (r & 1u) * 8u + fm, p.m - 1u);
        b_row[r] = wb + p.w + ulong(nr) * ulong(p.n) * 2ul + ulong(fcol) * 2ul;
    }

    for (uint kk = 0u; kk < p.n; kk += 32u) {
        const ulong kk_b = ulong(kk) * 2ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            bfloat4 b0, b1;
            nemo_mpp_bf16_ld8_b<Al16>(b_row[r] + kk_b, rem, b0, b1);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ct_b[r * 4u + j] = b0[j];
                ct_b[16u + r * 4u + j] = b1[j];
            }
        }
        // ct_a is K-inner (slot = mb*16 + tk*8 + r*4 + j); ct_b is N-inner (slot = tk*16 + r*4 + j).
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < MB_CNT; ++mb) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                bfloat4 a0, a1;
                nemo_mpp_bf16_ld8_a<XAl4>(arena, a_row[mb * 2u + r] + ulong(kk), a0, a1);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[mb * 16u + r * 4u + j] = a0[j];
                    ct_a[mb * 16u + 8u + r * 4u + j] = a1[j];
                }
            }
        }
        op.run(ct_a, ct_b, ct_c);
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < MB_CNT; ++mb) {
        #pragma clang loop unroll(full)
        for (uint tn_i = 0u; tn_i < 2u; ++tn_i) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint m_idx = m_sg + mb * 16u + fm + r * 8u;
                if (m_idx >= p.rows) continue;
                const ulong out_row = ulong(p.y) + ulong(p.row0 + m_idx) * ulong(p.ys);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint n_idx = n_sg + tn_i * 16u + fn + j;
                    if (n_idx < p.m) {
                        const float val = ct_c[mb * 16u + tn_i * 8u + r * 4u + j];
                        arena[out_row + ulong(n_idx)] = round_out ? mk_bf16(val) : val;
                    }
                }
            }
        }
    }
}

template <bool Al16, uint BM, uint BN, uint NSG>
static inline void nemo_mpp_bf16_z_dispatch(device const uchar *wb, device float *arena,
                                            constant MK &p,
                                            uint tgid, uint sg, uint lane) {
    if (p.rows == 0u || p.m == 0u || p.n == 0u || (p.n & 31u) != 0u ||
        (Al16 ? ((p.w & 15ul) != 0ul) : ((p.w & 1ul) != 0ul))) {
        return;
    }
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (Al16) {
        if (x_al4) nemo_mpp_bf16_z_impl<true, true, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
        else       nemo_mpp_bf16_z_impl<true, false, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
    } else if ((p.w & 15ul) == 0ul) {
        if (x_al4) nemo_mpp_bf16_z_impl<true, true, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
        else       nemo_mpp_bf16_z_impl<true, false, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
    } else {
        if (x_al4) nemo_mpp_bf16_z_impl<false, true, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
        else       nemo_mpp_bf16_z_impl<false, false, BM, BN, NSG>(wb, arena, p, tgid, sg, lane);
    }
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 32, group: 32 (m_tiles=(rows+31)/32, n_tiles=(m+31)/32).
// Target: skinny BF16 projections (p.m <= 192). Preconditions: dtype == 2, n % 32 == 0, p.w % 16 == 0.
kernel void mk_nemo_bf16_nax_32x32_al16(device const uchar *wb [[buffer(0)]],
                                        device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<true, 32u, 32u, 1u>(wb, arena, p, tgid, 0u, lane);
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 32, group: 32.
// Preconditions: dtype == 2, n % 32 == 0, p.w % 2 == 0 (even offsets 0..14, zero over-read).
kernel void mk_nemo_bf16_nax_32x32(device const uchar *wb [[buffer(0)]],
                                   device float *arena [[buffer(1)]],
                                   constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<false, 32u, 32u, 1u>(wb, arena, p, tgid, 0u, lane);
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128 (m_tiles=(rows+63)/64, n_tiles=(m+63)/64).
// Target: p.m > 192, rows > 48. Preconditions: dtype == 2, n % 32 == 0, p.w % 16 == 0.
kernel void mk_nemo_bf16_nax_64x64_al16(device const uchar *wb [[buffer(0)]],
                                        device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<true, 64u, 64u, 4u>(wb, arena, p, tgid, sg, lane);
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128.
// Target: p.m > 192, rows > 48. Preconditions: dtype == 2, n % 32 == 0, p.w % 2 == 0.
kernel void mk_nemo_bf16_nax_64x64(device const uchar *wb [[buffer(0)]],
                                   device float *arena [[buffer(1)]],
                                   constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<false, 64u, 64u, 4u>(wb, arena, p, tgid, sg, lane);
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128 (m_tiles=(rows+31)/32, n_tiles=(m+63)/64).
// Target: p.m > 192, 16 <= rows <= 48. Preconditions: dtype == 2, n % 32 == 0, p.w % 16 == 0.
kernel void mk_nemo_bf16_nax_32x64_al16(device const uchar *wb [[buffer(0)]],
                                        device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<true, 32u, 64u, 4u>(wb, arena, p, tgid, sg, lane);
}

// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 128, group: 128.
// Target: p.m > 192, 16 <= rows <= 48. Preconditions: dtype == 2, n % 32 == 0, p.w % 2 == 0.
kernel void mk_nemo_bf16_nax_32x64(device const uchar *wb [[buffer(0)]],
                                   device float *arena [[buffer(1)]],
                                   constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    nemo_mpp_bf16_z_dispatch<false, 32u, 64u, 4u>(wb, arena, p, tgid, sg, lane);
}
