// MSL 4.0 MPP (NAX) DSA BF16 indexer scorer and 16-head sparse MQA attention.
// Concatenated after nemo_mpp.metal inside gpu.nemo_mpp_source (NO #include or using).
// Relies on MKNemo and nemo_load_f4_arena from gpu.source and metal_tensor /
// mpp::tensor_ops / metal namespaces from nemo_mpp.metal.
//
// Live-verified M5 Ultra (applegpu_g17d) execution_simdgroup cooperative-tensor ABI:
//   qid = lane >> 2; fm = (qid & 4) | ((lane >> 1) & 3); fn = ((qid & 2) | (lane & 1)) * 4;
//   fcol = 2 * fn (permutes K of (16,32,32) identically across A & B for vec<bfloat,8> loads).
//   relaxed_precision=false gives exact FP32 accumulation on bf16xbf16 and f16xbf16.

static inline bfloat nemo_mpp_dsa_score_to_bf16(float v) {
    if (!isfinite(v)) return as_type<bfloat>(ushort(0xFF7Fu));
    const ushort b = as_type<ushort>(bfloat(v));
    if (b == 0x8000u) return as_type<bfloat>(ushort(0x0000u));
    if (b == 0x7F80u) return as_type<bfloat>(ushort(0x7F7Fu));
    if (b == 0xFF80u) return as_type<bfloat>(ushort(0xFF7Fu));
    return as_type<bfloat>(b);
}

static inline vec<bfloat, 8> nemo_mpp_dsa_load_q8(device const float *arena, ulong off, bool al4) {
    const float4 v0 = al4 ? *reinterpret_cast<device const float4 *>(arena + off) : nemo_load_f4_arena(arena, off);
    const float4 v1 = al4 ? *reinterpret_cast<device const float4 *>(arena + off + 4ul) : nemo_load_f4_arena(arena, off + 4ul);
    const bfloat4 b0 = bfloat4(v0), b1 = bfloat4(v1);
    return vec<bfloat, 8>(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
}

static inline void nemo_mpp_dsa_store_f8(device float *arena, ulong off, float4 w0, float4 w1, bool al4) {
    if (al4) {
        *reinterpret_cast<device float4 *>(arena + off) = w0;
        *reinterpret_cast<device float4 *>(arena + off + 4ul) = w1;
    } else {
        device float *o = arena + off;
        o[0] = w0.x; o[1] = w0.y; o[2] = w0.z; o[3] = w0.w;
        o[4] = w1.x; o[5] = w1.y; o[6] = w1.z; o[7] = w1.w;
    }
}

// ---- 1. NAX 64x64 BF16 DSA indexer scorer (H=4, D=128) ----------------------
// Buffers: [0=arena, 1=idx_k_cache (bfloat*), 2=scores_bf16 (bfloat*), 8=MKNemo].
// Grid: m_tiles * n_tiles * 128, group: 128 (4 SGs, WM=2, WN=2; each SG owns 32x32).
kernel void mk_nemo_dsa_score_nax(device const float *arena [[buffer(0)]],
                                  device const bfloat *idx_k_cache [[buffer(1)]],
                                  device bfloat *scores_bf16 [[buffer(2)]],
                                  constant MKNemo &p [[buffer(8)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (p.rows == 0u || p.n == 0u || p.idx_heads != 4u || p.dim != 128u) return;
    const uint m_tiles = (p.rows + 63u) >> 6u, n_tiles = (p.n + 63u) >> 6u;
    if (tgid >= m_tiles * n_tiles) return;
    const uint sm = (tgid / n_tiles) * 64u + (sg >> 1u) * 32u;
    const uint sn = (tgid % n_tiles) * 64u + (sg & 1u) * 32u;
    if (sm >= p.rows || sn >= p.n) return;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u, fcol = 2u * fn;
    const bool live = (sn <= p.pos + p.row0 + min(sm + 31u, p.rows - 1u));

    uint qrow[2][2];
    float acc[2][16];
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) qrow[mb][i] = min(sm + mb * 16u + fm + i * 8u, p.rows - 1u);
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 16u; ++e) acc[mb][e] = 0.0f;
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>;
        using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>;

        device const bfloat *kbase[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) kbase[r] = idx_k_cache + ulong(min(sn + r * 8u + fm, p.n - 1u)) * 128ul + fcol;
        const bool q_al4 = ((p.x_off | p.x_stride) & 3u) == 0u;

        for (uint h = 0u; h < 4u; ++h) {
            auto c0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
            auto c1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 16u; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
            const ulong hb = ulong(p.x_off) + ulong(h) * 128ul + fcol;
            const ulong q00 = hb + ulong(p.row0 + qrow[0][0]) * p.x_stride;
            const ulong q01 = hb + ulong(p.row0 + qrow[0][1]) * p.x_stride;
            const ulong q10 = hb + ulong(p.row0 + qrow[1][0]) * p.x_stride;
            const ulong q11 = hb + ulong(p.row0 + qrow[1][1]) * p.x_stride;

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 128u; kk += 32u) {
                const vec<bfloat, 8> kb0 = *reinterpret_cast<device const vec<bfloat, 8> *>(kbase[0] + kk);
                const vec<bfloat, 8> kb1 = *reinterpret_cast<device const vec<bfloat, 8> *>(kbase[1] + kk);
                const vec<bfloat, 8> kb2 = *reinterpret_cast<device const vec<bfloat, 8> *>(kbase[2] + kk);
                const vec<bfloat, 8> kb3 = *reinterpret_cast<device const vec<bfloat, 8> *>(kbase[3] + kk);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_b[j] = kb0[j]; ct_b[4u + j] = kb1[j]; ct_b[8u + j] = kb2[j]; ct_b[12u + j] = kb3[j];
                    ct_b[16u + j] = kb0[4u + j]; ct_b[20u + j] = kb1[4u + j]; ct_b[24u + j] = kb2[4u + j]; ct_b[28u + j] = kb3[4u + j];
                }
                const vec<bfloat, 8> a00 = nemo_mpp_dsa_load_q8(arena, q00 + kk, q_al4);
                const vec<bfloat, 8> a01 = nemo_mpp_dsa_load_q8(arena, q01 + kk, q_al4);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[j] = a00[j]; ct_a[4u + j] = a01[j]; ct_a[8u + j] = a00[4u + j]; ct_a[12u + j] = a01[4u + j];
                }
                op.run(ct_a, ct_b, c0);
                const vec<bfloat, 8> a10 = nemo_mpp_dsa_load_q8(arena, q10 + kk, q_al4);
                const vec<bfloat, 8> a11 = nemo_mpp_dsa_load_q8(arena, q11 + kk, q_al4);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    ct_a[j] = a10[j]; ct_a[4u + j] = a11[j]; ct_a[8u + j] = a10[4u + j]; ct_a[12u + j] = a11[4u + j];
                }
                op.run(ct_a, ct_b, c1);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const float w0 = arena[p.y_off + ulong(p.row0 + qrow[0][i]) * p.y_stride + h] * p.scale;
                const float w1 = arena[p.y_off + ulong(p.row0 + qrow[1][i]) * p.y_stride + h] * p.scale;
                const bool w0_ok = isfinite(w0), w1_ok = isfinite(w1);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < 2u; ++t) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint e = t * 8u + i * 4u + j;
                        const float s0 = c0[e], s1 = c1[e];
                        acc[0][e] = (!w0_ok || !isfinite(s0)) ? NAN : fma(max(s0, 0.0f), w0, acc[0][e]);
                        acc[1][e] = (!w1_ok || !isfinite(s1)) ? NAN : fma(max(s1, 0.0f), w1, acc[1][e]);
                    }
                }
            }
        }
    }

    const bfloat masked = as_type<bfloat>(ushort(0xFF7Fu));
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < 2u; ++mb) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint r = sm + mb * 16u + fm + i * 8u;
            if (r >= p.rows) continue;
            const uint q_pos = p.pos + p.row0 + r;
            const ulong out_row = ulong(r) * p.capacity;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 2u; ++t) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kp = sn + t * 16u + fn + j;
                    if (kp >= p.n) continue;
                    scores_bf16[out_row + kp] = (kp <= q_pos) ? nemo_mpp_dsa_score_to_bf16(acc[mb][t * 8u + i * 4u + j]) : masked;
                }
            }
        }
    }
}

// ---- 2. NAX 16-head sparse / dense MQA attention (dim == 256, kv_heads == 1) -
// Buffers: [0=arena, 1=k_cache (bfloat*), 2=v_cache (bfloat*), 3=selected (uint*), 8=MKNemo].
// Grid: rows * (heads / 16) * 64, group: 64 (2 SGs splitting D=256 into 2x128).
kernel void mk_nemo_sparse_mqa_nax(device float *arena [[buffer(0)]],
                                   device const bfloat *k_cache [[buffer(1)]],
                                   device const bfloat *v_cache [[buffer(2)]],
                                   device const uint *selected [[buffer(3)]],
                                   constant MKNemo &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint dh [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (p.rows == 0u || p.dim != 256u || p.kv_heads != 1u || p.heads == 0u || (p.heads & 15u) != 0u) return;
    constexpr uint SB = 32u;
    threadgroup float xchg[2][512]; // 4 KiB: exchanges both f=0,1 tiles in 1 barrier pair

    const uint h_groups = p.heads >> 4u;
    const uint hg = tgid % h_groups, r_local = tgid / h_groups;
    if (r_local >= p.rows) return;
    const uint row = p.row0 + r_local, valid_len = p.pos + row + 1u;
    const bool use_sparse = ((p.flags & 1u) != 0u) && (valid_len > p.topk);
    const uint eff_len = use_sparse ? p.topk : valid_len;
    const float scale2 = p.scale * 1.4426950408889634f;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u, fcol = 2u * fn;
    const uint h0 = hg * 16u + fm, h1 = h0 + 8u;
    const bool q_al4 = ((p.x_off | p.x_stride) & 3u) == 0u;
    const bool y_al4 = ((p.y_off | p.y_stride) & 3u) == 0u;

    if (eff_len == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const ulong ob = ulong(p.y_off) + ulong(row) * p.y_stride + ulong((i == 0u) ? h0 : h1) * 256ul + dh * 128u + fcol;
            #pragma clang loop unroll(full)
            for (uint jj = 0u; jj < 4u; ++jj) nemo_mpp_dsa_store_f8(arena, ob + jj * 32u, float4(0.0f), float4(0.0f), y_al4);
        }
        return;
    }

    const ulong qp0 = ulong(p.x_off) + ulong(row) * p.x_stride + ulong(h0) * 256ul + dh * 128u + fcol;
    const ulong qp1 = ulong(p.x_off) + ulong(row) * p.x_stride + ulong(h1) * 256ul + dh * 128u + fcol;
    device const bfloat *kb = k_cache + dh * 128u + fcol;
    device const bfloat *vb = v_cache + dh * 128u + fcol;
    device const uint *sel = use_sparse ? (selected + ulong(r_local) * p.topk) : nullptr;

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
            nrow_in[r] = (idx < eff_len);
            nrow[r] = nrow_in[r] ? (use_sparse ? sel[idx] : idx) : 0u;
        }
        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = s0 + 16u * f + fn + j;
                ncol_in[f][j] = (idx < eff_len);
                ncol[f][j] = ncol_in[f][j] ? (use_sparse ? sel[idx] : idx) : 0u;
            }
        }
    };
    fetch(0u);

    for (uint s0 = 0u; s0 < eff_len; s0 += SB) {
        uint krow[4];
        bool vis_row[4], vis[2][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            vis_row[r] = nrow_in[r] && (nrow[r] < valid_len);
            krow[r] = vis_row[r] ? nrow[r] : 0u;
        }
        #pragma clang loop unroll(full)
        for (uint f = 0u; f < 2u; ++f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) vis[f][j] = ncol_in[f][j] && (ncol[f][j] < valid_len);
        }
        if (s0 + SB < eff_len) fetch(s0 + SB);

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) s_ct[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint jj = 0u; jj < 4u; ++jj) {
            const vec<bfloat, 8> qa = nemo_mpp_dsa_load_q8(arena, qp0 + jj * 32u, q_al4);
            const vec<bfloat, 8> qb = nemo_mpp_dsa_load_q8(arena, qp1 + jj * 32u, q_al4);
            const vec<bfloat, 8> a0 = vis_row[0] ? *reinterpret_cast<device const vec<bfloat, 8> *>(kb + ulong(krow[0]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a1 = vis_row[1] ? *reinterpret_cast<device const vec<bfloat, 8> *>(kb + ulong(krow[1]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a2 = vis_row[2] ? *reinterpret_cast<device const vec<bfloat, 8> *>(kb + ulong(krow[2]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
            const vec<bfloat, 8> a3 = vis_row[3] ? *reinterpret_cast<device const vec<bfloat, 8> *>(kb + ulong(krow[3]) * 256ul + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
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
            for (uint t = 0u; t < 2u; ++t) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    of0[8u * t + j] *= factor[0]; of0[8u * t + 4u + j] *= factor[1];
                    of1[8u * t + j] *= factor[0]; of1[8u * t + 4u + j] *= factor[1];
                    of2[8u * t + j] *= factor[0]; of2[8u * t + 4u + j] *= factor[1];
                    of3[8u * t + j] *= factor[0]; of3[8u * t + 4u + j] *= factor[1];
                }
            }
        }

        // hi + lo FP16 probability residual split for ~22-bit mantissa precision in PV.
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
                const vec<bfloat, 8> ra = va ? *reinterpret_cast<device const vec<bfloat, 8> *>(vb + voa + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
                const vec<bfloat, 8> rb = vb_ok ? *reinterpret_cast<device const vec<bfloat, 8> *>(vb + vob + jj * 32u) : vec<bfloat, 8>(bfloat(0.0f));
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
        const ulong ob = ulong(p.y_off) + ulong(row) * p.y_stride + ulong((i == 0u) ? h0 : h1) * 256ul + dh * 128u + fcol;
        #pragma clang loop unroll(full)
        for (uint jj = 0u; jj < 4u; ++jj) {
            float4 w0, w1;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float e0, e1;
                if (jj == 0u) { e0 = of0[4u * i + j]; e1 = of0[8u + 4u * i + j]; }
                else if (jj == 1u) { e0 = of1[4u * i + j]; e1 = of1[8u + 4u * i + j]; }
                else if (jj == 2u) { e0 = of2[4u * i + j]; e1 = of2[8u + 4u * i + j]; }
                else { e0 = of3[4u * i + j]; e1 = of3[8u + 4u * i + j]; }
                w0[j] = e0 * rr; w1[j] = e1 * rr;
            }
            nemo_mpp_dsa_store_f8(arena, ob + jj * 32u, w0, w1, y_al4);
        }
    }
}
