// Pure Metal 3 (Apple7+) BF16 linear prefill MMA fallback for Mistral 5 / Nemotron.
// Appended into `gpu.source` after `nemo_decode.metal` (do NOT add #include, using, or MPP headers).
// Relies on `kernels.metal` (MK, MK_ROUND_BF16, MK_ROUND_OUT, mk_bf16) and
// `nemo_decode.metal` (nemo_load16_ptr).

template <bool Al16, bool XAl2>
static inline void nemo_fb_bf16_prefill_64x16_bk32_impl(device const uchar *wb, device float *arena,
                                                        constant MK &p,
                                                        threadgroup float *Ws,
                                                        uint tgid, uint simd, uint lane, uint lid) {
    constexpr uint BM = 64u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    const uint m_tiles = (p.rows + BM - 1u) / BM;
    const uint n_tiles = (p.m + BN - 1u) / BN;
    if (tgid >= m_tiles * n_tiles) return;

    const uint y_col = (tgid % n_tiles) * BN;
    const uint y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint a_valid[4];
    device const float *xa[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint r_idx = y_row + 8u * simd + 16u * i + sm;
        a_valid[i] = (r_idx < p.rows) ? 1u : 0u;
        xa[i] = arena + p.x + ulong(p.row0 + (a_valid[i] ? r_idx : 0u)) * p.xs + sn;
    }

    // Row byte stride p.n * 2 is a multiple of 64B (p.n % 32 == 0), so rem = p.w & 15 is invariant.
    const uint rem = uint(p.w & 15ul);
    const uint row_u = lid >> 2u;         // 0..15
    const uint col_u = (lid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gn = y_col + row_u;
    const bool w_valid = (gn < p.m);
    device const uchar *w_base = wb + p.w + (ulong(gn) * ulong(p.n) + col_u) * 2ul;

    uint4 cw = uint4(0u);
    auto fetch = [&](uint k0) {
        if (w_valid) {
            device const uchar *wp = w_base + ulong(k0) * 2ul;
            cw = Al16 ? *reinterpret_cast<const device uint4 *>(wp) : nemo_load16_ptr(wp, rem);
        } else {
            cw = uint4(0u);
        }
    };
    auto store = [&](uint b) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        dst[0] = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                        as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        dst[1] = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                        as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        // Top-of-loop barrier guarantees store(1 - buf) has no WAR hazard with iteration k0 - BK.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[4], B[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                float2 v = float2(0.0f);
                if (a_valid[i]) {
                    device const float *ap = xa[i] + k0 + kk;
                    v = XAl2 ? *reinterpret_cast<const device float2 *>(ap)
                             : float2(*reinterpret_cast<const device packed_float2 *>(ap));
                    if (round_in) v = float2(mk_bf16(v.x), mk_bf16(v.y));
                }
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *pt = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
                }
            }
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + 8u * simd + 16u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + 8u * j + sn;
            if (o < p.m) {
                const float v0 = C[i][j].thread_elements()[0];
                yr[o] = round_out ? mk_bf16(v0) : v0;
            }
            if (o + 1u < p.m) {
                const float v1 = C[i][j].thread_elements()[1];
                yr[o + 1u] = round_out ? mk_bf16(v1) : v1;
            }
        }
    }
}

// Pure Metal 3 BF16 prefill MMA fallback (BM=64, BN=16, BK=32, 2 simdgroups, 4.5 KiB TG SRAM).
// Buffers: [0=w, 1=arena, 8=MK]. Grid: m_tiles * n_tiles * 64, group: 64.
// Preconditions: dtype == 2 (BF16), n % 32 == 0, p.w % 2 == 0 (all even offsets 0..14, zero over-read).
kernel void mk_nemo_bf16_prefill_64x16_bk32_al2(device const uchar *wb [[buffer(0)]],
                                                device float *arena [[buffer(1)]],
                                                constant MK &p [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint lid [[thread_index_in_threadgroup]]) {
    if (p.rows == 0u || p.m == 0u || p.n == 0u || (p.n & 31u) != 0u || (p.w & 1ul) != 0ul) return;
    alignas(16) threadgroup float Ws[2u * 16u * 36u];
    const bool al16 = (p.w & 15ul) == 0ul;
    const bool x_al2 = ((p.x | p.xs) & 1u) == 0u;
    if (al16) {
        if (x_al2) nemo_fb_bf16_prefill_64x16_bk32_impl<true, true>(wb, arena, p, Ws, tgid, simd, lane, lid);
        else       nemo_fb_bf16_prefill_64x16_bk32_impl<true, false>(wb, arena, p, Ws, tgid, simd, lane, lid);
    } else {
        if (x_al2) nemo_fb_bf16_prefill_64x16_bk32_impl<false, true>(wb, arena, p, Ws, tgid, simd, lane, lid);
        else       nemo_fb_bf16_prefill_64x16_bk32_impl<false, false>(wb, arena, p, Ws, tgid, simd, lane, lid);
    }
}
