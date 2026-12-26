// ===== Mistral Large 5 (Nemotron/oQ8e) custom Metal kernels =====
// Appended after kernels.metal/fused.metal/nanbeige.metal in gpu.source.
// Uses MK, MK_ROUND_BF16, MK_ROUND_OUT, mk_load, mk_bf16, m1_ld_pbf16, m1_ld_bf16_al2.

// ---- Shared unaligned/aligned helpers ----

template <bool Al16>
inline uint4 nemo_oq_load16(device const uchar *p) {
    if (Al16) return *reinterpret_cast<const device uint4 *>(p);
    // packed_uchar4 performs unaligned 4B loads with zero over-read past p + 16.
    const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(p);
    return uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                 as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
}

template <bool XAl4>
inline float4 nemo_oq_load_f4_t(device const float *p) {
    if (XAl4) return *reinterpret_cast<const device float4 *>(p);
    return float4(*reinterpret_cast<const device packed_float4 *>(p));
}

inline float4 nemo_oq_load_f4(device const float *p) {
    return nemo_oq_load_f4_t<false>(p);
}

inline float nemo_oq_ld_bf16(device const uchar *base, ulong off, bool al2) {
    return al2 ? m1_ld_bf16_al2(base + off) : m1_ld_pbf16(base + off);
}

template <bool Bf16Fast>
inline float nemo_oq_ld_sb(device const uchar *base, ulong off, uint dt, ulong idx, bool al2) {
    if (Bf16Fast) return nemo_oq_ld_bf16(base, off + idx * 2ul, al2);
    return mk_load(base, off, dt, idx);
}

template <bool XAl4>
inline void nemo_oq_load_x16_t(device const float *xp,
                               thread float2 (&xv_ev)[4], thread float2 (&xv_od)[4],
                               thread float &xsum) {
    float s0 = 0.0f, s1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const float4 v = nemo_oq_load_f4_t<XAl4>(xp + i * 4u);
        xv_ev[i] = float2(v.x, v.z);
        xv_od[i] = float2(v.y, v.w);
        s0 += v.x + v.z;
        s1 += v.y + v.w;
    }
    xsum = s0 + s1;
}

inline void nemo_oq_load_x16(device const float *xp,
                             thread float2 (&xv_ev)[4], thread float2 (&xv_od)[4],
                             thread float &xsum) {
    nemo_oq_load_x16_t<false>(xp, xv_ev, xv_od, xsum);
}

// Exact FP16 0x6400 offset trick: 1024.0 + u for u in [0, 255] is exact in FP16.
inline float nemo_oq_dot16(uint4 cw, thread const float2 (&xv_ev)[4], thread const float2 (&xv_od)[4]) {
    const uint w[4] = {cw.x, cw.y, cw.z, cw.w};
    float2 acc = float2(0.0f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const half2 ev = as_type<half2>((w[i] & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        const half2 od = as_type<half2>(((w[i] >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        acc = fma(float2(ev), xv_ev[i], acc);
        acc = fma(float2(od), xv_od[i], acc);
    }
    return acc.x + acc.y;
}

inline float nemo_oq_bf16_fma8_pu4(device const uchar *p, float4 a0, float4 a1, float acc) {
    const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(p);
    const uint u0 = as_type<uint>(uchar4(p4[0]));
    const uint u1 = as_type<uint>(uchar4(p4[1]));
    const uint u2 = as_type<uint>(uchar4(p4[2]));
    const uint u3 = as_type<uint>(uchar4(p4[3]));
    const float4 w0(as_type<float>((u0 & 0xffffu) << 16u), as_type<float>(u0 & 0xffff0000u),
                    as_type<float>((u1 & 0xffffu) << 16u), as_type<float>(u1 & 0xffff0000u));
    const float4 w1(as_type<float>((u2 & 0xffffu) << 16u), as_type<float>(u2 & 0xffff0000u),
                    as_type<float>((u3 & 0xffffu) << 16u), as_type<float>(u3 & 0xffff0000u));
    acc = fma(a0.x, w0.x, fma(a0.y, w0.y, fma(a0.z, w0.z, fma(a0.w, w0.w, acc))));
    acc = fma(a1.x, w1.x, fma(a1.y, w1.y, fma(a1.z, w1.z, fma(a1.w, w1.w, acc))));
    return acc;
}

// ---- Q8 affine head g=64 decode (rows == 1, 2 output rows per SIMD) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128).
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}, rows == 1.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_head_g64_m1_impl(device const uchar *wb, device const uchar *sb,
                                        device const uchar *bb, device float *arena,
                                        constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;

    const uint r0 = col0;
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * p.n;
    const ulong rw1 = p.w + ulong(r1) * p.n;
    const ulong r0_g = ulong(r0) * row_groups;
    const ulong r1_g = ulong(r1) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        const bool active = (seg < segs);
        if (active) {
            const ulong g = ulong(seg >> 2u);
            const float s0 = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, r0_g + g, s_al2);
            const float b0 = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, r0_g + g, b_al2);
            const float s1 = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, r1_g + g, s_al2);
            const float b1 = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, r1_g + g, b_al2);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            nemo_oq_load_x16_t<XAl4>(x_base + seg * 16u, xv_ev, xv_od, xsum);
            const ulong wk = ulong(seg) * 16ul;
            const float d0 = nemo_oq_dot16(nemo_oq_load16<Al16>(wb + rw0 + wk), xv_ev, xv_od);
            const float d1 = nemo_oq_dot16(nemo_oq_load16<Al16>(wb + rw1 + wk), xv_ev, xv_od);
            acc0 = fma(s0, d0, fma(b0, xsum, acc0));
            acc1 = fma(s1, d1, fma(b1, xsum, acc1));
        }
    }

    const float v0 = simd_sum(acc0);
    const float v1 = simd_sum(acc1);
    if (lane == 0u) {
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *yp = arena + p.y + ulong(p.row0) * p.ys;
        yp[col0] = round_out ? mk_bf16(v0) : v0;
        if (col0 + 1u < p.m) yp[col0 + 1u] = round_out ? mk_bf16(v1) : v1;
    }
}

kernel void mk_nemo_q8_head_g64_m1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                   constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<false, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<false, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<false, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<false, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

kernel void mk_nemo_q8_head_g64_m1_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<true, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<true, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<true, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<true, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

// ---- Q8 affine g=64 decode (rows == 1, 2 output rows per SIMD, direct L1 s/b loads) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128).
// Shares nemo_oq_q8_head_g64_m1_impl (identical geometry without simd_shuffle).
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}, rows == 1.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

kernel void mk_nemo_q8_g64_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                              device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                              constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<false, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<false, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<false, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<false, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

kernel void mk_nemo_q8_g64_r2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                   constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<true, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<true, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_head_g64_m1_impl<true, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_head_g64_m1_impl<true, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

// ---- Q8 affine g=64 decode (rows == 1, 16 lanes/row, 2 output rows per SIMD) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128).
// Eliminates 50% idle lanes on n = 768 (segs = 48).
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}, rows == 1.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_h16_r2_impl(device const uchar *wb, device const uchar *sb,
                                       device const uchar *bb, device float *arena,
                                       constant MK &p, uint simd, uint lane) {
    if (p.m == 0u || p.rows == 0u || simd * 2u >= p.m) return;
    const uint half_id = lane >> 4u;
    const uint lane16 = lane & 15u;
    const uint col = simd * 2u + half_id;
    const uint rr = min(col, p.m - 1u);
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;
    const ulong rw = p.w + ulong(rr) * p.n;
    const ulong rg = ulong(rr) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    float acc = 0.0f;
    for (uint seg = lane16; seg < segs; seg += 16u) {
        const ulong g = ulong(seg >> 2u);
        const float sc = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, rg + g, s_al2);
        const float bi = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, rg + g, b_al2);
        float2 xv_ev[4], xv_od[4];
        float xsum;
        nemo_oq_load_x16_t<XAl4>(x_base + seg * 16u, xv_ev, xv_od, xsum);
        const float d = nemo_oq_dot16(nemo_oq_load16<Al16>(wb + rw + ulong(seg) * 16ul), xv_ev, xv_od);
        acc = fma(sc, d, fma(bi, xsum, acc));
    }

    // All 32 lanes of the SIMD enter here together (uniform early-return + clamped rr above).
    float v = acc;
    v += simd_shuffle_down(v, 8u);
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    if (lane16 == 0u && col < p.m) {
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *yp = arena + p.y + ulong(p.row0) * p.ys;
        yp[col] = round_out ? mk_bf16(v) : v;
    }
}

kernel void mk_nemo_q8_g64_h16_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_h16_r2_impl<false, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_g64_h16_r2_impl<false, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_h16_r2_impl<false, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_g64_h16_r2_impl<false, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

kernel void mk_nemo_q8_g64_h16_r2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_h16_r2_impl<true, true, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_g64_h16_r2_impl<true, true, false>(wb, sb, bb, arena, p, simd, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_h16_r2_impl<true, false, true>(wb, sb, bb, arena, p, simd, lane);
        else       nemo_oq_q8_g64_h16_r2_impl<true, false, false>(wb, sb, bb, arena, p, simd, lane);
    }
}

// ---- Q8 affine g=64 split-K decode (rows == 1, 1 output row per Splits*32-thread TG) ----
// sk2: Grid: p.m * 64, Group: 64 (2 SIMDs, direct L1 s/b loads, zero simd_shuffle).
// sk3: Grid: p.m * 96, Group: 96 (3 SIMDs; K=3072 -> 192 segs / 96 threads = 2 exact iters, 0% idle).
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}, rows == 1.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*/float*.

template <uint Splits, bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_r1_sk_impl(device const uchar *wb, device const uchar *sb,
                                      device const uchar *bb, device float *arena,
                                      constant MK &p, uint col, uint simd, uint lane,
                                      threadgroup float *red) {
    if (col >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;

    const ulong rw = p.w + ulong(col) * p.n;
    const ulong rg = ulong(col) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    float acc = 0.0f;
    for (uint seg_base = simd * 32u; seg_base < segs; seg_base += Splits * 32u) {
        const uint seg = seg_base + lane;
        const bool active = (seg < segs);
        if (active) {
            const ulong g = ulong(seg >> 2u);
            const float sc = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, rg + g, s_al2);
            const float bi = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, rg + g, b_al2);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            nemo_oq_load_x16_t<XAl4>(x_base + seg * 16u, xv_ev, xv_od, xsum);
            const float d = nemo_oq_dot16(nemo_oq_load16<Al16>(wb + rw + ulong(seg) * 16ul), xv_ev, xv_od);
            acc = fma(sc, d, fma(bi, xsum, acc));
        }
    }

    const float sum = simd_sum(acc);
    if (lane == 0u) red[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        float tot = red[0];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < Splits; ++s) tot += red[s];
        device float *y_base = arena + p.y + ulong(p.row0) * p.ys;
        y_base[col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(tot) : tot;
    }
}

kernel void mk_nemo_q8_g64_r1_sk2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<2u, false, true, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<2u, false, true, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<2u, false, false, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<2u, false, false, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<2u, true, true, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<2u, true, true, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<2u, true, false, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<2u, true, false, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk3(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[3];
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<3u, false, true, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<3u, false, true, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<3u, false, false, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<3u, false, false, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk3_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[3];
    const bool x_al4 = ((p.x | p.xs) & 3u) == 0u;
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<3u, true, true, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<3u, true, true, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_impl<3u, true, false, true>(wb, sb, bb, arena, p, tgid, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_impl<3u, true, false, false>(wb, sb, bb, arena, p, tgid, simd, lane, red);
    }
}

// ---- Q8 affine head & trunk g=64 multi-row verify (2 output rows per SIMD) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128). Zero TG SRAM, zero barriers.
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}.
// Specializes Rows = 2, 3, 4 with tiled fallback (4, 3, 2, 1) for rows == 1 or rows > 4.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <bool Al16, bool Bf16Fast, bool XAl4, uint Rows>
inline void nemo_oq_q8_g64_r2_m2to4_tile(device const uchar *wb, device const uchar *sb,
                                         device const uchar *bb, device float *arena,
                                         constant MK &p, uint col0, uint lane,
                                         uint t0, uint segs, uint row_groups,
                                         bool s_al2, bool b_al2, bool round_out) {
    const uint r0 = col0;
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * p.n;
    const ulong rw1 = p.w + ulong(r1) * p.n;
    const ulong r0_g = ulong(r0) * row_groups;
    const ulong r1_g = ulong(r1) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0 + t0) * p.xs;

    float acc0[Rows], acc1[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const ulong g = ulong(seg >> 2u);
            const ulong wk = ulong(seg) * 16ul;
            const uint4 cw0 = nemo_oq_load16<Al16>(wb + rw0 + wk);
            const uint4 cw1 = nemo_oq_load16<Al16>(wb + rw1 + wk);
            const float s0 = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, r0_g + g, s_al2);
            const float b0 = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, r0_g + g, b_al2);
            const float s1 = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, r1_g + g, s_al2);
            const float b1 = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, r1_g + g, b_al2);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                nemo_oq_load_x16_t<XAl4>(x_base + ulong(t) * p.xs + wk, xv_ev, xv_od, xsum);
                const float d0 = nemo_oq_dot16(cw0, xv_ev, xv_od);
                const float d1 = nemo_oq_dot16(cw1, xv_ev, xv_od);
                acc0[t] = fma(s0, d0, fma(b0, xsum, acc0[t]));
                acc1[t] = fma(s1, d1, fma(b1, xsum, acc1[t]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        const float v0 = simd_sum(acc0[t]);
        const float v1 = simd_sum(acc1[t]);
        if (lane == 0u) {
            device float *yp = arena + p.y + ulong(p.row0 + t0 + t) * p.ys;
            yp[col0] = round_out ? mk_bf16(v0) : v0;
            if (col0 + 1u < p.m) yp[col0 + 1u] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

template <bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_r2_m2to4_impl(device const uchar *wb, device const uchar *sb,
                                         device const uchar *bb, device float *arena,
                                         constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (p.rows == 2u) {
        nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, col0, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 3u) {
        nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, col0, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 4u) {
        nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, col0, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else {
        for (uint t0 = 0u; t0 < p.rows; t0 += 4u) {
            const uint rem = p.rows - t0;
            if (rem >= 4u) {
                nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, col0, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 3u) {
                nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, col0, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 2u) {
                nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, col0, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else {
                nemo_oq_q8_g64_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 1u>(wb, sb, bb, arena, p, col0, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            }
        }
    }
}

kernel void mk_nemo_q8_head_g64_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                      device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<false, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<false, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<false, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<false, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

kernel void mk_nemo_q8_head_g64_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                           device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                           constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<true, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<true, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<true, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<true, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

kernel void mk_nemo_q8_g64_r2_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<false, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<false, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<false, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<false, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

kernel void mk_nemo_q8_g64_r2_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                         constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<true, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<true, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r2_m2to4_impl<true, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_r2_m2to4_impl<true, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

// ---- Q8 affine g=64 split-K multi-row verify (1 output row per Splits*32-thread TG) ----
// sk2: Grid: p.m * 64, Group: 64 (2 SIMDs).
// sk3: Grid: p.m * 96, Group: 96 (3 SIMDs).
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}.
// Specializes Rows = 2, 3, 4 with tiled fallback (4, 3, 2, 1) for rows == 1 or rows > 4.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <uint Splits, bool Al16, bool Bf16Fast, bool XAl4, uint Rows>
inline void nemo_oq_q8_g64_r1_sk_m2to4_tile(device const uchar *wb, device const uchar *sb,
                                            device const uchar *bb, device float *arena,
                                            constant MK &p, uint row, uint simd, uint lane,
                                            uint t0, uint segs, uint row_groups,
                                            bool s_al2, bool b_al2, bool round_out,
                                            threadgroup float (*red)[4]) {
    const ulong rw = p.w + ulong(row) * p.n;
    const ulong rg = ulong(row) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0 + t0) * p.xs;

    float acc[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) acc[t] = 0.0f;

    for (uint seg_base = simd * 32u; seg_base < segs; seg_base += Splits * 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const ulong g = ulong(seg >> 2u);
            const ulong wk = ulong(seg) * 16ul;
            const uint4 cw = nemo_oq_load16<Al16>(wb + rw + wk);
            const float sc = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, rg + g, s_al2);
            const float bi = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, rg + g, b_al2);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                nemo_oq_load_x16_t<XAl4>(x_base + ulong(t) * p.xs + wk, xv_ev, xv_od, xsum);
                const float d = nemo_oq_dot16(cw, xv_ev, xv_od);
                acc[t] = fma(sc, d, fma(bi, xsum, acc[t]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        const float sum = simd_sum(acc[t]);
        if (lane == 0u) red[simd][t] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < Rows; ++t) {
            float tot = red[0][t];
            #pragma clang loop unroll(full)
            for (uint s = 1u; s < Splits; ++s) tot += red[s][t];
            arena[p.y + ulong(p.row0 + t0 + t) * p.ys + row] = round_out ? mk_bf16(tot) : tot;
        }
    }
}

template <uint Splits, bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_r1_sk_m2to4_impl(device const uchar *wb, device const uchar *sb,
                                            device const uchar *bb, device float *arena,
                                            constant MK &p, uint row, uint simd, uint lane,
                                            threadgroup float (*red)[4]) {
    if (p.m == 0u || p.rows == 0u || row >= p.m) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (p.rows == 2u) {
        nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, row, simd, lane, 0u, segs, row_groups, s_al2, b_al2, round_out, red);
    } else if (p.rows == 3u) {
        nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, row, simd, lane, 0u, segs, row_groups, s_al2, b_al2, round_out, red);
    } else if (p.rows == 4u) {
        nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, row, simd, lane, 0u, segs, row_groups, s_al2, b_al2, round_out, red);
    } else {
        for (uint t0 = 0u; t0 < p.rows; t0 += 4u) {
            const uint rem = p.rows - t0;
            if (rem >= 4u) {
                nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, row, simd, lane, t0, segs, row_groups, s_al2, b_al2, round_out, red);
            } else if (rem == 3u) {
                nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, row, simd, lane, t0, segs, row_groups, s_al2, b_al2, round_out, red);
            } else if (rem == 2u) {
                nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, row, simd, lane, t0, segs, row_groups, s_al2, b_al2, round_out, red);
            } else {
                nemo_oq_q8_g64_r1_sk_m2to4_tile<Splits, Al16, Bf16Fast, XAl4, 1u>(wb, sb, bb, arena, p, row, simd, lane, t0, segs, row_groups, s_al2, b_al2, round_out, red);
            }
            if (t0 + 4u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mk_nemo_q8_g64_r1_sk2_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][4];
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, false, true, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, false, true, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, false, false, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, false, false, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk2_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][4];
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, true, true, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, true, true, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, true, false, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<2u, true, false, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk3_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[3][4];
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, false, true, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, false, true, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, false, false, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, false, false, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    }
}

kernel void mk_nemo_q8_g64_r1_sk3_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[3][4];
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, true, true, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, true, true, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, true, false, true>(wb, sb, bb, arena, p, row, simd, lane, red);
        else       nemo_oq_q8_g64_r1_sk_m2to4_impl<3u, true, false, false>(wb, sb, bb, arena, p, row, simd, lane, red);
    }
}

// ---- Q8 affine g=64 multi-row verify (16 lanes/row, 2 output rows per SIMD) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128). Zero TG SRAM, zero barriers.
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}.
// Specializes Rows = 2, 3, 4 with tiled fallback (4, 3, 2, 1) for rows == 1 or rows > 4.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <bool Al16, bool Bf16Fast, bool XAl4, uint Rows>
inline void nemo_oq_q8_g64_h16_r2_m2to4_tile(device const uchar *wb, device const uchar *sb,
                                             device const uchar *bb, device float *arena,
                                             constant MK &p, uint col, uint rr, uint lane16,
                                             uint t0, uint segs, uint row_groups,
                                             bool s_al2, bool b_al2, bool round_out) {
    const ulong rw = p.w + ulong(rr) * p.n;
    const ulong rg = ulong(rr) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0 + t0) * p.xs;

    float acc[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) acc[t] = 0.0f;

    for (uint seg = lane16; seg < segs; seg += 16u) {
        const ulong g = ulong(seg >> 2u);
        const ulong wk = ulong(seg) * 16ul;
        const uint4 cw = nemo_oq_load16<Al16>(wb + rw + wk);
        const float sc = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, rg + g, s_al2);
        const float bi = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, rg + g, b_al2);
        float2 xv_ev[4], xv_od[4];
        float xsum;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < Rows; ++t) {
            nemo_oq_load_x16_t<XAl4>(x_base + ulong(t) * p.xs + wk, xv_ev, xv_od, xsum);
            const float d = nemo_oq_dot16(cw, xv_ev, xv_od);
            acc[t] = fma(sc, d, fma(bi, xsum, acc[t]));
        }
    }

    // All 32 lanes of the SIMD enter here together (uniform early-return + clamped rr above).
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        float v = acc[t];
        v += simd_shuffle_down(v, 8u);
        v += simd_shuffle_down(v, 4u);
        v += simd_shuffle_down(v, 2u);
        v += simd_shuffle_down(v, 1u);
        if (lane16 == 0u && col < p.m) {
            arena[p.y + ulong(p.row0 + t0 + t) * p.ys + col] = round_out ? mk_bf16(v) : v;
        }
    }
}

template <bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_h16_r2_m2to4_impl(device const uchar *wb, device const uchar *sb,
                                             device const uchar *bb, device float *arena,
                                             constant MK &p, uint simd, uint lane) {
    if (p.m == 0u || p.rows == 0u || simd * 2u >= p.m) return;
    const uint half_id = lane >> 4u;
    const uint lane16 = lane & 15u;
    const uint col = simd * 2u + half_id;
    const uint rr = min(col, p.m - 1u);
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (p.rows == 2u) {
        nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, col, rr, lane16, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 3u) {
        nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, col, rr, lane16, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 4u) {
        nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, col, rr, lane16, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else {
        for (uint t0 = 0u; t0 < p.rows; t0 += 4u) {
            const uint rem = p.rows - t0;
            if (rem >= 4u) {
                nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, col, rr, lane16, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 3u) {
                nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, col, rr, lane16, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 2u) {
                nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, col, rr, lane16, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else {
                nemo_oq_q8_g64_h16_r2_m2to4_tile<Al16, Bf16Fast, XAl4, 1u>(wb, sb, bb, arena, p, col, rr, lane16, t0, segs, row_groups, s_al2, b_al2, round_out);
            }
        }
    }
}

kernel void mk_nemo_q8_g64_h16_r2_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_h16_r2_m2to4_impl<false, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_h16_r2_m2to4_impl<false, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_h16_r2_m2to4_impl<false, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_h16_r2_m2to4_impl<false, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

kernel void mk_nemo_q8_g64_h16_r2_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_h16_r2_m2to4_impl<true, true, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_h16_r2_m2to4_impl<true, true, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_h16_r2_m2to4_impl<true, false, true>(wb, sb, bb, arena, p, gid / 32u, lane);
        else       nemo_oq_q8_g64_h16_r2_m2to4_impl<true, false, false>(wb, sb, bb, arena, p, gid / 32u, lane);
    }
}

// ---- Q8 affine trunk g=64 skinny multi-row verify (1 output row per SIMD) ----
// Grid: p.m * 32, Group: min(grid, 128). Zero TG SRAM, zero barriers.
// Preconditions: bits == 8, group == 64, n % 64 == 0, sdtype/bdtype in {0,1,2}.
// Specializes Rows = 2, 3, 4 with tiled fallback for rows == 1 or rows > 4.
// _al16 additionally requires p.w % 16 == 0. p.s/p.b alignment is checked before ushort*.

template <bool Al16, bool Bf16Fast, bool XAl4, uint Rows>
inline void nemo_oq_q8_g64_r1_m2to4_tile(device const uchar *wb, device const uchar *sb,
                                         device const uchar *bb, device float *arena,
                                         constant MK &p, uint row, uint lane,
                                         uint t0, uint segs, uint row_groups,
                                         bool s_al2, bool b_al2, bool round_out) {
    const ulong rw = p.w + ulong(row) * p.n;
    const ulong rg = ulong(row) * row_groups;
    device const float *x_base = arena + p.x + ulong(p.row0 + t0) * p.xs;
    float acc[Rows];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) acc[t] = 0.0f;

    for (uint seg_base = 0u; seg_base < segs; seg_base += 32u) {
        const uint seg = seg_base + lane;
        if (seg < segs) {
            const ulong g = ulong(seg >> 2u);
            const ulong wk = ulong(seg) * 16ul;
            const uint4 cw = nemo_oq_load16<Al16>(wb + rw + wk);
            const float sc = nemo_oq_ld_sb<Bf16Fast>(sb, p.s, p.sdtype, rg + g, s_al2);
            const float bi = nemo_oq_ld_sb<Bf16Fast>(bb, p.b, p.bdtype, rg + g, b_al2);
            float2 xv_ev[4], xv_od[4];
            float xsum;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                nemo_oq_load_x16_t<XAl4>(x_base + ulong(t) * p.xs + wk, xv_ev, xv_od, xsum);
                const float d = nemo_oq_dot16(cw, xv_ev, xv_od);
                acc[t] = fma(sc, d, fma(bi, xsum, acc[t]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0u) {
            arena[p.y + ulong(p.row0 + t0 + t) * p.ys + row] = round_out ? mk_bf16(v) : v;
        }
    }
}

template <bool Al16, bool Bf16Fast, bool XAl4>
inline void nemo_oq_q8_g64_r1_m2to4_impl(device const uchar *wb, device const uchar *sb,
                                         device const uchar *bb, device float *arena,
                                         constant MK &p, uint row, uint lane) {
    if (p.m == 0u || p.rows == 0u || row >= p.m) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n >> 6u;
    const bool s_al2 = (p.s & 1ul) == 0ul;
    const bool b_al2 = (p.b & 1ul) == 0ul;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (p.rows == 2u) {
        nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, row, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 3u) {
        nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, row, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else if (p.rows == 4u) {
        nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, row, lane, 0u, segs, row_groups, s_al2, b_al2, round_out);
    } else {
        for (uint t0 = 0u; t0 < p.rows; t0 += 4u) {
            const uint rem = p.rows - t0;
            if (rem >= 4u) {
                nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 4u>(wb, sb, bb, arena, p, row, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 3u) {
                nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 3u>(wb, sb, bb, arena, p, row, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else if (rem == 2u) {
                nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 2u>(wb, sb, bb, arena, p, row, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            } else {
                nemo_oq_q8_g64_r1_m2to4_tile<Al16, Bf16Fast, XAl4, 1u>(wb, sb, bb, arena, p, row, lane, t0, segs, row_groups, s_al2, b_al2, round_out);
            }
        }
    }
}

kernel void mk_nemo_q8_g64_r1_m2to4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32u;
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_m2to4_impl<false, true, true>(wb, sb, bb, arena, p, row, lane);
        else       nemo_oq_q8_g64_r1_m2to4_impl<false, true, false>(wb, sb, bb, arena, p, row, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_m2to4_impl<false, false, true>(wb, sb, bb, arena, p, row, lane);
        else       nemo_oq_q8_g64_r1_m2to4_impl<false, false, false>(wb, sb, bb, arena, p, row, lane);
    }
}

kernel void mk_nemo_q8_g64_r1_m2to4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                         constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32u;
    const bool x_al4 = ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u);
    if (p.sdtype == 2u && p.bdtype == 2u) {
        if (x_al4) nemo_oq_q8_g64_r1_m2to4_impl<true, true, true>(wb, sb, bb, arena, p, row, lane);
        else       nemo_oq_q8_g64_r1_m2to4_impl<true, true, false>(wb, sb, bb, arena, p, row, lane);
    } else {
        if (x_al4) nemo_oq_q8_g64_r1_m2to4_impl<true, false, true>(wb, sb, bb, arena, p, row, lane);
        else       nemo_oq_q8_g64_r1_m2to4_impl<true, false, false>(wb, sb, bb, arena, p, row, lane);
    }
}

// ---- BF16 linear unaligned (2 output rows/SIMD, packed_uchar4, zero over-read) ----
// Grid: ((p.m + 1) / 2) * 32, Group: min(grid, 128).
// Preconditions: bits == 0, dtype == 2 (BF16), n % 8 == 0. Safe for ANY p.w % 16.

kernel void mk_nemo_bf16_linear_2x1_unaligned(device const uchar *wb [[buffer(0)]],
                                              device float *arena [[buffer(1)]],
                                              constant MK &p [[buffer(8)]],
                                              uint gid [[thread_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint k_steps = p.n >> 3u;
    const ulong row_bytes = ulong(p.n) * 2ul;
    const ulong rw0 = p.w + ulong(col0) * row_bytes;
    const ulong rw1 = p.w + ulong(min(col0 + 1u, p.m - 1u)) * row_bytes;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint t = 0u; t < p.rows; ++t) {
        const uint row = p.row0 + t;
        device const float *xp = arena + p.x + ulong(row) * p.xs;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint k = lane; k < k_steps; k += 32u) {
            float4 a0 = nemo_oq_load_f4(xp + k * 8u);
            float4 a1 = nemo_oq_load_f4(xp + k * 8u + 4u);
            if (round_in) {
                a0 = float4(mk_bf16(a0.x), mk_bf16(a0.y), mk_bf16(a0.z), mk_bf16(a0.w));
                a1 = float4(mk_bf16(a1.x), mk_bf16(a1.y), mk_bf16(a1.z), mk_bf16(a1.w));
            }
            const ulong wk = ulong(k) * 16ul;
            acc0 = nemo_oq_bf16_fma8_pu4(wb + rw0 + wk, a0, a1, acc0);
            acc1 = nemo_oq_bf16_fma8_pu4(wb + rw1 + wk, a0, a1, acc1);
        }
        const float s0 = simd_sum(acc0);
        const float s1 = simd_sum(acc1);
        if (lane == 0u) {
            device float *yp = arena + p.y + ulong(row) * p.ys;
            yp[col0] = round_out ? mk_bf16(s0) : s0;
            if (col0 + 1u < p.m) yp[col0 + 1u] = round_out ? mk_bf16(s1) : s1;
        }
    }
}
