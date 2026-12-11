// ===== Nanbeige4.3-3B custom Metal kernels: Q8_0 (oQ8e + mixed MLX-4bit), BF16 _al8, Q4 g=32 =====

// ---- Q8 affine dequant helpers (group in {32, 64, 128}, sdtype/bdtype in {0: f32, 1: f16, 2: bf16}) ----

template <bool Al16>
inline uint4 nb_q8_load16(device const uchar *p) {
    if (Al16) return *reinterpret_cast<const device uint4 *>(p);
    // packed_uchar4 executes unaligned hardware loads cleanly for any alignment without reading past p + 16.
    const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(p);
    return uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                 as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
}

inline float nb_q8_ld_sb(device const uchar *a, uint dt) {
    if (dt == 2u) {
        ushort h = as_type<ushort>(uchar2(*reinterpret_cast<const device packed_uchar2 *>(a)));
        return as_type<float>(uint(h) << 16u);
    }
    if (dt == 1u) {
        ushort h = as_type<ushort>(uchar2(*reinterpret_cast<const device packed_uchar2 *>(a)));
        return float(as_type<half>(h));
    }
    return as_type<float>(as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4 *>(a))));
}

inline void nb_q8_load_x16(device const float *xp,
                           thread float2 (&xv_ev)[4], thread float2 (&xv_od)[4], thread float &xsum) {
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float4 v = float4(*reinterpret_cast<const device packed_float4 *>(xp + i * 4u));
        xv_ev[i] = float2(v.x, v.z);
        xv_od[i] = float2(v.y, v.w);
        s0 += v.x + v.z;
        s1 += v.y + v.w;
    }
    xsum = s0 + s1;
}

inline float nb_q8_dot16(uint4 cw, thread const float2 (&xv_ev)[4], thread const float2 (&xv_od)[4]) {
    const uint w[4] = {cw.x, cw.y, cw.z, cw.w};
    float2 acc = float2(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const half2 ev = as_type<half2>((w[i] & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        const half2 od = as_type<half2>(((w[i] >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
        acc = fma(float2(ev), xv_ev[i], acc);
        acc = fma(float2(od), xv_od[i], acc);
    }
    return acc.x + acc.y;
}

// ---- Q8 decode (rows == 1, 4 output rows per SIMD) ----

template <bool Al16>
inline void nb_q8_decode_r4(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                            device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 4u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint s_esz = (p.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (p.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + p.y + ulong(p.row0) * p.ys;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint r0 = min(col0 + 0u, p.m - 1u);
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const uint r2 = min(col0 + 2u, p.m - 1u);
    const uint r3 = min(col0 + 3u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * p.n;
    const ulong rw1 = p.w + ulong(r1) * p.n;
    const ulong rw2 = p.w + ulong(r2) * p.n;
    const ulong rw3 = p.w + ulong(r3) * p.n;
    const ulong rs0 = p.s + ulong(r0) * row_groups * s_esz;
    const ulong rs1 = p.s + ulong(r1) * row_groups * s_esz;
    const ulong rs2 = p.s + ulong(r2) * row_groups * s_esz;
    const ulong rs3 = p.s + ulong(r3) * row_groups * s_esz;
    const ulong rb0 = p.b + ulong(r0) * row_groups * b_esz;
    const ulong rb1 = p.b + ulong(r1) * row_groups * b_esz;
    const ulong rb2 = p.b + ulong(r2) * row_groups * b_esz;
    const ulong rb3 = p.b + ulong(r3) * row_groups * b_esz;

    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 xv_ev[4], xv_od[4];
        float xsum;
        nb_q8_load_x16(x_base + seg * 16u, xv_ev, xv_od, xsum);
        const ulong wk = ulong(seg) * 16ul;
        const ulong gs = ulong(seg / seg_group) * s_esz;
        const ulong gb = ulong(seg / seg_group) * b_esz;

        acc[0] = fma(nb_q8_ld_sb(sb + rs0 + gs, p.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw0 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(bb + rb0 + gb, p.bdtype), acc[0]));
        acc[1] = fma(nb_q8_ld_sb(sb + rs1 + gs, p.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw1 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(bb + rb1 + gb, p.bdtype), acc[1]));
        acc[2] = fma(nb_q8_ld_sb(sb + rs2 + gs, p.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw2 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(bb + rb2 + gb, p.bdtype), acc[2]));
        acc[3] = fma(nb_q8_ld_sb(sb + rs3 + gs, p.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw3 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(bb + rb3 + gb, p.bdtype), acc[3]));
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < p.m) y_base[col0 + r] = round_out ? mk_bf16(sum) : sum;
    }
}

kernel void mk_linear_q8_r4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                            device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                            constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_decode_r4<false>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_linear_q8_r4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                 device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                 constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_decode_r4<true>(wb, sb, bb, arena, p, gid / 32u, lane);
}

// ---- Q8 small-M split-K decode (1 output row per 128-thread TG, 4 SIMDs along K) ----

template <bool Al16>
inline void nb_q8_decode_r1_sk4(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, constant MK &p, uint col, uint simd, uint lane,
                                threadgroup float *partial) {
    if (col >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint s_esz = (p.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (p.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + p.y + ulong(p.row0) * p.ys;

    const ulong rw = p.w + ulong(col) * p.n;
    const ulong rs = p.s + ulong(col) * row_groups * s_esz;
    const ulong rb = p.b + ulong(col) * row_groups * b_esz;

    float acc = 0.0f;
    for (uint seg = simd * 32u + lane; seg < segs; seg += 128u) {
        float2 xv_ev[4], xv_od[4];
        float xsum;
        nb_q8_load_x16(x_base + seg * 16u, xv_ev, xv_od, xsum);
        const uint g = seg / seg_group;
        const float s = nb_q8_ld_sb(sb + rs + ulong(g) * s_esz, p.sdtype);
        const float b = nb_q8_ld_sb(bb + rb + ulong(g) * b_esz, p.bdtype);
        acc = fma(s, nb_q8_dot16(nb_q8_load16<Al16>(wb + rw + ulong(seg) * 16ul), xv_ev, xv_od), fma(xsum, b, acc));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        const float tot = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        y_base[col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(tot) : tot;
    }
}

kernel void mk_linear_q8_r1_sk4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    nb_q8_decode_r1_sk4<false>(wb, sb, bb, arena, p, tgid, simd, lane, partial);
}

kernel void mk_linear_q8_r1_sk4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    nb_q8_decode_r1_sk4<true>(wb, sb, bb, arena, p, tgid, simd, lane, partial);
}

// ---- Q8 fused multi-projection decode (rows == 1, 4 output rows per SIMD) ----

template <bool Al16>
inline void nb_q8_multi_r4(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = simd;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 3u) / 4u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    const uint col0 = local * 4u;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint s_esz = (mat.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (mat.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + mat.y + ulong(p.row0) * mat.ys;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint r0 = min(col0 + 0u, mat.m - 1u);
    const uint r1 = min(col0 + 1u, mat.m - 1u);
    const uint r2 = min(col0 + 2u, mat.m - 1u);
    const uint r3 = min(col0 + 3u, mat.m - 1u);
    const ulong rw0 = mat.w + ulong(r0) * p.n;
    const ulong rw1 = mat.w + ulong(r1) * p.n;
    const ulong rw2 = mat.w + ulong(r2) * p.n;
    const ulong rw3 = mat.w + ulong(r3) * p.n;
    const ulong rs0 = mat.s + ulong(r0) * row_groups * s_esz;
    const ulong rs1 = mat.s + ulong(r1) * row_groups * s_esz;
    const ulong rs2 = mat.s + ulong(r2) * row_groups * s_esz;
    const ulong rs3 = mat.s + ulong(r3) * row_groups * s_esz;
    const ulong rb0 = mat.b + ulong(r0) * row_groups * b_esz;
    const ulong rb1 = mat.b + ulong(r1) * row_groups * b_esz;
    const ulong rb2 = mat.b + ulong(r2) * row_groups * b_esz;
    const ulong rb3 = mat.b + ulong(r3) * row_groups * b_esz;

    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 xv_ev[4], xv_od[4];
        float xsum;
        nb_q8_load_x16(x_base + seg * 16u, xv_ev, xv_od, xsum);
        const ulong wk = ulong(seg) * 16ul;
        const ulong gs = ulong(seg / seg_group) * s_esz;
        const ulong gb = ulong(seg / seg_group) * b_esz;

        acc[0] = fma(nb_q8_ld_sb(wb + rs0 + gs, mat.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw0 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(wb + rb0 + gb, mat.bdtype), acc[0]));
        acc[1] = fma(nb_q8_ld_sb(wb + rs1 + gs, mat.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw1 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(wb + rb1 + gb, mat.bdtype), acc[1]));
        acc[2] = fma(nb_q8_ld_sb(wb + rs2 + gs, mat.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw2 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(wb + rb2 + gb, mat.bdtype), acc[2]));
        acc[3] = fma(nb_q8_ld_sb(wb + rs3 + gs, mat.sdtype), nb_q8_dot16(nb_q8_load16<Al16>(wb + rw3 + wk), xv_ev, xv_od),
                     fma(xsum, nb_q8_ld_sb(wb + rb3 + gb, mat.bdtype), acc[3]));
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < mat.m) y_base[col0 + r] = round_out ? mk_bf16(sum) : sum;
    }
}

kernel void mk_multi_q8_r4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                           constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_multi_r4<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_multi_q8_r4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_multi_r4<true>(wb, arena, x, gid / 32u, lane);
}

// ---- Q8 fused GLU decode (rows == 1, 4 output rows per SIMD) ----

template <bool Al16>
inline void nb_q8_glu_r4(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col0 = simd * 4u;
    if (col0 >= m0.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint gs_esz = (m0.sdtype == 0u) ? 4u : 2u;
    const uint gb_esz = (m0.bdtype == 0u) ? 4u : 2u;
    const uint us_esz = (m1.sdtype == 0u) ? 4u : 2u;
    const uint ub_esz = (m1.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + p.y + ulong(p.row0) * p.ys;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 xv_ev[4], xv_od[4];
        float xsum;
        nb_q8_load_x16(x_base + seg * 16u, xv_ev, xv_od, xsum);
        const ulong wk = ulong(seg) * 16ul;
        const uint g = seg / seg_group;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = min(col0 + r, m0.m - 1u);
            const ulong rw_off = ulong(row) * p.n + wk;
            const ulong gr_off = ulong(row) * row_groups + g;
            const float gs = nb_q8_ld_sb(wb + m0.s + gr_off * gs_esz, m0.sdtype);
            const float gb = nb_q8_ld_sb(wb + m0.b + gr_off * gb_esz, m0.bdtype);
            const float us = nb_q8_ld_sb(wb + m1.s + gr_off * us_esz, m1.sdtype);
            const float ub = nb_q8_ld_sb(wb + m1.b + gr_off * ub_esz, m1.bdtype);
            ga[r] = fma(gs, nb_q8_dot16(nb_q8_load16<Al16>(wb + m0.w + rw_off), xv_ev, xv_od), fma(xsum, gb, ga[r]));
            ua[r] = fma(us, nb_q8_dot16(nb_q8_load16<Al16>(wb + m1.w + rw_off), xv_ev, xv_od), fma(xsum, ub, ua[r]));
        }
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float va = mk_act(simd_sum(ga[r]), x.act_a);
        const float vb = mk_act(simd_sum(ua[r]), x.act_b);
        const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
        if (lane == 0u && col0 + r < m0.m) y_base[col0 + r] = round_out ? mk_bf16(out) : out;
    }
}

kernel void mk_glu_q8_r4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                         constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_glu_r4<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_glu_q8_r4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_glu_r4<true>(wb, arena, x, gid / 32u, lane);
}

// ---- Q8 verify linear (rows <= 8 reused across 1 weight load per 2 output rows per SIMD) ----

template <bool Al16>
inline void nb_q8_verify_r2(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                            device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint s_esz = (p.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (p.bdtype == 0u) ? 4u : 2u;
    const uint r0 = min(col0 + 0u, p.m - 1u);
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * p.n;
    const ulong rw1 = p.w + ulong(r1) * p.n;
    const ulong rs0 = p.s + ulong(r0) * row_groups * s_esz;
    const ulong rs1 = p.s + ulong(r1) * row_groups * s_esz;
    const ulong rb0 = p.b + ulong(r0) * row_groups * b_esz;
    const ulong rb1 = p.b + ulong(r1) * row_groups * b_esz;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint t0 = 0u; t0 < p.rows; t0 += 8u) {
        const uint cnt = min(8u, p.rows - t0);
        float acc[8][2];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

        for (uint seg = lane; seg < segs; seg += 32u) {
            const ulong wk = ulong(seg) * 16ul;
            const ulong gs = ulong(seg / seg_group) * s_esz;
            const ulong gb = ulong(seg / seg_group) * b_esz;
            const uint4 w0 = nb_q8_load16<Al16>(wb + rw0 + wk);
            const uint4 w1 = nb_q8_load16<Al16>(wb + rw1 + wk);
            const float s0 = nb_q8_ld_sb(sb + rs0 + gs, p.sdtype);
            const float b0 = nb_q8_ld_sb(bb + rb0 + gb, p.bdtype);
            const float s1 = nb_q8_ld_sb(sb + rs1 + gs, p.sdtype);
            const float b1 = nb_q8_ld_sb(bb + rb1 + gb, p.bdtype);
            for (uint t = 0u; t < cnt; ++t) {
                float2 xv_ev[4], xv_od[4];
                float xsum;
                nb_q8_load_x16(arena + p.x + ulong(p.row0 + t0 + t) * p.xs + seg * 16u, xv_ev, xv_od, xsum);
                acc[t][0] = fma(s0, nb_q8_dot16(w0, xv_ev, xv_od), fma(xsum, b0, acc[t][0]));
                acc[t][1] = fma(s1, nb_q8_dot16(w1, xv_ev, xv_od), fma(xsum, b1, acc[t][1]));
            }
        }
        for (uint t = 0u; t < cnt; ++t) {
            device float *yp = arena + p.y + ulong(p.row0 + t0 + t) * p.ys;
            const float v0 = simd_sum(acc[t][0]);
            const float v1 = simd_sum(acc[t][1]);
            if (lane == 0u) {
                yp[col0] = round_out ? mk_bf16(v0) : v0;
                if (col0 + 1u < p.m) yp[col0 + 1u] = round_out ? mk_bf16(v1) : v1;
            }
        }
    }
}

kernel void mk_linear_q8_verify_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                   constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_verify_r2<false>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_linear_q8_verify_r2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_verify_r2<true>(wb, sb, bb, arena, p, gid / 32u, lane);
}

// ---- Q8 verify fused GLU (rows <= 8, 2 output cols per SIMD) ----

template <bool Al16>
inline void nb_q8_glu_verify_r2(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col0 = simd * 2u;
    if (col0 >= m0.m || p.rows == 0u) return;
    const uint segs = p.n >> 4u;
    const uint row_groups = p.n / p.group;
    const uint seg_group = p.group >> 4u;
    const uint gs_esz = (m0.sdtype == 0u) ? 4u : 2u;
    const uint gb_esz = (m0.bdtype == 0u) ? 4u : 2u;
    const uint us_esz = (m1.sdtype == 0u) ? 4u : 2u;
    const uint ub_esz = (m1.bdtype == 0u) ? 4u : 2u;
    const uint r0 = min(col0 + 0u, m0.m - 1u);
    const uint r1 = min(col0 + 1u, m0.m - 1u);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint t0 = 0u; t0 < p.rows; t0 += 8u) {
        const uint cnt = min(8u, p.rows - t0);
        float ga[8][2], ua[8][2];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) { ga[t][0] = 0.0f; ga[t][1] = 0.0f; ua[t][0] = 0.0f; ua[t][1] = 0.0f; }

        for (uint seg = lane; seg < segs; seg += 32u) {
            const ulong wk = ulong(seg) * 16ul;
            const uint g = seg / seg_group;
            const uint4 gw0 = nb_q8_load16<Al16>(wb + m0.w + ulong(r0) * p.n + wk);
            const uint4 gw1 = nb_q8_load16<Al16>(wb + m0.w + ulong(r1) * p.n + wk);
            const uint4 uw0 = nb_q8_load16<Al16>(wb + m1.w + ulong(r0) * p.n + wk);
            const uint4 uw1 = nb_q8_load16<Al16>(wb + m1.w + ulong(r1) * p.n + wk);
            const ulong g0 = ulong(r0) * row_groups + g;
            const ulong g1 = ulong(r1) * row_groups + g;
            const float gs0 = nb_q8_ld_sb(wb + m0.s + g0 * gs_esz, m0.sdtype);
            const float gb0 = nb_q8_ld_sb(wb + m0.b + g0 * gb_esz, m0.bdtype);
            const float gs1 = nb_q8_ld_sb(wb + m0.s + g1 * gs_esz, m0.sdtype);
            const float gb1 = nb_q8_ld_sb(wb + m0.b + g1 * gb_esz, m0.bdtype);
            const float us0 = nb_q8_ld_sb(wb + m1.s + g0 * us_esz, m1.sdtype);
            const float ub0 = nb_q8_ld_sb(wb + m1.b + g0 * ub_esz, m1.bdtype);
            const float us1 = nb_q8_ld_sb(wb + m1.s + g1 * us_esz, m1.sdtype);
            const float ub1 = nb_q8_ld_sb(wb + m1.b + g1 * ub_esz, m1.bdtype);
            for (uint t = 0u; t < cnt; ++t) {
                float2 xv_ev[4], xv_od[4];
                float xsum;
                nb_q8_load_x16(arena + p.x + ulong(p.row0 + t0 + t) * p.xs + seg * 16u, xv_ev, xv_od, xsum);
                ga[t][0] = fma(gs0, nb_q8_dot16(gw0, xv_ev, xv_od), fma(xsum, gb0, ga[t][0]));
                ga[t][1] = fma(gs1, nb_q8_dot16(gw1, xv_ev, xv_od), fma(xsum, gb1, ga[t][1]));
                ua[t][0] = fma(us0, nb_q8_dot16(uw0, xv_ev, xv_od), fma(xsum, ub0, ua[t][0]));
                ua[t][1] = fma(us1, nb_q8_dot16(uw1, xv_ev, xv_od), fma(xsum, ub1, ua[t][1]));
            }
        }
        for (uint t = 0u; t < cnt; ++t) {
            device float *yp = arena + p.y + ulong(p.row0 + t0 + t) * p.ys;
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const float va = mk_act(simd_sum(ga[t][r]), x.act_a);
                const float vb = mk_act(simd_sum(ua[t][r]), x.act_b);
                const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
                if (lane == 0u && col0 + r < m0.m) yp[col0 + r] = round_out ? mk_bf16(out) : out;
            }
        }
    }
}

kernel void mk_glu_q8_verify_r2(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_glu_verify_r2<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_glu_q8_verify_r2_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    nb_q8_glu_verify_r2<true>(wb, arena, x, gid / 32u, lane);
}

// ---- Q8 prefill MMA kernels (simdgroup_float8x8, double-buffered dequantized B in TG memory) ----
// BK = 64, BN = 16, TG = 64 * NMAT threads (NMAT=1 -> NSIMD=2, BM=32/64; NMAT=2 -> NSIMD=4, BM=32).
// Every thread dequantizes exactly 1 unit of 16 weights per K block -> zero branches in fetch/store.

template <uint BM, uint NMAT, bool Al16>
inline void nb_q8_prefill_mm(thread simdgroup_float8x8 (&C)[NMAT][BM / (8u * ((NMAT == 2u) ? 4u : 2u))][2],
                             device const float *xr, uint xs, uint M, uint K, uint N, uint group,
                             device const uchar *wb, device const uchar *sb, device const uchar *bb,
                             thread const ulong (&wo)[NMAT], thread const ulong (&so)[NMAT], thread const ulong (&bo)[NMAT],
                             thread const uint (&sdt)[NMAT], thread const uint (&bdt)[NMAT],
                             uint y_row, uint y_col, uint lid, uint simd, uint lane, threadgroup float *Ws) {
    constexpr uint BK = 64u;
    constexpr uint BN = 16u;
    constexpr uint LDW = BK + 4u; // 68: padded to avoid bank conflicts while staying 16B aligned
    constexpr uint WTILE = BN * LDW;
    constexpr uint NSIMD = (NMAT == 2u) ? 4u : 2u;
    constexpr uint RI = BM / (8u * NSIMD);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    #pragma unroll
    for (uint m = 0u; m < NMAT; ++m) for (uint i = 0u; i < RI; ++i) for (uint j = 0u; j < 2u; ++j)
        C[m][i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[RI];
    #pragma unroll
    for (uint i = 0u; i < RI; ++i)
        xa[i] = xr + ulong(min(y_row + 8u * simd + (8u * NSIMD) * i + sm, M - 1u)) * xs + sn;

    const uint mat = (NMAT == 1u) ? 0u : (lid >> 6u);
    const uint cc = lid & 63u;
    const uint row_loc = cc >> 2u;       // 0..15
    const uint col_loc = (cc & 3u) * 16u; // 0, 16, 32, 48
    const uint o = min(y_col + row_loc, N - 1u);
    const uint s_esz = (sdt[mat] == 0u) ? 4u : 2u;
    const uint b_esz = (bdt[mat] == 0u) ? 4u : 2u;
    device const uchar *wp = wb + wo[mat] + ulong(o) * K + col_loc;
    device const uchar *sp = sb + so[mat] + ulong(o) * (K / group) * s_esz;
    device const uchar *bp = bb + bo[mat] + ulong(o) * (K / group) * b_esz;

    uint4 cw = uint4(0u);
    float sv = 0.0f, bv = 0.0f;
    auto fetch = [&](uint k0) {
        cw = nb_q8_load16<Al16>(wp + k0);
        const uint g = (k0 + col_loc) / group;
        sv = nb_q8_ld_sb(sp + ulong(g) * s_esz, sdt[mat]);
        bv = nb_q8_ld_sb(bp + ulong(g) * b_esz, bdt[mat]);
    };
    auto store = [&](threadgroup float *wt) {
        threadgroup float *d = wt + mat * WTILE + row_loc * LDW + col_loc;
        const uint ww[4] = {cw.x, cw.y, cw.z, cw.w};
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const half2 ev = as_type<half2>((ww[q] & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
            const half2 od = as_type<half2>(((ww[q] >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
            ((threadgroup float4 *)d)[q] = fma(float4(ev.x, od.x, ev.y, od.y), sv, bv);
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * NMAT * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[RI], B[NMAT][2];
            #pragma unroll
            for (uint i = 0u; i < RI; ++i) {
                const float2 v = float2(*reinterpret_cast<const device packed_float2 *>(xa[i] + k0 + kk));
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            #pragma unroll
            for (uint m = 0u; m < NMAT; ++m) for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *tp = wt + m * WTILE + (8u * j + sn) * LDW + kk + sm;
                B[m][j].thread_elements()[0] = tp[0];
                B[m][j].thread_elements()[1] = tp[LDW];
            }
            #pragma unroll
            for (uint m = 0u; m < NMAT; ++m) for (uint i = 0u; i < RI; ++i) for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(C[m][i][j], A[i], B[m][j], C[m][i][j]);
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * NMAT * WTILE);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }
}

template <uint BM, bool Al16>
inline void nb_q8_prefill_single(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                 device float *arena, constant MK &p,
                                 uint tgid, uint simd, uint lane, uint lid, threadgroup float *Ws) {
    constexpr uint NSIMD = 2u;
    constexpr uint RI = BM / 16u;
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint y_col = (tgid % n_tiles) * 16u;
    const uint y_row = (tgid / n_tiles) * BM;
    if (y_row >= p.rows || y_col >= p.m || p.n == 0u) return;

    const ulong wo[1] = {p.w}, so[1] = {p.s}, bo[1] = {p.b};
    const uint sdt[1] = {p.sdtype}, bdt[1] = {p.bdtype};
    simdgroup_float8x8 C[1][RI][2];
    nb_q8_prefill_mm<BM, 1u, Al16>(C, arena + p.x + ulong(p.row0) * p.xs, p.xs, p.rows, p.n, p.m, p.group,
                                   wb, sb, bb, wo, so, bo, sdt, bdt, y_row, y_col, lid, simd, lane, Ws);

    device float *y = arena + p.y + ulong(p.row0) * p.ys;
    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint i = 0u; i < RI; ++i) for (uint j = 0u; j < 2u; ++j) {
        const uint t = y_row + 8u * simd + (8u * NSIMD) * i + sm;
        const uint o = y_col + 8u * j + sn;
        if (t >= p.rows) continue;
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) if (o + e < p.m) {
            const float val = C[0][i][j].thread_elements()[e];
            y[ulong(t) * p.ys + o + e] = round_out ? mk_bf16(val) : val;
        }
    }
}

kernel void mk_q8_prefill_mma_32x16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_single<32u, false>(wb, sb, bb, arena, p, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_mma_32x16_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                         constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_single<32u, true>(wb, sb, bb, arena, p, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_mma_64x16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_single<64u, false>(wb, sb, bb, arena, p, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_mma_64x16_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                         constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_single<64u, true>(wb, sb, bb, arena, p, tgid, simd, lane, lid, Ws);
}

template <uint BM, bool Al16>
inline void nb_q8_prefill_multi(device const uchar *wb, device float *arena, constant MKX &x,
                                uint tgid, uint simd, uint lane, uint lid, threadgroup float *Ws) {
    constexpr uint NSIMD = 2u;
    constexpr uint RI = BM / 16u;
    const uint m_tiles = (x.p.rows + BM - 1u) / BM;
    uint t = tgid, k = 0u;
    for (; k < x.count; ++k) {
        const uint nt = ((x.mat[k].m + 15u) / 16u) * m_tiles;
        if (t < nt) break;
        t -= nt;
    }
    if (k >= x.count || x.p.rows == 0u || x.p.n == 0u) return;
    const uint N = x.mat[k].m, n_tiles = (N + 15u) / 16u;
    const uint y_col = (t % n_tiles) * 16u;
    const uint y_row = (t / n_tiles) * BM;
    const ulong wo[1] = {x.mat[k].w}, so[1] = {x.mat[k].s}, bo[1] = {x.mat[k].b};
    const uint sdt[1] = {x.mat[k].sdtype}, bdt[1] = {x.mat[k].bdtype};
    simdgroup_float8x8 C[1][RI][2];
    nb_q8_prefill_mm<BM, 1u, Al16>(C, arena + x.p.x + ulong(x.p.row0) * x.p.xs, x.p.xs, x.p.rows, x.p.n, N, x.p.group,
                                   wb, wb, wb, wo, so, bo, sdt, bdt, y_row, y_col, lid, simd, lane, Ws);

    device float *y = arena + x.mat[k].y + ulong(x.p.row0) * x.mat[k].ys;
    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool round_out = (x.p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint i = 0u; i < RI; ++i) for (uint j = 0u; j < 2u; ++j) {
        const uint row_t = y_row + 8u * simd + (8u * NSIMD) * i + sm;
        const uint o = y_col + 8u * j + sn;
        if (row_t >= x.p.rows) continue;
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) if (o + e < N) {
            const float val = C[0][i][j].thread_elements()[e];
            y[ulong(row_t) * x.mat[k].ys + o + e] = round_out ? mk_bf16(val) : val;
        }
    }
}

kernel void mk_q8_prefill_multi_32x16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                      uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_multi<32u, false>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_multi_32x16_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                           uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_multi<32u, true>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_multi_64x16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                      uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_multi<64u, false>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_multi_64x16_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                           uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 16 * 68];
    nb_q8_prefill_multi<64u, true>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

template <uint BM, bool Al16>
inline void nb_q8_prefill_glu(device const uchar *wb, device float *arena, constant MKX &x,
                              uint tgid, uint simd, uint lane, uint lid, threadgroup float *Ws) {
    constexpr uint NSIMD = 4u;
    constexpr uint RI = BM / 32u;
    const uint N = x.mat[0].m, M = x.p.rows;
    const uint n_tiles = (N + 15u) / 16u;
    const uint y_col = (tgid % n_tiles) * 16u;
    const uint y_row = (tgid / n_tiles) * BM;
    if (y_row >= M || y_col >= N || x.p.n == 0u) return;

    const ulong wo[2] = {x.mat[0].w, x.mat[1].w};
    const ulong so[2] = {x.mat[0].s, x.mat[1].s};
    const ulong bo[2] = {x.mat[0].b, x.mat[1].b};
    const uint sdt[2] = {x.mat[0].sdtype, x.mat[1].sdtype};
    const uint bdt[2] = {x.mat[0].bdtype, x.mat[1].bdtype};
    simdgroup_float8x8 C[2][RI][2];
    nb_q8_prefill_mm<BM, 2u, Al16>(C, arena + x.p.x + ulong(x.p.row0) * x.p.xs, x.p.xs, M, x.p.n, N, x.p.group,
                                    wb, wb, wb, wo, so, bo, sdt, bdt, y_row, y_col, lid, simd, lane, Ws);

    device float *y = arena + x.p.y + ulong(x.p.row0) * x.p.ys;
    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const bool round_out = (x.p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint i = 0u; i < RI; ++i) {
        const uint t = y_row + 8u * simd + (8u * NSIMD) * i + sm;
        if (t >= M) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + 8u * j + sn;
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) if (o + e < N) {
                const float a = mk_act(C[0][i][j].thread_elements()[e], x.act_a);
                const float b = mk_act(C[1][i][j].thread_elements()[e], x.act_b);
                const float out = (x.kind == 0u) ? (a + b) : (a * b);
                y[ulong(t) * x.p.ys + o + e] = round_out ? mk_bf16(out) : out;
            }
        }
    }
}

kernel void mk_q8_prefill_glu_32x16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 2 * 16 * 68];
    nb_q8_prefill_glu<32u, false>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_glu_32x16_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 2 * 16 * 68];
    nb_q8_prefill_glu<32u, true>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_glu_64x16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 2 * 16 * 68];
    nb_q8_prefill_glu<64u, false>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_q8_prefill_glu_64x16_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Ws[2 * 2 * 16 * 68];
    nb_q8_prefill_glu<64u, true>(wb, arena, x, tgid, simd, lane, lid, Ws);
}

// ===== BF16 dense _al8 & FP32-input verify / fused GLU / prefill kernels =====

template <bool Al16>
inline uint4 nb_bf16_load8(device const uchar *p) {
    if (Al16) return *reinterpret_cast<const device uint4 *>(p);
    const device uint2 *p2 = reinterpret_cast<const device uint2 *>(p);
    const uint2 lo = p2[0], hi = p2[1];
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

inline uint2 nb_bf16_load4(device const uchar *p) {
    return *reinterpret_cast<const device uint2 *>(p);
}

inline void nb_bf16_accum8(uint4 raw, float4 a0, float4 a1, thread float &acc) {
    const ushort4 u0(ushort(raw.x), ushort(raw.x >> 16), ushort(raw.y), ushort(raw.y >> 16));
    const ushort4 u1(ushort(raw.z), ushort(raw.z >> 16), ushort(raw.w), ushort(raw.w >> 16));
    const float4 b0 = as_type<float4>(uint4(u0) << 16);
    const float4 b1 = as_type<float4>(uint4(u1) << 16);
    acc = fma(a0.x, b0.x, fma(a0.y, b0.y, fma(a0.z, b0.z, fma(a0.w, b0.w, acc))));
    acc = fma(a1.x, b1.x, fma(a1.y, b1.y, fma(a1.z, b1.z, fma(a1.w, b1.w, acc))));
}

inline void nb_bf16_accum4(uint2 raw, float4 a, thread float &acc) {
    const ushort4 u(ushort(raw.x), ushort(raw.x >> 16), ushort(raw.y), ushort(raw.y >> 16));
    const float4 b = as_type<float4>(uint4(u) << 16);
    acc = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, acc))));
}

// Wide 8B-aligned BF16 decode matvec (`n % 256 == 0`, `w.offset % 8 == 0`, `p.x % 4 == 0`).
kernel void mk_bf16_linear_4x1_vec8_al8(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint wstride2 = p.n / 4u; // uint2 elements per row (4 bf16)
    const uint k_steps = p.n / 8u;
    device const float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    const device uint2 *w0 = reinterpret_cast<const device uint2 *>(w + p.w) + ulong(min(col0 + 0u, p.m - 1u)) * wstride2;
    const device uint2 *w1 = reinterpret_cast<const device uint2 *>(w + p.w) + ulong(min(col0 + 1u, p.m - 1u)) * wstride2;
    const device uint2 *w2 = reinterpret_cast<const device uint2 *>(w + p.w) + ulong(min(col0 + 2u, p.m - 1u)) * wstride2;
    const device uint2 *w3 = reinterpret_cast<const device uint2 *>(w + p.w) + ulong(min(col0 + 3u, p.m - 1u)) * wstride2;
    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane; k < k_steps; k += 32u) {
        const float4 a0 = xp[2u * k];
        const float4 a1 = xp[2u * k + 1u];
        const uint k2 = 2u * k;
        nb_bf16_accum8(uint4(w0[k2].x, w0[k2].y, w0[k2 + 1u].x, w0[k2 + 1u].y), a0, a1, partial[0]);
        nb_bf16_accum8(uint4(w1[k2].x, w1[k2].y, w1[k2 + 1u].x, w1[k2 + 1u].y), a0, a1, partial[1]);
        nb_bf16_accum8(uint4(w2[k2].x, w2[k2].y, w2[k2 + 1u].x, w2[k2 + 1u].y), a0, a1, partial[2]);
        nb_bf16_accum8(uint4(w3[k2].x, w3[k2].y, w3[k2 + 1u].x, w3[k2 + 1u].y), a0, a1, partial[3]);
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(partial[j]);
        if (lane == 0u && col0 + j < p.m) yp[col0 + j] = round_out ? mk_bf16(sum) : sum;
    }
}

// Wide 8B-aligned fused multi-projection BF16 decode (`n % 256 == 0`, `mat.w % 8 == 0`, `p.x % 4 == 0`).
kernel void mk_multi_bf16_4x1_vec8_al8(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 3u) / 4u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    const uint col0 = local * 4u;
    const uint wstride2 = p.n / 4u;
    const uint k_steps = p.n / 8u;
    device const float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    const device uint2 *w0 = reinterpret_cast<const device uint2 *>(w + mat.w) + ulong(min(col0 + 0u, mat.m - 1u)) * wstride2;
    const device uint2 *w1 = reinterpret_cast<const device uint2 *>(w + mat.w) + ulong(min(col0 + 1u, mat.m - 1u)) * wstride2;
    const device uint2 *w2 = reinterpret_cast<const device uint2 *>(w + mat.w) + ulong(min(col0 + 2u, mat.m - 1u)) * wstride2;
    const device uint2 *w3 = reinterpret_cast<const device uint2 *>(w + mat.w) + ulong(min(col0 + 3u, mat.m - 1u)) * wstride2;
    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane; k < k_steps; k += 32u) {
        const float4 a0 = xp[2u * k];
        const float4 a1 = xp[2u * k + 1u];
        const uint k2 = 2u * k;
        nb_bf16_accum8(uint4(w0[k2].x, w0[k2].y, w0[k2 + 1u].x, w0[k2 + 1u].y), a0, a1, partial[0]);
        nb_bf16_accum8(uint4(w1[k2].x, w1[k2].y, w1[k2 + 1u].x, w1[k2 + 1u].y), a0, a1, partial[1]);
        nb_bf16_accum8(uint4(w2[k2].x, w2[k2].y, w2[k2 + 1u].x, w2[k2 + 1u].y), a0, a1, partial[2]);
        nb_bf16_accum8(uint4(w3[k2].x, w3[k2].y, w3[k2 + 1u].x, w3[k2 + 1u].y), a0, a1, partial[3]);
    }
    const bool round_out = ((x.kind >> which) & 1u) != 0u;
    device float *yp = arena + mat.y + ulong(p.row0) * mat.ys;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(partial[j]);
        if (lane == 0u && col0 + j < mat.m) yp[col0 + j] = round_out ? mk_bf16(sum) : sum;
    }
}

// Fused BF16 GLU decode (`rows == 1`, `n % 128 == 0`, `m0/m1.w % 8 == 0`, `p.x % 4 == 0`).
template <bool Al16>
inline void nb_glu_bf16_4x1_vec8(device const uchar *w0, device const uchar *w1, device float *arena,
                                 constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col0 = simd * 4u;
    if (col0 >= m0.m || p.rows == 0u) return;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (Al16 && (p.n & 255u) == 0u) {
        const uint k_steps = p.n / 8u;
        const device uint4 *gw0 = reinterpret_cast<const device uint4 *>(w0 + m0.w) + ulong(min(col0 + 0u, m0.m - 1u)) * k_steps;
        const device uint4 *gw1 = reinterpret_cast<const device uint4 *>(w0 + m0.w) + ulong(min(col0 + 1u, m0.m - 1u)) * k_steps;
        const device uint4 *gw2 = reinterpret_cast<const device uint4 *>(w0 + m0.w) + ulong(min(col0 + 2u, m0.m - 1u)) * k_steps;
        const device uint4 *gw3 = reinterpret_cast<const device uint4 *>(w0 + m0.w) + ulong(min(col0 + 3u, m0.m - 1u)) * k_steps;
        const device uint4 *uw0 = reinterpret_cast<const device uint4 *>(w1 + m1.w) + ulong(min(col0 + 0u, m0.m - 1u)) * k_steps;
        const device uint4 *uw1 = reinterpret_cast<const device uint4 *>(w1 + m1.w) + ulong(min(col0 + 1u, m0.m - 1u)) * k_steps;
        const device uint4 *uw2 = reinterpret_cast<const device uint4 *>(w1 + m1.w) + ulong(min(col0 + 2u, m0.m - 1u)) * k_steps;
        const device uint4 *uw3 = reinterpret_cast<const device uint4 *>(w1 + m1.w) + ulong(min(col0 + 3u, m0.m - 1u)) * k_steps;
        for (uint k = lane; k < k_steps; k += 32u) {
            const float4 a0 = xp[2u * k];
            const float4 a1 = xp[2u * k + 1u];
            nb_bf16_accum8(gw0[k], a0, a1, ga[0]);
            nb_bf16_accum8(gw1[k], a0, a1, ga[1]);
            nb_bf16_accum8(gw2[k], a0, a1, ga[2]);
            nb_bf16_accum8(gw3[k], a0, a1, ga[3]);
            nb_bf16_accum8(uw0[k], a0, a1, ua[0]);
            nb_bf16_accum8(uw1[k], a0, a1, ua[1]);
            nb_bf16_accum8(uw2[k], a0, a1, ua[2]);
            nb_bf16_accum8(uw3[k], a0, a1, ua[3]);
        }
    } else {
        const uint k_steps = p.n / 4u;
        const device uint2 *gw0 = reinterpret_cast<const device uint2 *>(w0 + m0.w) + ulong(min(col0 + 0u, m0.m - 1u)) * k_steps;
        const device uint2 *gw1 = reinterpret_cast<const device uint2 *>(w0 + m0.w) + ulong(min(col0 + 1u, m0.m - 1u)) * k_steps;
        const device uint2 *gw2 = reinterpret_cast<const device uint2 *>(w0 + m0.w) + ulong(min(col0 + 2u, m0.m - 1u)) * k_steps;
        const device uint2 *gw3 = reinterpret_cast<const device uint2 *>(w0 + m0.w) + ulong(min(col0 + 3u, m0.m - 1u)) * k_steps;
        const device uint2 *uw0 = reinterpret_cast<const device uint2 *>(w1 + m1.w) + ulong(min(col0 + 0u, m0.m - 1u)) * k_steps;
        const device uint2 *uw1 = reinterpret_cast<const device uint2 *>(w1 + m1.w) + ulong(min(col0 + 1u, m0.m - 1u)) * k_steps;
        const device uint2 *uw2 = reinterpret_cast<const device uint2 *>(w1 + m1.w) + ulong(min(col0 + 2u, m0.m - 1u)) * k_steps;
        const device uint2 *uw3 = reinterpret_cast<const device uint2 *>(w1 + m1.w) + ulong(min(col0 + 3u, m0.m - 1u)) * k_steps;
        for (uint k = lane; k < k_steps; k += 32u) {
            const float4 a = xp[k];
            nb_bf16_accum4(gw0[k], a, ga[0]);
            nb_bf16_accum4(gw1[k], a, ga[1]);
            nb_bf16_accum4(gw2[k], a, ga[2]);
            nb_bf16_accum4(gw3[k], a, ga[3]);
            nb_bf16_accum4(uw0[k], a, ua[0]);
            nb_bf16_accum4(uw1[k], a, ua[1]);
            nb_bf16_accum4(uw2[k], a, ua[2]);
            nb_bf16_accum4(uw3[k], a, ua[3]);
        }
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float va = mk_act(simd_sum(ga[j]), x.act_a);
        const float vb = mk_act(simd_sum(ua[j]), x.act_b);
        const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
        if (lane == 0u && col0 + j < m0.m) yp[col0 + j] = round_out ? mk_bf16(out) : out;
    }
}

kernel void mk_glu_bf16_4x1_vec8(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                 device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    nb_glu_bf16_4x1_vec8<false>(w0, w1, arena, x, gid / 32u, lane);
}

kernel void mk_glu_bf16_4x1_vec8_al16(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                      device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                      uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    nb_glu_bf16_4x1_vec8<true>(w0, w1, arena, x, gid / 32u, lane);
}

// Register-resident simdgroup_float8x8 verify MMA (rows 2..8, FP32 input, % 8 == 0 safe, zero TG when S==1).
template <uint NT, uint S, bool Al16>
inline void nb_bf16_verify_dspark_fp32_core(device const uchar *wb, device float *arena, constant MK &p,
                                            uint tgid, uint simd, uint lane, threadgroup float *part) {
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    if (rows == 0u) return;
    const uint n0 = tgid * (8u * NT);
    if (n0 >= p.m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device ushort *W = reinterpret_cast<const device ushort *>(wb + p.w);
    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    simdgroup_float8x8 P[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += S * 32u) {
        uint4 wv[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            wv[t] = nb_bf16_load8<Al16>(reinterpret_cast<const device uchar *>(W + ulong(nrow[t]) * p.n + k + fn * 4u));
        }
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        if (round_in) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) { xv0[s] = mk_bf16(xv0[s]); xv1[s] = mk_bf16(xv1[s]); }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s];
            b.thread_elements()[1] = xv1[s];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                const uint packed = wv[t][s];
                simdgroup_float8x8 a;
                a.thread_elements()[0] = as_type<float>((packed & 0xffffu) << 16u);
                a.thread_elements()[1] = as_type<float>(packed & 0xffff0000u);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
    }

    if (S == 1u) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const uint col = n0 + 8u * t + fm;
            if (col < p.m) {
                if (fn < rows) {
                    const float v0 = P[t].thread_elements()[0];
                    arena[p.y + ulong(p.row0 + fn) * p.ys + col] = round_out ? mk_bf16(v0) : v0;
                }
                if (fn + 1u < rows) {
                    const float v1 = P[t].thread_elements()[1];
                    arena[p.y + ulong(p.row0 + fn + 1u) * p.ys + col] = round_out ? mk_bf16(v1) : v1;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = P[t].thread_elements()[0];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = P[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        if (round_out) v = mk_bf16(v);
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < p.m) arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = v;
    }
}

kernel void mk_bf16_verify_dspark_fp32_nt2_s4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_bf16_verify_dspark_fp32_core<2u, 4u, false>(wb, arena, p, tgid, simd, lane, part);
}

kernel void mk_bf16_verify_dspark_fp32_nt2_s4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_bf16_verify_dspark_fp32_core<2u, 4u, true>(wb, arena, p, tgid, simd, lane, part);
}

kernel void mk_bf16_verify_dspark_fp32_nt4_s1(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    nb_bf16_verify_dspark_fp32_core<4u, 1u, false>(wb, arena, p, tgid, simd, lane, nullptr);
}

kernel void mk_bf16_verify_dspark_fp32_nt4_s1_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    nb_bf16_verify_dspark_fp32_core<4u, 1u, true>(wb, arena, p, tgid, simd, lane, nullptr);
}

// Fused BF16 GLU verify MMA (rows 2..8, FP32 input, NT=1 S=4 = 128 threads, 8 cols/TG).
template <bool Al16>
inline void nb_glu_bf16_verify_dspark_fp32(device const uchar *w0, device const uchar *w1, device float *arena,
                                           constant MKX &x, uint tgid, uint simd, uint lane,
                                           threadgroup float *part_g, threadgroup float *part_u) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    if (rows == 0u) return;
    const uint n0 = tgid * 8u;
    if (n0 >= m0.m) return;

    const uint nrow = min(n0 + fm, m0.m - 1u);
    const device ushort *Wg = reinterpret_cast<const device ushort *>(w0 + m0.w);
    const device ushort *Wu = reinterpret_cast<const device ushort *>(w1 + m1.w);
    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += 128u) {
        const ulong woff = ulong(nrow) * p.n + k + fn * 4u;
        const uint4 wgv = nb_bf16_load8<Al16>(reinterpret_cast<const device uchar *>(Wg + woff));
        const uint4 wuv = nb_bf16_load8<Al16>(reinterpret_cast<const device uchar *>(Wu + woff));
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        if (round_in) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) { xv0[s] = mk_bf16(xv0[s]); xv1[s] = mk_bf16(xv1[s]); }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s];
            b.thread_elements()[1] = xv1[s];
            const uint pg = wgv[s], pu = wuv[s];
            simdgroup_float8x8 ag, au;
            ag.thread_elements()[0] = as_type<float>((pg & 0xffffu) << 16u);
            ag.thread_elements()[1] = as_type<float>(pg & 0xffff0000u);
            au.thread_elements()[0] = as_type<float>((pu & 0xffffu) << 16u);
            au.thread_elements()[1] = as_type<float>(pu & 0xffff0000u);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
    }

    part_g[simd * 64u + fm * 8u + fn + 0u] = Pg.thread_elements()[0];
    part_g[simd * 64u + fm * 8u + fn + 1u] = Pg.thread_elements()[1];
    part_u[simd * 64u + fm * 8u + fn + 0u] = Pu.thread_elements()[0];
    part_u[simd * 64u + fm * 8u + fn + 1u] = Pu.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd < 2u) {
        const uint i = simd * 32u + lane;
        const float vg = (part_g[i] + part_g[64u + i]) + (part_g[128u + i] + part_g[192u + i]);
        const float vu = (part_u[i] + part_u[64u + i]) + (part_u[128u + i] + part_u[192u + i]);
        const uint row_i = i & 7u;
        const uint col = n0 + (i >> 3u);
        if (row_i < rows && col < m0.m) {
            const float va = mk_act(vg, x.act_a);
            const float vb = mk_act(vu, x.act_b);
            const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
            arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = round_out ? mk_bf16(out) : out;
        }
    }
}

kernel void mk_glu_bf16_verify_dspark_fp32_nt1_s4(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                                  device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                                  uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_bf16_verify_dspark_fp32<false>(w0, w1, arena, x, tgid, simd, lane, part_g, part_u);
}

kernel void mk_glu_bf16_verify_dspark_fp32_nt1_s4_al16(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                                       device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                                       uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_bf16_verify_dspark_fp32<true>(w0, w1, arena, x, tgid, simd, lane, part_g, part_u);
}

// BF16 prefill MMA kernels for 8B-aligned weights (`p.w % 8 == 0`, `n % 32 == 0`, FP32 input).
kernel void mk_bf16_prefill_64x16_bk32_fp32_al8(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    if (y_row >= p.rows || y_col >= p.m || p.n == 0u) return;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 2u; ++j)
        C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + 8u * simd + 16u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const device uint2 *wp = reinterpret_cast<const device uint2 *>(wb + p.w + (ulong(o_safe) * p.n + col_u) * 2ul);
    uint4 cw = uint4(0u);
    auto fetch = [&](uint k0) {
        const uint k2 = k0 / 4u;
        const uint2 lo = wp[k2], hi = wp[k2 + 1u];
        cw = uint4(lo.x, lo.y, hi.x, hi.y);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[4], B[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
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
            for (uint i = 0u; i < 4u; ++i) for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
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
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_bf16_prefill_16x16_bk32_fp32_al8(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 16u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    if (y_row >= p.rows || y_col >= p.m || p.n == 0u) return;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j)
        C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + 8u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint row_u = lane >> 1u, col_u = (lane & 1u) * 16u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const device uint2 *wp = reinterpret_cast<const device uint2 *>(wb + p.w + (ulong(o_safe) * p.n + col_u) * 2ul);
    uint4 cw0 = uint4(0u), cw1 = uint4(0u);
    auto fetch = [&](uint k0) {
        const uint k2 = k0 / 4u;
        const uint2 a = wp[k2], b = wp[k2 + 1u], c = wp[k2 + 2u], d = wp[k2 + 3u];
        cw0 = uint4(a.x, a.y, b.x, b.y);
        cw1 = uint4(c.x, c.y, d.x, d.y);
    };
    auto store = [&](uint b) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        dst[0] = float4(as_type<float>((cw0.x & 0xffffu) << 16u), as_type<float>(cw0.x & 0xffff0000u),
                        as_type<float>((cw0.y & 0xffffu) << 16u), as_type<float>(cw0.y & 0xffff0000u));
        dst[1] = float4(as_type<float>((cw0.z & 0xffffu) << 16u), as_type<float>(cw0.z & 0xffff0000u),
                        as_type<float>((cw0.w & 0xffffu) << 16u), as_type<float>(cw0.w & 0xffff0000u));
        dst[2] = float4(as_type<float>((cw1.x & 0xffffu) << 16u), as_type<float>(cw1.x & 0xffff0000u),
                        as_type<float>((cw1.y & 0xffffu) << 16u), as_type<float>(cw1.y & 0xffff0000u));
        dst[3] = float4(as_type<float>((cw1.z & 0xffffu) << 16u), as_type<float>(cw1.z & 0xffff0000u),
                        as_type<float>((cw1.w & 0xffffu) << 16u), as_type<float>(cw1.w & 0xffff0000u));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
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
            for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint t = y_row + 8u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + 8u * j + sn;
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

// Fused BF16 GLU prefill MMA (`BM=32, BN=16, BK=32`, 128 threads = 4 SIMDs, `n % 32 == 0`, `w.off % 8 == 0`, `x.off % 2 == 0`).
template <bool Al16>
inline void nb_glu_bf16_prefill_32x16(device const uchar *w0, device const uchar *w1, device float *arena,
                                      constant MKX &x, uint tgid, uint simd, uint lane, uint lid, threadgroup float *Ws) {
    constexpr uint BM = 32u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    const uint N = x.mat[0].m, M = x.p.rows, K = x.p.n;
    const uint n_tiles = (N + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN;
    const uint y_row = (tgid / n_tiles) * BM;
    if (y_row >= M || y_col >= N || K == 0u) return;

    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint m = 0u; m < 2u; ++m) for (uint j = 0u; j < 2u; ++j)
        C[m][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa = arena + x.p.x + ulong(x.p.row0 + min(y_row + 8u * simd + sm, M - 1u)) * x.p.xs + sn;
    const uint mat = lid >> 6u;
    const uint cc = lid & 63u;
    const uint row_u = cc >> 2u;
    const uint col_u = (cc & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, N - 1u);
    const device uchar *wb_m = (mat == 0u) ? w0 : w1;
    const ulong w_off = (mat == 0u ? x.mat[0].w : x.mat[1].w) + (ulong(o_safe) * K + col_u) * 2ul;

    uint4 cw = uint4(0u);
    auto fetch = [&](uint k0) { cw = nb_bf16_load8<Al16>(wb_m + w_off + ulong(k0) * 2ul); };
    auto store = [&](threadgroup float *wt) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(wt + mat * WTILE + row_u * LDW + col_u);
        dst[0] = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                        as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        dst[1] = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                        as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * 2u * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A, B[2][2];
            const float2 v = float2(*reinterpret_cast<const device packed_float2 *>(xa + k0 + kk));
            A.thread_elements()[0] = v.x;
            A.thread_elements()[1] = v.y;
            #pragma unroll
            for (uint m = 0u; m < 2u; ++m) for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *pt = wt + m * WTILE + (8u * j + sn) * LDW + kk + sm;
                B[m][j].thread_elements()[0] = pt[0];
                B[m][j].thread_elements()[1] = pt[LDW];
            }
            #pragma unroll
            for (uint m = 0u; m < 2u; ++m) for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(C[m][j], A, B[m][j], C[m][j]);
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * 2u * WTILE);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    const uint t = y_row + 8u * simd + sm;
    if (t >= M) return;
    device float *y = arena + x.p.y + ulong(x.p.row0 + t) * x.p.ys;
    const bool round_out = (x.p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint o = y_col + 8u * j + sn;
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) if (o + e < N) {
            const float a = mk_act(C[0][j].thread_elements()[e], x.act_a);
            const float b = mk_act(C[1][j].thread_elements()[e], x.act_b);
            const float out = (x.kind == 0u) ? (a + b) : (a * b);
            y[o + e] = round_out ? mk_bf16(out) : out;
        }
    }
}

kernel void mk_glu_bf16_prefill_32x16_bk32_fp32(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                                device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                                uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 2u * 16u * 36u];
    nb_glu_bf16_prefill_32x16<false>(w0, w1, arena, x, tgid, simd, lane, lid, Ws);
}

kernel void mk_glu_bf16_prefill_32x16_bk32_fp32_al16(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                                                     device float *arena [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                                     uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 2u * 16u * 36u];
    nb_glu_bf16_prefill_32x16<true>(w0, w1, arena, x, tgid, simd, lane, lid, Ws);
}

// ===== Affine Q4 g=32 decode & verify kernels (1 uint4 = 32 weights = 1 scale/bias group) =====

template <bool Al16>
inline void nb_q4_g32_decode_r4(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 4u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 5u;
    const uint row_wb = p.n >> 1u;
    const uint s_esz = (p.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (p.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + p.y + ulong(p.row0) * p.ys;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint r0 = min(col0 + 0u, p.m - 1u);
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const uint r2 = min(col0 + 2u, p.m - 1u);
    const uint r3 = min(col0 + 3u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * row_wb;
    const ulong rw1 = p.w + ulong(r1) * row_wb;
    const ulong rw2 = p.w + ulong(r2) * row_wb;
    const ulong rw3 = p.w + ulong(r3) * row_wb;
    const ulong rs0 = p.s + ulong(r0) * segs * s_esz;
    const ulong rs1 = p.s + ulong(r1) * segs * s_esz;
    const ulong rs2 = p.s + ulong(r2) * segs * s_esz;
    const ulong rs3 = p.s + ulong(r3) * segs * s_esz;
    const ulong rb0 = p.b + ulong(r0) * segs * b_esz;
    const ulong rb1 = p.b + ulong(r1) * segs * b_esz;
    const ulong rb2 = p.b + ulong(r2) * segs * b_esz;
    const ulong rb3 = p.b + ulong(r3) * segs * b_esz;

    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + seg * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(seg) * 16ul;
        const ulong gs = ulong(seg) * s_esz;
        const ulong gb = ulong(seg) * b_esz;
        acc[0] = fma(nb_q8_ld_sb(sb + rs0 + gs, p.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw0 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(bb + rb0 + gb, p.bdtype), acc[0]));
        acc[1] = fma(nb_q8_ld_sb(sb + rs1 + gs, p.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw1 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(bb + rb1 + gb, p.bdtype), acc[1]));
        acc[2] = fma(nb_q8_ld_sb(sb + rs2 + gs, p.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw2 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(bb + rb2 + gb, p.bdtype), acc[2]));
        acc[3] = fma(nb_q8_ld_sb(sb + rs3 + gs, p.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw3 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(bb + rb3 + gb, p.bdtype), acc[3]));
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < p.m) y_base[col0 + r] = round_out ? mk_bf16(sum) : sum;
    }
}

kernel void mk_linear_q4_g32_r4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_decode_r4<false>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_linear_q4_g32_r4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_decode_r4<true>(wb, sb, bb, arena, p, gid / 32u, lane);
}

template <bool Al16>
inline void nb_q4_g32_multi_r4(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = simd;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 3u) / 4u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    const uint col0 = local * 4u;
    const uint segs = p.n >> 5u;
    const uint row_wb = p.n >> 1u;
    const uint s_esz = (mat.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (mat.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + mat.y + ulong(p.row0) * mat.ys;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint r0 = min(col0 + 0u, mat.m - 1u);
    const uint r1 = min(col0 + 1u, mat.m - 1u);
    const uint r2 = min(col0 + 2u, mat.m - 1u);
    const uint r3 = min(col0 + 3u, mat.m - 1u);
    const ulong rw0 = mat.w + ulong(r0) * row_wb;
    const ulong rw1 = mat.w + ulong(r1) * row_wb;
    const ulong rw2 = mat.w + ulong(r2) * row_wb;
    const ulong rw3 = mat.w + ulong(r3) * row_wb;
    const ulong rs0 = mat.s + ulong(r0) * segs * s_esz;
    const ulong rs1 = mat.s + ulong(r1) * segs * s_esz;
    const ulong rs2 = mat.s + ulong(r2) * segs * s_esz;
    const ulong rs3 = mat.s + ulong(r3) * segs * s_esz;
    const ulong rb0 = mat.b + ulong(r0) * segs * b_esz;
    const ulong rb1 = mat.b + ulong(r1) * segs * b_esz;
    const ulong rb2 = mat.b + ulong(r2) * segs * b_esz;
    const ulong rb3 = mat.b + ulong(r3) * segs * b_esz;

    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + seg * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(seg) * 16ul;
        const ulong gs = ulong(seg) * s_esz;
        const ulong gb = ulong(seg) * b_esz;
        acc[0] = fma(nb_q8_ld_sb(wb + rs0 + gs, mat.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw0 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(wb + rb0 + gb, mat.bdtype), acc[0]));
        acc[1] = fma(nb_q8_ld_sb(wb + rs1 + gs, mat.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw1 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(wb + rb1 + gb, mat.bdtype), acc[1]));
        acc[2] = fma(nb_q8_ld_sb(wb + rs2 + gs, mat.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw2 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(wb + rb2 + gb, mat.bdtype), acc[2]));
        acc[3] = fma(nb_q8_ld_sb(wb + rs3 + gs, mat.sdtype), m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + rw3 + wk), x04, x15, x26, x37, 0.0f),
                     fma(xsum, nb_q8_ld_sb(wb + rb3 + gb, mat.bdtype), acc[3]));
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < mat.m) y_base[col0 + r] = round_out ? mk_bf16(sum) : sum;
    }
}

kernel void mk_multi_q4_g32_r4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_multi_r4<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_multi_q4_g32_r4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_multi_r4<true>(wb, arena, x, gid / 32u, lane);
}

template <bool Al16>
inline void nb_q4_g32_glu_r4(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col0 = simd * 4u;
    if (col0 >= m0.m || p.rows == 0u) return;
    const uint segs = p.n >> 5u;
    const uint row_wb = p.n >> 1u;
    const uint gs_esz = (m0.sdtype == 0u) ? 4u : 2u;
    const uint gb_esz = (m0.bdtype == 0u) ? 4u : 2u;
    const uint us_esz = (m1.sdtype == 0u) ? 4u : 2u;
    const uint ub_esz = (m1.bdtype == 0u) ? 4u : 2u;
    device const float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *y_base = arena + p.y + ulong(p.row0) * p.ys;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint seg = lane; seg < segs; seg += 32u) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + seg * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(seg) * 16ul;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = min(col0 + r, m0.m - 1u);
            const ulong rw_off = ulong(row) * row_wb + wk;
            const ulong gr_off = ulong(row) * segs + seg;
            const float gs = nb_q8_ld_sb(wb + m0.s + gr_off * gs_esz, m0.sdtype);
            const float gb = nb_q8_ld_sb(wb + m0.b + gr_off * gb_esz, m0.bdtype);
            const float us = nb_q8_ld_sb(wb + m1.s + gr_off * us_esz, m1.sdtype);
            const float ub = nb_q8_ld_sb(wb + m1.b + gr_off * ub_esz, m1.bdtype);
            ga[r] = fma(gs, m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + m0.w + rw_off), x04, x15, x26, x37, 0.0f), fma(xsum, gb, ga[r]));
            ua[r] = fma(us, m1_dot32_u4_f32(nb_q8_load16<Al16>(wb + m1.w + rw_off), x04, x15, x26, x37, 0.0f), fma(xsum, ub, ua[r]));
        }
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float va = mk_act(simd_sum(ga[r]), x.act_a);
        const float vb = mk_act(simd_sum(ua[r]), x.act_b);
        const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
        if (lane == 0u && col0 + r < m0.m) y_base[col0 + r] = round_out ? mk_bf16(out) : out;
    }
}

kernel void mk_glu_q4_g32_r4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                             constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_glu_r4<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_glu_q4_g32_r4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_glu_r4<true>(wb, arena, x, gid / 32u, lane);
}

template <bool Al16>
inline void nb_q4_g32_verify_r2(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    const uint segs = p.n >> 5u;
    const uint row_wb = p.n >> 1u;
    const uint s_esz = (p.sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (p.bdtype == 0u) ? 4u : 2u;
    const uint r0 = min(col0 + 0u, p.m - 1u);
    const uint r1 = min(col0 + 1u, p.m - 1u);
    const ulong rw0 = p.w + ulong(r0) * row_wb;
    const ulong rw1 = p.w + ulong(r1) * row_wb;
    const ulong rs0 = p.s + ulong(r0) * segs * s_esz;
    const ulong rs1 = p.s + ulong(r1) * segs * s_esz;
    const ulong rb0 = p.b + ulong(r0) * segs * b_esz;
    const ulong rb1 = p.b + ulong(r1) * segs * b_esz;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint t0 = 0u; t0 < p.rows; t0 += 8u) {
        const uint cnt = min(8u, p.rows - t0);
        float acc[8][2];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

        for (uint seg = lane; seg < segs; seg += 32u) {
            const ulong wk = ulong(seg) * 16ul;
            const ulong gs = ulong(seg) * s_esz;
            const ulong gb = ulong(seg) * b_esz;
            const uint4 w0 = nb_q8_load16<Al16>(wb + rw0 + wk);
            const uint4 w1 = nb_q8_load16<Al16>(wb + rw1 + wk);
            const float s0 = nb_q8_ld_sb(sb + rs0 + gs, p.sdtype);
            const float b0 = nb_q8_ld_sb(bb + rb0 + gb, p.bdtype);
            const float s1 = nb_q8_ld_sb(sb + rs1 + gs, p.sdtype);
            const float b1 = nb_q8_ld_sb(bb + rb1 + gb, p.bdtype);
            for (uint t = 0u; t < cnt; ++t) {
                float2 x04[4], x15[4], x26[4], x37[4];
                float xsum, bias_corr;
                m1_load_x32_f2(reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t0 + t) * p.xs + seg * 32u),
                               x04, x15, x26, x37, xsum, bias_corr);
                acc[t][0] = fma(s0, m1_dot32_u4_f32(w0, x04, x15, x26, x37, 0.0f), fma(xsum, b0, acc[t][0]));
                acc[t][1] = fma(s1, m1_dot32_u4_f32(w1, x04, x15, x26, x37, 0.0f), fma(xsum, b1, acc[t][1]));
            }
        }
        for (uint t = 0u; t < cnt; ++t) {
            device float *yp = arena + p.y + ulong(p.row0 + t0 + t) * p.ys;
            const float v0 = simd_sum(acc[t][0]);
            const float v1 = simd_sum(acc[t][1]);
            if (lane == 0u) {
                yp[col0] = round_out ? mk_bf16(v0) : v0;
                if (col0 + 1u < p.m) yp[col0 + 1u] = round_out ? mk_bf16(v1) : v1;
            }
        }
    }
}

kernel void mk_q4_g32_verify_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_verify_r2<false>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_q4_g32_verify_r2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_verify_r2<true>(wb, sb, bb, arena, p, gid / 32u, lane);
}

template <bool Al16>
inline void nb_q4_g32_glu_verify_r2(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col0 = simd * 2u;
    if (col0 >= m0.m || p.rows == 0u) return;
    const uint segs = p.n >> 5u;
    const uint row_wb = p.n >> 1u;
    const uint gs_esz = (m0.sdtype == 0u) ? 4u : 2u;
    const uint gb_esz = (m0.bdtype == 0u) ? 4u : 2u;
    const uint us_esz = (m1.sdtype == 0u) ? 4u : 2u;
    const uint ub_esz = (m1.bdtype == 0u) ? 4u : 2u;
    const uint r0 = min(col0 + 0u, m0.m - 1u);
    const uint r1 = min(col0 + 1u, m0.m - 1u);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint t0 = 0u; t0 < p.rows; t0 += 8u) {
        const uint cnt = min(8u, p.rows - t0);
        float ga[8][2], ua[8][2];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) { ga[t][0] = 0.0f; ga[t][1] = 0.0f; ua[t][0] = 0.0f; ua[t][1] = 0.0f; }

        for (uint seg = lane; seg < segs; seg += 32u) {
            const ulong wk = ulong(seg) * 16ul;
            const uint4 gw0 = nb_q8_load16<Al16>(wb + m0.w + ulong(r0) * row_wb + wk);
            const uint4 gw1 = nb_q8_load16<Al16>(wb + m0.w + ulong(r1) * row_wb + wk);
            const uint4 uw0 = nb_q8_load16<Al16>(wb + m1.w + ulong(r0) * row_wb + wk);
            const uint4 uw1 = nb_q8_load16<Al16>(wb + m1.w + ulong(r1) * row_wb + wk);
            const ulong g0 = ulong(r0) * segs + seg;
            const ulong g1 = ulong(r1) * segs + seg;
            const float gs0 = nb_q8_ld_sb(wb + m0.s + g0 * gs_esz, m0.sdtype);
            const float gb0 = nb_q8_ld_sb(wb + m0.b + g0 * gb_esz, m0.bdtype);
            const float gs1 = nb_q8_ld_sb(wb + m0.s + g1 * gs_esz, m0.sdtype);
            const float gb1 = nb_q8_ld_sb(wb + m0.b + g1 * gb_esz, m0.bdtype);
            const float us0 = nb_q8_ld_sb(wb + m1.s + g0 * us_esz, m1.sdtype);
            const float ub0 = nb_q8_ld_sb(wb + m1.b + g0 * ub_esz, m1.bdtype);
            const float us1 = nb_q8_ld_sb(wb + m1.s + g1 * us_esz, m1.sdtype);
            const float ub1 = nb_q8_ld_sb(wb + m1.b + g1 * ub_esz, m1.bdtype);
            for (uint t = 0u; t < cnt; ++t) {
                float2 x04[4], x15[4], x26[4], x37[4];
                float xsum, bias_corr;
                m1_load_x32_f2(reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t0 + t) * p.xs + seg * 32u),
                               x04, x15, x26, x37, xsum, bias_corr);
                ga[t][0] = fma(gs0, m1_dot32_u4_f32(gw0, x04, x15, x26, x37, 0.0f), fma(xsum, gb0, ga[t][0]));
                ga[t][1] = fma(gs1, m1_dot32_u4_f32(gw1, x04, x15, x26, x37, 0.0f), fma(xsum, gb1, ga[t][1]));
                ua[t][0] = fma(us0, m1_dot32_u4_f32(uw0, x04, x15, x26, x37, 0.0f), fma(xsum, ub0, ua[t][0]));
                ua[t][1] = fma(us1, m1_dot32_u4_f32(uw1, x04, x15, x26, x37, 0.0f), fma(xsum, ub1, ua[t][1]));
            }
        }
        for (uint t = 0u; t < cnt; ++t) {
            device float *yp = arena + p.y + ulong(p.row0 + t0 + t) * p.ys;
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const float va = mk_act(simd_sum(ga[t][r]), x.act_a);
                const float vb = mk_act(simd_sum(ua[t][r]), x.act_b);
                const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
                if (lane == 0u && col0 + r < m0.m) yp[col0 + r] = round_out ? mk_bf16(out) : out;
            }
        }
    }
}

kernel void mk_glu_q4_g32_verify_r2(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_glu_verify_r2<false>(wb, arena, x, gid / 32u, lane);
}

kernel void mk_glu_q4_g32_verify_r2_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    nb_q4_g32_glu_verify_r2<true>(wb, arena, x, gid / 32u, lane);
}

// ===== Climb 4: FP32 GQA-6 Striped Verify Attention + Q8/Q4_g32 dspark Verify MMA =====

// Exact FP32 simdgroup_float8x8 striped verify attention for rows=2..8, D=128, Hq=6*Hkv.
// Grid: p.kv_heads * p.taps TGs of 192 threads (6 SIMDs/TG, 1 SIMD per query head).
kernel void mk_verify_attn_gqa6_fp32_keys(
    device const float *arena [[buffer(0)]],
    device const float *Kc [[buffer(1)]],
    device const float *Vc [[buffer(2)]],
    device float *att_partials [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint L = 136u;
    alignas(16) threadgroup float kv_tg[16u * L];
    const uint stripes = p.taps;
    const uint kvh = tgid / stripes;
    const uint stripe = tgid % stripes;
    if (kvh >= p.kv_heads || stripe >= stripes) return;

    const uint rows = min(p.rows, 8u);
    if (rows == 0u) return;
    const uint first = p.pos + p.row0;
    const uint kL = first + rows;
    const uint origin = (p.window != 0u && first + 1u > p.window) ? (first + 1u - p.window) : 0u;
    const uint span = kL - origin;
    const uint num_tiles = (span + 15u) / 16u;
    const uint tile_start = (stripe * num_tiles) / stripes;
    const uint tile_end = ((stripe + 1u) * num_tiles) / stripes;

    const uint fm = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fn = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const bool row_ok = (fm < rows);
    const uint h = kvh * 6u + simd;
    const uint q_pos_fm = first + fm;
    const uint first_r = (p.window != 0u && q_pos_fm + 1u > p.window) ? (q_pos_fm + 1u - p.window) : 0u;
    const ulong stride = ulong(p.kv_heads) * 128u;
    constexpr float LOG2E_F = 1.4426950408889634f;
    const float qscale = p.scale * LOG2E_F;

    simdgroup_float8x8 q[16], a[16];
    const device float *q_base = arena + ulong(p.x) + ulong(p.row0 + (row_ok ? fm : 0u)) * p.xs + ulong(h) * 128u + fn;
    #pragma unroll
    for (uint I = 0u; I < 16u; ++I) {
        q[I].thread_elements()[0] = row_ok ? q_base[I * 8u] : 0.0f;
        q[I].thread_elements()[1] = row_ok ? q_base[I * 8u + 1u] : 0.0f;
        a[I] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint tile = tile_start; tile < tile_end; ++tile) {
        const uint t0 = origin + tile * 16u;
        const bool aligned_ring = (t0 + 16u <= kL) && ((t0 % p.capacity) + 16u <= p.capacity);
        const uint slot0 = aligned_ring ? (t0 % p.capacity) : 0u;

        if (aligned_ring) {
            #pragma unroll
            for (uint rk = simd; rk < 16u; rk += 6u) {
                const float4 kv4 = reinterpret_cast<const device float4 *>(Kc + ulong(slot0 + rk) * stride + ulong(kvh) * 128u)[lane];
                reinterpret_cast<threadgroup float4 *>(kv_tg + rk * L)[lane] = kv4;
            }
        } else {
            #pragma unroll
            for (uint rk = simd; rk < 16u; rk += 6u) {
                const uint k_pos = t0 + rk;
                float4 kv4 = float4(0.0f);
                if (k_pos < kL) {
                    const uint slot = (k_pos < p.capacity) ? k_pos : (k_pos % p.capacity);
                    kv4 = reinterpret_cast<const device float4 *>(Kc + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                }
                reinterpret_cast<threadgroup float4 *>(kv_tg + rk * L)[lane] = kv4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint I = 0u; I < 16u; ++I) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, kv_tg + I * 8u, L, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, q[I], k0, s0);
            simdgroup_load(k1, kv_tg + 8u * L + I * 8u, L, ulong2(0), true);
            simdgroup_multiply_accumulate(s1, q[I], k1, s1);
        }

        float tile_max = -INFINITY;
        uint orig_vis_mask = 0u;
        #define NB_VATTN_SCORE(S, KB, E) { \
            const uint j = (KB) * 8u + fn + (E); \
            const uint key_pos = t0 + j; \
            const bool vis = row_ok && (key_pos >= first_r) && (key_pos <= q_pos_fm); \
            float sc = -INFINITY; \
            if (vis) { \
                orig_vis_mask |= (1u << ((KB) * 2u + (E))); \
                sc = (S).thread_elements()[(E)] * qscale; \
                tile_max = max(tile_max, sc); \
            } \
            (S).thread_elements()[(E)] = sc; \
        }
        NB_VATTN_SCORE(s0, 0u, 0u)
        NB_VATTN_SCORE(s0, 0u, 1u)
        NB_VATTN_SCORE(s1, 1u, 0u)
        NB_VATTN_SCORE(s1, 1u, 1u)
        #undef NB_VATTN_SCORE

        uint row_vis_mask = orig_vis_mask;
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 1);
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 8);
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

        const bool tile_has = (row_vis_mask != 0u);
        const float new_max = tile_has ? ((row_sum > 0.0f) ? max(row_max, tile_max) : tile_max) : row_max;
        const float factor = tile_has ? ((row_sum > 0.0f) ? metal::fast::exp2(row_max - new_max) : 0.0f) : 1.0f;
        float tile_sum = 0.0f;
        simdgroup_float8x8 p0, p1;
        #define NB_VATTN_PROB(P, S, KB, E) { \
            const float pr = (((orig_vis_mask >> ((KB) * 2u + (E))) & 1u) != 0u) \
                ? metal::fast::exp2((S).thread_elements()[(E)] - new_max) \
                : 0.0f; \
            (P).thread_elements()[(E)] = pr; \
            tile_sum += pr; \
        }
        NB_VATTN_PROB(p0, s0, 0u, 0u)
        NB_VATTN_PROB(p0, s0, 0u, 1u)
        NB_VATTN_PROB(p1, s1, 1u, 0u)
        NB_VATTN_PROB(p1, s1, 1u, 1u)
        #undef NB_VATTN_PROB

        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned_ring) {
            #pragma unroll
            for (uint rk = simd; rk < 16u; rk += 6u) {
                const float4 vv4 = reinterpret_cast<const device float4 *>(Vc + ulong(slot0 + rk) * stride + ulong(kvh) * 128u)[lane];
                reinterpret_cast<threadgroup float4 *>(kv_tg + rk * L)[lane] = vv4;
            }
        } else {
            #pragma unroll
            for (uint rk = simd; rk < 16u; rk += 6u) {
                const uint k_pos = t0 + rk;
                float4 vv4 = float4(0.0f);
                if (k_pos < kL) {
                    const uint slot = (k_pos < p.capacity) ? k_pos : (k_pos % p.capacity);
                    vv4 = reinterpret_cast<const device float4 *>(Vc + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                }
                reinterpret_cast<threadgroup float4 *>(kv_tg + rk * L)[lane] = vv4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint I = 0u; I < 16u; ++I) {
            a[I].thread_elements()[0] *= factor;
            a[I].thread_elements()[1] *= factor;
            simdgroup_float8x8 v0, v1;
            simdgroup_load(v0, kv_tg + I * 8u, L);
            simdgroup_multiply_accumulate(a[I], p0, v0, a[I]);
            simdgroup_load(v1, kv_tg + 8u * L + I * 8u, L);
            simdgroup_multiply_accumulate(a[I], p1, v1, a[I]);
        }
        if (tile + 1u < tile_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        device float *dst = att_partials + ((ulong(fm) * p.heads + h) * stripes + stripe) * 132u;
        #pragma unroll
        for (uint I = 0u; I < 16u; ++I) {
            dst[I * 8u + fn] = a[I].thread_elements()[0];
            dst[I * 8u + fn + 1u] = a[I].thread_elements()[1];
        }
        if (fn == 0u) {
            dst[128] = row_max;
            dst[129] = row_sum;
        }
    }
}

kernel void mk_verify_attn_gqa6_fp32_merge(
    device float *arena [[buffer(0)]],
    device const float *att_partials [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_id = gid / 32u;
    const uint r = simd_id / p.heads;
    const uint h = simd_id % p.heads;
    if (r >= p.rows) return;

    const uint stripes = p.taps;
    const device float *src = att_partials + (ulong(r) * p.heads + h) * stripes * 132u;
    const float ms = (lane < stripes) ? src[ulong(lane) * 132u + 128u] : -INFINITY;
    const float ls = (lane < stripes) ? src[ulong(lane) * 132u + 129u] : 0.0f;
    const float m_all = simd_max(ms);
    const float scale = (ls > 0.0f) ? metal::fast::exp2(ms - m_all) : 0.0f;
    const float denom = simd_sum(ls * scale);

    float4 acc = float4(0.0f);
    for (uint s = 0u; s < stripes; ++s) {
        const float fk = simd_shuffle(scale, ushort(s));
        if (fk != 0.0f) {
            acc += fk * reinterpret_cast<const device float4 *>(src + ulong(s) * 132u)[lane];
        }
    }
    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const float4 res = acc * inv_d;
    device float *dst = arena + ulong(p.y) + ulong(p.row0 + r) * p.ys + ulong(h) * 128u + lane * 4u;
    dst[0] = res.x;
    dst[1] = res.y;
    dst[2] = res.z;
    dst[3] = res.w;
}

// Register-resident simdgroup_float8x8 verify MMA for Q8 & Q4 g=32 (rows=2..8, zero TG when S==1).
template <bool IsQ4, bool Al16>
inline void nb_quant_load_w8(device const uchar *wb, ulong w_off, uint nrow, uint n, uint k, uint fn,
                             thread float (&w0)[4], thread float (&w1)[4]) {
    if (IsQ4) {
        const device uchar *wp = wb + w_off + ulong(nrow) * (n >> 1u) + (k >> 1u) + (fn << 1u);
        uint w32;
        if (Al16) {
            w32 = *reinterpret_cast<const device uint *>(wp);
        } else {
            const packed_uchar4 v = *reinterpret_cast<const device packed_uchar4 *>(wp);
            w32 = as_type<uint>(uchar4(v));
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            w0[s] = float((w32 >> (s * 8u)) & 0xfu);
            w1[s] = float((w32 >> (s * 8u + 4u)) & 0xfu);
        }
    } else {
        const device uchar *wp = wb + w_off + ulong(nrow) * n + k + fn * 4u;
        uint2 qv;
        if (Al16) {
            qv = *reinterpret_cast<const device uint2 *>(wp);
        } else {
            const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(wp);
            qv = uint2(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])));
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint pair = (s < 2u) ? qv.x : qv.y;
            const uint sh = (s & 1u) * 16u;
            w0[s] = float((pair >> sh) & 0xffu);
            w1[s] = float((pair >> (sh + 8u)) & 0xffu);
        }
    }
}

template <bool IsQ4, uint NT, uint S, bool Al16>
inline void nb_quant_verify_dspark_core(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    ulong w_off, ulong s_off, ulong b_off, uint sdtype, uint bdtype,
    uint m, uint y_off, uint ys,
    device float *arena, constant MK &p, uint local_tgid, uint simd, uint lane,
    threadgroup float *part) {
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    if (rows == 0u) return;
    const uint n0 = local_tgid * (8u * NT);
    if (n0 >= m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, m - 1u);

    const uint group = IsQ4 ? 32u : p.group;
    const uint ng = p.n / group;
    const uint s_esz = (sdtype == 0u) ? 4u : 2u;
    const uint b_esz = (bdtype == 0u) ? 4u : 2u;
    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    simdgroup_float8x8 P[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += S * 32u) {
        const uint g = k / group;
        float sc[NT], bi[NT];
        float w0[NT][4], w1[NT][4];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const ulong gi = ulong(nrow[t]) * ng + g;
            sc[t] = nb_q8_ld_sb(sb + s_off + gi * s_esz, sdtype);
            bi[t] = nb_q8_ld_sb(bb + b_off + gi * b_esz, bdtype);
            nb_quant_load_w8<IsQ4, Al16>(wb, w_off, nrow[t], p.n, k, fn, w0[t], w1[t]);
        }
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        if (round_in) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) { xv0[s] = mk_bf16(xv0[s]); xv1[s] = mk_bf16(xv1[s]); }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s];
            b.thread_elements()[1] = xv1[s];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = fma(w0[t][s], sc[t], bi[t]);
                a.thread_elements()[1] = fma(w1[t][s], sc[t], bi[t]);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
    }

    if (S == 1u) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const uint col = n0 + 8u * t + fm;
            if (col < m) {
                if (fn < rows) {
                    const float v0 = P[t].thread_elements()[0];
                    arena[y_off + ulong(p.row0 + fn) * ys + col] = round_out ? mk_bf16(v0) : v0;
                }
                if (fn + 1u < rows) {
                    const float v1 = P[t].thread_elements()[1];
                    arena[y_off + ulong(p.row0 + fn + 1u) * ys + col] = round_out ? mk_bf16(v1) : v1;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = P[t].thread_elements()[0];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = P[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        if (round_out) v = mk_bf16(v);
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < m) arena[y_off + ulong(p.row0 + row_i) * ys + col] = v;
    }
}

template <bool IsQ4, bool Al16>
inline void nb_quant_multi_verify_dspark_nt2_s4(
    device const uchar *wb, device float *arena, constant MKX &x,
    uint tgid, uint simd, uint lane, threadgroup float *part) {
    uint which = 0u, local_tg = tgid;
    for (; which < x.count; ++which) {
        const uint tgs = (x.mat[which].m + 15u) >> 4u;
        if (local_tg < tgs) break;
        local_tg -= tgs;
    }
    if (which >= x.count) return;
    constant MKMat &mt = x.mat[which];
    nb_quant_verify_dspark_core<IsQ4, 2u, 4u, Al16>(
        wb, wb, wb, mt.w, mt.s, mt.b, mt.sdtype, mt.bdtype,
        mt.m, mt.y, mt.ys, arena, x.p, local_tg, simd, lane, part);
}

template <bool IsQ4, bool Al16>
inline void nb_glu_quant_verify_dspark_nt1_s4(
    device const uchar *wb, device float *arena, constant MKX &x,
    uint tgid, uint simd, uint lane, threadgroup float *part_g, threadgroup float *part_u) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    if (rows == 0u) return;
    const uint n0 = tgid * 8u;
    if (n0 >= m0.m) return;

    const uint nrow = min(n0 + fm, m0.m - 1u);
    const uint group = IsQ4 ? 32u : p.group;
    const uint ng = p.n / group;
    const uint gs_esz = (m0.sdtype == 0u) ? 4u : 2u;
    const uint gb_esz = (m0.bdtype == 0u) ? 4u : 2u;
    const uint us_esz = (m1.sdtype == 0u) ? 4u : 2u;
    const uint ub_esz = (m1.bdtype == 0u) ? 4u : 2u;
    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += 128u) {
        const ulong gi = ulong(nrow) * ng + (k / group);
        const float sg = nb_q8_ld_sb(wb + m0.s + gi * gs_esz, m0.sdtype);
        const float bg = nb_q8_ld_sb(wb + m0.b + gi * gb_esz, m0.bdtype);
        const float su = nb_q8_ld_sb(wb + m1.s + gi * us_esz, m1.sdtype);
        const float bu = nb_q8_ld_sb(wb + m1.b + gi * ub_esz, m1.bdtype);
        float wg0[4], wg1[4], wu0[4], wu1[4];
        nb_quant_load_w8<IsQ4, Al16>(wb, m0.w, nrow, p.n, k, fn, wg0, wg1);
        nb_quant_load_w8<IsQ4, Al16>(wb, m1.w, nrow, p.n, k, fn, wu0, wu1);

        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        if (round_in) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) { xv0[s] = mk_bf16(xv0[s]); xv1[s] = mk_bf16(xv1[s]); }
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b, ag, au;
            b.thread_elements()[0] = xv0[s];
            b.thread_elements()[1] = xv1[s];
            ag.thread_elements()[0] = fma(wg0[s], sg, bg);
            ag.thread_elements()[1] = fma(wg1[s], sg, bg);
            au.thread_elements()[0] = fma(wu0[s], su, bu);
            au.thread_elements()[1] = fma(wu1[s], su, bu);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
    }

    part_g[simd * 64u + fm * 8u + fn + 0u] = Pg.thread_elements()[0];
    part_g[simd * 64u + fm * 8u + fn + 1u] = Pg.thread_elements()[1];
    part_u[simd * 64u + fm * 8u + fn + 0u] = Pu.thread_elements()[0];
    part_u[simd * 64u + fm * 8u + fn + 1u] = Pu.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd < 2u) {
        const uint i = simd * 32u + lane;
        const float vg = (part_g[i] + part_g[64u + i]) + (part_g[128u + i] + part_g[192u + i]);
        const float vu = (part_u[i] + part_u[64u + i]) + (part_u[128u + i] + part_u[192u + i]);
        const uint row_i = i & 7u;
        const uint col = n0 + (i >> 3u);
        if (row_i < rows && col < m0.m) {
            const float va = mk_act(vg, x.act_a);
            const float vb = mk_act(vu, x.act_b);
            const float out = (x.kind == 0u) ? (va + vb) : (va * vb);
            arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = round_out ? mk_bf16(out) : out;
        }
    }
}

kernel void mk_q8_verify_dspark_nt2_s4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_verify_dspark_core<false, 2u, 4u, false>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, part);
}

kernel void mk_q8_verify_dspark_nt2_s4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_verify_dspark_core<false, 2u, 4u, true>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, part);
}

kernel void mk_q8_verify_dspark_nt4_s1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    nb_quant_verify_dspark_core<false, 4u, 1u, false>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, nullptr);
}

kernel void mk_q8_verify_dspark_nt4_s1_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    nb_quant_verify_dspark_core<false, 4u, 1u, true>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, nullptr);
}

kernel void mk_multi_q8_verify_dspark_nt2_s4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                              constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_multi_verify_dspark_nt2_s4<false, false>(wb, arena, x, tgid, simd, lane, part);
}

kernel void mk_multi_q8_verify_dspark_nt2_s4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                   constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_multi_verify_dspark_nt2_s4<false, true>(wb, arena, x, tgid, simd, lane, part);
}

kernel void mk_glu_q8_verify_dspark_nt1_s4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                            constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_quant_verify_dspark_nt1_s4<false, false>(wb, arena, x, tgid, simd, lane, part_g, part_u);
}

kernel void mk_glu_q8_verify_dspark_nt1_s4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                 constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_quant_verify_dspark_nt1_s4<false, true>(wb, arena, x, tgid, simd, lane, part_g, part_u);
}

kernel void mk_q4_g32_verify_dspark_nt2_s4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                            device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                            constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_verify_dspark_core<true, 2u, 4u, false>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, part);
}

kernel void mk_q4_g32_verify_dspark_nt2_s4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                                 device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                                 constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_verify_dspark_core<true, 2u, 4u, true>(wb, sb, bb, p.w, p.s, p.b, p.sdtype, p.bdtype, p.m, p.y, p.ys, arena, p, tgid, simd, lane, part);
}

kernel void mk_multi_q4_g32_verify_dspark_nt2_s4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                  constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_multi_verify_dspark_nt2_s4<true, false>(wb, arena, x, tgid, simd, lane, part);
}

kernel void mk_multi_q4_g32_verify_dspark_nt2_s4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                       constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 2u * 64u];
    nb_quant_multi_verify_dspark_nt2_s4<true, true>(wb, arena, x, tgid, simd, lane, part);
}

kernel void mk_glu_q4_g32_verify_dspark_nt1_s4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_quant_verify_dspark_nt1_s4<true, false>(wb, arena, x, tgid, simd, lane, part_g, part_u);
}

kernel void mk_glu_q4_g32_verify_dspark_nt1_s4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                                     constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_g[4u * 64u];
    threadgroup float part_u[4u * 64u];
    nb_glu_quant_verify_dspark_nt1_s4<true, true>(wb, arena, x, tgid, simd, lane, part_g, part_u);
}

