// Megakernel fused variants. Each is selected by a knob and must reproduce,
// for every token row, the reference kernels' expression trees exactly
// (kernels.metal): same lane ownership, same accumulation order, same
// formulas; only launches, stores of dead intermediates and loads are removed.
// Admission (tools/nano_qd.py) checks bit identity against the reference.

// One matrix of a multi-matrix launch: weight/scale/bias byte offsets in the
// single bound weight buffer, output rows, output word offset and stride.
struct MKMat {
    ulong w, s, b;
    uint m, y, ys, sdtype, bdtype, pad;
};
// Host mirror: ParamsX in src/mega/gpu.zig (160 + 6 * 48 + 16 bytes).
struct MKX {
    MK p;
    MKMat mat[6];
    uint count, act_a, act_b, kind;
};

// The reference segment load of mk_q4_tile, for one token row.
inline float mk_q4_load(device const float *x, thread float *xv) {
    float xsum = 0;
    for (uint j = 0; j < 16; j += 4) {
        float v0 = x[j], v1 = x[j + 1], v2 = x[j + 2], v3 = x[j + 3];
        xsum += v0 + v1 + v2 + v3;
        xv[j] = v0;
        xv[j + 1] = v1 / 16.0f;
        xv[j + 2] = v2 / 256.0f;
        xv[j + 3] = v3 / 4096.0f;
    }
    return xsum;
}
// The reference per-segment row contribution of mk_q4_tile.
inline float mk_q4_dot(thread const float *xv, uint c0, uint c1) {
    float dot = 0;
    for (uint j = 0; j < 16; j += 4) {
        uint codes = j < 8 ? c0 : c1;
        uint hw = (j & 7u) < 4 ? codes : codes >> 16;
        dot += (xv[j] * float(hw & 0x000fu) +
                xv[j + 1] * float(hw & 0x00f0u) +
                xv[j + 2] * float(hw & 0x0f00u) +
                xv[j + 3] * float(hw & 0xf000u));
    }
    return dot;
}

// ---- multi-projection: up to 4 linears sharing one input --------------------
// SIMD tiles enumerate matrix 0's tiles, then matrix 1's, ... Each matrix keeps
// mk_q4_tile's per-row arithmetic; this is launch fusion only.
template <uint R, uint TT, uint K = 0>
inline void mk_multi_tile(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    const uint tiles_t = K ? 1u : (p.rows + TT - 1) / TT;
    uint which = 0, local = simd;
    for (; which < x.count; ++which) {
        uint tiles = ((x.mat[which].m + R - 1) / R) * tiles_t;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    uint first = (local / tiles_t) * R, t0 = (local % tiles_t) * TT;
    const uint n = K ? K : p.n, group_size = K ? 64u : p.group;
    uint row_words = n / 8, row_groups = n / group_size, seg_group = group_size / 16;
    float acc[TT][R];
    for (uint t = 0; t < TT; ++t) for (uint r = 0; r < R; ++r) acc[t][r] = 0;
    for (uint seg = lane; seg < n / 16; seg += 32) {
        float xv[TT][16], xsum[TT];
        for (uint t = 0; t < TT; ++t) {
            xsum[t] = 0;
            if (K || t0 + t < p.rows) xsum[t] = mk_q4_load(arena + p.x + (p.row0 + t0 + t) * p.xs + seg * 16, xv[t]);
        }
        for (uint r = 0; r < R; ++r) {
            uint row = first + r;
            if (row >= mat.m) continue;
            ulong base = ulong(row) * row_words + seg * 2;
            uint c0 = mk_word(wb, mat.w, base), c1 = mk_word(wb, mat.w, base + 1);
            uint group = row * row_groups + seg / seg_group;
            float scale = mk_load(wb, mat.s, K ? 2u : mat.sdtype, group), bias = mk_load(wb, mat.b, K ? 2u : mat.bdtype, group);
            for (uint t = 0; t < TT; ++t) {
                if (!K && t0 + t >= p.rows) continue;
                float dot = mk_q4_dot(xv[t], c0, c1);
                acc[t][r] += scale * dot + xsum[t] * bias;
            }
        }
    }
    for (uint t = 0; t < TT; ++t) {
        if (!K && t0 + t >= p.rows) continue;
        device float *out = arena + mat.y + (p.row0 + t0 + t) * mat.ys;
        for (uint r = 0; r < R; ++r) {
            float sum = simd_sum(acc[t][r]);
            if (lane == 0 && first + r < mat.m) out[first + r] = sum;
        }
    }
}
#define MK_MULTI(R, TT) \
kernel void mk_multi_q4_r##R##_t##TT(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], \
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    mk_multi_tile<R, TT>(w, arena, x, i / 32, lane); \
}
MK_MULTI(1, 1) MK_MULTI(2, 1)
template <uint R>
[[clang::noinline]] static void m1_multi_tile_r_general(
    device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    mk_multi_tile<R, 1>(wb, arena, x, simd, lane);
}

template <uint R>
inline void m1_multi_q4_fast_r(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    if (p.rows != 1u || p.n != 2048u || p.group != 64u || ((p.flags & (MK_ROUND_BF16 | MK_ROUND_OUT)) != 0u) || ((p.x & 3u) != 0u)) {
        m1_multi_tile_r_general<R>(wb, arena, x, simd, lane);
        return;
    }
    uint which = 0u, local = simd;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + R - 1u) / R;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    const ulong mw = x.mat[which].w, ms = x.mat[which].s, mb = x.mat[which].b;
    const uint mm = x.mat[which].m, my = x.mat[which].y, mys = x.mat[which].ys;
    if (x.mat[which].sdtype != 2u || x.mat[which].bdtype != 2u) {
        m1_multi_tile_r_general<R>(wb, arena, x, simd, lane);
        return;
    }
    const uint col0 = local * R;
    const bool full = (col0 + R <= mm);
    float tot[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) tot[r] = 0.0f;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong gk = ulong(kb * 16u + g_in);
        if (full) {
            const device uchar *wp0 = wb + mw + ulong(col0) * 1024ul + wk;
            const device uchar *sp0 = wb + ms + (ulong(col0) * 32ul + gk) * 2ul;
            const device uchar *bp0 = wb + mb + (ulong(col0) * 32ul + gk) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint col = min(col0 + r, mm - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + mw + ulong(col) * 1024ul + wk);
                const ulong gr = ulong(col) * 32ul + gk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + ms + gr * 2ul), fma(xsum, m1_ld_pbf16(wb + mb + gr * 2ul), tot[r]));
            }
        }
    }
    device float *yp = arena + my + ulong(p.row0) * mys;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < mm) yp[col0 + r] = s;
    }
}


kernel void mk_multi_q4_r4_t1(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_multi_q4_fast_r<4>(w, arena, x, i / 32, lane);
}
kernel void mk_multi_q4_r8_t1(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_multi_q4_fast_r<8>(w, arena, x, i / 32, lane);
}
MK_MULTI(1, 2) MK_MULTI(2, 2) MK_MULTI(4, 2) MK_MULTI(8, 2)
MK_MULTI(1, 4) MK_MULTI(2, 4) MK_MULTI(4, 4) MK_MULTI(8, 4)

// ---- gated pair: out = act_a(W0 x) (+|*) act_b(W1 x), intermediates never stored --
// Both matrices have the same shape; each row's two dot products are the
// reference ones, combined by mk_binary's formula.
template <uint R, uint TT, uint K = 0>
inline void mk_glu_tile(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint tiles_t = K ? 1u : (p.rows + TT - 1) / TT;
    uint first = (simd / tiles_t) * R, t0 = (simd % tiles_t) * TT;
    if (first >= m0.m) return;
    const uint n = K ? K : p.n, group_size = K ? 64u : p.group;
    uint row_words = n / 8, row_groups = n / group_size, seg_group = group_size / 16;
    float a0[TT][R], a1[TT][R];
    for (uint t = 0; t < TT; ++t) for (uint r = 0; r < R; ++r) { a0[t][r] = 0; a1[t][r] = 0; }
    for (uint seg = lane; seg < n / 16; seg += 32) {
        float xv[TT][16], xsum[TT];
        for (uint t = 0; t < TT; ++t) {
            xsum[t] = 0;
            if (K || t0 + t < p.rows) xsum[t] = mk_q4_load(arena + p.x + (p.row0 + t0 + t) * p.xs + seg * 16, xv[t]);
        }
        for (uint r = 0; r < R; ++r) {
            uint row = first + r;
            if (row >= m0.m) continue;
            ulong base = ulong(row) * row_words + seg * 2;
            uint g0 = mk_word(wb, m0.w, base), g1 = mk_word(wb, m0.w, base + 1);
            uint u0 = mk_word(wb, m1.w, base), u1 = mk_word(wb, m1.w, base + 1);
            uint group = row * row_groups + seg / seg_group;
            float s0 = mk_load(wb, m0.s, K ? 2u : m0.sdtype, group), b0 = mk_load(wb, m0.b, K ? 2u : m0.bdtype, group);
            float s1 = mk_load(wb, m1.s, K ? 2u : m1.sdtype, group), b1 = mk_load(wb, m1.b, K ? 2u : m1.bdtype, group);
            for (uint t = 0; t < TT; ++t) {
                if (!K && t0 + t >= p.rows) continue;
                float d0 = mk_q4_dot(xv[t], g0, g1);
                a0[t][r] += s0 * d0 + xsum[t] * b0;
                float d1 = mk_q4_dot(xv[t], u0, u1);
                a1[t][r] += s1 * d1 + xsum[t] * b1;
            }
        }
    }
    for (uint t = 0; t < TT; ++t) {
        if (!K && t0 + t >= p.rows) continue;
        device float *out = arena + p.y + (p.row0 + t0 + t) * p.ys;
        for (uint r = 0; r < R; ++r) {
            float g = simd_sum(a0[t][r]);
            float u = simd_sum(a1[t][r]);
            float a = mk_act(g, x.act_a), b = mk_act(u, x.act_b);
            if (lane == 0 && first + r < m0.m) out[first + r] = x.kind == 0 ? a + b : a * b;
        }
    }
}
#define MK_GLU(R, TT) \
kernel void mk_glu_q4_r##R##_t##TT(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], \
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    mk_glu_tile<R, TT>(w, arena, x, i / 32, lane); \
}
MK_GLU(1, 1) MK_GLU(2, 1)
template <uint R>
[[clang::noinline]] static void m1_glu_tile_r_general(
    device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    mk_glu_tile<R, 1>(wb, arena, x, simd, lane);
}

template <uint R>
inline void m1_glu_q4_fast_r(device const uchar *wb, device float *arena, constant MKX &x, uint simd, uint lane) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    if (p.rows != 1u || p.n != 2048u || p.group != 64u || m0.sdtype != 2u || m0.bdtype != 2u ||
        m1.sdtype != 2u || m1.bdtype != 2u || ((p.flags & (MK_ROUND_BF16 | MK_ROUND_OUT)) != 0u) || ((p.x & 3u) != 0u)) {
        m1_glu_tile_r_general<R>(wb, arena, x, simd, lane);
        return;
    }
    const uint col0 = simd * R;
    if (col0 >= m0.m) return;
    const bool full = (col0 + R <= m0.m);
    float ga[R], ua[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) { ga[r] = 0.0f; ua[r] = 0.0f; }
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong gk = ulong(kb * 16u + g_in);
        if (full) {
            const device uchar *gwp0 = wb + m0.w + ulong(col0) * 1024ul + wk;
            const device uchar *uwp0 = wb + m1.w + ulong(col0) * 1024ul + wk;
            const device uchar *gs0 = wb + m0.s + (ulong(col0) * 32ul + gk) * 2ul;
            const device uchar *gb0 = wb + m0.b + (ulong(col0) * 32ul + gk) * 2ul;
            const device uchar *us0 = wb + m1.s + (ulong(col0) * 32ul + gk) * 2ul;
            const device uchar *ub0 = wb + m1.b + (ulong(col0) * 32ul + gk) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device packed_uchar4 *gwp = reinterpret_cast<const device packed_uchar4 *>(gwp0 + ulong(r) * 1024ul);
                const device packed_uchar4 *uwp = reinterpret_cast<const device packed_uchar4 *>(uwp0 + ulong(r) * 1024ul);
                ga[r] = fma(m1_dot32_pu4_f32(gwp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(gs0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(gb0 + ulong(r) * 64ul), ga[r]));
                ua[r] = fma(m1_dot32_pu4_f32(uwp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(us0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(ub0 + ulong(r) * 64ul), ua[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint col = min(col0 + r, m0.m - 1u);
                const ulong rw = ulong(col) * 1024ul + wk;
                const ulong gr = ulong(col) * 32ul + gk;
                const device packed_uchar4 *gwp = reinterpret_cast<const device packed_uchar4 *>(wb + m0.w + rw);
                const device packed_uchar4 *uwp = reinterpret_cast<const device packed_uchar4 *>(wb + m1.w + rw);
                ga[r] = fma(m1_dot32_pu4_f32(gwp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + m0.s + gr * 2ul), fma(xsum, m1_ld_pbf16(wb + m0.b + gr * 2ul), ga[r]));
                ua[r] = fma(m1_dot32_pu4_f32(uwp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + m1.s + gr * 2ul), fma(xsum, m1_ld_pbf16(wb + m1.b + gr * 2ul), ua[r]));
            }
        }
    }
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const float va = mk_act(simd_sum(ga[r]), x.act_a);
        const float vb = mk_act(simd_sum(ua[r]), x.act_b);
        if (lane == 0u && col0 + r < m0.m) yp[col0 + r] = (x.kind == 0u) ? (va + vb) : (va * vb);
    }
}

kernel void mk_glu_q4_r4_t1(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_glu_q4_fast_r<4>(w, arena, x, i / 32, lane);
}
kernel void mk_glu_q4_r8_t1(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_glu_q4_fast_r<8>(w, arena, x, i / 32, lane);
}
MK_GLU(1, 2) MK_GLU(2, 2) MK_GLU(4, 2) MK_GLU(8, 2)
MK_GLU(1, 4) MK_GLU(2, 4) MK_GLU(4, 4) MK_GLU(8, 4)

kernel void mk_multi_q4_static_2048(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    mk_multi_tile<2, 1, 2048>(w, arena, x, i / 32, lane);
}
kernel void mk_glu_q4_static_2048(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
        constant MKX &x [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    mk_glu_tile<2, 1, 2048>(w, arena, x, i / 32, lane);
}

// ---- sandwich residual: r = r (+) norm(y) * w0; out = norm(r) * w1 --------------
// One threadgroup per row with mk_rmsnorm's size; each thread owns the same
// words in all three passes, so both reductions follow mk_inv_rms's order.
// p.x = y, p.y = r (updated in place), p.z = out; p.w / p.s = byte offsets of
// the two norm weights in buffer 0, p.dtype / p.sdtype their dtypes;
// p.kind 0: r + t, 1: t + r (the reference add's operand order).
inline float mk_reduce_inv(float acc, uint n, float eps, uint simd, uint lane, threadgroup float *partial) {
    acc = simd_sum(acc);
    if (simd == 0) partial[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        acc = simd_sum(partial[lane]);
        if (lane == 0) partial[32] = metal::precise::rsqrt(acc / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inv;
}
// One decode row, full width 2048: materialize the residual and reuse its
// four words per thread in the same RMS reduction and output expression.
kernel void mk_add_norm_2048(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                            constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[17];
    const uint base = lid * 4;
    float r[4], acc = 0;
    for (uint j = 0; j < 4; ++j) {
        const uint c = base + j;
        r[j] = arena[p.x + c] + arena[p.y + c];
        arena[p.z + c] = r[j];
        acc += r[j] * r[j];
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        // Reference's inactive lanes have +0 partials; synthesize them.
        acc = simd_sum(lane < 16 ? partial[lane] : 0.0f);
        if (lane == 0) partial[16] = metal::precise::rsqrt(acc / 2048.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[16];
    for (uint j = 0; j < 4; ++j) {
        const uint c = base + j;
        float v = r[j] * inv;
        arena[p.every + c] = mk_load(w, p.w, p.dtype, c) * v;
    }
}
kernel void mk_norm_add_norm(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                             constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                             uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    if (tgid >= p.rows) return;
    uint row = p.row0 + tgid;
    device const float *y = arena + p.x + row * p.xs;
    device float *res = arena + p.y + row * p.ys;
    device float *out = arena + p.z + row * p.zs;
    float acc = 0;
    for (uint base = lid * 4; base < p.n; base += tg * 4)
        for (uint j = 0; j < 4; ++j) if (base + j < p.n) { float v = y[base + j]; acc += v * v; }
    float inv = mk_reduce_inv(acc, p.n, p.eps, simd, lane, partial);
    acc = 0;
    for (uint base = lid * 4; base < p.n; base += tg * 4)
        for (uint j = 0; j < 4; ++j) if (base + j < p.n) {
            float v = y[base + j] * inv;
            float t = mk_load(w, p.w, p.dtype, base + j) * v;
            float r = p.kind == 0 ? res[base + j] + t : t + res[base + j];
            res[base + j] = r;
            acc += r * r;
        }
    float inv2 = mk_reduce_inv(acc, p.n, p.eps, simd, lane, partial);
    for (uint base = lid * 4; base < p.n; base += tg * 4)
        for (uint j = 0; j < 4; ++j) if (base + j < p.n) {
            float v = res[base + j] * inv2;
            out[base + j] = mk_load(w, p.s, p.sdtype, base + j) * v;
        }
}

// ---- gated short conv: u = a*b; ring <- u; v = conv(ring); out = c * v ---------
// One thread per channel walks the batch rows in order, so its ring writes
// precede its own reads (same thread, same channel). p.x / p.y = the two
// factors of u, p.z = the other factor of out, p.m = out word offset, p.every =
// out stride. p.act_a = act(a) | act(b) << 2; p.act_b = left act | right act << 2;
// p.kind bit 0: the conv output is the left operand of out.
kernel void mk_gated_conv(device float *ring [[buffer(0)]], device const uchar *w [[buffer(1)]],
                          device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                          uint c [[thread_position_in_grid]]) {
    if (c >= p.n) return;
    for (uint r = 0; r < p.rows; ++r) {
        uint row = p.row0 + r;
        long position = long(p.pos) + row;
        float a = mk_act(arena[p.x + row * p.xs + c], p.act_a & 3u);
        float b = mk_act(arena[p.y + row * p.ys + c], (p.act_a >> 2) & 3u);
        ring[ulong((p.pos + row) % p.capacity) * p.n + c] = a * b;
        float acc = 0;
        for (uint k = 0; k < p.taps; ++k) {
            long q = position - long(p.taps) + 1 + k;
            float u = q < 0 ? 0.0f : ring[ulong(q % p.capacity) * p.n + c];
            acc += mk_load(w, p.w, p.dtype, ulong(c) * p.taps + k) * u;
        }
        float other = arena[p.z + row * p.zs + c];
        float left = (p.kind & 1u) ? mk_act(acc, p.act_b & 3u) : mk_act(other, p.act_b & 3u);
        float right = (p.kind & 1u) ? mk_act(other, (p.act_b >> 2) & 3u) : mk_act(acc, (p.act_b >> 2) & 3u);
        arena[p.m + row * p.every + c] = left * right;
    }
}

// ---- attention with a per-head gate epilogue -----------------------------------
// mk_attention's arithmetic, then out = att * act(gate[head]) (mk_binary with
// b_every = dim). p.z = gate word offset, p.zs = its row stride, p.act_b its act.
kernel void mk_attention_gated(device float *arena [[buffer(0)]], device const float *K [[buffer(1)]],
                               device const float *V [[buffer(2)]], constant MK &p [[buffer(8)]],
                               uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_ATT_SIMDS], sums[MK_ATT_SIMDS], outs[MK_ATT_SIMDS][512];
    uint r = tgid / p.heads, h = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint position = p.pos + row;
    uint kvh = h / (p.heads / p.kv_heads);
    uint start = p.window && position + 1 > p.window ? position + 1 - p.window : 0;
    if (p.window && p.pad_r > start) start = p.pad_r;
    uint E = (p.dim + 31) / 32;
    float q[16], o[16];
    device const float *qp = arena + p.x + row * p.xs + h * p.dim;
    for (uint e = 0; e < 16; ++e) {
        uint d = lane + 32 * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0;
        o[e] = 0;
    }
    float m = -INFINITY, l = 0;
    for (uint t = start + simd; t <= position; t += MK_ATT_SIMDS) {
        ulong base = ulong(t % p.capacity) * (p.kv_heads * p.dim) + kvh * p.dim;
        float dot = 0;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) dot += q[e] * K[base + d]; }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = metal::precise::exp(m - nm), es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) o[e] = o[e] * f + es * V[base + d]; }
    }
    if (lane == 0) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) outs[simd][d] = o[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    float M = -INFINITY;
    for (uint s = 0; s < MK_ATT_SIMDS; ++s) if (sums[s] > 0.0f) M = max(M, maxes[s]);
    float total = 0;
    float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0; s < MK_ATT_SIMDS; ++s) {
        float f = sums[s] == 0 ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) acc[e] += outs[s][d] * f; }
    }
    float g = mk_act(arena[p.z + row * p.zs + h], p.act_b);
    device float *out = arena + p.y + row * p.ys + h * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32 * e;
        if (d < p.dim) { float a = total > 0.0f ? (acc[e] / total) : 0.0f; out[d] = a * g; }
    }
}
