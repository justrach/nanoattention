
// ---- M1 (Apple7) Native Zero-Noinline Dedicated Decode Kernels (bin/nano-m1) ----
// Every kernel below is 100% free of [[clang::noinline]] calls and fallback branches
// (exec.zig checks rows==1, g==64, bf16 s/b, !round_in, !round_out, x%4==0 before dispatch).

template <uint R>
inline void m1_nat_linear_k2048(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * R;
    if (col0 >= p.m) return;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    const bool full = (col0 + R <= p.m);
    float tot[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) tot[r] = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbk = ulong(kb * 16u + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + p.w + ulong(col0) * 1024ul + wk;
            const device uchar *sp0 = sb + p.s + ulong(col0) * 64ul + sbk;
            const device uchar *bp0 = bb + p.b + ulong(col0) * 64ul + sbk;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint col = min(col0 + r, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * 1024ul + wk);
                const ulong sbo = ulong(col) * 64ul + sbk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sb + p.s + sbo), fma(xsum, m1_ld_pbf16(bb + p.b + sbo), tot[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
    }
}

kernel void mk_m1_linear_q4_k2048_r4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    m1_nat_linear_k2048<4>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_m1_linear_q4_k2048_r8(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    m1_nat_linear_k2048<8>(wb, sb, bb, arena, p, gid / 32u, lane);
}

kernel void mk_m1_linear_q4_k4096_r4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m) return;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    const bool full = (col0 + 4u <= p.m);
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbk = ulong(kb * 16u + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + p.w + ulong(col0) * 2048ul + wk;
            const device uchar *sp0 = sb + p.s + ulong(col0) * 128ul + sbk;
            const device uchar *bp0 = bb + p.b + ulong(col0) * 128ul + sbk;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 2048ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 128ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 128ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint col = min(col0 + r, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * 2048ul + wk);
                const ulong sbo = ulong(col) * 128ul + sbk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sb + p.s + sbo), fma(xsum, m1_ld_pbf16(bb + p.b + sbo), tot[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
    }
}

kernel void mk_m1_linear_q4_k512_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 2u;
    if (col0 >= p.m) return;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + lane * 16u);
    const float4 a0 = xp[0], b0 = xp[1], a1 = xp[2], b1 = xp[3];
    const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
    const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
    const float xsum = xe + xo, bias_corr = 0.0f;
    const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
    const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
    const uint gr_l = lane >> 2u;
    const bool full = (col0 + 2u <= p.m);
    float acc[2];
    if (full) {
        const device uchar *wp0 = wb + p.w + ulong(col0) * 256ul + ulong(lane) * 8ul;
        const device uchar *sp0 = sb + p.s + (ulong(col0) * 8ul + gr_l) * 2ul;
        const device uchar *bp0 = bb + p.b + (ulong(col0) * 8ul + gr_l) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 256ul);
            float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
            d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
            acc[r] = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(r) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(r) * 16ul));
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint col = min(col0 + r, p.m - 1u);
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * 256ul + ulong(lane) * 8ul);
            const ulong sbo = (ulong(col) * 8ul + gr_l) * 2ul;
            float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
            d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
            acc[r] = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sb + p.s + sbo), xsum * m1_ld_pbf16(bb + p.b + sbo));
        }
    }
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
    }
}

kernel void mk_m1_multi_q4_k2048_r4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 3u) / 4u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    const ulong mw = x.mat[which].w, ms = x.mat[which].s, mb = x.mat[which].b;
    const uint mm = x.mat[which].m, my = x.mat[which].y, mys = x.mat[which].ys;
    const uint col0 = local * 4u;
    const bool full = (col0 + 4u <= mm);
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbk = ulong(kb * 16u + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + mw + ulong(col0) * 1024ul + wk;
            const device uchar *sp0 = wb + ms + ulong(col0) * 64ul + sbk;
            const device uchar *bp0 = wb + mb + ulong(col0) * 64ul + sbk;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint col = min(col0 + r, mm - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + mw + ulong(col) * 1024ul + wk);
                const ulong sbo = ulong(col) * 64ul + sbk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + ms + sbo), fma(xsum, m1_ld_pbf16(wb + mb + sbo), tot[r]));
            }
        }
    }
    device float *yp = arena + my + ulong(p.row0) * mys;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < mm) yp[col0 + r] = s;
    }
}

kernel void mk_m1_glu_q4_k2048_r1(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint col = gid / 32u;
    constant MKMat &m0 = mx.mat[0];
    constant MKMat &m1 = mx.mat[1];
    if (col >= m0.m) return;
    constant MK &p = mx.p;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    const uint g_in = lane >> 1u;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong bo = ulong(col) * 1024ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbo = (ulong(col) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        const device packed_uchar4 *gp = reinterpret_cast<const device packed_uchar4 *>(wb + m0.w + bo);
        const device packed_uchar4 *up = reinterpret_cast<const device packed_uchar4 *>(wb + m1.w + bo);
        a0 = fma(m1_dot32_pu4_f32(gp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + m0.s + sbo), fma(xsum, m1_ld_pbf16(wb + m0.b + sbo), a0));
        a1 = fma(m1_dot32_pu4_f32(up, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + m1.s + sbo), fma(xsum, m1_ld_pbf16(wb + m1.b + sbo), a1));
    }
    const float va = mk_act(simd_sum(a0), mx.act_a);
    const float vb = mk_act(simd_sum(a1), mx.act_b);
    if (lane == 0u) arena[p.y + ulong(p.row0) * p.ys + col] = (mx.kind == 0u) ? (va + vb) : (va * vb);
}

kernel void mk_m1_hyper_down_gate_k8192(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_red[4];
    const uint col = tgid;
    if (col >= p.m) return;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    const device uchar *w_row = wb + p.w + ulong(col) * 4096ul;
    const device uchar *s_row = sb + p.s + ulong(col) * 256ul;
    const device uchar *b_row = bb + p.b + ulong(col) * 256ul;
    const uint seg0 = simd * 64u + lane;
    float acc = 0.0f;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint seg = seg0 + it * 32u;
        const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(w_row + ulong(seg) * 16ul);
        const ulong go = ulong(seg >> 1u) * 2ul;
        float xsum = 0.0f;
        const float d = m1_dot32_pu4_stream(wp, reinterpret_cast<const device float4 *>(x + ulong(seg) * 32ul), xsum);
        acc = fma(d, m1_ld_pbf16(s_row + go), fma(xsum, m1_ld_pbf16(b_row + go), acc));
    }
    acc = simd_sum(acc);
    if (lane == 0u) s_red[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        const float sum = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        const float v = sum / float(p.heads);
        arena[p.y + ulong(p.row0) * p.ys + col] = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
    }
}

kernel void mk_m1_hyper_up_mix_r4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m) return;
    const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + lane * 8u);
    const float4 x0 = xp4[0], x1 = xp4[1];
    const float xe = (x0.x + x0.z) + (x1.x + x1.z);
    const float xo = (x0.y + x0.w) + (x1.y + x1.w);
    const float xsum = xe + xo;
    const float bias_corr = 0.0f;
    const float2 x04 = float2(x0.x, x1.x), x15 = float2(x0.y, x1.y), x26 = float2(x0.z, x1.z), x37 = float2(x0.w, x1.w);
    const uint grp = lane >> 3u;
    const ulong pm = ulong(p.m);
    const ulong ws = pm * 128ul, ss = pm * 8ul;
    const device float *nr_base = arena + p.z + ulong(p.row0) * p.zs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const bool full = (col0 + 4u <= p.m);
    const device uchar *wp0 = wb + p.w + ulong(col0) * 128ul + ulong(lane) * 4ul;
    const device uchar *sp0 = sb + p.s + (ulong(col0) * 4ul + grp) * 2ul;
    const device uchar *bp0 = bb + p.b + (ulong(col0) * 4ul + grp) * 2ul;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint c = full ? (col0 + r) : min(col0 + r, p.m - 1u);
        float gv[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const ulong wo = full ? (ulong(r) * 128ul + ulong(s) * ws) : ((ulong(s) * pm + c) * 128ul + ulong(lane) * 4ul);
            const ulong so = full ? (ulong(r) * 8ul + ulong(s) * ss) : (((ulong(s) * pm + c) * 4ul + grp) * 2ul);
            const uint cw = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4 *>(full ? (wp0 + wo) : (wb + p.w + wo))));
            const float sc = m1_ld_pbf16(full ? (sp0 + so) : (sb + p.s + so));
            const float bi = m1_ld_pbf16(full ? (bp0 + so) : (bb + p.b + so));
            const float2 d = m1_dot8_f32_raw(cw, x04, x15, x26, x37, float2(0.0f));
            gv[s] = fma((d.x + d.y) + bias_corr, sc, xsum * bi);
        }
        const float g0 = simd_sum(gv[0]);
        const float g1 = simd_sum(gv[1]);
        const float g2 = simd_sum(gv[2]);
        const float g3 = simd_sum(gv[3]);
        if (lane == 0u && col0 + r < p.m) {
            const device float *nr = nr_base + c;
            yp[c] = (nr[0] * mk_sigmoid(g0) + nr[pm] * mk_sigmoid(g1)
                   + nr[2ul * pm] * mk_sigmoid(g2) + nr[3ul * pm] * mk_sigmoid(g3)) * 0.25f;
        }
    }
}

kernel void mk_m1_sh_scalar_route_r1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MKX &mx [[buffer(8)]], uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint row = p.row0;
    if (simd == 0u) {
        mk_topk_softmax_simd_reg(arena + p.x + ulong(row) * p.xs, p.n, p.m, arena + p.y + ulong(row) * p.ys, lane);
    } else if (simd == 1u) {
        constant MKMat &sm = mx.mat[0];
        const device float *x = arena + p.z + ulong(row) * p.zs;
        const uint blocks = p.dim >> 10u;
        const uint g_in = lane >> 1u;
        float acc = 0.0f;
        for (uint kb = 0u; kb < blocks; ++kb) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(
                wb + sm.w + ulong(kb) * 512ul + ulong(lane) * 16ul);
            const ulong sbo = ulong(kb * 16u + g_in) * 2ul;
            float xsum = 0.0f;
            const float d = m1_dot32_pu4_stream(wp, reinterpret_cast<const device float4 *>(x + kb * 1024u + lane * 32u), xsum);
            acc = fma(d, m1_ld_pbf16(sb + sm.s + sbo), fma(xsum, m1_ld_pbf16(bb + sm.b + sbo), acc));
        }
        const float res = simd_sum(acc);
        if (lane == 0u) arena[p.every + ulong(row) * p.pad_k] = res;
    }
}

kernel void mk_m1_moe_down_nb_r4(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                 device const uchar *db [[buffer(2)]], device float *arena [[buffer(3)]],
                                 constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m) return;
    const uint row = p.row0;
    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const device float *routes = arena + p.z + ulong(row) * p.zs;
    const device float *x_row = arena + p.x + ulong(row) * p.xs;
    const uint gr_lane = lane >> 2u;
    const bool full = (col0 + 4u <= p.m);
    const ulong base_w = ulong(col0) * 256ul + ulong(lane) * 8ul;
    const ulong base_sb = (ulong(col0) * 8ul + gr_lane) * 2ul;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint slot = 0u; slot < p.heads; ++slot) {
        const uint eid = as_type<uint>(routes[slot]);
        const float rw = routes[p.heads + slot];
        if (eid >= p.dim) continue;
        const ulong ew = p.w + ulong(eid) * e_w_bytes;
        const ulong es = p.s + ulong(eid) * e_sb_bytes;
        const ulong eb = p.b + ulong(eid) * e_sb_bytes;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x_row + ulong(slot) * 512u + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo;
        const float bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        if (full) {
            const device uchar *wp0 = dw + ew + base_w;
            const device uchar *sp0 = ds + es + base_sb;
            const device uchar *bp0 = db + eb + base_sb;
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
                acc[rr] = fma(v, rw, acc[rr]);
            }
        } else {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint orow = min(col0 + rr, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(dw + ew + ulong(orow) * 256ul + ulong(lane) * 8ul);
                const ulong sbo = (ulong(orow) * 8ul + gr_lane) * 2ul;
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(ds + es + sbo), xsum * m1_ld_pbf16(db + eb + sbo));
                acc[rr] = fma(v, rw, acc[rr]);
            }
        }
    }
    device float *yp = arena + p.y + ulong(row) * p.ys;
    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const float s = simd_sum(acc[rr]);
        if (lane == 0u && col0 + rr < p.m) yp[col0 + rr] = s;
    }
}

kernel void mk_m1_moe_down_shared_nb_r4(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                        device const uchar *db [[buffer(2)]], device const uchar *shw [[buffer(3)]],
                                        device const uchar *shs [[buffer(4)]], device const uchar *shb [[buffer(5)]],
                                        device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m) return;
    const uint row = p.row0;
    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const device float *routes = arena + p.z + ulong(row) * p.zs;
    const device float *x_row = arena + p.x + ulong(row) * p.xs;
    const uint gr_lane = lane >> 2u;
    const bool full = (col0 + 4u <= p.m);
    const ulong base_w = ulong(col0) * 256ul + ulong(lane) * 8ul;
    const ulong base_sb = (ulong(col0) * 8ul + gr_lane) * 2ul;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // 1. All routed experts (slot 0..heads-1)
    for (uint slot = 0u; slot < p.heads; ++slot) {
        const uint eid = as_type<uint>(routes[slot]);
        const float rw = routes[p.heads + slot];
        if (eid >= p.dim) continue;
        const ulong ew = p.w + ulong(eid) * e_w_bytes;
        const ulong es = p.s + ulong(eid) * e_sb_bytes;
        const ulong eb = p.b + ulong(eid) * e_sb_bytes;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x_row + ulong(slot) * 512u + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo;
        const float bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        if (full) {
            const device uchar *wp0 = dw + ew + base_w;
            const device uchar *sp0 = ds + es + base_sb;
            const device uchar *bp0 = db + eb + base_sb;
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
                acc[rr] = fma(v, rw, acc[rr]);
            }
        } else {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint orow = min(col0 + rr, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(dw + ew + ulong(orow) * 256ul + ulong(lane) * 8ul);
                const ulong sbo = (ulong(orow) * 8ul + gr_lane) * 2ul;
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(ds + es + sbo), xsum * m1_ld_pbf16(db + eb + sbo));
                acc[rr] = fma(v, rw, acc[rr]);
            }
        }
    }
    // 2. Fused 9th expert: sigmoid(sh_scalar) * shared_expert.down_proj(sh_mid)
    {
        constant MKMat &sm = mx.mat[0];
        const float sh_w = mk_sigmoid(arena[mx.mat[1].y + ulong(row) * mx.mat[1].ys]);
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + sm.y + ulong(row) * sm.ys + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo;
        const float bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        if (full) {
            const device uchar *wp0 = shw + sm.w + base_w;
            const device uchar *sp0 = shs + sm.s + base_sb;
            const device uchar *bp0 = shb + sm.b + base_sb;
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
                acc[rr] = fma(v, sh_w, acc[rr]);
            }
        } else {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint orow = min(col0 + rr, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(shw + sm.w + ulong(orow) * 256ul + ulong(lane) * 8ul);
                const ulong sbo = (ulong(orow) * 8ul + gr_lane) * 2ul;
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(shs + sm.s + sbo), xsum * m1_ld_pbf16(shb + sm.b + sbo));
                acc[rr] = fma(v, sh_w, acc[rr]);
            }
        }
    }
    device float *yp = arena + p.y + ulong(row) * p.ys;
    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const float s = simd_sum(acc[rr]);
        if (lane == 0u && col0 + rr < p.m) yp[col0 + rr] = s;
    }
}

// ---- Wave 7 High-Occupancy R=8 / 8-Lane / Multi-Row / 2-Pass M1 Native Kernels ----

kernel void mk_m1_linear_q4_k4096_r8(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 8u;
    if (col0 >= p.m) return;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + p.w + ulong(col0) * 2048ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = sb + p.s + (ulong(col0) * 64ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = bb + p.b + (ulong(col0) * 64ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 2048ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 128ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 128ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u) yp[col0 + r] = s;
    }
}

kernel void mk_m1_multi_q4_k2048_r8(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 7u) / 8u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    const ulong mw = x.mat[which].w, ms = x.mat[which].s, mb = x.mat[which].b;
    const uint mm = x.mat[which].m, my = x.mat[which].y, mys = x.mat[which].ys;
    const uint col0 = local * 8u;
    const bool full = (col0 + 8u <= mm);
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbk = ulong(kb * 16u + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + mw + ulong(col0) * 1024ul + wk;
            const device uchar *sp0 = wb + ms + ulong(col0) * 64ul + sbk;
            const device uchar *bp0 = wb + mb + ulong(col0) * 64ul + sbk;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const uint col = min(col0 + r, mm - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + mw + ulong(col) * 1024ul + wk);
                const ulong sbo = ulong(col) * 64ul + sbk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(wb + ms + sbo), fma(xsum, m1_ld_pbf16(wb + mb + sbo), tot[r]));
            }
        }
    }
    device float *yp = arena + my + ulong(p.row0) * mys;
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < mm) yp[col0 + r] = s;
    }
}

kernel void mk_m1_glu_q4_k2048_2p_r2(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (gid / 32u) * 2u;
    constant MKMat &m0 = mx.mat[0];
    constant MKMat &m1 = mx.mat[1];
    if (first >= m0.m) return;
    constant MK &p = mx.p;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    float tot[2] = {0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + m0.w + ulong(first) * 1024ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = wb + m0.s + (ulong(first) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = wb + m0.b + (ulong(first) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float va = mk_act(simd_sum(tot[r]), mx.act_a);
        if (lane == 0u) yp[first + r] = va;
    }
    tot[0] = 0.0f; tot[1] = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + m1.w + ulong(first) * 1024ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = wb + m1.s + (ulong(first) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = wb + m1.b + (ulong(first) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float vb = mk_act(simd_sum(tot[r]), mx.act_b);
        if (lane == 0u) {
            const float va = yp[first + r];
            yp[first + r] = (mx.kind == 0u) ? (va + vb) : (va * vb);
        }
    }
}

// 8-lane/stream parallel hyper_up_mix (R=2, 16-byte loads per lane, butterfly shuffle!)
kernel void mk_m1_hyper_up_mix_8l_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 2u;
    if (col0 >= p.m) return;
    const uint s = lane >> 3u;     // stream 0..3
    const uint sub = lane & 7u;    // 0..7 -> 32 elements = 16 bytes per lane!
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + sub * 32u);
    float2 x04[4], x15[4], x26[4], x37[4];
    float xsum, bias_corr;
    m1_load_x32_f2(xp, x04, x15, x26, x37, xsum, bias_corr);
    const ulong pm = ulong(p.m);
    const ulong orow0 = ulong(s) * pm + col0;
    const device uchar *wp0 = wb + p.w + orow0 * 128ul + ulong(sub) * 16ul;
    const device uchar *sp0 = sb + p.s + (orow0 * 4ul + (sub >> 1u)) * 2ul;
    const device uchar *bp0 = bb + p.b + (orow0 * 4ul + (sub >> 1u)) * 2ul;
    const device float *nr_s = arena + p.z + ulong(p.row0) * p.zs + ulong(s) * pm + col0;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 128ul);
        float v = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 8ul), xsum * m1_ld_pbf16(bp0 + ulong(r) * 8ul));
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        const float term = (sub == 0u) ? (nr_s[r] * mk_sigmoid(v)) : 0.0f;
        const float t0 = simd_shuffle(term, 0u);
        const float t1 = simd_shuffle(term, 8u);
        const float t2 = simd_shuffle(term, 16u);
        const float t3 = simd_shuffle(term, 24u);
        if (lane == 0u) yp[col0 + r] = ((t0 + t1) + (t2 + t3)) * 0.25f;
    }
}

// Multi-row R=4, S=8 SIMDs/TG hyper_down_gate for K=8192 (4x fewer x reads, 1 kb per SIMD!)
kernel void mk_m1_hyper_down_gate_r4_s8(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                        device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8][4];
    const uint col0 = tgid * 4u;
    if (col0 >= p.m) return;
    const uint kb = simd; // 0..7 covers all 8192 elements in 1 pass!
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + kb * 1024u + lane * 32u);
    float2 x04[4], x15[4], x26[4], x37[4];
    float xsum, bias_corr;
    m1_load_x32_f2(xp, x04, x15, x26, x37, xsum, bias_corr);
    const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
    const ulong sbk = ulong(kb * 16u + (lane >> 1u)) * 2ul;
    const device uchar *wp0 = wb + p.w + ulong(col0) * 4096ul + wk;
    const device uchar *sp0 = sb + p.s + ulong(col0) * 256ul + sbk;
    const device uchar *bp0 = bb + p.b + ulong(col0) * 256ul + sbk;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 4096ul);
        const float v = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 256ul), xsum * m1_ld_pbf16(bp0 + ulong(r) * 256ul));
        const float s = simd_sum(v);
        if (lane == 0u) sr[simd][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 4u) {
        float sum = (sr[0][lane] + sr[1][lane]) + (sr[2][lane] + sr[3][lane])
                  + (sr[4][lane] + sr[5][lane]) + (sr[6][lane] + sr[7][lane]);
        const float v = sum / float(p.heads);
        const uint col = col0 + lane;
        arena[p.y + ulong(p.row0) * p.ys + col] = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
    }
}

// 2-pass dead-register R=8 MoE gate+up with half2 x (16 regs) + float2 acc (zero spill!)
kernel void mk_m1_moe_gate_up_2p_r8_hx(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                       device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                       device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                       device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                       uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = p.m >> 3u; // p.m % 8 == 0
    const uint slot = simd / r_tiles;
    const uint first = (simd % r_tiles) * 8u;
    if (slot >= p.heads) return;
    const uint row = p.row0;
    const uint eid = as_type<uint>(arena[p.z + ulong(row) * p.zs + slot]);
    if (eid >= p.dim) return;
    const ulong ew = ulong(eid) * ulong(p.m) * 1024ul + ulong(first) * 1024ul;
    const ulong esb = ulong(eid) * ulong(p.m) * 64ul + ulong(first) * 64ul;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(row) * p.xs;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m + first;

    // Pass 1: GATE
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = gw + mx.mat[0].w + ew + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = gs + mx.mat[0].s + esb + ulong(kb * 16u + g_in) * 2ul;
        const device uchar *bp0 = gb + mx.mat[0].b + esb + ulong(kb * 16u + g_in) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float gv = simd_sum(tot[r]);
        if (lane == 0u) out[r] = gv * mk_sigmoid(gv);
    }

    // Pass 2: UP (tot[] reused, zero extra live regs!)
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) tot[r] = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = uw + mx.mat[1].w + ew + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = us + mx.mat[1].s + esb + ulong(kb * 16u + g_in) * 2ul;
        const device uchar *bp0 = ub + mx.mat[1].b + esb + ulong(kb * 16u + g_in) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float uv = simd_sum(tot[r]);
        if (lane == 0u) out[r] *= uv;
    }
}

// Fused MoE gate+up + 9th shared_expert GLU (5-buffer, separate non-aliasing branches for Apple7!)
kernel void mk_m1_moe_gate_up_shared_2p_r8_hx(device const uchar *gw [[buffer(0)]], device const uchar *uw [[buffer(1)]],
                                              device const uchar *shg [[buffer(2)]], device const uchar *shu [[buffer(3)]],
                                              device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
                                              uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = p.m >> 3u; // p.m % 8 == 0
    const uint slot = simd / r_tiles;
    const uint first = (simd % r_tiles) * 8u;
    if (slot > p.heads) return;
    const uint row = p.row0;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(row) * p.xs;

    if (slot == p.heads) {
        // Slot 8: shared_expert GLU (directly accesses shg/shu buffers, no cross-buffer pointer select!)
        const ulong fw = ulong(first) * 1024ul, fsb = ulong(first) * 64ul;
        device float *out = arena + mx.mat[2].y + ulong(row) * mx.mat[2].ys + first;
        float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint kb = 0u; kb < 2u; ++kb) {
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum, bias_corr;
            m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
            const device uchar *wp0 = shg + mx.mat[2].w + fw + ulong(kb) * 512ul + ulong(lane) * 16ul;
            const device uchar *sp0 = shg + mx.mat[2].s + fsb + ulong(kb * 16u + g_in) * 2ul;
            const device uchar *bp0 = shg + mx.mat[2].b + fsb + ulong(kb * 16u + g_in) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const float gv = simd_sum(tot[r]);
            if (lane == 0u) out[r] = gv * mk_sigmoid(gv);
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) tot[r] = 0.0f;
        #pragma unroll
        for (uint kb = 0u; kb < 2u; ++kb) {
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum, bias_corr;
            m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
            const device uchar *wp0 = shu + mx.mat[3].w + fw + ulong(kb) * 512ul + ulong(lane) * 16ul;
            const device uchar *sp0 = shu + mx.mat[3].s + fsb + ulong(kb * 16u + g_in) * 2ul;
            const device uchar *bp0 = shu + mx.mat[3].b + fsb + ulong(kb * 16u + g_in) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const float uv = simd_sum(tot[r]);
            if (lane == 0u) out[r] *= uv;
        }
        return;
    }

    // Slots 0..heads-1: routed experts (directly accesses gw/uw buffers!)
    const uint eid = as_type<uint>(arena[p.z + ulong(row) * p.zs + slot]);
    if (eid >= p.dim) return;
    const ulong ew = ulong(eid) * ulong(p.m) * 1024ul + ulong(first) * 1024ul;
    const ulong esb = ulong(eid) * ulong(p.m) * 64ul + ulong(first) * 64ul;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m + first;

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = gw + mx.mat[0].w + ew + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = gw + mx.mat[0].s + esb + ulong(kb * 16u + g_in) * 2ul;
        const device uchar *bp0 = gw + mx.mat[0].b + esb + ulong(kb * 16u + g_in) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float gv = simd_sum(tot[r]);
        if (lane == 0u) out[r] = gv * mk_sigmoid(gv);
    }

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) tot[r] = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = uw + mx.mat[1].w + ew + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = uw + mx.mat[1].s + esb + ulong(kb * 16u + g_in) * 2ul;
        const device uchar *bp0 = uw + mx.mat[1].b + esb + ulong(kb * 16u + g_in) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float uv = simd_sum(tot[r]);
        if (lane == 0u) out[r] *= uv;
    }
}

// ---- Wave 9 16-byte-aligned uint4 (ld128) + ushort (al2) M1 Native Kernels (aligned_q4_buf!) ----

kernel void mk_m1_linear_q4_k2048_r8_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 8u;
    if (col0 >= p.m) return;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    const bool full = (col0 + 8u <= p.m);
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
        const ulong sbk = ulong(kb * 16u + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + p.w + ulong(col0) * 1024ul + wk;
            const device uchar *sp0 = sb + p.s + ulong(col0) * 64ul + sbk;
            const device uchar *bp0 = bb + p.b + ulong(col0) * 64ul + sbk;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const uint4 cw = *reinterpret_cast<const device uint4 *>(wp0 + ulong(r) * 1024ul);
                tot[r] = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_bf16_al2(bp0 + ulong(r) * 64ul), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const uint col = min(col0 + r, p.m - 1u);
                const uint4 cw = *reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * 1024ul + wk);
                const ulong sbo = ulong(col) * 64ul + sbk;
                tot[r] = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sb + p.s + sbo), fma(xsum, m1_ld_bf16_al2(bb + p.b + sbo), tot[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
    }
}

kernel void mk_m1_linear_q4_k4096_r8_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 8u;
    if (col0 >= p.m) return;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const uint g_in = lane >> 1u;
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + p.w + ulong(col0) * 2048ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = sb + p.s + (ulong(col0) * 64ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = bb + p.b + (ulong(col0) * 64ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint4 cw = *reinterpret_cast<const device uint4 *>(wp0 + ulong(r) * 2048ul);
            tot[r] = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sp0 + ulong(r) * 128ul), fma(xsum, m1_ld_bf16_al2(bp0 + ulong(r) * 128ul), tot[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u) yp[col0 + r] = s;
    }
}

kernel void mk_m1_multi_q4_k2048_r4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = x.mat[which].m >> 2u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    const ulong mw = x.mat[which].w, ms = x.mat[which].s, mb = x.mat[which].b;
    const uint my = x.mat[which].y, mys = x.mat[which].ys;
    const uint col0 = local * 4u;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + mw + ulong(col0) * 1024ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = wb + ms + (ulong(col0) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = wb + mb + (ulong(col0) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint4 cw = *reinterpret_cast<const device uint4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_bf16_al2(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    device float *yp = arena + my + ulong(p.row0) * mys;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u) yp[col0 + r] = s;
    }
}

kernel void mk_m1_hyper_down_gate_r4_s8_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                             device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                             constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8][4];
    const uint col0 = tgid * 4u;
    if (col0 >= p.m) return;
    const uint kb = simd;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + kb * 1024u + lane * 32u);
    float2 x04[4], x15[4], x26[4], x37[4];
    float xsum, bias_corr;
    m1_load_x32_f2(xp, x04, x15, x26, x37, xsum, bias_corr);
    const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
    const ulong sbk = ulong(kb * 16u + (lane >> 1u)) * 2ul;
    const device uchar *wp0 = wb + p.w + ulong(col0) * 4096ul + wk;
    const device uchar *sp0 = sb + p.s + ulong(col0) * 256ul + sbk;
    const device uchar *bp0 = bb + p.b + ulong(col0) * 256ul + sbk;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint4 cw = *reinterpret_cast<const device uint4 *>(wp0 + ulong(r) * 4096ul);
        const float v = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sp0 + ulong(r) * 256ul), xsum * m1_ld_bf16_al2(bp0 + ulong(r) * 256ul));
        const float s = simd_sum(v);
        if (lane == 0u) sr[simd][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 4u) {
        float sum = (sr[0][lane] + sr[1][lane]) + (sr[2][lane] + sr[3][lane])
                  + (sr[4][lane] + sr[5][lane]) + (sr[6][lane] + sr[7][lane]);
        const float v = sum / float(p.heads);
        const uint col = col0 + lane;
        arena[p.y + ulong(p.row0) * p.ys + col] = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
    }
}

kernel void mk_m1_hyper_up_mix_8l_r2_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 2u;
    if (col0 >= p.m) return;
    const uint s = lane >> 3u;
    const uint sub = lane & 7u;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + sub * 32u);
    float2 x04[4], x15[4], x26[4], x37[4];
    float xsum, bias_corr;
    m1_load_x32_f2(xp, x04, x15, x26, x37, xsum, bias_corr);
    const ulong pm = ulong(p.m);
    const ulong orow0 = ulong(s) * pm + col0;
    const device uchar *wp0 = wb + p.w + orow0 * 128ul + ulong(sub) * 16ul;
    const device uchar *sp0 = sb + p.s + (orow0 * 4ul + (sub >> 1u)) * 2ul;
    const device uchar *bp0 = bb + p.b + (orow0 * 4ul + (sub >> 1u)) * 2ul;
    const device float *nr_s = arena + p.z + ulong(p.row0) * p.zs + ulong(s) * pm + col0;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint4 cw = *reinterpret_cast<const device uint4 *>(wp0 + ulong(r) * 128ul);
        float v = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr), m1_ld_bf16_al2(sp0 + ulong(r) * 8ul), xsum * m1_ld_bf16_al2(bp0 + ulong(r) * 8ul));
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        const float term = (sub == 0u) ? (nr_s[r] * mk_sigmoid(v)) : 0.0f;
        const float t0 = simd_shuffle(term, 0u);
        const float t1 = simd_shuffle(term, 8u);
        const float t2 = simd_shuffle(term, 16u);
        const float t3 = simd_shuffle(term, 24u);
        if (lane == 0u) yp[col0 + r] = ((t0 + t1) + (t2 + t3)) * 0.25f;
    }
}

// Branchless multi_q4 R=4 (all mat[k].m % 4 == 0, tg=64!)
kernel void mk_m1_multi_q4_k2048_r4_nb(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = x.mat[which].m >> 2u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    const ulong mw = x.mat[which].w, ms = x.mat[which].s, mb = x.mat[which].b;
    const uint my = x.mat[which].y, mys = x.mat[which].ys;
    const uint col0 = local * 4u;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const device uchar *wp0 = wb + mw + ulong(col0) * 1024ul + ulong(kb) * 512ul + ulong(lane) * 16ul;
        const device uchar *sp0 = wb + ms + (ulong(col0) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        const device uchar *bp0 = wb + mb + (ulong(col0) * 32ul + ulong(kb * 16u + g_in)) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 1024ul);
            tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * 64ul), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * 64ul), tot[r]));
        }
    }
    device float *yp = arena + my + ulong(p.row0) * mys;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u) yp[col0 + r] = s;
    }
}

// Zero-barrier R=8 MoE down (standalone & fused 9th shared expert, branchless M%8==0!)
kernel void mk_m1_moe_down_nb_r8(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                 device const uchar *db [[buffer(2)]], device float *arena [[buffer(3)]],
                                 constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 8u;
    if (col0 >= p.m) return;
    const uint row = p.row0;
    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const device float *routes = arena + p.z + ulong(row) * p.zs;
    const device float *x_row = arena + p.x + ulong(row) * p.xs;
    const uint gr_lane = lane >> 2u;
    const ulong base_w = ulong(col0) * 256ul + ulong(lane) * 8ul;
    const ulong base_sb = (ulong(col0) * 8ul + gr_lane) * 2ul;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint slot = 0u; slot < p.heads; ++slot) {
        const uint eid = as_type<uint>(routes[slot]);
        const float rw = routes[p.heads + slot];
        if (eid >= p.dim) continue;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x_row + ulong(slot) * 512u + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo, bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        const device uchar *wp0 = dw + p.w + ulong(eid) * e_w_bytes + base_w;
        const device uchar *sp0 = ds + p.s + ulong(eid) * e_sb_bytes + base_sb;
        const device uchar *bp0 = db + p.b + ulong(eid) * e_sb_bytes + base_sb;
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
            float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
            d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
            const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
            acc[rr] = fma(v, rw, acc[rr]);
        }
    }
    device float *yp = arena + p.y + ulong(row) * p.ys;
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        const float s = simd_sum(acc[rr]);
        if (lane == 0u) yp[col0 + rr] = s;
    }
}

kernel void mk_m1_moe_down_shared_nb_r8(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                        device const uchar *db [[buffer(2)]], device const uchar *shw [[buffer(3)]],
                                        device const uchar *shs [[buffer(4)]], device const uchar *shb [[buffer(5)]],
                                        device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint col0 = (gid / 32u) * 8u;
    if (col0 >= p.m) return;
    const uint row = p.row0;
    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const device float *routes = arena + p.z + ulong(row) * p.zs;
    const device float *x_row = arena + p.x + ulong(row) * p.xs;
    const uint gr_lane = lane >> 2u;
    const ulong base_w = ulong(col0) * 256ul + ulong(lane) * 8ul;
    const ulong base_sb = (ulong(col0) * 8ul + gr_lane) * 2ul;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint slot = 0u; slot < p.heads; ++slot) {
        const uint eid = as_type<uint>(routes[slot]);
        const float rw = routes[p.heads + slot];
        if (eid >= p.dim) continue;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x_row + ulong(slot) * 512u + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo, bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        const device uchar *wp0 = dw + p.w + ulong(eid) * e_w_bytes + base_w;
        const device uchar *sp0 = ds + p.s + ulong(eid) * e_sb_bytes + base_sb;
        const device uchar *bp0 = db + p.b + ulong(eid) * e_sb_bytes + base_sb;
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
            float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
            d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
            const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
            acc[rr] = fma(v, rw, acc[rr]);
        }
    }
    {
        constant MKMat &sm = mx.mat[0];
        const float sh_w = mk_sigmoid(arena[mx.mat[1].y + ulong(row) * mx.mat[1].ys]);
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + sm.y + ulong(row) * sm.ys + lane * 16u);
        const float4 a0 = xp4[0], b0 = xp4[1], a1 = xp4[2], b1 = xp4[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo, bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        const device uchar *wp0 = shw + sm.w + base_w;
        const device uchar *sp0 = shs + sm.s + base_sb;
        const device uchar *bp0 = shb + sm.b + base_sb;
        #pragma unroll
        for (uint rr = 0u; rr < 8u; ++rr) {
            const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(rr) * 256ul);
            float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
            d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
            const float v = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(rr) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(rr) * 16ul));
            acc[rr] = fma(v, sh_w, acc[rr]);
        }
    }
    device float *yp = arena + p.y + ulong(row) * p.ys;
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        const float s = simd_sum(acc[rr]);
        if (lane == 0u) yp[col0 + rr] = s;
    }
}

// Clean zero-fallback GDN single-row decode: 4 dv rows per SIMD (4x fewer exp/log/rsqrt & q/k loads!)
kernel void mk_m1_gdn_decode_d128_r4(device const uchar *a_log [[buffer(0)]],
                                     device const uchar *dt_bias [[buffer(1)]],
                                     device float *arena [[buffer(2)]],
                                     device float *state [[buffer(3)]],
                                     constant MK &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_id = gid / 32u;
    const uint dv_tiles = p.m >> 2u; // p.m % 4 == 0
    const uint hv = simd_id / dv_tiles;
    if (hv >= p.heads) return;
    const uint dv0 = (simd_id % dv_tiles) * 4u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const uint row = p.row0;

    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const device float *row_qkv = arena + p.x + ulong(row) * p.xs;
    const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
    const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
    const float a_val = arena[p.y + ulong(row) * p.ys + hv];
    const float b_val = arena[p.z + ulong(row) * p.zs + hv];

    const float sp_in = a_val + dt_b;
    const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
    const float g_val = metal::precise::exp(-a_exp * sp);
    const float beta_val = mk_sigmoid(b_val);

    const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * 0.08838834764831845f; // rsqrt(128)
    const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
    const float4 qn4 = qq4 * q_inv;
    const float4 kn4 = kk4 * k_inv;

    const device float *v_ptr = row_qkv + 2u * key_dim + ulong(hv) * p.m + dv0;
    device float *out_ptr = arena + p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv0;
    device float4 *st_base = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0) * 128ul);

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        device float4 *stp = st_base + r * 32u;
        float4 st4 = stp[lane] * g_val;
        const float kv_mem = simd_sum(dot(st4, kn4));
        const float delta = (v_ptr[r] - kv_mem) * beta_val;
        st4 = fma(kn4, delta, st4);
        stp[lane] = st4;
        const float out = simd_sum(dot(st4, qn4));
        if (lane == 0u) out_ptr[r] = out;
    }
}

// ---- Wave 10A: 3-way fused M=1 GDN (conv_silu + gdn_decode + gdn_norm_gate, -60 dispatches/tok!) ----
inline float m1_conv4_silu(device const float *src_row, device float *ring, device const uchar *cw,
                           ulong cw_off, uint cw_dt, ulong conv_n, long pos0,
                           ulong h0_idx, ulong h1_idx, ulong h2_idx, ulong pos_wr, uint c, bool wr) {
    const float x_cur = src_row[c];
    const float h0 = (pos0 >= 3l) ? ring[h0_idx * conv_n + c] : 0.0f;
    const float h1 = (pos0 >= 2l) ? ring[h1_idx * conv_n + c] : 0.0f;
    const float h2 = (pos0 >= 1l) ? ring[h2_idx * conv_n + c] : 0.0f;
    const float4 wt = mk_load4(cw, cw_off, cw_dt, ulong(c) * 4ul);
    const float acc = fma(wt.x, h0, fma(wt.y, h1, fma(wt.z, h2, wt.w * x_cur)));
    if (wr) ring[pos_wr * conv_n + c] = x_cur;
    return acc * mk_sigmoid(acc);
}

// Buffers: 0=a_log, 1=dt_bias, 2=conv_ring, 3=conv_w, 4=norm_w, 5=gdn_state, 6=arena.
// Grid: v_heads * 512, group 512 (32 TGs x 16 SIMDs/TG, Wave 19 2-row dv pipelined: 33.2 us, 89% R/W BW ceiling!).
kernel void mk_m1_gdn_conv_delta_norm_gate_r1(device const uchar *a_log [[buffer(0)]],
                                              device const uchar *dt_bias [[buffer(1)]],
                                              device float *ring [[buffer(2)]],
                                              device const uchar *cw [[buffer(3)]],
                                              device const uchar *nw [[buffer(4)]],
                                              device float *state [[buffer(5)]],
                                              device float *arena [[buffer(6)]],
                                              constant MKX &mx [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint lid [[thread_position_in_threadgroup]],
                                              uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float q_tg[128];
    alignas(16) threadgroup float k_tg[128];
    alignas(16) threadgroup float v_tg[128];
    alignas(16) threadgroup float o_tg[128];

    constant MK &p = mx.p;
    const uint hv = tgid;
    if (hv >= p.heads) return;
    const uint g_ratio = p.heads / p.kv_heads;
    const uint hk = hv / g_ratio;
    const uint k_dim = p.kv_heads * 128u;
    const ulong conv_n = ulong(mx.mat[0].m);
    const ulong cw_off = mx.mat[0].w;
    const uint cw_dt = mx.mat[0].sdtype;
    const uint row = p.row0;
    const long pos0 = long(p.pos) + long(row);
    const ulong cap = ulong(p.capacity);
    const ulong pos_wr = ulong(p.pos + row) % cap;
    const ulong h0_idx = (pos0 >= 3l) ? (ulong(pos0 - 3l) % cap) : 0ul;
    const ulong h1_idx = (pos0 >= 2l) ? (ulong(pos0 - 2l) % cap) : 0ul;
    const ulong h2_idx = (pos0 >= 1l) ? (ulong(pos0 - 1l) % cap) : 0ul;
    const device float *src_row = arena + p.x + ulong(row) * p.xs;
    const bool write_qk = ((hv % g_ratio) == 0u);

    if (lid < 128u) {
        q_tg[lid] = m1_conv4_silu(src_row, ring, cw, cw_off, cw_dt, conv_n, pos0, h0_idx, h1_idx, h2_idx, pos_wr, hk * 128u + lid, write_qk);
    } else if (lid < 256u) {
        const uint d = lid - 128u;
        k_tg[d] = m1_conv4_silu(src_row, ring, cw, cw_off, cw_dt, conv_n, pos0, h0_idx, h1_idx, h2_idx, pos_wr, k_dim + hk * 128u + d, write_qk);
    } else if (lid < 384u) {
        const uint d = lid - 256u;
        v_tg[d] = m1_conv4_silu(src_row, ring, cw, cw_off, cw_dt, conv_n, pos0, h0_idx, h1_idx, h2_idx, pos_wr, 2u * k_dim + hv * 128u + d, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float a_val = arena[p.y + ulong(row) * p.ys + hv];
    const float b_val = arena[p.z + ulong(row) * p.zs + hv];
    const float sp_in = a_val + dt_b;
    const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
    const float g_val = metal::precise::exp(-a_exp * sp);
    const float beta_val = mk_sigmoid(b_val);

    const float4 qq4 = reinterpret_cast<const threadgroup float4 *>(q_tg)[lane];
    const float4 kk4 = reinterpret_cast<const threadgroup float4 *>(k_tg)[lane];
    const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * 0.08838834764831845f;
    const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
    const float4 qn4 = qq4 * q_inv;
    const float4 kn4 = kk4 * k_inv;

    device float4 *st_head = reinterpret_cast<device float4 *>(state + ulong(hv) * 16384ul);
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < 4u; ++step) {
        const uint dv0 = simd + (step * 2u + 0u) * 16u;
        const uint dv1 = simd + (step * 2u + 1u) * 16u;
        device float4 *p0 = st_head + dv0 * 32u;
        device float4 *p1 = st_head + dv1 * 32u;
        float4 s0 = p0[lane] * g_val;
        float4 s1 = p1[lane] * g_val;
        const float d0 = (v_tg[dv0] - simd_sum(dot(s0, kn4))) * beta_val;
        const float d1 = (v_tg[dv1] - simd_sum(dot(s1, kn4))) * beta_val;
        s0 = fma(kn4, d0, s0);
        s1 = fma(kn4, d1, s1);
        p0[lane] = s0;
        p1[lane] = s1;
        const float o0 = simd_sum(dot(s0, qn4));
        const float o1 = simd_sum(dot(s1, qn4));
        if (lane == 0u) { o_tg[dv0] = o0; o_tg[dv1] = o1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        const float4 xv = reinterpret_cast<const threadgroup float4 *>(o_tg)[lane];
        const float norm_eps = as_type<float>(mx.mat[1].m);
        const float inv = metal::precise::rsqrt(simd_sum(dot(xv, xv)) / 128.0f + norm_eps);
        const device float4 *zp = reinterpret_cast<const device float4 *>(arena + mx.mat[0].y + ulong(row) * mx.mat[0].ys + ulong(hv) * 128u);
        device float4 *yp = reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k + ulong(hv) * 128u);
        const float4 zv = zp[lane];
        const float4 gate = (p.act_b == 2u)
            ? float4(mk_sigmoid(zv.x), mk_sigmoid(zv.y), mk_sigmoid(zv.z), mk_sigmoid(zv.w))
            : float4(zv.x * mk_sigmoid(zv.x), zv.y * mk_sigmoid(zv.y), zv.z * mk_sigmoid(zv.z), zv.w * mk_sigmoid(zv.w));
        const float4 wv = mk_load4(nw, mx.mat[1].w, mx.mat[1].sdtype, ulong(lane) * 4ul);
        yp[lane] = (xv * inv * wv) * gate;
    }
}

// ---- Wave 13: Cherry-Picked Zero-Regression M=2..8 Verify Kernels ----
// 1. Weight-stationary zero-register-array hyper_down_gate (Wave 10B: 27.6 us at M=4 = 5.4x faster, 46.9 us at M=8 = 3.3x faster!)
inline void m1_dot32_u4_pair_x(uint4 cw0, uint4 cw1, const device float4 *xp,
                               thread float &d0, thread float &d1, thread float &xsum) {
    float xe = 0.0f, xo = 0.0f;
    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float4 a = xp[c * 2u];
        const float4 b = xp[c * 2u + 1u];
        xe += (a.x + a.z) + (b.x + b.z);
        xo += (a.y + a.w) + (b.y + b.w);
        const float2 x04 = float2(a.x, b.x), x15 = float2(a.y, b.y);
        const float2 x26 = float2(a.z, b.z), x37 = float2(a.w, b.w);
        acc0 = m1_dot8_f32_raw(cw0[c], x04, x15, x26, x37, acc0);
        acc1 = m1_dot8_f32_raw(cw1[c], x04, x15, x26, x37, acc1);
    }
    xsum = xe + xo;
    d0 = acc0.x + acc0.y;
    d1 = acc1.x + acc1.y;
}

template <uint TMAX>
inline void m1_hyper_down_gate_v_al16(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                      device float *arena, constant MK &p, threadgroup float *sr,
                                      uint tgid, uint simd, uint lane) {
    const uint col0 = tgid * 2u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, TMAX);
    const uint kb = simd;
    const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
    const ulong sbk = ulong(kb * 16u + (lane >> 1u)) * 2ul;
    const device uchar *wp0 = wb + p.w + ulong(col0) * 4096ul + wk;
    const device uchar *sp0 = sb + p.s + ulong(col0) * 256ul + sbk;
    const device uchar *bp0 = bb + p.b + ulong(col0) * 256ul + sbk;
    const uint4 cw0 = *reinterpret_cast<const device uint4 *>(wp0);
    const uint4 cw1 = *reinterpret_cast<const device uint4 *>(wp0 + 4096ul);
    const float sc0 = m1_ld_bf16_al2(sp0), bi0 = m1_ld_bf16_al2(bp0);
    const float sc1 = m1_ld_bf16_al2(sp0 + 256ul), bi1 = m1_ld_bf16_al2(bp0 + 256ul);
    const device float *x_base = arena + p.x + kb * 1024u + lane * 32u;
    for (uint t = 0u; t < rows; ++t) {
        const device float4 *xp = reinterpret_cast<const device float4 *>(x_base + ulong(p.row0 + t) * p.xs);
        float d0, d1, xsum;
        m1_dot32_u4_pair_x(cw0, cw1, xp, d0, d1, xsum);
        const float s0 = simd_sum(fma(d0, sc0, xsum * bi0));
        const float s1 = simd_sum(fma(d1, sc1, xsum * bi1));
        if (lane == 0u) {
            sr[(simd * 2u + 0u) * TMAX + t] = s0;
            sr[(simd * 2u + 1u) * TMAX + t] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 2u * rows) {
        const uint r = lane / rows, t = lane % rows;
        const float sum = (sr[(0u * 2u + r) * TMAX + t] + sr[(1u * 2u + r) * TMAX + t])
                        + (sr[(2u * 2u + r) * TMAX + t] + sr[(3u * 2u + r) * TMAX + t])
                        + (sr[(4u * 2u + r) * TMAX + t] + sr[(5u * 2u + r) * TMAX + t])
                        + (sr[(6u * 2u + r) * TMAX + t] + sr[(7u * 2u + r) * TMAX + t]);
        const uint col = col0 + r;
        float out = sum;
        if (p.pad_k != 0u) {
            const float g = sum / float(p.heads);
            out = (col < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
        }
        arena[p.y + ulong(p.row0 + t) * p.ys + col] = out;
    }
}

kernel void mk_m1_hyper_down_gate_v4_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8u * 2u * 4u];
    m1_hyper_down_gate_v_al16<4u>(wb, sb, bb, arena, p, sr, tgid, simd, lane);
}
kernel void mk_m1_hyper_down_gate_v8_al16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8u * 2u * 8u];
    m1_hyper_down_gate_v_al16<8u>(wb, sb, bb, arena, p, sr, tgid, simd, lane);
}

// 2. shared-expert glu verify (K=2048, M=512): v4 (37.9 us vs 61.5 us!), v8 (zero-array simd_sum inside t loop!)
kernel void mk_m1_glu_q4_k2048_v4_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col = gid / 32u;
    if (col >= m0.m) return;
    const uint rows = min(p.rows, 4u);
    const uint g_in = lane >> 1u;
    const ulong sbk0 = ulong(g_in) * 2ul, sbk1 = ulong(16u + g_in) * 2ul;
    const uint4 gw0 = *reinterpret_cast<const device uint4 *>(wb + m0.w + ulong(col) * 1024ul + ulong(lane) * 16ul);
    const uint4 uw0 = *reinterpret_cast<const device uint4 *>(wb + m1.w + ulong(col) * 1024ul + ulong(lane) * 16ul);
    const float gs0 = m1_ld_bf16_al2(wb + m0.s + ulong(col) * 64ul + sbk0);
    const float gb0 = m1_ld_bf16_al2(wb + m0.b + ulong(col) * 64ul + sbk0);
    const float us0 = m1_ld_bf16_al2(wb + m1.s + ulong(col) * 64ul + sbk0);
    const float ub0 = m1_ld_bf16_al2(wb + m1.b + ulong(col) * 64ul + sbk0);
    const uint4 gw1 = *reinterpret_cast<const device uint4 *>(wb + m0.w + ulong(col) * 1024ul + 512ul + ulong(lane) * 16ul);
    const uint4 uw1 = *reinterpret_cast<const device uint4 *>(wb + m1.w + ulong(col) * 1024ul + 512ul + ulong(lane) * 16ul);
    const float gs1 = m1_ld_bf16_al2(wb + m0.s + ulong(col) * 64ul + sbk1);
    const float gb1 = m1_ld_bf16_al2(wb + m0.b + ulong(col) * 64ul + sbk1);
    const float us1 = m1_ld_bf16_al2(wb + m1.s + ulong(col) * 64ul + sbk1);
    const float ub1 = m1_ld_bf16_al2(wb + m1.b + ulong(col) * 64ul + sbk1);
    const device float *x_base = arena + p.x + lane * 32u;
    for (uint t = 0u; t < rows; ++t) {
        const device float4 *xp0 = reinterpret_cast<const device float4 *>(x_base + ulong(p.row0 + t) * p.xs);
        const device float4 *xp1 = xp0 + 256u;
        float d0, d1, xsum;
        m1_dot32_u4_pair_x(gw0, uw0, xp0, d0, d1, xsum);
        float gacc = fma(d0, gs0, xsum * gb0);
        float uacc = fma(d1, us0, xsum * ub0);
        m1_dot32_u4_pair_x(gw1, uw1, xp1, d0, d1, xsum);
        gacc = fma(d0, gs1, fma(xsum, gb1, gacc));
        uacc = fma(d1, us1, fma(xsum, ub1, uacc));
        const float va = simd_sum(gacc);
        const float vb = simd_sum(uacc);
        if (lane == 0u) arena[p.y + ulong(p.row0 + t) * p.ys + col] = (va * mk_sigmoid(va)) * vb;
    }
}

kernel void mk_m1_glu_q4_k2048_v8_al16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    const uint col = gid / 32u;
    if (col >= m0.m) return;
    const uint rows = min(p.rows, 8u);
    const uint g_in = lane >> 1u;
    const ulong sbk0 = ulong(g_in) * 2ul, sbk1 = ulong(16u + g_in) * 2ul;
    const uint4 gw0 = *reinterpret_cast<const device uint4 *>(wb + m0.w + ulong(col) * 1024ul + ulong(lane) * 16ul);
    const uint4 uw0 = *reinterpret_cast<const device uint4 *>(wb + m1.w + ulong(col) * 1024ul + ulong(lane) * 16ul);
    const float gs0 = m1_ld_bf16_al2(wb + m0.s + ulong(col) * 64ul + sbk0);
    const float gb0 = m1_ld_bf16_al2(wb + m0.b + ulong(col) * 64ul + sbk0);
    const float us0 = m1_ld_bf16_al2(wb + m1.s + ulong(col) * 64ul + sbk0);
    const float ub0 = m1_ld_bf16_al2(wb + m1.b + ulong(col) * 64ul + sbk0);
    const uint4 gw1 = *reinterpret_cast<const device uint4 *>(wb + m0.w + ulong(col) * 1024ul + 512ul + ulong(lane) * 16ul);
    const uint4 uw1 = *reinterpret_cast<const device uint4 *>(wb + m1.w + ulong(col) * 1024ul + 512ul + ulong(lane) * 16ul);
    const float gs1 = m1_ld_bf16_al2(wb + m0.s + ulong(col) * 64ul + sbk1);
    const float gb1 = m1_ld_bf16_al2(wb + m0.b + ulong(col) * 64ul + sbk1);
    const float us1 = m1_ld_bf16_al2(wb + m1.s + ulong(col) * 64ul + sbk1);
    const float ub1 = m1_ld_bf16_al2(wb + m1.b + ulong(col) * 64ul + sbk1);
    const device float *x_base = arena + p.x + lane * 32u;
    for (uint t = 0u; t < rows; ++t) {
        const device float4 *xp0 = reinterpret_cast<const device float4 *>(x_base + ulong(p.row0 + t) * p.xs);
        const device float4 *xp1 = xp0 + 256u;
        float d0, d1, xsum;
        m1_dot32_u4_pair_x(gw0, uw0, xp0, d0, d1, xsum);
        float gacc = fma(d0, gs0, xsum * gb0);
        float uacc = fma(d1, us0, xsum * ub0);
        m1_dot32_u4_pair_x(gw1, uw1, xp1, d0, d1, xsum);
        gacc = fma(d0, gs1, fma(xsum, gb1, gacc));
        uacc = fma(d1, us1, fma(xsum, ub1, uacc));
        const float va = simd_sum(gacc);
        const float vb = simd_sum(uacc);
        if (lane == 0u) arena[p.y + ulong(p.row0 + t) * p.ys + col] = (va * mk_sigmoid(va)) * vb;
    }
}

// ---- Wave 17b: Clean 4s_nt2_k128_db multi_q4 (130 us) + Zero-Barrier FP32 shared_down (K=512) + NT=4 lm_head ----
// 3. multi_q4 verify (rows=3..8, K%128==0, al16): Wave 14/16 winner 4s_nt2_k128_db (129.9 us M=4, 131.6 us M=8!)
kernel void mk_m1_multi_q4_regmma_4s_nt2_k128_db_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint t = (mx.mat[mi].m + 63u) >> 6u;
        if (tile < t) break;
        tile -= t;
    }
    if (mi >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 64u + simd * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    const device uchar *wa[2];
    ulong gr_row[2];
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = min(tile_col0 + nt * 8u + fr, mt.m - 1u);
        wa[nt] = wb + mt.w + ulong(col) * rb;
        gr_row[nt] = ulong(col) * ng;
    }

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 128u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        float sc[2], bi[2];
        #pragma unroll
        for (uint nt = 0u; nt < 2u; ++nt) {
            wv[nt] = *reinterpret_cast<const device uint4 *>(wa[nt] + kb);
            const float v_mine = mk_load_bf16_al2(wb, (is_b ? mt.b : mt.s) + (gr_row[nt] + g_off) * 2ul);
            const float v_other = simd_shuffle_xor(v_mine, 1u);
            sc[nt] = is_b ? v_other : v_mine;
            bi[nt] = is_b ? v_mine : v_other;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            #pragma unroll
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < mt.m) {
            if (fc < rows) arena[mt.y + ulong(p.row0 + fc) * mt.ys + col] = C[nt].thread_elements()[0];
            if (fc + 1u < rows) arena[mt.y + ulong(p.row0 + fc + 1u) * mt.ys + col] = C[nt].thread_elements()[1];
        }
    }
}

// 3b. Zero-barrier, zero-K-loop, 100% FP32 shared_down verify (K=512, M%4==0, al16): 16 lanes = full K=512, R=2/half-SIMD!
kernel void mk_m1_linear_q4_k512_v8_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
    const uint col0 = ((tgid * 2u + simd) * 2u + r_in_s) * 2u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const ulong wr0 = p.w + ulong(col0) * 256ul + ulong(q) * 16ul;
    const uint4 cw0 = *reinterpret_cast<const device uint4 *>(wb + wr0);
    const uint4 cw1 = *reinterpret_cast<const device uint4 *>(wb + wr0 + 256ul);
    const bool hi = (q >= 8u);
    const uint g_in = q >> 1u;
    const ulong g_sb = ulong(q & 7u) * 2ul;
    const float v0 = mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + ulong(col0) * 16ul + g_sb);
    const float v1 = mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + ulong(col0 + 1u) * 16ul + g_sb);
    const float sc0 = simd_shuffle(v0, base_l + g_in), bi0 = simd_shuffle(v0, base_l + 8u + g_in);
    const float sc1 = simd_shuffle(v1, base_l + g_in), bi1 = simd_shuffle(v1, base_l + 8u + g_in);
    const device float *x_base = arena + p.x + q * 32u;
    for (uint t = 0u; t < rows; ++t) {
        const device float4 *xp = reinterpret_cast<const device float4 *>(x_base + ulong(p.row0 + t) * p.xs);
        float d0, d1, xsum;
        m1_dot32_u4_pair_x(cw0, cw1, xp, d0, d1, xsum);
        float s0 = fma(d0, sc0, xsum * bi0);
        float s1 = fma(d1, sc1, xsum * bi1);
        s0 += simd_shuffle_xor(s0, 1u); s1 += simd_shuffle_xor(s1, 1u);
        s0 += simd_shuffle_xor(s0, 2u); s1 += simd_shuffle_xor(s1, 2u);
        s0 += simd_shuffle_xor(s0, 4u); s1 += simd_shuffle_xor(s1, 4u);
        s0 += simd_shuffle_xor(s0, 8u); s1 += simd_shuffle_xor(s1, 8u);
        if (q == 0u) {
            device float *yp = arena + p.y + ulong(p.row0 + t) * p.ys + col0;
            yp[0] = s0;
            yp[1] = s1;
        }
    }
}

// 4. lm_head & df_lm_head verify (rows=1..8, huge M=248320, K%128==0, al16): Wave 19 half2 packed 4s_nt4_k128_db (1922 us vs 2082 us, -7.7%!)
inline void m1_regmma_4s_nt4_k128_db_al16_core(
    device const float *src, device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *dst, constant MK &p, uint tgid, uint simd, uint lane, threadgroup float *As) {
    const uint tile_col0 = (tgid * 4u + simd) * 32u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = src + p.x + ulong(p.row0) * p.xs;
    const device uchar *sb_ptr = (is_b ? bb : sb) + (is_b ? p.b : p.s);

    simdgroup_float8x8 C[4];
    _Pragma("clang loop unroll(full)")
    for (uint nt = 0u; nt < 4u; ++nt) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 128u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[4];
        float sc[4], bi[4];
        _Pragma("clang loop unroll(full)")
        for (uint nt = 0u; nt < 4u; ++nt) {
            const uint col = min(tile_col0 + nt * 8u + fr, p.m - 1u);
            wv[nt] = *reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * rb + kb);
            const float v_mine = m1_ld_bf16_al2(sb_ptr + (ulong(col) * ng + g_off) * 2ul);
            const float v_other = simd_shuffle_xor(v_mine, 1u);
            sc[nt] = is_b ? v_other : v_mine;
            bi[nt] = is_b ? v_mine : v_other;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            _Pragma("clang loop unroll(full)")
            for (uint nt = 0u; nt < 4u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        buf ^= 1u;
    }

    _Pragma("clang loop unroll(full)")
    for (uint nt = 0u; nt < 4u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < p.m) {
            if (fc < rows) dst[p.y + ulong(p.row0 + fc) * p.ys + col] = C[nt].thread_elements()[0];
            if (fc + 1u < rows) dst[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C[nt].thread_elements()[1];
        }
    }
}

kernel void mk_m1_linear_regmma_4s_nt4_k128_db_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    m1_regmma_4s_nt4_k128_db_al16_core(arena, wb, sb, bb, arena, p, tgid, simd, lane, As);
}

kernel void mk_m1_df_linear_regmma_4s_nt4_k128_db_al16(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    m1_regmma_4s_nt4_k128_db_al16_core(src, wb, sb, bb, dst, p, tgid, simd, lane, As);
}

// ---- Wave 19: High-Throughput Verify (8s_nt1_k256, sk8_k64_db hyper_down) + Single-Wave M=1 Decode ----
// 5. Wave 19 linear_k4096 verify (rows=4..8, K%256==0, al16): 8s_nt1_k256_h2 (76.8 us vs 88.3 us, -13%!)
kernel void mk_m1_linear_regmma_8s_nt1_k256_h2_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    const uint tile_col0 = (tgid * 8u + simd) * 8u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const uint col_c = min(tile_col0 + fr, p.m - 1u);
    const device uchar *wa = wb + p.w + ulong(col_c) * rb;
    const device uchar *sb_ptr = (is_b ? bb : sb) + (is_b ? p.b : p.s) + ulong(col_c) * ng * 2ul;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 256u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        const uint4 wv = *reinterpret_cast<const device uint4 *>(wa + kb);
        const float vm = m1_ld_bf16_al2(sb_ptr + g_off * 2ul);
        const float vo = simd_shuffle_xor(vm, 1u);
        const float sc = is_b ? vo : vm, bi = is_b ? vm : vo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm, Wm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
            Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
            Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
            simdgroup_multiply_accumulate(C, Wm, Xm, C);
        }
        buf ^= 1u;
    }
    const uint col = tile_col0 + fr;
    if (col < p.m) {
        if (fc < rows) arena[p.y + ulong(p.row0 + fc) * p.ys + col] = C.thread_elements()[0];
        if (fc + 1u < rows) arena[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C.thread_elements()[1];
    }
}

// 6. Wave 19 multi_q4 verify (rows=3..8, K%256==0, al16): 8s_nt1_k256_h2 (124.4 us vs 133.4 us, -6.7%!)
kernel void mk_m1_multi_q4_regmma_8s_nt1_k256_h2_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint t = (mx.mat[mi].m + 63u) >> 6u;
        if (tile < t) break;
        tile -= t;
    }
    if (mi >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 64u + simd * 8u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const uint col_c = min(tile_col0 + fr, mt.m - 1u);
    const device uchar *wa = wb + mt.w + ulong(col_c) * rb;
    const device uchar *sb_ptr = wb + (is_b ? mt.b : mt.s) + ulong(col_c) * ng * 2ul;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 256u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        const uint4 wv = *reinterpret_cast<const device uint4 *>(wa + kb);
        const float vm = m1_ld_bf16_al2(sb_ptr + g_off * 2ul);
        const float vo = simd_shuffle_xor(vm, 1u);
        const float sc = is_b ? vo : vm, bi = is_b ? vm : vo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm, Wm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
            Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
            Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
            simdgroup_multiply_accumulate(C, Wm, Xm, C);
        }
        buf ^= 1u;
    }
    const uint col = tile_col0 + fr;
    if (col < mt.m) {
        if (fc < rows) arena[mt.y + ulong(p.row0 + fc) * mt.ys + col] = C.thread_elements()[0];
        if (fc + 1u < rows) arena[mt.y + ulong(p.row0 + fc + 1u) * mt.ys + col] = C.thread_elements()[1];
    }
}

// 7. Wave 19 hyper_down_gate verify (rows=5..8, K=8192, al16): sk8_k64_db_h2_pre (45.5 us vs 66.0 us, -31%!)
kernel void mk_m1_hyper_down_gate_sk8_mma_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[8u * 256u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const uint col_c = min(col0 + fr, p.m - 1u);
    const device uchar *wa = wb + p.w + ulong(col_c) * rb;
    const device uchar *sb_ptr = (is_b ? bb : sb) + (is_b ? p.b : p.s) + ulong(col_c) * ng * 2ul;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const uint k_chunk = p.n >> 3u, ks = simd * k_chunk, ke = ks + k_chunk;
    threadgroup float *my_As = As + simd * 256u;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = ks; k0 < ke; k0 += 64u) {
        const uint2 wv = *reinterpret_cast<const device uint2 *>(wa + ulong((k0 >> 1u) + c * 8u));
        const float vm = m1_ld_bf16_al2(sb_ptr + ulong(k0 >> 6u) * 2ul);
        const float vo = simd_shuffle_xor(vm, 1u);
        const float sc = is_b ? vo : vm, bi = is_b ? vm : vo;
        _Pragma("clang loop unroll(full)")
        for (uint sub = 0u; sub < 2u; ++sub) {
            _Pragma("clang loop unroll(full)")
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint idx = pass * 32u + lane;
                const uint r = idx >> 3u, q8 = idx & 7u;
                const uint cc = q8 >> 1u, p2 = q8 & 1u;
                const uint q4 = cc * 4u + sub * 2u + p2;
                const float4 v = (r < rows)
                    ? *reinterpret_cast<const device float4 *>(x_base + ulong(r) * p.xs + k0 + q4 * 4u)
                    : float4(0.0f);
                const uint j_loc = p2 * 2u;
                const uint k_lo = cc * 2u, k_hi = k_lo + 1u;
                my_As[(j_loc * 8u + k_lo) * 8u + r] = v.x;
                my_As[(j_loc * 8u + k_hi) * 8u + r] = v.y;
                my_As[((j_loc + 1u) * 8u + k_lo) * 8u + r] = v.z;
                my_As[((j_loc + 1u) * 8u + k_hi) * 8u + r] = v.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint w = wv[sub];
            _Pragma("clang loop unroll(full)")
            for (uint jl = 0u; jl < 4u; ++jl) {
                simdgroup_float8x8 Xm, Wm;
                simdgroup_load(Xm, my_As + jl * 64u, 8u, ulong2(0), false);
                const uint byte_v = (w >> (jl * 8u)) & 0xffu;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
                simdgroup_multiply_accumulate(C, Wm, Xm, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float *rp = As + simd * 64u;
    rp[fr * 8u + fc + 0u] = C.thread_elements()[0];
    rp[fr * 8u + fc + 1u] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rr = tid >> 3u, rm = tid & 7u, col_o = col0 + rr;
        if (rm < rows && col_o < p.m) {
            const float sum = (As[0u * 64u + tid] + As[1u * 64u + tid])
                            + (As[2u * 64u + tid] + As[3u * 64u + tid])
                            + (As[4u * 64u + tid] + As[5u * 64u + tid])
                            + (As[6u * 64u + tid] + As[7u * 64u + tid]);
            float out = sum;
            if (p.pad_k != 0u) {
                const float g = sum / float(p.heads);
                out = (col_o < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            arena[p.y + ulong(p.row0 + rm) * p.ys + col_o] = out;
        }
    }
}

// 8. Wave 19 M=1 single-wave hyper_down_gate (R=6 -> 44 TGs <= 48 TGs on 24 cores: 15.7 us vs 18.6 us, -15.6%, bit-exact!)
kernel void mk_m1_hyper_down_gate_r6_s8_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8][6];
    const uint col0 = tgid * 6u;
    if (col0 >= p.m) return;
    const uint kb = simd;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + kb * 1024u + lane * 32u);
    float2 x04[4], x15[4], x26[4], x37[4];
    float xsum, bias_corr;
    m1_load_x32_f2(xp, x04, x15, x26, x37, xsum, bias_corr);
    const ulong wk = ulong(kb) * 512ul + ulong(lane) * 16ul;
    const ulong sbk = ulong(kb * 16u + (lane >> 1u)) * 2ul;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 6u; ++r) {
        const uint col = min(col0 + r, p.m - 1u);
        const uint4 cw = *reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * 4096ul + wk);
        const float v = fma(m1_dot32_u4_f32(cw, x04, x15, x26, x37, bias_corr),
                            m1_ld_bf16_al2(sb + p.s + ulong(col) * 256ul + sbk),
                            xsum * m1_ld_bf16_al2(bb + p.b + ulong(col) * 256ul + sbk));
        const float s = simd_sum(v);
        if (lane == 0u) sr[simd][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 6u) {
        const uint col = col0 + lane;
        if (col < p.m) {
            const float sum = (sr[0][lane] + sr[1][lane]) + (sr[2][lane] + sr[3][lane])
                            + (sr[4][lane] + sr[5][lane]) + (sr[6][lane] + sr[7][lane]);
            const float v = sum / float(p.heads);
            arena[p.y + ulong(p.row0) * p.ys + col] = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
        }
    }
}

// 9. Wave 19 M=1 zero-barrier BF16 router decode (1 SIMD/row, tg=64, 9.5 us vs 11.0 us, -13.6%!)
kernel void mk_m1_bf16_decode_r1_nb(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = gid >> 5u;
    if (col >= p.m) return;
    const device uint4 *wp = reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * ulong(p.n) * 2ul);
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    const uint iters = p.n >> 8u;
    float4 acc = float4(0.0f);
    for (uint it = 0u; it < iters; ++it) {
        const uint idx = it * 32u + lane;
        const uint4 w = wp[idx];
        const float4 w0 = float4(as_type<float>((w.x & 0xffffu) << 16u), as_type<float>(w.x & 0xffff0000u),
                                 as_type<float>((w.y & 0xffffu) << 16u), as_type<float>(w.y & 0xffff0000u));
        const float4 w1 = float4(as_type<float>((w.z & 0xffffu) << 16u), as_type<float>(w.z & 0xffff0000u),
                                 as_type<float>((w.w & 0xffffu) << 16u), as_type<float>(w.w & 0xffff0000u));
        acc = fma(w0, xp[idx * 2u], fma(w1, xp[idx * 2u + 1u], acc));
    }
    const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0u) arena[p.y + ulong(p.row0) * p.ys + col] = s;
}

// ---- Climb 2B: Zero-Spill Pure-FP32 M=9..16 Verify Kernels ----
kernel void mk_q4_g64_fp32_stream_sk8_bn2_r16_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sr[8u * 2u * 16u];
    m1_hyper_down_gate_v_al16<16u>(wb, sb, bb, arena, p, sr, tgid, simd, lane);
}

kernel void mk_m1_multi_q4_regmma_8s_nt1_m16_k64_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint t = (mx.mat[mi].m + 63u) >> 6u;
        if (tile < t) break;
        tile -= t;
    }
    if (mi >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 64u + simd * 8u;
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const uint l0 = lane & ~9u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;
    const uint col_c = min(tile_col0 + fr, mt.m - 1u);
    const device uchar *wa = wb + mt.w + ulong(col_c) * rb;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup float *cur_As0 = As + buf * 1024u;
        threadgroup float *cur_As1 = cur_As0 + 512u;
        if (tid < 128u) {
            const uint r = tid >> 4u, q4 = tid & 15u;
            const float4 v = (r < rows0) ? *reinterpret_cast<const device float4 *>(x_base + ulong(r) * p.xs + k0 + q4 * 4u) : float4(0.0f);
            const uint cc = q4 >> 2u, j0 = (q4 & 3u) * 2u, k_lo = cc * 2u, k_hi = k_lo + 1u;
            cur_As0[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As0[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As0[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As0[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        } else if (rows1 > 0u) {
            const uint lid1 = tid - 128u;
            const uint r = lid1 >> 4u, q4 = lid1 & 15u;
            const float4 v = (r < rows1) ? *reinterpret_cast<const device float4 *>(x_base1 + ulong(r) * p.xs + k0 + q4 * 4u) : float4(0.0f);
            const uint cc = q4 >> 2u, j0 = (q4 & 3u) * 2u, k_lo = cc * 2u, k_hi = k_lo + 1u;
            cur_As1[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As1[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As1[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As1[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        const ulong g_off = ulong(k0 >> 6u);
        const uint2 wv = *reinterpret_cast<const device uint2 *>(wa + ulong((k0 >> 1u) + c * 8u));
        const float fsb = (c < 2u)
            ? m1_ld_bf16_al2(wb + ((c == 0u) ? mt.s : mt.b) + (ulong(col_c) * ng + g_off) * 2ul)
            : 0.0f;
        const float sc = simd_shuffle(fsb, l0);
        const float bi = simd_shuffle(fsb, l0 | 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
            simdgroup_float8x8 Wm, Xm0;
            Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
            Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
            simdgroup_load(Xm0, cur_As0 + j * 64u, 8u, ulong2(0), false);
            simdgroup_multiply_accumulate(C0, Wm, Xm0, C0);
            if (rows1 > 0u) {
                simdgroup_float8x8 Xm1;
                simdgroup_load(Xm1, cur_As1 + j * 64u, 8u, ulong2(0), false);
                simdgroup_multiply_accumulate(C1, Wm, Xm1, C1);
            }
        }
        buf ^= 1u;
    }
    const uint col = tile_col0 + fr;
    if (col < mt.m) {
        if (fc < rows) arena[mt.y + ulong(p.row0 + fc) * mt.ys + col] = C0.thread_elements()[0];
        if (fc + 1u < rows) arena[mt.y + ulong(p.row0 + fc + 1u) * mt.ys + col] = C0.thread_elements()[1];
        if (rows1 > 0u) {
            if (8u + fc < rows) arena[mt.y + ulong(p.row0 + 8u + fc) * mt.ys + col] = C1.thread_elements()[0];
            if (8u + fc + 1u < rows) arena[mt.y + ulong(p.row0 + 8u + fc + 1u) * mt.ys + col] = C1.thread_elements()[1];
        }
    }
}

template <uint SIMDS>
inline void mk_q4_g64_fp32_regmma_sk_nt1_m16_k64_core(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *arena, constant MK &p, uint col0,
    uint simd, uint lane, threadgroup float *smem) {
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const uint l0 = lane & ~9u;
    const uint k_chunk = p.n / SIMDS, ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const uint col_c = min(col0 + fr, p.m - 1u);
    const device uchar *wa = wb + p.w + ulong(col_c) * rb;
    const ulong gr_row = ulong(col_c) * ng;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;
    threadgroup float *my_As0 = smem + simd * 256u;
    threadgroup float *my_As1 = my_As0 + 128u;
    const uint r = lane >> 2u, q_c = lane & 3u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = ks; k0 < ke; k0 += 64u) {
        const ulong g_off = ulong(k0 >> 6u);
        const uint2 wv = *reinterpret_cast<const device uint2 *>(wa + ulong((k0 >> 1u) + c * 8u));
        const float fsb = (c < 2u)
            ? mk_load_bf16_al2((c == 0u) ? sb : bb, ((c == 0u) ? p.s : p.b) + (gr_row + g_off) * 2ul)
            : 0.0f;
        const float sc = simd_shuffle(fsb, l0);
        const float bi = simd_shuffle(fsb, l0 | 1u);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const float4 v0 = (r < rows0)
                ? *reinterpret_cast<const device float4 *>(x_base + ulong(r) * p.xs + k0 + (q_c * 4u + sub) * 4u)
                : float4(0.0f);
            my_As0[(0u * 8u + q_c * 2u + 0u) * 8u + r] = v0.x;
            my_As0[(0u * 8u + q_c * 2u + 1u) * 8u + r] = v0.y;
            my_As0[(1u * 8u + q_c * 2u + 0u) * 8u + r] = v0.z;
            my_As0[(1u * 8u + q_c * 2u + 1u) * 8u + r] = v0.w;
            if (rows1 > 0u) {
                const float4 v1 = (r < rows1)
                    ? *reinterpret_cast<const device float4 *>(x_base1 + ulong(r) * p.xs + k0 + (q_c * 4u + sub) * 4u)
                    : float4(0.0f);
                my_As1[(0u * 8u + q_c * 2u + 0u) * 8u + r] = v1.x;
                my_As1[(0u * 8u + q_c * 2u + 1u) * 8u + r] = v1.y;
                my_As1[(1u * 8u + q_c * 2u + 0u) * 8u + r] = v1.z;
                my_As1[(1u * 8u + q_c * 2u + 1u) * 8u + r] = v1.w;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint jl = 0u; jl < 2u; ++jl) {
                const uint j = sub * 2u + jl;
                const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
                simdgroup_float8x8 Wm, Xm0;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
                simdgroup_load(Xm0, my_As0 + jl * 64u, 8u, ulong2(0), false);
                simdgroup_multiply_accumulate(C0, Wm, Xm0, C0);
                if (rows1 > 0u) {
                    simdgroup_float8x8 Xm1;
                    simdgroup_load(Xm1, my_As1 + jl * 64u, 8u, ulong2(0), false);
                    simdgroup_multiply_accumulate(C1, Wm, Xm1, C1);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *rp0 = smem + (simd * 2u + 0u) * 64u;
    threadgroup float *rp1 = smem + (simd * 2u + 1u) * 64u;
    rp0[fr * 8u + fc + 0u] = C0.thread_elements()[0];
    rp0[fr * 8u + fc + 1u] = C0.thread_elements()[1];
    rp1[fr * 8u + fc + 0u] = C1.thread_elements()[0];
    rp1[fr * 8u + fc + 1u] = C1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    const uint tot = (rows1 > 0u) ? 128u : 64u;
    for (uint i = tid; i < tot; i += SIMDS * 32u) {
        const uint half_r = i >> 6u, rem64 = i & 63u;
        const uint rr = rem64 >> 3u, rm = rem64 & 7u;
        const uint rm_full = half_r * 8u + rm;
        const uint col = col0 + rr;
        if (rm_full < rows && col < p.m) {
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < SIMDS; ++s) sum += smem[(s * 2u + half_r) * 64u + rem64];
            arena[p.y + ulong(p.row0 + rm_full) * p.ys + col] = sum;
        }
    }
}

kernel void mk_q4_g64_fp32_regmma_sk8_nt1_m16_k64_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[2048u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_regmma_sk_nt1_m16_k64_core<8u>(wb, sb, bb, arena, p, col0, simd, lane, smem);
}

kernel void mk_q4_g64_fp32_regmma_sk4_nt1_m16_k64_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[1024u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_regmma_sk_nt1_m16_k64_core<4u>(wb, sb, bb, arena, p, col0, simd, lane, smem);
}

kernel void mk_m1_linear_regmma_4s_nt1_m16_k64_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    const uint tile_col0 = (tgid * 4u + simd) * 8u;
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const uint l0 = lane & ~9u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;
    const uint col_c = min(tile_col0 + fr, p.m - 1u);
    const device uchar *wa = wb + p.w + ulong(col_c) * rb;
    const ulong gr_row = ulong(col_c) * ng;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup float *cur_As0 = As + buf * 1024u;
        threadgroup float *cur_As1 = cur_As0 + 512u;
        mk_fill_as_k64<float>(x_base, p.xs, rows0, k0, tid, 128u, cur_As0);
        if (rows1 > 0u) {
            mk_fill_as_k64<float>(x_base1, p.xs, rows1, k0, tid, 128u, cur_As1);
        }
        const ulong g_off = ulong(k0 >> 6u);
        const uint2 wv = *reinterpret_cast<const device uint2 *>(wa + ulong((k0 >> 1u) + c * 8u));
        const float fsb = (c < 2u)
            ? m1_ld_bf16_al2(((c == 0u) ? sb : bb) + ((c == 0u) ? p.s : p.b) + (gr_row + g_off) * 2ul)
            : 0.0f;
        const float sc = simd_shuffle(fsb, l0);
        const float bi = simd_shuffle(fsb, l0 | 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
            simdgroup_float8x8 Wm, Xm0;
            Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
            Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
            simdgroup_load(Xm0, cur_As0 + j * 64u, 8u, ulong2(0), false);
            simdgroup_multiply_accumulate(C0, Wm, Xm0, C0);
            if (rows1 > 0u) {
                simdgroup_float8x8 Xm1;
                simdgroup_load(Xm1, cur_As1 + j * 64u, 8u, ulong2(0), false);
                simdgroup_multiply_accumulate(C1, Wm, Xm1, C1);
            }
        }
        buf ^= 1u;
    }

    const uint col = tile_col0 + fr;
    if (col < p.m) {
        if (fc + 0u < rows) arena[p.y + ulong(p.row0 + fc + 0u) * p.ys + col] = C0.thread_elements()[0];
        if (fc + 1u < rows) arena[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C0.thread_elements()[1];
        if (rows1 > 0u) {
            if (8u + fc + 0u < rows) arena[p.y + ulong(p.row0 + 8u + fc + 0u) * p.ys + col] = C1.thread_elements()[0];
            if (8u + fc + 1u < rows) arena[p.y + ulong(p.row0 + 8u + fc + 1u) * p.ys + col] = C1.thread_elements()[1];
        }
    }
}

kernel void mk_m1_multi_q4_regmma_8s_nt1_m16_k128_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[4096u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint t = (mx.mat[mi].m + 63u) >> 6u;
        if (tile < t) break;
        tile -= t;
    }
    if (mi >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 64u + simd * 8u;
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;
    const uint col_c = min(tile_col0 + fr, mt.m - 1u);
    const device uchar *wa = wb + mt.w + ulong(col_c) * rb;
    const device uchar *sb_ptr = wb + (is_b ? mt.b : mt.s) + ulong(col_c) * ng * 2ul;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As0 = As + buf * 2048u;
        threadgroup float *cur_As1 = cur_As0 + 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows0, k0, tid, 256u, cur_As0);
        if (rows1 > 0u) {
            mk_fill_as_k128<float>(x_base1, p.xs, rows1, k0, tid, 256u, cur_As1);
        }
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        const uint4 wv = *reinterpret_cast<const device uint4 *>(wa + kb);
        const float vm = m1_ld_bf16_al2(sb_ptr + g_off * 2ul);
        const float vo = simd_shuffle_xor(vm, 1u);
        const float sc = is_b ? vo : vm, bi = is_b ? vm : vo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            const uint byte_v = (wv[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
            simdgroup_float8x8 Wm, Xm0;
            Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc, bi);
            Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc, bi);
            simdgroup_load(Xm0, cur_As0 + j * 64u, 8u, ulong2(0), false);
            simdgroup_multiply_accumulate(C0, Wm, Xm0, C0);
            if (rows1 > 0u) {
                simdgroup_float8x8 Xm1;
                simdgroup_load(Xm1, cur_As1 + j * 64u, 8u, ulong2(0), false);
                simdgroup_multiply_accumulate(C1, Wm, Xm1, C1);
            }
        }
        buf ^= 1u;
    }

    const uint col = tile_col0 + fr;
    if (col < mt.m) {
        if (fc + 0u < rows) arena[mt.y + ulong(p.row0 + fc + 0u) * mt.ys + col] = C0.thread_elements()[0];
        if (fc + 1u < rows) arena[mt.y + ulong(p.row0 + fc + 1u) * mt.ys + col] = C0.thread_elements()[1];
        if (rows1 > 0u) {
            if (8u + fc + 0u < rows) arena[mt.y + ulong(p.row0 + 8u + fc + 0u) * mt.ys + col] = C1.thread_elements()[0];
            if (8u + fc + 1u < rows) arena[mt.y + ulong(p.row0 + 8u + fc + 1u) * mt.ys + col] = C1.thread_elements()[1];
        }
    }
}

kernel void mk_q4_g64_fp32_regmma_4s_nt2_m16_k128_db_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[4096u];
    const uint tile_col0 = (tgid * 4u + simd) * 16u;
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;
    const device uchar *sb_ptr = (is_b ? bb : sb) + (is_b ? p.b : p.s);

    simdgroup_float8x8 C0[2], C1[2];
    _Pragma("clang loop unroll(full)")
    for (uint nt = 0u; nt < 2u; ++nt) {
        C0[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As0 = As + buf * 2048u;
        threadgroup float *cur_As1 = cur_As0 + 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows0, k0, tid, 128u, cur_As0);
        if (rows1 > 0u) {
            mk_fill_as_k128<float>(x_base1, p.xs, rows1, k0, tid, 128u, cur_As1);
        }
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        float sc[2], bi[2];
        _Pragma("clang loop unroll(full)")
        for (uint nt = 0u; nt < 2u; ++nt) {
            const uint col = min(tile_col0 + nt * 8u + fr, p.m - 1u);
            wv[nt] = *reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * rb + kb);
            const float v_mine = m1_ld_bf16_al2(sb_ptr + (ulong(col) * ng + g_off) * 2ul);
            const float v_other = simd_shuffle_xor(v_mine, 1u);
            sc[nt] = is_b ? v_other : v_mine;
            bi[nt] = is_b ? v_mine : v_other;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm0, Xm1;
            simdgroup_load(Xm0, cur_As0 + j * 64u, 8u, ulong2(0), false);
            if (rows1 > 0u) {
                simdgroup_load(Xm1, cur_As1 + j * 64u, 8u, ulong2(0), false);
            }
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            _Pragma("clang loop unroll(full)")
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C0[nt], Wm, Xm0, C0[nt]);
                if (rows1 > 0u) {
                    simdgroup_multiply_accumulate(C1[nt], Wm, Xm1, C1[nt]);
                }
            }
        }
        buf ^= 1u;
    }

    _Pragma("clang loop unroll(full)")
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < p.m) {
            if (fc + 0u < rows) arena[p.y + ulong(p.row0 + fc + 0u) * p.ys + col] = C0[nt].thread_elements()[0];
            if (fc + 1u < rows) arena[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C0[nt].thread_elements()[1];
            if (rows1 > 0u) {
                if (8u + fc + 0u < rows) arena[p.y + ulong(p.row0 + 8u + fc + 0u) * p.ys + col] = C1[nt].thread_elements()[0];
                if (8u + fc + 1u < rows) arena[p.y + ulong(p.row0 + 8u + fc + 1u) * p.ys + col] = C1[nt].thread_elements()[1];
            }
        }
    }
}


// ---- Wave 18b: Apple7 8-SIMD (256th) Pipelined GDN Prefill (25% faster than c8_4dv, 0.00e+00 bit-exact!) ----
kernel void mk_m1_gdn_prefill_c8_8s_4dv(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                        device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_dv = p.m / 32u;
    const uint hv = tgid / tiles_dv;
    const uint dv_base = (tgid % tiles_dv) * 32u;
    if (hv >= p.heads) return;

    const uint dv0 = dv_base + simd * 4u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);

    device float4 *st_ptr0 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0 + 0u) * 128u);
    device float4 *st_ptr1 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0 + 1u) * 128u);
    device float4 *st_ptr2 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0 + 2u) * 128u);
    device float4 *st_ptr3 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0 + 3u) * 128u);
    float4 s0 = st_ptr0[lane], s1 = st_ptr1[lane], s2 = st_ptr2[lane], s3 = st_ptr3[lane];

    alignas(16) threadgroup float q_tg[8][128];
    alignas(16) threadgroup float k_tg[8][128];
    alignas(16) threadgroup float v_tg[8][32];
    alignas(16) threadgroup float o_tg[8][32];
    threadgroup float g_tg[8], b_tg[8];

    for (uint r0 = 0u; r0 < p.rows; r0 += 8u) {
        const uint cnt = min(8u, p.rows - r0);
        if (simd < cnt) {
            const uint row = p.row0 + r0 + simd;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
            const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
            const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
            const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
            reinterpret_cast<threadgroup float4 *>(q_tg[simd])[lane] = qq4 * q_inv;
            reinterpret_cast<threadgroup float4 *>(k_tg[simd])[lane] = kk4 * k_inv;
            v_tg[simd][lane] = row_qkv[2u * key_dim + ulong(hv) * p.m + dv_base + lane];
            if (lane == 0u) {
                const float a_val = arena[p.y + ulong(row) * p.ys + hv];
                const float b_val = arena[p.z + ulong(row) * p.zs + hv];
                const float sp_in = a_val + dt_b;
                const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                g_tg[simd] = metal::precise::exp(-a_exp * sp);
                b_tg[simd] = mk_sigmoid(b_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < cnt; ++u) {
            const float4 qn4 = reinterpret_cast<const threadgroup float4 *>(q_tg[u])[lane];
            const float4 kn4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u])[lane];
            const float g_val = g_tg[u], beta_val = b_tg[u];
            s0 *= g_val; s1 *= g_val; s2 *= g_val; s3 *= g_val;
            const float k0 = simd_sum(dot(s0, kn4));
            const float k1 = simd_sum(dot(s1, kn4));
            const float k2 = simd_sum(dot(s2, kn4));
            const float k3 = simd_sum(dot(s3, kn4));
            s0 = fma(kn4, (v_tg[u][simd * 4u + 0u] - k0) * beta_val, s0);
            s1 = fma(kn4, (v_tg[u][simd * 4u + 1u] - k1) * beta_val, s1);
            s2 = fma(kn4, (v_tg[u][simd * 4u + 2u] - k2) * beta_val, s2);
            s3 = fma(kn4, (v_tg[u][simd * 4u + 3u] - k3) * beta_val, s3);
            const float o0 = simd_sum(dot(s0, qn4));
            const float o1 = simd_sum(dot(s1, qn4));
            const float o2 = simd_sum(dot(s2, qn4));
            const float o3 = simd_sum(dot(s3, qn4));
            if (lane == 0u) {
                o_tg[u][simd * 4u + 0u] = o0; o_tg[u][simd * 4u + 1u] = o1;
                o_tg[u][simd * 4u + 2u] = o2; o_tg[u][simd * 4u + 3u] = o3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd < cnt) {
            const uint row = p.row0 + r0 + simd;
            arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv_base + lane] = o_tg[simd][lane];
        }
    }
    st_ptr0[lane] = s0; st_ptr1[lane] = s1; st_ptr2[lane] = s2; st_ptr3[lane] = s3;
}

// Interleaved 3D M-RoPE [11, 11, 10] lookup helper (section layout matching T/H/W grid positions).
inline uint mk_mrope_pos(device const uint *mrope_pos, uint abs_pos, uint j, uint half_rot) {
    device const uint *mp = mrope_pos + ulong(abs_pos) * 3ul;
    const uint m = j % 3u;
    const uint hw_limit = (half_rot / 3u) * 3u;
    if (m == 1u) return mp[1];
    if (m == 2u && j < hw_limit) return mp[2];
    return mp[0];
}

// 1m. mk_qsa_prep_qkv_mrope: M-RoPE version of mk_qsa_prep_qkv (buffer(7) = mrope_pos).
kernel void mk_qsa_prep_qkv_mrope(device const float *arena [[buffer(0)]], device float *qsa_q [[buffer(1)]],
                                  device const uchar *qn_w [[buffer(2)]], device const uchar *kn_w [[buffer(3)]],
                                  device const float *freqs [[buffer(4)]], device float *k_cache [[buffer(5)]],
                                  device float *v_cache [[buffer(6)]], device const uint *mrope_pos [[buffer(7)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    uint total_heads = p.heads + p.kv_heads;
    uint unit = tgid * 4u + simd;
    bool active = unit < p.rows * total_heads;
    uint r = active ? (unit / total_heads) : 0u;
    uint u = active ? (unit % total_heads) : 0u;
    uint row = p.row0 + r;
    uint abs_pos = p.pos + row;
    uint q_dim = p.heads * p.dim;
    uint kv_dim = p.kv_heads * p.dim;
    uint E = (p.dim + 31u) / 32u;
    uint half_rot = p.rot / 2u;

    device const float *in_row = arena + p.x + ulong(row) * p.xs;
    if (active) {
        if (u < p.heads) {
            device const float *qp = in_row + ulong(u) * (2u * p.dim);
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? qp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(qn_w, p.w, p.dtype, d);
            }
        } else {
            uint g = u - p.heads;
            device const float *kp = in_row + 2u * q_dim + ulong(g) * p.dim;
            device const float *vp = in_row + 2u * q_dim + kv_dim + ulong(g) * p.dim;
            ulong cache_base = ulong(abs_pos % p.capacity) * kv_dim + ulong(g) * p.dim;
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? kp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
                if (d < p.dim) v_cache[cache_base + d] = vp[d];
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(kn_w, p.s, p.sdtype, d);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    device float *dst = (u < p.heads)
        ? (qsa_q + ulong(r) * q_dim + ulong(u) * p.dim)
        : (k_cache + ulong(abs_pos % p.capacity) * kv_dim + ulong(u - p.heads) * p.dim);
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { dst[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        uint pos_j = mk_mrope_pos(mrope_pos, abs_pos, j, half_rot);
        float theta = float(pos_j) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        dst[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

// Register-direct M-RoPE QKV prep for dim == 256 && rot == 64 (buffer(7) = mrope_pos).
kernel void mk_qsa_prep_qkv_r64_mrope(device const float *arena [[buffer(0)]], device float *qsa_q [[buffer(1)]],
                                      device const uchar *qn_w [[buffer(2)]], device const uchar *kn_w [[buffer(3)]],
                                      device const float *freqs [[buffer(4)]], device float *k_cache [[buffer(5)]],
                                      device float *v_cache [[buffer(6)]], device const uint *mrope_pos [[buffer(7)]],
                                      constant MK &p [[buffer(8)]],
                                      uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint total_heads = p.heads + p.kv_heads;
    const uint unit = gid / 32u;
    if (unit >= p.rows * total_heads || p.dim != 256u || p.rot != 64u) return;
    const uint r = unit / total_heads;
    const uint u = unit % total_heads;
    const uint row = p.row0 + r;
    const uint abs_pos = p.pos + row;
    const uint q_dim = p.heads * 256u;
    const uint kv_dim = p.kv_heads * 256u;
    device const float *in_row = arena + p.x + ulong(row) * p.xs;

    float vals[8];
    float s2 = 0.0f;
    const bool is_q = (u < p.heads);
    device const float *srcp = is_q
        ? (in_row + ulong(u) * 512u)
        : (in_row + 2u * q_dim + ulong(u - p.heads) * 256u);
    device const float *vp = is_q ? nullptr : (srcp + kv_dim);
    const ulong cache_base = is_q ? 0ul : (ulong(abs_pos % p.capacity) * kv_dim + ulong(u - p.heads) * 256u);

    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        const float v = srcp[d];
        vals[e] = v;
        s2 += v * v;
        if (!is_q) v_cache[cache_base + d] = vp[d];
    }
    const float inv = metal::precise::rsqrt(simd_sum(s2) / 256.0f + p.eps);
    device const uchar *nw = is_q ? qn_w : kn_w;
    const ulong nw_off = is_q ? p.w : p.s;
    const uint nw_dt = is_q ? p.dtype : p.sdtype;

    float nval[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        nval[e] = (vals[e] * inv) * mk_load(nw, nw_off, nw_dt, d);
    }

    device float *dst = is_q
        ? (qsa_q + ulong(r) * q_dim + ulong(u) * 256u)
        : (k_cache + cache_base);
    const uint pos_lane = mk_mrope_pos(mrope_pos, abs_pos, lane, 32u);
    const float theta = float(pos_lane) * freqs[p.z + lane];
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    dst[lane] = nval[0] * c - nval[1] * s;
    dst[lane + 32u] = nval[0] * s + nval[1] * c;
    #pragma unroll
    for (uint e = 2u; e < 8u; ++e) {
        dst[lane + 32u * e] = nval[e];
    }
}

kernel void mk_qsa_prep_idx_mrope(device const float *arena [[buffer(0)]], device float *qsa_iq [[buffer(1)]],
                                  device const uchar *iqn_w [[buffer(2)]], device const float *freqs [[buffer(3)]],
                                  device float *idx_raw_k [[buffer(4)]], device const uint *mrope_pos [[buffer(5)]],
                                  constant MK &p [[buffer(8)]],
                                  uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    bool need_iq = (p.kind != 0u);
    uint total_units = need_iq ? (p.heads + 1u) : 1u;
    uint unit = tgid * 4u + simd;
    bool active = unit < p.rows * total_units;
    uint r = active ? (unit / total_units) : 0u;
    uint u = active ? (need_iq ? (unit % total_units) : p.heads) : 0u;
    uint row = p.row0 + r;
    uint abs_pos = p.pos + row;
    uint E = (p.dim + 31u) / 32u;
    uint half_rot = p.rot / 2u;
    device const float *idx_base = arena + p.x + ulong(row) * p.xs + p.y;

    if (active) {
        if (u < p.heads) {
            device const float *iqp = idx_base + ulong(u) * p.dim;
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? iqp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(iqn_w, p.w, p.dtype, d);
            }
        } else {
            device const float *ikp = idx_base + ulong(p.heads) * p.dim;
            device float *dst = idx_raw_k + ulong(abs_pos % p.capacity) * p.dim;
            for (uint d = lane; d < p.dim; d += 32u) dst[d] = ikp[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active || u >= p.heads) return;

    device float *iq_out = qsa_iq + ulong(r) * (p.heads * p.dim) + ulong(u) * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { iq_out[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        uint pos_j = mk_mrope_pos(mrope_pos, abs_pos, j, half_rot);
        float theta = float(pos_j) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        iq_out[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

kernel void mk_qsa_pool_blocks_packed_mrope(device const float *idx_raw_k [[buffer(0)]], device float *idx_block_k [[buffer(1)]],
                                            device const uchar *ikn_w [[buffer(2)]], device const float *freqs [[buffer(3)]],
                                            device const uint *mrope_pos [[buffer(4)]], constant MK &p [[buffer(8)]],
                                            uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    const uint first_r = (p.every - 1u - ((p.pos + p.row0) % p.every)) % p.every;
    const uint r = first_r + (tgid * 4u + simd) * p.every;
    const bool active = r < p.rows;
    const uint abs_pos = active ? (p.pos + p.row0 + r) : 0u;
    const uint blk_start = active ? (abs_pos + 1u - p.every) : 0u;
    const uint E = (p.dim + 31u) / 32u;
    const uint half_rot = p.rot / 2u;
    if (active) {
        float vals[8], s2 = 0.0f;
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            float acc = 0.0f;
            if (d < p.dim) {
                for (uint t = 0; t < p.every; ++t) {
                    acc += idx_raw_k[ulong((blk_start + t) % p.capacity) * p.dim + d];
                }
                acc /= float(p.every);
            }
            vals[e] = acc;
            s2 += acc * acc;
        }
        float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(ikn_w, p.w, p.dtype, d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    const ulong blk_cap = (p.pad_k != 0u) ? ulong(p.pad_k) : ulong(p.capacity);
    const ulong dst_slot = ((p.flags & 1u) != 0u) ? (ulong(abs_pos / p.every) % blk_cap) : (ulong(abs_pos) % blk_cap);
    device float *dst = idx_block_k + dst_slot * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { dst[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        uint pos_j = mk_mrope_pos(mrope_pos, blk_start, j, half_rot);
        float theta = float(pos_j) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        dst[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

kernel void mk_qsa_prep_idx_pool_mrope(device const float *arena [[buffer(0)]], device float *qsa_iq [[buffer(1)]],
                                       device const uchar *iqn_w [[buffer(2)]], device const uchar *ikn_w [[buffer(3)]],
                                       device const float *freqs [[buffer(4)]], device float *idx_raw_k [[buffer(5)]],
                                       device float *idx_block_k [[buffer(6)]], device const uint *mrope_pos [[buffer(7)]],
                                       constant MK &p [[buffer(8)]],
                                       uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.dim != 128u || p.rot != 64u) return;
    const uint iq_units = (p.kind != 0u) ? (p.rows * p.heads) : 0u;
    const uint ik_units = p.rows;
    const uint pool_units = p.pad_r;
    const uint unit = gid / 32u;
    if (unit >= iq_units + ik_units + pool_units) return;

    if (unit < iq_units) {
        const uint r = unit / p.heads;
        const uint u = unit % p.heads;
        const uint row = p.row0 + r;
        const uint abs_pos = p.pos + row;
        device const float *iqp = arena + p.x + ulong(row) * p.xs + p.y + ulong(u) * 128u;
        float vals[4], s2 = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const float v = iqp[lane + 32u * e];
            vals[e] = v;
            s2 += v * v;
        }
        const float inv = metal::precise::rsqrt(simd_sum(s2) / 128.0f + p.eps);
        float nval[4];
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            nval[e] = (vals[e] * inv) * mk_load(iqn_w, p.w, p.dtype, d);
        }
        device float *iq_out = qsa_iq + ulong(r) * (p.heads * 128u) + ulong(u) * 128u;
        const uint pos_lane = mk_mrope_pos(mrope_pos, abs_pos, lane, 32u);
        const float theta = float(pos_lane) * freqs[p.z + lane];
        const float c = metal::precise::cos(theta);
        const float s = metal::precise::sin(theta);
        iq_out[lane] = nval[0] * c - nval[1] * s;
        iq_out[lane + 32u] = nval[0] * s + nval[1] * c;
        iq_out[lane + 64u] = nval[2];
        iq_out[lane + 96u] = nval[3];
    } else if (unit < iq_units + ik_units) {
        const uint r = unit - iq_units;
        const uint row = p.row0 + r;
        const uint abs_pos = p.pos + row;
        device const float *ikp = arena + p.x + ulong(row) * p.xs + p.y + ulong(p.heads) * 128u;
        device float *dst = idx_raw_k + ulong(abs_pos % p.capacity) * 128u;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            dst[d] = ikp[d];
        }
    } else {
        const uint bo = unit - iq_units - ik_units;
        const uint start_abs = p.pos + p.row0;
        const uint first_r = (p.every - 1u - (start_abs % p.every)) % p.every;
        const uint abs_pos = start_abs + first_r + bo * p.every;
        const uint blk_start = abs_pos + 1u - p.every;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint t = 0u; t < p.every; ++t) {
            const uint pos_t = blk_start + t;
            device const float *src_t = (pos_t >= start_abs)
                ? (arena + p.x + ulong(pos_t - p.pos) * p.xs + p.y + ulong(p.heads) * 128u)
                : (idx_raw_k + ulong(pos_t % p.capacity) * 128u);
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                acc[e] += src_t[lane + 32u * e];
            }
        }
        float s2 = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            acc[e] /= float(p.every);
            s2 += acc[e] * acc[e];
        }
        const float inv = metal::precise::rsqrt(simd_sum(s2) / 128.0f + p.eps);
        float nval[4];
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            nval[e] = (acc[e] * inv) * mk_load(ikn_w, p.s, p.sdtype, d);
        }
        const ulong dst_slot = ((p.flags & 1u) != 0u) ? (ulong(abs_pos / p.every) % p.pad_k) : (ulong(abs_pos) % p.pad_k);
        device float *dst = idx_block_k + dst_slot * 128u;
        const uint pos_lane = mk_mrope_pos(mrope_pos, blk_start, lane, 32u);
        const float theta = float(pos_lane) * freqs[p.z + lane];
        const float c = metal::precise::cos(theta);
        const float s = metal::precise::sin(theta);
        dst[lane] = nval[0] * c - nval[1] * s;
        dst[lane + 32u] = nval[0] * s + nval[1] * c;
        dst[lane + 64u] = nval[2];
        dst[lane + 96u] = nval[3];
    }
}

