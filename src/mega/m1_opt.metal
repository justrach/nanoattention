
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
    threadgroup float gb_tg[2];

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
    } else if (lid == 384u) {
        const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
        const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
        const float a_val = arena[p.y + ulong(row) * p.ys + hv];
        const float b_val = arena[p.z + ulong(row) * p.zs + hv];
        const float sp_in = a_val + dt_b;
        const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
        gb_tg[0] = metal::precise::exp(-a_exp * sp);
        gb_tg[1] = mk_sigmoid(b_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_val = gb_tg[0];
    const float beta_val = gb_tg[1];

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
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
    alignas(16) threadgroup float As[2048u];
    const uint tile_col0 = (tgid * 4u + simd) * 16u;
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const uint rows1 = (rows > 8u) ? (rows - 8u) : 0u;
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const device float *x_base1 = x_base + 8ul * p.xs;

    simdgroup_float8x8 C0[2], C1[2];
    _Pragma("clang loop unroll(full)")
    for (uint nt = 0u; nt < 2u; ++nt) {
        C0[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        mk_fill_as_k128<float>(x_base, p.xs, rows0, k0, tid, 128u, As);
        if (rows1 > 0u) {
            mk_fill_as_k128<float>(x_base1, p.xs, rows1, k0, tid, 128u, As + 1024u);
        }
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        float sc[2], bi[2];
        _Pragma("clang loop unroll(full)")
        for (uint nt = 0u; nt < 2u; ++nt) {
            const uint col = min(tile_col0 + nt * 8u + fr, p.m - 1u);
            wv[nt] = *reinterpret_cast<const device uint4 *>(wb + p.w + ulong(col) * rb + kb);
            const ulong sb_off = (ulong(col) * ng + g_off) * 2ul;
            sc[nt] = m1_ld_bf16_al2(sb + p.s + sb_off);
            bi[nt] = m1_ld_bf16_al2(bb + p.b + sb_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm0, Xm1;
            simdgroup_load(Xm0, As + j * 64u, 8u, ulong2(0), false);
            if (rows1 > 0u) {
                simdgroup_load(Xm1, As + 1024u + j * 64u, 8u, ulong2(0), false);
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


// ---- M1/Apple7-Tuned Prefill & Verify Kernels (split from qwen4.metal so M3/M4/M5 Ultra keep upstream grids) ----

// [M1-tuned qsa_prefill]
// Full-FP32 8-SIMD D-split direct-load GQA-8 QSA dense prefill (D == 256, Hq == 8 * Hkv, BQ=2 pos x 8 heads, BK=32).
// Grid: ((rows + 1) / 2) * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache.
kernel void mk_m1_qsa_attn_dense_prefill_mma(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                          device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    // Wave 18c: Zero-spill BK=16 100% FP32 MMA attention (9.1 KB TG mem = 3 TGs/core, L1 Q reload, 1.79e-7 FP32 exact!)
    alignas(16) threadgroup float S_tg[8u * 16u * 16u];
    alignas(16) threadgroup float P_tg[16u * 16u];
    threadgroup float m_tg[16u], l_tg[16u], alpha_tg[16u];

    const uint r_pairs = (p.rows + 1u) / 2u;
    const uint kvh = tgid / r_pairs;
    const uint rp_raw = tgid % r_pairs;
    if (kvh >= p.kv_heads) return;
    const uint rp = r_pairs - 1u - rp_raw;
    const uint r0 = rp * 2u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < p.rows);
    const uint row0_g = p.row0 + r0;
    const uint pos0 = p.pos + row0_g;
    const uint pos1 = has_r1 ? (pos0 + 1u) : pos0;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 32u;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * 256u;
    device const float *q0_ptr = qsa_q + ulong(r0) * (p.heads * 256u) + ulong(h0) * 256u + d0;
    device const float *q1_ptr = qsa_q + ulong(has_r1 ? r1 : r0) * (p.heads * 256u) + ulong(h0) * 256u + d0;

    simdgroup_float8x8 Or_0[4], Or_1[4];
    MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
        Or_0[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Or_1[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    if (lid < 16u) {
        m_tg[lid] = -INFINITY;
        l_tg[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb <= pos1; kb += 16u) {
        const uint tk0 = kb;
        const uint tk1 = (kb + 8u < p.capacity) ? (kb + 8u) : 0u;

        simdgroup_float8x8 S00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
            simdgroup_float8x8 Q0, Q1, K0, K1;
            simdgroup_load(K0, k_cache + (ulong(tk0) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_load(K1, k_cache + (ulong(tk1) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_load(Q0, q0_ptr + d * 8u, 256u);
            Q0.thread_elements()[0] *= scale_log2;
            Q0.thread_elements()[1] *= scale_log2;
            simdgroup_multiply_accumulate(S00, Q0, K0, S00);
            simdgroup_multiply_accumulate(S01, Q0, K1, S01);
            simdgroup_load(Q1, q1_ptr + d * 8u, 256u);
            Q1.thread_elements()[0] *= scale_log2;
            Q1.thread_elements()[1] *= scale_log2;
            simdgroup_multiply_accumulate(S10, Q1, K0, S10);
            simdgroup_multiply_accumulate(S11, Q1, K1, S11);
        }

        simdgroup_store(S00, my_s + 0u, 16u);
        simdgroup_store(S01, my_s + 8u, 16u);
        simdgroup_store(S10, my_s + 128u + 0u, 16u);
        simdgroup_store(S11, my_s + 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint r = lid >> 4u;
            const uint c = lid & 15u;
            const uint gq = (r < 8u) ? pos0 : pos1;
            const bool full_causal = (kb + 15u <= pos0);

            float s0 = 0.0f;
            MK_UNROLL for (uint si = 0u; si < 8u; ++si) {
                s0 += S_tg[si * 256u + r * 16u + c];
            }
            s0 = (full_causal || ((kb + c) <= gq)) ? s0 : -INFINITY;

            float rm = s0;
            rm = fmax(rm, simd_shuffle_xor(rm, 8u));
            rm = fmax(rm, simd_shuffle_xor(rm, 4u));
            rm = fmax(rm, simd_shuffle_xor(rm, 2u));
            rm = fmax(rm, simd_shuffle_xor(rm, 1u));

            const float m_old = m_tg[r];
            const float m_new = fmax(m_old, rm);
            const float p0 = (s0 == -INFINITY) ? 0.0f : fast::exp2(s0 - m_new);
            P_tg[r * 16u + c] = p0;

            float ls = p0;
            ls += simd_shuffle_xor(ls, 8u);
            ls += simd_shuffle_xor(ls, 4u);
            ls += simd_shuffle_xor(ls, 2u);
            ls += simd_shuffle_xor(ls, 1u);

            if (c == 0u) {
                const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
                m_tg[r] = m_new;
                l_tg[r] = l_tg[r] * alpha + ls;
                alpha_tg[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        const float a1 = alpha_tg[8u + my_row];
        if (a0 != 1.0f) {
            MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
                Or_0[d].thread_elements()[0] *= a0;
                Or_0[d].thread_elements()[1] *= a0;
            }
        }
        if (a1 != 1.0f) {
            MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
                Or_1[d].thread_elements()[0] *= a1;
                Or_1[d].thread_elements()[1] *= a1;
            }
        }

        simdgroup_float8x8 P00, P01, P10, P11;
        simdgroup_load(P00, P_tg + 0u, 16u);
        simdgroup_load(P01, P_tg + 8u, 16u);
        simdgroup_load(P10, P_tg + 128u + 0u, 16u);
        simdgroup_load(P11, P_tg + 128u + 8u, 16u);

        MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
            simdgroup_float8x8 V0, V1;
            simdgroup_load(V0, v_cache + (ulong(tk0) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_load(V1, v_cache + (ulong(tk1) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_multiply_accumulate(Or_0[d], P00, V0, Or_0[d]);
            simdgroup_multiply_accumulate(Or_0[d], P01, V1, Or_0[d]);
            simdgroup_multiply_accumulate(Or_1[d], P10, V0, Or_1[d]);
            simdgroup_multiply_accumulate(Or_1[d], P11, V1, Or_1[d]);
        }
    }

    const float inv0 = (l_tg[my_row] > 0.0f) ? (1.0f / l_tg[my_row]) : 0.0f;
    MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
        Or_0[d].thread_elements()[0] *= inv0;
        Or_0[d].thread_elements()[1] *= inv0;
        simdgroup_store(Or_0[d], my_s + d * 8u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * 32u + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row0_g) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row0_g) * p.ys + ulong(h0 + hr) * 256u + d0 + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }

    if (has_r1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint row1_g = row0_g + 1u;
        const float inv1 = (l_tg[8u + my_row] > 0.0f) ? (1.0f / l_tg[8u + my_row]) : 0.0f;
        MK_UNROLL for (uint d = 0u; d < 4u; ++d) {
            Or_1[d].thread_elements()[0] *= inv1;
            Or_1[d].thread_elements()[1] *= inv1;
            simdgroup_store(Or_1[d], my_s + d * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * 32u + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row1_g) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row1_g) * p.ys + ulong(h0 + hr) * 256u + d0 + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }
}

// [M1-tuned moe_gu_bn32]
kernel void mk_m1_mlx_moe_gate_up_q4_prefill_sorted_bn32(device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
                                                     device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
                                                     device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
                                                     uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Wave 20: 100% Pure FP32 BM=32, BN=32, BK=32, 4 SIMDs, 9.2 KB Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint LDW = 36u, WTILE = 32u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + 31u) / 32u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 32u;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint sm_id = simd >> 1u;
    const uint sn_id = simd & 1u;
    const uint sn_off = sn_id * 16u;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 16u);
    const bool need_i1 = (t_cnt > 16u * sm_id + 8u);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = x_sorted + ulong(t_start + min(16u * sm_id + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    // 128 threads: is_u = lid>>6 (0=G, 1=U), loc = lid&63 -> row_u = loc>>1 (0..31), col_u = (loc&1)*16 (0,16)
    const uint is_u = lid >> 6u;
    const uint loc = lid & 63u;
    const uint row_u = loc >> 1u;
    const uint col_u = (loc & 1u) * 16u;
    const uint o_safe = min(y_col + row_u, m - 1u);
    const uint row_groups = p.n >> 6u;
    const ulong ew = ulong(m) * (p.n >> 1u);
    const ulong esb = ulong(m) * row_groups * 2ul;
    const device uchar *src_buf = is_u ? u_buf : g_buf;
    const device uchar *wp = src_buf + (is_u ? mu.w : mg.w) + ulong(eid) * ew + ulong(o_safe) * (p.n >> 1u) + (col_u >> 1u);
    const uint half_u = lane & 1u, r_base = lane & ~1u;
    const ulong sbo = ulong(eid) * esb + ulong(o_safe) * row_groups * 2ul;
    const device uchar *sbp = src_buf + (is_u ? ((half_u == 0u) ? mu.s : mu.b) : ((half_u == 0u) ? mg.s : mg.b)) + sbo;

    uint2 cw0 = m1_ld_u2_pu4(wp);
    uint2 cw1 = m1_ld_u2_pu4(wp + 16ul);
    float v0 = m1_ld_pbf16(sbp);
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        // Sub-step 0: k0..k0+31
        {
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u);
            m1_unpack_u32_f4(d + 0u, cw0.x, sc, bi);
            m1_unpack_u32_f4(d + 2u, cw0.y, sc, bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wg = Ws + sn_off * LDW, *wu = wg + WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Sub-step 1: k0+32..k0+63
        {
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u);
            m1_unpack_u32_f4(d + 0u, cw1.x, sc, bi);
            m1_unpack_u32_f4(d + 2u, cw1.y, sc, bi);
        }
        if (k0 + 64u < p.n) {
            cw0 = m1_ld_u2_pu4(wp + ulong((k0 + 64u) >> 1u));
            cw1 = m1_ld_u2_pu4(wp + ulong((k0 + 96u) >> 1u));
            const float v = m1_ld_pbf16(sbp + ulong((k0 + 64u) >> 6u) * 2ul);
            sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wg = Ws + sn_off * LDW, *wu = wg + WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + 32u + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        if (k0 + 64u < p.n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + sn_off + 8u * j + sn;
                    const float gx = Cg[i][j].thread_elements()[0], gy = Cg[i][j].thread_elements()[1];
                    const float ux = Cu[i][j].thread_elements()[0], uy = Cu[i][j].thread_elements()[1];
                    const float r0 = (gx * mk_sigmoid(gx)) * ux;
                    const float r1 = (gy * mk_sigmoid(gy)) * uy;
                    if (o < m) out[o] = round_out ? mk_bf16(r0) : r0;
                    if (o + 1u < m) out[o + 1u] = round_out ? mk_bf16(r1) : r1;
                }
            }
        }
    }
}

// [M1-tuned moe_dn_bn16]
// 2-SIMD (2x1) BM=32, BN=16, BK=32 double-buffered FP32 MMA prefill MoE down reading contiguous sorted moe_mid -> moe_down_tmp.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_m1_mlx_moe_down_q4_prefill_sorted_2s_bn16_db(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Wave 20: 100% Pure FP32 BM=32, BN=16, BK=32, 2 SIMDs, 4.6 KB double-buf Ws (6 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint LDW = 36u, WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint sm_id = simd;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 16u);
    const bool need_i1 = (t_cnt > 16u * sm_id + 8u);

    const uint row_groups = p.n >> 6u;
    const ulong ew = ulong(p.m) * (p.n >> 1u), esb = ulong(p.m) * row_groups * 2ul;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + min(16u * sm_id + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const device uchar *dwp = dw + p.w + ulong(eid) * ew + ulong(o_safe) * (p.n >> 1u) + (col_u >> 1u);
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device uchar *sbp = ((lir == 0u) ? (ds + p.s) : (db + p.b)) + ulong(eid) * esb + ulong(o_safe) * row_groups * 2ul;

    simdgroup_float8x8 C[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw0 = m1_ld_u1_pu4(dwp), cw1 = m1_ld_u1_pu4(dwp + 16ul);
    float v0 = (lir < 2u) ? m1_ld_pbf16(sbp) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + row_u * LDW + col_u), cw0, sc, bi);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wt = Ws;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(B0, wt + kk, LDW, ulong2(0), true);
                    simdgroup_load(B1, wt + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(B0, wt + kk, LDW, ulong2(0), true);
                    simdgroup_load(B1, wt + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                }
            }
        }
        m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + WTILE + row_u * LDW + col_u), cw1, sc, bi);
        if (k0 + 64u < p.n) {
            cw0 = m1_ld_u1_pu4(dwp + ulong((k0 + 64u) >> 1u));
            cw1 = m1_ld_u1_pu4(dwp + ulong((k0 + 96u) >> 1u));
            const float v = (lir < 2u) ? m1_ld_pbf16(sbp + ulong((k0 + 64u) >> 6u) * 2ul) : 0.0f;
            sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wt = Ws + WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + 32u + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(B0, wt + kk, LDW, ulong2(0), true);
                    simdgroup_load(B1, wt + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(B0, wt + kk, LDW, ulong2(0), true);
                    simdgroup_load(B1, wt + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                }
            }
        }
        if (k0 + 64u < p.n) {
            m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + row_u * LDW + col_u), cw0, sc, bi);
        }
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
                const uint r_i = pair >> 8u, slot_i = pair & 0xffu;
                const uint row_sm = p.row0 + r_i;
                const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
                device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + 8u * j + sn;
                    const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                    if (even_m && (o + 1u < p.m)) {
                        *reinterpret_cast<device float2 *>(dst + o) = val;
                    } else {
                        if (o < p.m) dst[o] = val.x;
                        if (o + 1u < p.m) dst[o + 1u] = val.y;
                    }
                }
            }
        }
    }
}

// [M1-tuned moe_sk2_gu]
// Single-pass 64-thread (2 SIMDs) SK=2 MoE gate+up+SwiGLU for n=2048 (`gu_ntiles = p.m`, group 64).
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, bool AL16 = false>
kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint uid = tgid.y;
    if (uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong row_elems = ulong(p.m) * row_wb;
    const ulong sb_stride = ulong(p.n >> 6u) * 2ul;
    const ulong eid_w = ulong(eid) * row_elems;
    const ulong eid_sb = ulong(eid) * ulong(p.m) * sb_stride;

    if constexpr (M_FIX == 1u) {
        const uint r0 = tgid.x * 4u;
        if (r0 >= p.m) return;
        const uint pr = task[2];
        const uint rl = pr >> 8u, sl = pr & 0xffu;
        const device float *x_row = arena + p.x + ulong(p.row0 + rl) * p.xs;
        const uint g_in = lane >> 1u;
        const uint k_blocks = p.n >> 10u;
        float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint kb = 0u; kb < k_blocks; ++kb) {
            const uint k = kb * 1024u;
            float2 x04[4], x15[4], x26[4], x37[4];
            float xsum, bias_corr;
            m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_row + k + lane * 32u), x04, x15, x26, x37, xsum, bias_corr);
            const ulong wk = ulong(k >> 1u) + ulong(lane) * 16ul;
            const ulong sbk = ulong((k >> 6u) + g_in) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint rr = min(r0 + r, p.m - 1u);
                const ulong wr = eid_w + ulong(rr) * row_wb + wk;
                const ulong sbr = eid_sb + ulong(rr) * sb_stride + sbk;
                const float sg = AL16 ? mk_load_bf16_al2(gs, mg.s + sbr) : m1_ld_pbf16(gs + mg.s + sbr);
                const float bg = AL16 ? mk_load_bf16_al2(gb, mg.b + sbr) : m1_ld_pbf16(gb + mg.b + sbr);
                const float su = AL16 ? mk_load_bf16_al2(us, mu.s + sbr) : m1_ld_pbf16(us + mu.s + sbr);
                const float bu = AL16 ? mk_load_bf16_al2(ub, mu.b + sbr) : m1_ld_pbf16(ub + mu.b + sbr);
                const float dg = AL16
                    ? m1_dot32_u4_f32(*reinterpret_cast<const device uint4 *>(gw + mg.w + wr), x04, x15, x26, x37, bias_corr)
                    : m1_dot32_pu4_f32(reinterpret_cast<const device packed_uchar4 *>(gw + mg.w + wr), x04, x15, x26, x37, bias_corr);
                const float du = AL16
                    ? m1_dot32_u4_f32(*reinterpret_cast<const device uint4 *>(uw + mu.w + wr), x04, x15, x26, x37, bias_corr)
                    : m1_dot32_pu4_f32(reinterpret_cast<const device packed_uchar4 *>(uw + mu.w + wr), x04, x15, x26, x37, bias_corr);
                ga[r] = fma(dg, sg, fma(xsum, bg, ga[r]));
                ua[r] = fma(du, su, fma(xsum, bu, ua[r]));
            }
        }
        device float *dst = arena + p.y + ulong(p.row0 + rl) * p.ys + ulong(sl) * p.m;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float vg = simd_sum(ga[r]), vu = simd_sum(ua[r]);
            if (lane == 0u && r0 + r < p.m) dst[r0 + r] = (vg * mk_sigmoid(vg)) * vu;
        }
        return;
    }

    alignas(16) threadgroup float As[2048u];
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < 512u; i += 128u) {
        *reinterpret_cast<threadgroup float4 *>(As + i * 4u) = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const uint col = tgid.x * 32u + simd * 8u + fr;
    const uint col_c = min(col, p.m - 1u);

    const ulong sb_off = eid_sb + ulong(col_c) * sb_stride;
    const device uchar *ga = gw + mg.w + eid_w + ulong(col_c) * row_wb;
    const device uchar *ua = uw + mu.w + eid_w + ulong(col_c) * row_wb;
    const ulong eg_s = mg.s + sb_off, eg_b = mg.b + sb_off;
    const ulong eu_s = mu.s + sb_off, eu_b = mu.b + sb_off;

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_load = tid >> 5u;
    const uint q4 = tid & 31u;
    const uint cc = q4 >> 3u, j0 = (q4 & 7u) * 2u;
    const uint k_lo = cc * 2u, k_hi = k_lo + 1u;
    const bool r_valid = (r_load < M_FIX);
    const uint rl_load = task[2u + min(r_load, M_FIX - 1u)] >> 8u;
    const device float *x_load = arena + p.x + ulong(p.row0 + rl_load) * p.xs + q4 * 4u;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        if (r_valid) {
            const float4 v = *reinterpret_cast<const device float4 *>(x_load + k0);
            cur_As[(j0 * 8u + k_lo) * 8u + r_load] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r_load] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r_load] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r_load] = v.w;
        }
        const ulong g_sb = (ulong(k0 >> 6u) + ulong(c >> 1u)) * 2ul;
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        const uint4 wg = AL16 ? *reinterpret_cast<const device uint4 *>(ga + kb) : m1_ld_u4_pu4(ga + kb);
        const uint4 wu = AL16 ? *reinterpret_cast<const device uint4 *>(ua + kb) : m1_ld_u4_pu4(ua + kb);
        const float fg_m = AL16 ? mk_load_bf16_al2(is_b ? gb : gs, (is_b ? eg_b : eg_s) + g_sb)
                                : m1_ld_pbf16((is_b ? gb : gs) + (is_b ? eg_b : eg_s) + g_sb);
        const float fg_o = simd_shuffle_xor(fg_m, 1u);
        const float scg = is_b ? fg_o : fg_m, big = is_b ? fg_m : fg_o;
        const float fu_m = AL16 ? mk_load_bf16_al2(is_b ? ub : us, (is_b ? eu_b : eu_s) + g_sb)
                                : m1_ld_pbf16((is_b ? ub : us) + (is_b ? eu_b : eu_s) + g_sb);
        const float fu_o = simd_shuffle_xor(fu_m, 1u);
        const float scu = is_b ? fu_o : fu_m, biu = is_b ? fu_m : fu_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm, Wm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            {
                const uint bg_v = (wg[widx] >> shf) & 0xffu;
                Wm.thread_elements()[0] = fma(float(bg_v & 0xfu), scg, big);
                Wm.thread_elements()[1] = fma(float(bg_v >> 4u), scg, big);
                simdgroup_multiply_accumulate(Cg, Wm, Xm, Cg);
            }
            {
                const uint bu_v = (wu[widx] >> shf) & 0xffu;
                Wm.thread_elements()[0] = fma(float(bu_v & 0xfu), scu, biu);
                Wm.thread_elements()[1] = fma(float(bu_v >> 4u), scu, biu);
                simdgroup_multiply_accumulate(Cu, Wm, Xm, Cu);
            }
        }
        buf ^= 1u;
    }

    if (col < p.m) {
        if (fc + 0u < M_FIX) {
            const uint pr0 = task[2u + min(fc + 0u, M_FIX - 1u)];
            const float sg = Cg.thread_elements()[0], su = Cu.thread_elements()[0];
            arena[p.y + ulong(p.row0 + (pr0 >> 8u)) * p.ys + ulong(pr0 & 0xffu) * p.m + col] = (sg * mk_sigmoid(sg)) * su;
        }
        if (fc + 1u < M_FIX) {
            const uint pr1 = task[2u + min(fc + 1u, M_FIX - 1u)];
            const float sg = Cg.thread_elements()[1], su = Cu.thread_elements()[1];
            arena[p.y + ulong(p.row0 + (pr1 >> 8u)) * p.ys + ulong(pr1 & 0xffu) * p.m + col] = (sg * mk_sigmoid(sg)) * su;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b1_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 32u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b2_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 800u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b3_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 1184u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b4_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 1472u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb1_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 64u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb2_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 1600u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb3_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 3200u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb4_fp32")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 4800u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b1_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 32u, 24u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b2_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 800u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b3_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 1184u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_b4_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 1472u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 64u, 24u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 1600u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 3200u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_sk2_64_wb4_fp32_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 4800u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

// Zero-TG-memory, zero-barrier weights-as-operand-A (dspark) pure-FP32 verify MoE gate+up (b2/b3/b4).
// Adapted from ARahim3/mlx-dspark (Apache-2.0) & jundot/omlx (Apache-2.0).
// Grid: indirect (ceil(p.m / 32), b_tot, 1), group 128 (4 simds, 8 cols/simd).
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, bool AL16 = false>
kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[CNT_IDX]) return;
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint col = tgid.x * 32u + simd * 8u + fm;
    const uint nrow = min(col, p.m - 1u);

    const uint G = p.n >> 6u;
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong eid_w = ulong(eid) * ulong(p.m) * row_wb;
    const ulong sb_off = (ulong(eid) * ulong(p.m) + ulong(nrow)) * ulong(G) * 2ul;
    const device uchar *wg_row = gw + mg.w + eid_w + ulong(nrow) * row_wb;
    const device uchar *wu_row = uw + mu.w + eid_w + ulong(nrow) * row_wb;
    const ulong eg_s = mg.s + sb_off, eg_b = mg.b + sb_off;
    const ulong eu_s = mu.s + sb_off, eu_b = mu.b + sb_off;

    const uint r0_i = min(fn, M_FIX - 1u);
    const uint r1_i = min(fn + 1u, M_FIX - 1u);
    const device float *x0 = arena + p.x + ulong(p.row0 + rl[r0_i]) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + rl[r1_i]) * p.xs;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong wb_off = ulong(8u * g + fn) * 4ul;
        const uint2 wg = AL16 ? *reinterpret_cast<const device uint2 *>(wg_row + wb_off) : m1_ld_u2_pu4(wg_row + wb_off);
        const uint2 wu = AL16 ? *reinterpret_cast<const device uint2 *>(wu_row + wb_off) : m1_ld_u2_pu4(wu_row + wb_off);
        const ulong g_sb = ulong(g) * 2ul;
        const float gsc = AL16 ? m1_ld_bf16_al2(gs + eg_s + g_sb) : m1_ld_pbf16(gs + eg_s + g_sb);
        const float gbi = AL16 ? m1_ld_bf16_al2(gb + eg_b + g_sb) : m1_ld_pbf16(gb + eg_b + g_sb);
        const float usc = AL16 ? m1_ld_bf16_al2(us + eu_s + g_sb) : m1_ld_pbf16(us + eu_s + g_sb);
        const float ubi = AL16 ? m1_ld_bf16_al2(ub + eu_b + g_sb) : m1_ld_pbf16(ub + eu_b + g_sb);

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 ag, au, b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            ag.thread_elements()[0] = float(wg.x & mask);
            ag.thread_elements()[1] = float(wg.y & mask);
            au.thread_elements()[0] = float(wu.x & mask);
            au.thread_elements()[1] = float(wu.y & mask);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        ga0 = fma(gbi, sum0, fma(gsc, Pg.thread_elements()[0], ga0));
        ga1 = fma(gbi, sum1, fma(gsc, Pg.thread_elements()[1], ga1));
        ua0 = fma(ubi, sum0, fma(usc, Pu.thread_elements()[0], ua0));
        ua1 = fma(ubi, sum1, fma(usc, Pu.thread_elements()[1], ua1));
    }

    if (col < p.m) {
        if (fn < M_FIX) {
            arena[p.y + ulong(p.row0 + rl[fn]) * p.ys + ulong(sl[fn]) * p.m + col] = (ga0 * mk_sigmoid(ga0)) * ua0;
        }
        if (fn + 1u < M_FIX) {
            arena[p.y + ulong(p.row0 + rl[fn + 1u]) * p.ys + ulong(sl[fn + 1u]) * p.m + col] = (ga1 * mk_sigmoid(ga1)) * ua1;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_gate_up_q4_b2_dspark")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<2u, 800u, 25u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b3_dspark")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<3u, 1184u, 26u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b4_dspark")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<4u, 1472u, 27u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b2_dspark_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<2u, 800u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b3_dspark_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<3u, 1184u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b4_dspark_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_b_dspark<4u, 1472u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

// Unified b2..8 zero-TG-mem, zero-barrier weights-as-operand-A (dspark) pure-FP32 verify MoE gate+up.
// Handles all multi-token experts (cnt in 2..8) in a single indirect dispatch without splitting 5..8-token
// experts across two weight-reading tasks; each lane loads only its 2 assigned pairs (zero rl[8] reg array).
// Grid: indirect (ceil(p.m / 32), b28_tot, 1) at gb byte offset 12, group 128 (4 simds, 8 cols/simd).
template <bool AL16 = false>
kernel void mk_m1_mlx_moe_gate_up_q4_b28_dspark_t(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[25u]) return;
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];

    device const uint *task = group_buf + 800ul + ulong(uid) * 10ul;
    const uint eid = task[0];
    const uint cnt = task[1];

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint col = tgid.x * 32u + simd * 8u + fm;
    const uint nrow = min(col, p.m - 1u);

    const uint r0_i = min(fn, cnt - 1u);
    const uint r1_i = min(fn + 1u, cnt - 1u);
    const uint pr0 = task[2u + r0_i];
    const uint pr1 = task[2u + r1_i];
    const uint rl0 = pr0 >> 8u, sl0 = pr0 & 0xffu;
    const uint rl1 = pr1 >> 8u, sl1 = pr1 & 0xffu;

    const uint G = p.n >> 6u;
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong eid_w = ulong(eid) * ulong(p.m) * row_wb;
    const ulong sb_off = (ulong(eid) * ulong(p.m) + ulong(nrow)) * ulong(G) * 2ul;
    const device uchar *wg_row = gw + mg.w + eid_w + ulong(nrow) * row_wb;
    const device uchar *wu_row = uw + mu.w + eid_w + ulong(nrow) * row_wb;
    const ulong eg_s = mg.s + sb_off, eg_b = mg.b + sb_off;
    const ulong eu_s = mu.s + sb_off, eu_b = mu.b + sb_off;

    const device float *x0 = arena + p.x + ulong(p.row0 + rl0) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + rl1) * p.xs;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong wb_off = ulong(8u * g + fn) * 4ul;
        const uint2 wg = AL16 ? *reinterpret_cast<const device uint2 *>(wg_row + wb_off) : m1_ld_u2_pu4(wg_row + wb_off);
        const uint2 wu = AL16 ? *reinterpret_cast<const device uint2 *>(wu_row + wb_off) : m1_ld_u2_pu4(wu_row + wb_off);
        const ulong g_sb = ulong(g) * 2ul;
        const float gsc = AL16 ? m1_ld_bf16_al2(gs + eg_s + g_sb) : m1_ld_pbf16(gs + eg_s + g_sb);
        const float gbi = AL16 ? m1_ld_bf16_al2(gb + eg_b + g_sb) : m1_ld_pbf16(gb + eg_b + g_sb);
        const float usc = AL16 ? m1_ld_bf16_al2(us + eu_s + g_sb) : m1_ld_pbf16(us + eu_s + g_sb);
        const float ubi = AL16 ? m1_ld_bf16_al2(ub + eu_b + g_sb) : m1_ld_pbf16(ub + eu_b + g_sb);

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 ag, au, b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            ag.thread_elements()[0] = float(wg.x & mask);
            ag.thread_elements()[1] = float(wg.y & mask);
            au.thread_elements()[0] = float(wu.x & mask);
            au.thread_elements()[1] = float(wu.y & mask);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        ga0 = fma(gbi, sum0, fma(gsc, Pg.thread_elements()[0], ga0));
        ga1 = fma(gbi, sum1, fma(gsc, Pg.thread_elements()[1], ga1));
        ua0 = fma(ubi, sum0, fma(usc, Pu.thread_elements()[0], ua0));
        ua1 = fma(ubi, sum1, fma(usc, Pu.thread_elements()[1], ua1));
    }

    if (col < p.m) {
        if (fn < cnt) {
            arena[p.y + ulong(p.row0 + rl0) * p.ys + ulong(sl0) * p.m + col] = (ga0 * mk_sigmoid(ga0)) * ua0;
        }
        if (fn + 1u < cnt) {
            arena[p.y + ulong(p.row0 + rl1) * p.ys + ulong(sl1) * p.m + col] = (ga1 * mk_sigmoid(ga1)) * ua1;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_gate_up_q4_b28_dspark")]] kernel void mk_m1_mlx_moe_gate_up_q4_b28_dspark_t<false>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b28_dspark_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_b28_dspark_t<true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

// Split-K (S=4, NT=1) unified b2..8 dspark pure-FP32 verify MoE gate+up (K=2048 -> 8 groups/simd, 8 cols/TG).
// Keeps only 8 weight rows (~8 KB) in L1 per TG and hides DRAM latency across 4 K-splitting simdgroups
// (microbenchmarked 249.2 -> 149.5 us, 1.67x faster than no-split-K ns4_nt1 on Apple7).
// Grid: indirect (ceil(p.m / 8), b28_tot, 1) at gb byte offset 12, group 128 (4 simds).
template <bool AL16 = false>
kernel void mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark_t(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[25u]) return;
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];

    device const uint *task = group_buf + 800ul + ulong(uid) * 10ul;
    const uint eid = task[0];
    const uint cnt = task[1];

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint col = tgid.x * 8u + fm;
    const uint nrow = min(col, p.m - 1u);

    const uint r0_i = min(fn, cnt - 1u);
    const uint r1_i = min(fn + 1u, cnt - 1u);
    const uint pr0 = task[2u + r0_i];
    const uint pr1 = task[2u + r1_i];
    const uint rl0 = pr0 >> 8u, sl0 = pr0 & 0xffu;
    const uint rl1 = pr1 >> 8u, sl1 = pr1 & 0xffu;

    const uint G = p.n >> 6u;
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong eid_w = ulong(eid) * ulong(p.m) * row_wb;
    const ulong sb_off = (ulong(eid) * ulong(p.m) + ulong(nrow)) * ulong(G) * 2ul;
    const device uchar *wg_row = gw + mg.w + eid_w + ulong(nrow) * row_wb;
    const device uchar *wu_row = uw + mu.w + eid_w + ulong(nrow) * row_wb;
    const ulong eg_s = mg.s + sb_off, eg_b = mg.b + sb_off;
    const ulong eu_s = mu.s + sb_off, eu_b = mu.b + sb_off;

    const device float *x0 = arena + p.x + ulong(p.row0 + rl0) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + rl1) * p.xs;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint g = simd; g < G; g += 4u) {
        simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong wb_off = ulong(8u * g + fn) * 4ul;
        const uint2 wg = AL16 ? *reinterpret_cast<const device uint2 *>(wg_row + wb_off) : m1_ld_u2_pu4(wg_row + wb_off);
        const uint2 wu = AL16 ? *reinterpret_cast<const device uint2 *>(wu_row + wb_off) : m1_ld_u2_pu4(wu_row + wb_off);
        const ulong g_sb = ulong(g) * 2ul;
        const float gsc = AL16 ? m1_ld_bf16_al2(gs + eg_s + g_sb) : m1_ld_pbf16(gs + eg_s + g_sb);
        const float gbi = AL16 ? m1_ld_bf16_al2(gb + eg_b + g_sb) : m1_ld_pbf16(gb + eg_b + g_sb);
        const float usc = AL16 ? m1_ld_bf16_al2(us + eu_s + g_sb) : m1_ld_pbf16(us + eu_s + g_sb);
        const float ubi = AL16 ? m1_ld_bf16_al2(ub + eu_b + g_sb) : m1_ld_pbf16(ub + eu_b + g_sb);

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 ag, au, b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            ag.thread_elements()[0] = float(wg.x & mask);
            ag.thread_elements()[1] = float(wg.y & mask);
            au.thread_elements()[0] = float(wu.x & mask);
            au.thread_elements()[1] = float(wu.y & mask);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        ga0 = fma(gbi, sum0, fma(gsc, Pg.thread_elements()[0], ga0));
        ga1 = fma(gbi, sum1, fma(gsc, Pg.thread_elements()[1], ga1));
        ua0 = fma(ubi, sum0, fma(usc, Pu.thread_elements()[0], ua0));
        ua1 = fma(ubi, sum1, fma(usc, Pu.thread_elements()[1], ua1));
    }

    threadgroup float pg[4u * 64u];
    threadgroup float pu[4u * 64u];
    pg[simd * 64u + lane * 2u + 0u] = ga0;
    pg[simd * 64u + lane * 2u + 1u] = ga1;
    pu[simd * 64u + lane * 2u + 0u] = ua0;
    pu[simd * 64u + lane * 2u + 1u] = ua1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && col < p.m) {
        const float g0 = pg[lane * 2u] + pg[64u + lane * 2u] + pg[128u + lane * 2u] + pg[192u + lane * 2u];
        const float g1 = pg[lane * 2u + 1u] + pg[64u + lane * 2u + 1u] + pg[128u + lane * 2u + 1u] + pg[192u + lane * 2u + 1u];
        const float u0 = pu[lane * 2u] + pu[64u + lane * 2u] + pu[128u + lane * 2u] + pu[192u + lane * 2u];
        const float u1 = pu[lane * 2u + 1u] + pu[64u + lane * 2u + 1u] + pu[128u + lane * 2u + 1u] + pu[192u + lane * 2u + 1u];
        if (fn < cnt) {
            arena[p.y + ulong(p.row0 + rl0) * p.ys + ulong(sl0) * p.m + col] = (g0 * mk_sigmoid(g0)) * u0;
        }
        if (fn + 1u < cnt) {
            arena[p.y + ulong(p.row0 + rl1) * p.ys + ulong(sl1) * p.m + col] = (g1 * mk_sigmoid(g1)) * u1;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark")]] kernel void mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark_t<false>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark_al16")]] kernel void mk_m1_mlx_moe_gate_up_q4_b28_sk4_dspark_t<true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

// Zero-TG-memory, zero-barrier weights-as-operand-A (dspark) pure-FP32 verify MoE down (b2/b3/b4, K=512).
// Grid: indirect (ceil(p.m / 64), b_tot, 1), group 128 (4 simds, 16 cols/simd = NT=2).
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, bool AL16 = false>
kernel void mk_m1_mlx_moe_down_q4_b_dspark(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint col0 = (tgid.x * 4u + simd) * 16u;
    if (col0 >= p.m) return;
    const uint nrow0 = min(col0 + fm, p.m - 1u);
    const uint nrow1 = min(col0 + 8u + fm, p.m - 1u);

    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong sb_off = ulong(eid) * ulong(p.m) * 16ul;
    const ulong s_base = p.s + sb_off;
    const ulong b_base = p.b + sb_off;
    const device uchar *w_row0 = dw + w_base + ulong(nrow0) * 256ul;
    const device uchar *w_row1 = dw + w_base + ulong(nrow1) * 256ul;

    const uint r0_i = min(fn, M_FIX - 1u);
    const uint r1_i = min(fn + 1u, M_FIX - 1u);
    const device float *x0 = arena + p.x + ulong(p.row0 + rl[r0_i]) * p.xs + ulong(sl[r0_i]) * 512ul;
    const device float *x1 = arena + p.x + ulong(p.row0 + rl[r1_i]) * p.xs + ulong(sl[r1_i]) * 512ul;

    float acc0[2] = { 0.0f, 0.0f };
    float acc1[2] = { 0.0f, 0.0f };
    for (uint g = 0u; g < 8u; ++g) {
        simdgroup_float8x8 P0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 P1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const ulong wb_off = ulong(8u * g + fn) * 4ul;
        const uint2 w0 = AL16 ? *reinterpret_cast<const device uint2 *>(w_row0 + wb_off) : m1_ld_u2_pu4(w_row0 + wb_off);
        const uint2 w1 = AL16 ? *reinterpret_cast<const device uint2 *>(w_row1 + wb_off) : m1_ld_u2_pu4(w_row1 + wb_off);

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 a0, a1, b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            a0.thread_elements()[0] = float(w0.x & mask);
            a0.thread_elements()[1] = float(w0.y & mask);
            a1.thread_elements()[0] = float(w1.x & mask);
            a1.thread_elements()[1] = float(w1.y & mask);
            simdgroup_multiply_accumulate(P0, a0, b, P0);
            simdgroup_multiply_accumulate(P1, a1, b, P1);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        const ulong g_sb = ulong(g) * 2ul;
        const float sc0 = AL16 ? m1_ld_bf16_al2(ds + s_base + ulong(nrow0) * 16ul + g_sb) : m1_ld_pbf16(ds + s_base + ulong(nrow0) * 16ul + g_sb);
        const float bi0 = AL16 ? m1_ld_bf16_al2(db + b_base + ulong(nrow0) * 16ul + g_sb) : m1_ld_pbf16(db + b_base + ulong(nrow0) * 16ul + g_sb);
        const float sc1 = AL16 ? m1_ld_bf16_al2(ds + s_base + ulong(nrow1) * 16ul + g_sb) : m1_ld_pbf16(ds + s_base + ulong(nrow1) * 16ul + g_sb);
        const float bi1 = AL16 ? m1_ld_bf16_al2(db + b_base + ulong(nrow1) * 16ul + g_sb) : m1_ld_pbf16(db + b_base + ulong(nrow1) * 16ul + g_sb);
        acc0[0] = fma(bi0, sum0, fma(sc0, P0.thread_elements()[0], acc0[0]));
        acc1[0] = fma(bi0, sum1, fma(sc0, P0.thread_elements()[1], acc1[0]));
        acc0[1] = fma(bi1, sum0, fma(sc1, P1.thread_elements()[0], acc0[1]));
        acc1[1] = fma(bi1, sum1, fma(sc1, P1.thread_elements()[1], acc1[1]));
    }

    if (fn < M_FIX) {
        const float rw0 = arena[p.z + ulong(p.row0 + rl[fn]) * p.zs + p.heads + sl[fn]];
        device float *dst0 = moe_down_tmp + (ulong(rl[fn]) * p.heads + sl[fn]) * p.m;
        if (col0 + fm < p.m) dst0[col0 + fm] = acc0[0] * rw0;
        if (col0 + 8u + fm < p.m) dst0[col0 + 8u + fm] = acc0[1] * rw0;
    }
    if (fn + 1u < M_FIX) {
        const float rw1 = arena[p.z + ulong(p.row0 + rl[fn + 1u]) * p.zs + p.heads + sl[fn + 1u]];
        device float *dst1 = moe_down_tmp + (ulong(rl[fn + 1u]) * p.heads + sl[fn + 1u]) * p.m;
        if (col0 + fm < p.m) dst1[col0 + fm] = acc1[0] * rw1;
        if (col0 + 8u + fm < p.m) dst1[col0 + 8u + fm] = acc1[1] * rw1;
    }
}

template [[host_name("mk_m1_mlx_moe_down_q4_b2_dspark")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<2u, 800u, 25u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b3_dspark")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<3u, 1184u, 26u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b4_dspark")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<4u, 1472u, 27u, false>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b2_dspark_al16")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<2u, 800u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b3_dspark_al16")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<3u, 1184u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b4_dspark_al16")]] kernel void mk_m1_mlx_moe_down_q4_b_dspark<4u, 1472u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);

// Unified b2..8 zero-TG-mem, zero-barrier weights-as-operand-A (dspark) pure-FP32 verify MoE down (K=512).
// Grid: indirect (ceil(p.m / 64), b28_tot, 1) at gb byte offset 60, group 128 (4 simds, 16 cols/simd = NT=2).
template <bool AL16 = false>
kernel void mk_m1_mlx_moe_down_q4_b28_dspark_t(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[25u]) return;

    device const uint *task = group_buf + 800ul + ulong(uid) * 10ul;
    const uint eid = task[0];
    const uint cnt = task[1];

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint col0 = (tgid.x * 2u + simd) * 32u;
    if (col0 >= p.m) return;
    uint nrow[4];
    #pragma unroll
    for (uint t = 0u; t < 4u; ++t) nrow[t] = min(col0 + 8u * t + fm, p.m - 1u);

    const uint r0_i = min(fn, cnt - 1u);
    const uint r1_i = min(fn + 1u, cnt - 1u);
    const uint pr0 = task[2u + r0_i];
    const uint pr1 = task[2u + r1_i];
    const uint rl0 = pr0 >> 8u, sl0 = pr0 & 0xffu;
    const uint rl1 = pr1 >> 8u, sl1 = pr1 & 0xffu;

    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong sb_off = ulong(eid) * ulong(p.m) * 16ul;
    const ulong s_base = p.s + sb_off;
    const ulong b_base = p.b + sb_off;

    const device float *x0 = arena + p.x + ulong(p.row0 + rl0) * p.xs + ulong(sl0) * 512ul;
    const device float *x1 = arena + p.x + ulong(p.row0 + rl1) * p.xs + ulong(sl1) * 512ul;

    float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint g = 0u; g < 8u; ++g) {
        simdgroup_float8x8 P[4];
        uint2 w[4];
        float sc[4], bi[4];
        const ulong wb_off = ulong(8u * g + fn) * 4ul;
        const ulong g_sb = ulong(g) * 2ul;
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const device uchar *wr = dw + w_base + ulong(nrow[t]) * 256ul + wb_off;
            w[t] = AL16 ? *reinterpret_cast<const device uint2 *>(wr) : m1_ld_u2_pu4(wr);
            sc[t] = AL16 ? m1_ld_bf16_al2(ds + s_base + ulong(nrow[t]) * 16ul + g_sb) : m1_ld_pbf16(ds + s_base + ulong(nrow[t]) * 16ul + g_sb);
            bi[t] = AL16 ? m1_ld_bf16_al2(db + b_base + ulong(nrow[t]) * 16ul + g_sb) : m1_ld_pbf16(db + b_base + ulong(nrow[t]) * 16ul + g_sb);
        }

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(w[t].x & mask);
                a.thread_elements()[1] = float(w[t].y & mask);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            acc0[t] = fma(bi[t], sum0, fma(sc[t], P[t].thread_elements()[0], acc0[t]));
            acc1[t] = fma(bi[t], sum1, fma(sc[t], P[t].thread_elements()[1], acc1[t]));
        }
    }

    if (fn < cnt) {
        const float rw0 = arena[p.z + ulong(p.row0 + rl0) * p.zs + p.heads + sl0];
        device float *dst0 = moe_down_tmp + (ulong(rl0) * p.heads + sl0) * p.m;
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            if (col0 + 8u * t + fm < p.m) dst0[col0 + 8u * t + fm] = acc0[t] * rw0;
        }
    }
    if (fn + 1u < cnt) {
        const float rw1 = arena[p.z + ulong(p.row0 + rl1) * p.zs + p.heads + sl1];
        device float *dst1 = moe_down_tmp + (ulong(rl1) * p.heads + sl1) * p.m;
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            if (col0 + 8u * t + fm < p.m) dst1[col0 + 8u * t + fm] = acc1[t] * rw1;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_down_q4_b28_dspark")]] kernel void mk_m1_mlx_moe_down_q4_b28_dspark_t<false>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_b28_dspark_al16")]] kernel void mk_m1_mlx_moe_down_q4_b28_dspark_t<true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);

// [M1-tuned moe_h16_dn]
// Tuned 8-rows/TG half-SIMD MoE down (`dn_ntiles = (p.m + 7) / 8`) for k_dim=512:
// s2_bn2 (64 threads) for rows <= 4, s1_bn4 (32 threads) for rows >= 5.
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, uint SIMDS_PER_TG, uint BN, bool AL16 = false>
kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint uid = tgid.y;
    if (uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong sb_off = ulong(eid) * ulong(p.m) * 16ul;
    const ulong s_base = p.s + sb_off;
    const ulong b_base = p.b + sb_off;

    if constexpr (M_FIX == 1u) {
        const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
        const uint row0 = (tgid.x * SIMDS_PER_TG + simd) * (2u * BN) + r_in_s * BN;
        if (row0 >= p.m) return;
        const bool hi = (q >= 8u);
        const uint g_in = q >> 1u;
        const ulong g_sb = ulong(q & 7u) * 2ul;
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        const device float4 *xp0 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + rl[0]) * p.xs + ulong(sl[0]) * 512ul + q * 32u);
        m1_load_x32_f2(xp0, x04, x15, x26, x37, xsum, bias_corr);
        const float rw = (q == 0u) ? arena[p.z + ulong(p.row0 + rl[0]) * p.zs + p.heads + sl[0]] : 0.0f;
        device float *dst = moe_down_tmp + (ulong(rl[0]) * p.heads + sl[0]) * p.m;
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            const uint rr = min(row0 + r, p.m - 1u);
            const ulong wr = w_base + ulong(rr) * 256ul + ulong(q) * 16ul;
            const float vsb = AL16 ? mk_load_bf16_al2(hi ? db : ds, (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb)
                                   : m1_ld_pbf16((hi ? db : ds) + (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb);
            const float sc = simd_shuffle(vsb, base_l + g_in);
            const float bi = simd_shuffle(vsb, base_l + 8u + g_in);
            const float d = AL16
                ? m1_dot32_u4_f32(*reinterpret_cast<const device uint4 *>(dw + wr), x04, x15, x26, x37, bias_corr)
                : m1_dot32_pu4_f32(reinterpret_cast<const device packed_uchar4 *>(dw + wr), x04, x15, x26, x37, bias_corr);
            float s = fma(d, sc, xsum * bi);
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 4u);
            s += simd_shuffle_xor(s, 8u);
            if (q == 0u && row0 + r < p.m) dst[row0 + r] = s * rw;
        }
        return;
    }

    if constexpr (SIMDS_PER_TG != 2u) {
        const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
        const uint row0 = (tgid.x * SIMDS_PER_TG + simd) * (2u * BN) + r_in_s * BN;
        if (row0 >= p.m) return;
        const bool hi = (q >= 8u);
        const uint g_in = q >> 1u;
        const ulong g_sb = ulong(q & 7u) * 2ul;
        uint4 w[BN]; float sc[BN], bi[BN];
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            const uint rr = min(row0 + r, p.m - 1u);
            const ulong wr = w_base + ulong(rr) * 256ul + ulong(q) * 16ul;
            w[r] = AL16 ? *reinterpret_cast<const device uint4 *>(dw + wr) : m1_ld_u4_pu4(dw + wr);
            const float vsb = AL16 ? mk_load_bf16_al2(hi ? db : ds, (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb)
                                   : m1_ld_pbf16((hi ? db : ds) + (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb);
            sc[r] = simd_shuffle(vsb, base_l + g_in);
            bi[r] = simd_shuffle(vsb, base_l + 8u + g_in);
        }
        float4 acc[BN][M_FIX];
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) for (uint m = 0u; m < M_FIX; ++m) acc[r][m] = float4(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 w0[BN], w1[BN];
            #pragma unroll
            for (uint r = 0u; r < BN; ++r) {
                const uint v = w[r][c];
                w0[r] = fma(float4(float(v & 0xfu), float((v >> 4u) & 0xfu), float((v >> 8u) & 0xfu), float((v >> 12u) & 0xfu)), sc[r], bi[r]);
                w1[r] = fma(float4(float((v >> 16u) & 0xfu), float((v >> 20u) & 0xfu), float((v >> 24u) & 0xfu), float((v >> 28u) & 0xfu)), sc[r], bi[r]);
            }
            #pragma unroll
            for (uint m = 0u; m < M_FIX; ++m) {
                const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + rl[m]) * p.xs + ulong(sl[m]) * 512ul + q * 32u) + c * 2u;
                for (uint r = 0u; r < BN; ++r) acc[r][m] = fma(w0[r], x4[0], fma(w1[r], x4[1], acc[r][m]));
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            const float rw = (q == 0u) ? arena[p.z + ulong(p.row0 + rl[m]) * p.zs + p.heads + sl[m]] : 0.0f;
            device float *dst = moe_down_tmp + (ulong(rl[m]) * p.heads + sl[m]) * p.m;
            #pragma unroll
            for (uint r = 0u; r < BN; ++r) {
                float s = (acc[r][m].x + acc[r][m].y) + (acc[r][m].z + acc[r][m].w);
                s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u); s += simd_shuffle_xor(s, 8u);
                if (q == 0u && row0 + r < p.m) dst[row0 + r] = s * rw;
            }
        }
        return;
    }

    alignas(16) threadgroup float As[2048u];
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < 512u; i += 128u) {
        *reinterpret_cast<threadgroup float4 *>(As + i * 4u) = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const bool is_b = (c & 1u) != 0u;
    const uint tile_col0 = (tgid.x * 4u + simd) * 16u;

    const device uchar *wa[2];
    ulong sb_row[2];
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col_c = min(tile_col0 + nt * 8u + fr, p.m - 1u);
        wa[nt] = dw + w_base + ulong(col_c) * 256ul;
        sb_row[nt] = ulong(col_c) * 16ul;
    }

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_load = tid >> 5u;
    const uint q4 = tid & 31u;
    const uint cc = q4 >> 3u, j0 = (q4 & 7u) * 2u;
    const uint k_lo = cc * 2u, k_hi = k_lo + 1u;
    const bool r_valid = (r_load < M_FIX);
    const uint pr_load = task[2u + min(r_load, M_FIX - 1u)];
    const device float *x_load = arena + p.x + ulong(p.row0 + (pr_load >> 8u)) * p.xs + ulong(pr_load & 0xffu) * 512ul + q4 * 4u;

    uint buf = 0u;
    #pragma unroll
    for (uint k0 = 0u; k0 < 512u; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        if (r_valid) {
            const float4 v = *reinterpret_cast<const device float4 *>(x_load + k0);
            cur_As[(j0 * 8u + k_lo) * 8u + r_load] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r_load] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r_load] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r_load] = v.w;
        }
        const ulong g_sb = (ulong(k0 >> 6u) + ulong(c >> 1u)) * 2ul;
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        float sc[2], bi[2];
        MK_UNROLL
        for (uint nt = 0u; nt < 2u; ++nt) {
            wv[nt] = AL16 ? *reinterpret_cast<const device uint4 *>(wa[nt] + kb) : m1_ld_u4_pu4(wa[nt] + kb);
            const float fm = AL16 ? mk_load_bf16_al2(is_b ? db : ds, (is_b ? b_base : s_base) + sb_row[nt] + g_sb)
                                  : m1_ld_pbf16((is_b ? db : ds) + (is_b ? b_base : s_base) + sb_row[nt] + g_sb);
            const float fo = simd_shuffle_xor(fm, 1u);
            sc[nt] = is_b ? fo : fm;
            bi[nt] = is_b ? fm : fo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm, Wm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            MK_UNROLL
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        buf ^= 1u;
    }

    const uint pr0 = task[2u + min(fc + 0u, M_FIX - 1u)];
    const uint pr1 = task[2u + min(fc + 1u, M_FIX - 1u)];
    const uint rl0 = pr0 >> 8u, sl0 = pr0 & 0xffu;
    const uint rl1 = pr1 >> 8u, sl1 = pr1 & 0xffu;
    const float rw0 = (fc + 0u < M_FIX) ? arena[p.z + ulong(p.row0 + rl0) * p.zs + p.heads + sl0] : 0.0f;
    const float rw1 = (fc + 1u < M_FIX) ? arena[p.z + ulong(p.row0 + rl1) * p.zs + p.heads + sl1] : 0.0f;
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < p.m) {
            if (fc + 0u < M_FIX) moe_down_tmp[(ulong(rl0) * p.heads + sl0) * p.m + col] = C[nt].thread_elements()[0] * rw0;
            if (fc + 1u < M_FIX) moe_down_tmp[(ulong(rl1) * p.heads + sl1) * p.m + col] = C[nt].thread_elements()[1] * rw1;
        }
    }
}

template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b1_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b2_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b3_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b4_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_b1_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_b2_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_b3_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_b4_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb1_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<1u, 64u, 24u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb2_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<2u, 1600u, 25u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb3_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<3u, 3200u, 26u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb4_fp32")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<4u, 4800u, 27u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b1_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b2_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b3_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s2_bn2_b4_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb1_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<1u, 64u, 24u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb2_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<2u, 1600u, 25u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb3_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<3u, 3200u, 26u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_m1_mlx_moe_down_q4_s1_bn4_wb4_fp32_al16")]] kernel void mk_m1_mlx_moe_down_q4_h16_b_fp32<4u, 4800u, 27u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);

// [M1-tuned wave21_prefill]
// ---- Wave 21 FP16 Long-Prefill MMA Kernels ----

inline void mk_m1_q4_g64_prefill_64x32_bk64_f16f32_core(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device const float *X, uint xs, device float *Y, uint ys,
    ulong wo, ulong so, ulong bo, uint M, uint K, uint N,
    uint y_row, uint y_col, uint lid, uint simd, uint lane,
    threadgroup float *Ws) {
    // Wave 20: 100% Pure FP32 BM=64, BN=32, BK=32, 2 SIMDs, 9.2 KB double-buf Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B) -> 5.36 TFLOP/s!
    constexpr uint BN = 32u, LDW = 36u, WTILE = BN * LDW;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 C[4][4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = X + ulong(min(y_row + simd * 32u + 8u * i + sm, M - 1u)) * xs + sn;

    const uint r0 = lid >> 1u, c_off = (lid & 1u) * 16u, half_u = lane & 1u, r_base = lane & ~1u;
    const uint o0 = min(y_col + r0, N - 1u);
    const device uint2 *wp0 = reinterpret_cast<const device uint2 *>(wb + wo + ulong(o0) * (K / 2u) + c_off / 2u);
    const device ushort *sb0 = reinterpret_cast<const device ushort *>(((half_u == 0u) ? sb : bb) + ((half_u == 0u) ? so : bo) + ulong(o0) * (K / 64u) * 2ul);

    uint2 cw0 = wp0[0], cw1 = wp0[2];
    float v0 = as_type<float>(uint(sb0[0]) << 16u);
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    {
        threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + r0 * LDW + c_off);
        m1_unpack_u32_f4(d + 0u, cw0.x, sc, bi);
        m1_unpack_u32_f4(d + 2u, cw0.y, sc, bi);
    }

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wt = Ws;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A[4], B[4];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                    A[i].thread_elements()[0] = v.x; A[i].thread_elements()[1] = v.y;
                }
                MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + WTILE + r0 * LDW + c_off);
            m1_unpack_u32_f4(d + 0u, cw1.x, sc, bi);
            m1_unpack_u32_f4(d + 2u, cw1.y, sc, bi);
            if (k0 + 64u < K) {
                cw0 = wp0[(k0 + 64u) / 16u];
                cw1 = wp0[(k0 + 96u) / 16u];
                const float v = as_type<float>(uint(sb0[(k0 + 64u) / 64u]) << 16u);
                sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wt = Ws + WTILE;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A[4], B[4];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + 32u + kk);
                    A[i].thread_elements()[0] = v.x; A[i].thread_elements()[1] = v.y;
                }
                MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
            if (k0 + 64u < K) {
                threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + r0 * LDW + c_off);
                m1_unpack_u32_f4(d + 0u, cw0.x, sc, bi);
                m1_unpack_u32_f4(d + 2u, cw0.y, sc, bi);
            }
        }
    }

    MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + simd * 32u + 8u * i + sm;
        if (t >= M) continue;
        device float *yr = Y + ulong(t) * ys;
        MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) yr[col] = C[i][j].thread_elements()[0];
            if (col + 1u < N) yr[col + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_m1_q4_g64_prefill_64x32_bk64_f16f32_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 32u * 36u];
    const uint n_tiles = (p.m + 31u) / 32u;
    const uint y_col = (tgid % n_tiles) * 32u, y_row = (tgid / n_tiles) * 64u;
    mk_m1_q4_g64_prefill_64x32_bk64_f16f32_core(
        wb, sb, bb,
        arena + p.x + ulong(p.row0) * p.xs, p.xs,
        arena + p.y + ulong(p.row0) * p.ys, p.ys,
        p.w, p.s, p.b, p.rows, p.n, p.m, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_m1_q4_g64_prefill_multi_64x32_bk64_f16f32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 32u * 36u];
    const uint m_tiles = (mx.p.rows + 63u) / 64u;
    uint t = tgid, k = 0u;
    for (; k + 1u < mx.count; ++k) {
        const uint nt = ((mx.mat[k].m + 31u) / 32u) * m_tiles;
        if (t < nt) break;
        t -= nt;
    }
    const uint N = mx.mat[k].m, n_tiles = (N + 31u) / 32u;
    const uint y_col = (t % n_tiles) * 32u, y_row = (t / n_tiles) * 64u;
    mk_m1_q4_g64_prefill_64x32_bk64_f16f32_core(
        w, w, w,
        arena + mx.p.x + ulong(mx.p.row0) * mx.p.xs, mx.p.xs,
        arena + mx.mat[k].y + ulong(mx.p.row0) * mx.mat[k].ys, mx.mat[k].ys,
        mx.mat[k].w, mx.mat[k].s, mx.mat[k].b, mx.p.rows, mx.p.n, N, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_m1_q4_g64_prefill_64x32_bk64_4s_f16f32_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    // Wave 20: 100% Pure FP32 BM=64, BN=32, BK=32, 4 SIMDs, 9.2 KB double-buf Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint BM = 64u, BN = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint sm_id = simd >> 1u, sn_id = simd & 1u;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[4][2];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + sm_id * 32u + 8u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint r0 = lid >> 2u, c_off = (lid & 3u) * 8u, lir = lane & 3u, r_base = lane & ~3u;
    const uint o0 = min(y_col + r0, p.m - 1u);
    const device uint *wp0 = reinterpret_cast<const device uint *>(wb + p.w + ulong(o0) * (p.n / 2u) + c_off / 2u);
    const device ushort *sb0 = reinterpret_cast<const device ushort *>(((lir == 0u) ? sb : bb) + ((lir == 0u) ? p.s : p.b) + ulong(o0) * (p.n / 64u) * 2ul);

    uint cw0 = wp0[0], cw1 = wp0[4];
    float v0 = (lir < 2u) ? as_type<float>(uint(sb0[0]) << 16u) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + r0 * LDW + c_off), cw0, sc, bi);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wt = Ws;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A[4], B[2];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                    A[i].thread_elements()[0] = v.x; A[i].thread_elements()[1] = v.y;
                }
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(B[j], wt + (sn_id * 16u + 8u * j) * LDW + kk, LDW, ulong2(0), true);
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
            m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + WTILE + r0 * LDW + c_off), cw1, sc, bi);
            if (k0 + 64u < p.n) {
                cw0 = wp0[(k0 + 64u) / 8u];
                cw1 = wp0[(k0 + 96u) / 8u];
                const float v = (lir < 2u) ? as_type<float>(uint(sb0[(k0 + 64u) / 64u]) << 16u) : 0.0f;
                sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wt = Ws + WTILE;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A[4], B[2];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + 32u + kk);
                    A[i].thread_elements()[0] = v.x; A[i].thread_elements()[1] = v.y;
                }
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(B[j], wt + (sn_id * 16u + 8u * j) * LDW + kk, LDW, ulong2(0), true);
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
            if (k0 + 64u < p.n) {
                m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + r0 * LDW + c_off), cw0, sc, bi);
            }
        }
    }

    MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + sm_id * 32u + 8u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + sn_id * 16u + 8u * j + sn;
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_m1_q4_g64_prefill_glu_64x16_bk64_f16f32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    // Wave 20: 100% Pure FP32 BM=64, BN=16, BK=32, 4 SIMDs, 9.2 KB double-buf Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint BM = 64u, BN = 16u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[4u * WTILE];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint N = mg.m, M = p.rows, K = p.n;
    const uint n_tiles = (N + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + simd * 16u + 8u * i + sm, M - 1u)) * p.xs + sn;

    const uint is_u = lid >> 6u, loc = lid & 63u;
    const uint row_u = loc >> 2u, col_u = (loc & 3u) * 8u, o_safe = min(y_col + row_u, N - 1u);
    const device uint *wp0 = reinterpret_cast<const device uint *>(w + (is_u ? mu.w : mg.w) + ulong(o_safe) * (K / 2u) + col_u / 2u);
    const ulong sb_o = ulong(o_safe) * (K / 64u) * 2ul;
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(
        w + (is_u ? ((lir == 0u) ? mu.s : mu.b) : ((lir == 0u) ? mg.s : mg.b)) + sb_o);

    uint cw0 = wp0[0], cw1 = wp0[4];
    float v0 = (lir < 2u) ? as_type<float>(uint(sbp[0]) << 16u) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u), cw0, sc, bi);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wg = Ws, *wu = Ws + WTILE;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
            }
            m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + (2u + is_u) * WTILE + row_u * LDW + col_u), cw1, sc, bi);
            if (k0 + 64u < K) {
                cw0 = wp0[(k0 + 64u) / 8u];
                cw1 = wp0[(k0 + 96u) / 8u];
                const float v = (lir < 2u) ? as_type<float>(uint(sbp[(k0 + 64u) / 64u]) << 16u) : 0.0f;
                sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float *wg = Ws + 2u * WTILE, *wu = Ws + 3u * WTILE;
            MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + 32u + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
            }
            if (k0 + 64u < K) {
                m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u), cw0, sc, bi);
            }
        }
    }

    MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint t = y_row + simd * 16u + 8u * i + sm;
        if (t >= M) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) {
                const float a0 = mk_act(Cg[i][j].thread_elements()[0], mx.act_a);
                const float b0 = mk_act(Cu[i][j].thread_elements()[0], mx.act_b);
                yr[col] = (mx.kind == 0u) ? (a0 + b0) : (a0 * b0);
            }
            if (col + 1u < N) {
                const float a1 = mk_act(Cg[i][j].thread_elements()[1], mx.act_a);
                const float b1 = mk_act(Cu[i][j].thread_elements()[1], mx.act_b);
                yr[col + 1u] = (mx.kind == 0u) ? (a1 + b1) : (a1 * b1);
            }
        }
    }
}

kernel void mk_m1_mlx_moe_gate_up_q4_prefill_sorted64_f16f32(
    device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
    device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
    device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Wave 20: 100% Pure FP32 BM=64, BN=16, BK=32, 4 SIMDs, 9.2 KB double-buf Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint BN = 16u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[4u * WTILE];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + BN - 1u) / BN;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * BN;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool active_sm = (simd == 0u) || (t_cnt > 16u * simd);
    const bool need_i1 = (t_cnt > 16u * simd + 8u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = x_sorted + ulong(t_start + min(16u * simd + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint is_u = lid >> 6u, loc = lid & 63u;
    const uint row_u = loc >> 2u, col_u = (loc & 3u) * 8u, o_safe = min(y_col + row_u, m - 1u);
    const uint row_groups = p.n >> 6u;
    const ulong ew = ulong(m) * (p.n >> 1u), esb = ulong(m) * row_groups * 2ul;
    const device uchar *src_buf = is_u ? u_buf : g_buf;
    const device uchar *wp = src_buf + (is_u ? mu.w : mg.w) + ulong(eid) * ew + ulong(o_safe) * (p.n >> 1u) + (col_u >> 1u);
    const ulong sb_o = ulong(eid) * esb + ulong(o_safe) * row_groups * 2ul;
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device uchar *sbp = src_buf + (is_u ? ((lir == 0u) ? mu.s : mu.b) : ((lir == 0u) ? mg.s : mg.b)) + sb_o;

    uint cw0 = m1_ld_u1_pu4(wp), cw1 = m1_ld_u1_pu4(wp + 16ul);
    float v0 = (lir < 2u) ? m1_ld_pbf16(sbp) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u), cw0, sc, bi);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wg = Ws, *wu = Ws + WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + (2u + is_u) * WTILE + row_u * LDW + col_u), cw1, sc, bi);
        if (k0 + 64u < p.n) {
            cw0 = m1_ld_u1_pu4(wp + ulong((k0 + 64u) >> 1u));
            cw1 = m1_ld_u1_pu4(wp + ulong((k0 + 96u) >> 1u));
            const float v = (lir < 2u) ? m1_ld_pbf16(sbp + ulong((k0 + 64u) >> 6u) * 2ul) : 0.0f;
            sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wg = Ws + 2u * WTILE, *wu = Ws + 3u * WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + 32u + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]); simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]); simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    simdgroup_load(Bg0, wg + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bg1, wg + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]); simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_load(Bu0, wu + kk, LDW, ulong2(0), true);
                    simdgroup_load(Bu1, wu + 8u * LDW + kk, LDW, ulong2(0), true);
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]); simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        if (k0 + 64u < p.n) {
            m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + is_u * WTILE + row_u * LDW + col_u), cw0, sc, bi);
        }
    }

    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * simd + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + 8u * j + sn;
                    const float gx = Cg[i][j].thread_elements()[0], gy = Cg[i][j].thread_elements()[1];
                    const float ux = Cu[i][j].thread_elements()[0], uy = Cu[i][j].thread_elements()[1];
                    if (o < m) out[o] = (gx * mk_sigmoid(gx)) * ux;
                    if (o + 1u < m) out[o + 1u] = (gy * mk_sigmoid(gy)) * uy;
                }
            }
        }
    }
}

kernel void mk_m1_mlx_moe_down_q4_prefill_sorted64_f16f32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Wave 20: 100% Pure FP32 BM=64, BN=32, BK=32, 4 SIMDs, 9.2 KB double-buf Ws (3 TGs/core!), 1 sb/64K, simdgroup_load(B)
    constexpr uint BN = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * BN;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool active_sm = (simd == 0u) || (t_cnt > 16u * simd);
    const bool need_i1 = (t_cnt > 16u * simd + 8u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[2][4];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + min(16u * simd + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 8u, o_safe = min(y_col + row_u, p.m - 1u);
    const uint row_groups = p.n >> 6u;
    const ulong ew = ulong(p.m) * (p.n >> 1u), esb = ulong(p.m) * row_groups * 2ul;
    const device uchar *dwp = dw + p.w + ulong(eid) * ew + ulong(o_safe) * (p.n >> 1u) + (col_u >> 1u);
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device uchar *sbp = ((lir == 0u) ? (ds + p.s) : (db + p.b)) + ulong(eid) * esb + ulong(o_safe) * row_groups * 2ul;

    uint cw0 = m1_ld_u1_pu4(dwp), cw1 = m1_ld_u1_pu4(dwp + 16ul);
    float v0 = (lir < 2u) ? m1_ld_pbf16(sbp) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + row_u * LDW + col_u), cw0, sc, bi);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wt = Ws;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B[4];
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C[0][j], A0, B[j], C[0][j]);
                        simdgroup_multiply_accumulate(C[1][j], A1, B[j], C[1][j]);
                    }
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, B[4];
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[0][j], A0, B[j], C[0][j]);
                }
            }
        }
        m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + WTILE + row_u * LDW + col_u), cw1, sc, bi);
        if (k0 + 64u < p.n) {
            cw0 = m1_ld_u1_pu4(dwp + ulong((k0 + 64u) >> 1u));
            cw1 = m1_ld_u1_pu4(dwp + ulong((k0 + 96u) >> 1u));
            const float v = (lir < 2u) ? m1_ld_pbf16(sbp + ulong((k0 + 64u) >> 6u) * 2ul) : 0.0f;
            sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            threadgroup const float *wt = Ws + WTILE;
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B[4];
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + 32u + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C[0][j], A0, B[j], C[0][j]);
                        simdgroup_multiply_accumulate(C[1][j], A1, B[j], C[1][j]);
                    }
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 A0, B[4];
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + 32u + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(B[j], wt + (8u * j) * LDW + kk, LDW, ulong2(0), true);
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[0][j], A0, B[j], C[0][j]);
                }
            }
        }
        if (k0 + 64u < p.n) {
            m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(Ws + row_u * LDW + col_u), cw0, sc, bi);
        }
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * simd + 8u * i + sm;
            if (rl >= t_cnt) continue;
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u, slot_i = pair & 0xffu;
            const uint row_sm = p.row0 + r_i;
            const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
            device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
            MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                const uint o = y_col + 8u * j + sn;
                const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                if (even_m && (o + 1u < p.m)) {
                    *reinterpret_cast<device float2 *>(dst + o) = val;
                } else {
                    if (o < p.m) dst[o] = val.x;
                    if (o + 1u < p.m) dst[o + 1u] = val.y;
                }
            }
        }
    }
}

// ---- Fused Router Top-K + Shared Scalar Gate + MoE Gate+Up+SwiGLU (T == 1) ----
// Adapted from jundot/omlx (`omlx/patches/qwen35_moe_routed_decode.py`, Apache-2.0):
// Eliminates the separate 64-thread `mk_m1_sh_scalar_route_r1` launch (40 dependent launches/token)
// by folding router top-k selection and the 1-row shared_expert_gate scalar dot product directly into
// the 1-token MoE gate+up+SwiGLU dispatch:
//   - Extra TG (slot == p.heads + 1): simd 0 runs `mk_topk_softmax_simd_reg` to materialize routes+weights
//     for `moe_down`; simd 1 computes the Q4 `shared_expert_gate` scalar dot product.
//   - Routed TGs (slot < p.heads, tg = 64 = 2 simdgroups serving the same slot): simd 0 selects only
//     `slot`-th expert ID from L1-hot router logits via `mk_topk_nth_simd_reg` (bit-identical to
//     `mk_topk_softmax_simd_reg`) and broadcasts `eid` via 4 bytes of threadgroup memory.
static inline uint mk_topk_nth_simd_reg(
    device const float *lp, uint n_experts, uint target_slot, uint lane) {
    const uint e0 = lane;
    const uint e1 = lane + 32u;
    const uint e2 = lane + 64u;
    const uint e3 = lane + 96u;
    const uint e4 = lane + 128u;
    const uint e5 = lane + 160u;
    const uint e6 = lane + 192u;
    const uint e7 = lane + 224u;
    float v0 = (e0 < n_experts) ? lp[e0] : -INFINITY;
    float v1 = (e1 < n_experts) ? lp[e1] : -INFINITY;
    float v2 = (e2 < n_experts) ? lp[e2] : -INFINITY;
    float v3 = (e3 < n_experts) ? lp[e3] : -INFINITY;
    float v4 = (e4 < n_experts) ? lp[e4] : -INFINITY;
    float v5 = (e5 < n_experts) ? lp[e5] : -INFINITY;
    float v6 = (e6 < n_experts) ? lp[e6] : -INFINITY;
    float v7 = (e7 < n_experts) ? lp[e7] : -INFINITY;

    float lv;
    uint li;
    mk_rescan_8(v0, v1, v2, v3, v4, v5, v6, v7, e0, e1, e2, e3, e4, e5, e6, e7, n_experts, lv, li);

    uint top_i = 0xffffffffu;
    for (uint k = 0u; k <= target_slot; ++k) {
        const float top_v = simd_max(lv);
        top_i = simd_min((lv == top_v) ? li : 0xffffffffu);
        if (k < target_slot && (top_i & 31u) == lane && top_i < n_experts) {
            const uint q = top_i >> 5u;
            if (q == 0u) v0 = -INFINITY;
            else if (q == 1u) v1 = -INFINITY;
            else if (q == 2u) v2 = -INFINITY;
            else if (q == 3u) v3 = -INFINITY;
            else if (q == 4u) v4 = -INFINITY;
            else if (q == 5u) v5 = -INFINITY;
            else if (q == 6u) v6 = -INFINITY;
            else if (q == 7u) v7 = -INFINITY;
            mk_rescan_8(v0, v1, v2, v3, v4, v5, v6, v7, e0, e1, e2, e3, e4, e5, e6, e7, n_experts, lv, li);
        }
    }
    return top_i;
}

kernel void mk_m1_moe_gate_up_shared_route_2p_r8_hx(
    device const uchar *gw [[buffer(0)]], device const uchar *uw [[buffer(1)]],
    device const uchar *shg [[buffer(2)]], device const uchar *shu [[buffer(3)]],
    device const uchar *shs [[buffer(4)]], device float *arena [[buffer(5)]],
    constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
    uint simd_in_tg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid;
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = p.m >> 3u; // p.m % 8 == 0, even (64 for Qwen4)
    const uint main_simds = (p.heads + 1u) * r_tiles;
    const uint row = p.row0;
    const uint g_in = lane >> 1u;
    const device float *x_base = arena + p.x + ulong(row) * p.xs;

    if (simd >= main_simds) {
        // Extra TG: simd 0 writes routes+weights; simd 1 writes shared_expert_gate scalar.
        const uint sub = simd - main_simds;
        if (sub == 0u) {
            mk_topk_softmax_simd_reg(arena + mx.mat[5].y + ulong(row) * mx.mat[5].ys, p.dim, p.heads,
                                     arena + p.z + ulong(row) * p.zs, lane);
        } else if (sub == 1u) {
            constant MKMat &sm = mx.mat[4];
            float acc = 0.0f;
            #pragma unroll
            for (uint kb = 0u; kb < 2u; ++kb) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(
                    shs + sm.w + ulong(kb) * 512ul + ulong(lane) * 16ul);
                const ulong sbo = ulong(kb * 16u + g_in) * 2ul;
                float xsum = 0.0f;
                const float d = m1_dot32_pu4_stream(wp, reinterpret_cast<const device float4 *>(x_base + kb * 1024u + lane * 32u), xsum);
                acc = fma(d, m1_ld_pbf16(shs + sm.s + sbo), fma(xsum, m1_ld_pbf16(shs + sm.b + sbo), acc));
            }
            const float res = simd_sum(acc);
            if (lane == 0u) arena[sm.y + ulong(row) * sm.ys] = res;
        }
        return;
    }

    const uint slot = simd / r_tiles;
    const uint first = (simd % r_tiles) * 8u;

    if (slot == p.heads) {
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

    // Routed slots 0..heads-1: both simdgroups in TG (r_tiles is even) share the same slot ->
    // simd 0 selects slot's expert ID from L1-hot router logits and broadcasts via tg_eid.
    if (simd_in_tg == 0u) {
        const uint e = mk_topk_nth_simd_reg(arena + mx.mat[5].y + ulong(row) * mx.mat[5].ys, p.dim, slot, lane);
        if (lane == 0u) tg_eid = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eid = tg_eid;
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


// ---- Verify-Width (rows <= 8) Q4 Group-64 Weights-as-Operand-A MMA Kernels ----
// Adapted from jundot/omlx (`omlx/patches/m1_verify_mma.py`, Apache-2.0) and
// ARahim3/mlx-dspark (`src/mlx_dspark/skinny_qmm.py`, MIT; crediting TensorFold simd_qmm
// and llama.cpp pre-scaled-input dot product):
//   - Computes C = W * X^T on 8x8 simdgroup_matrix units with 4-bit weights as operand A.
//   - Zero threadgroup staging for X and zero barriers inside the K-loop.
//   - Masks nibble field s in place (`w & (0xFu << (4*s))`) against FP32 inputs pre-scaled
//     by 2^(-4*s) (exact power-of-two scaling in FP32), factoring scale and bias*sum(x) out
//     once per 64-element group (64x fewer dequant FMAs than per-nibble fma(q, sc, bi)).
template <uint NT, uint S>
kernel void mk_m1_q4_verify_dspark_sk_t(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * (8u * NT);
    if (n0 >= p.m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + p.w);

    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint g = simd; g < G; g += S) {
        simdgroup_float8x8 P[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint2 w[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2 *>(wq_base + ulong(nrow[t]) * WPR + 8u * g + fn);
            const ulong sbo = (ulong(nrow[t]) * G + g) * 2ul;
            sc[t] = m1_ld_bf16_al2(sb + p.s + sbo);
            bi[t] = m1_ld_bf16_al2(bb + p.b + sbo);
        }

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(w[t].x & mask);
                a.thread_elements()[1] = float(w[t].y & mask);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc0[t] = fma(bi[t], sum0, fma(sc[t], P[t].thread_elements()[0], acc0[t]));
            acc1[t] = fma(bi[t], sum1, fma(sc[t], P[t].thread_elements()[1], acc1[t]));
        }
    }

    threadgroup float part[S * NT * 64u];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = acc0[t];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = acc1[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < p.m) arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = v;
    }
}

template <uint NT, uint S>
kernel void mk_m1_df_q4_verify_dspark_sk_t(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * (8u * NT);
    if (n0 >= p.m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device float *x0 = src + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = src + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + p.w);

    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint g = simd; g < G; g += S) {
        simdgroup_float8x8 P[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint2 w[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2 *>(wq_base + ulong(nrow[t]) * WPR + 8u * g + fn);
            const ulong sbo = (ulong(nrow[t]) * G + g) * 2ul;
            sc[t] = m1_ld_bf16_al2(sb + p.s + sbo);
            bi[t] = m1_ld_bf16_al2(bb + p.b + sbo);
        }

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(w[t].x & mask);
                a.thread_elements()[1] = float(w[t].y & mask);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc0[t] = fma(bi[t], sum0, fma(sc[t], P[t].thread_elements()[0], acc0[t]));
            acc1[t] = fma(bi[t], sum1, fma(sc[t], P[t].thread_elements()[1], acc1[t]));
        }
    }

    threadgroup float part[S * NT * 64u];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = acc0[t];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = acc1[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < p.m) dst[p.y + ulong(p.row0 + row_i) * p.ys + col] = v;
    }
}

template [[host_name("mk_m1_q4_verify_dspark_nt4_s8")]] kernel void mk_m1_q4_verify_dspark_sk_t<4u, 8u>(
    device const uchar *, device const uchar *, device const uchar *, device float *,
    constant MK &, uint, uint, uint);

template [[host_name("mk_m1_q4_verify_dspark_nt2_s8")]] kernel void mk_m1_q4_verify_dspark_sk_t<2u, 8u>(
    device const uchar *, device const uchar *, device const uchar *, device float *,
    constant MK &, uint, uint, uint);

template [[host_name("mk_m1_df_q4_verify_dspark_nt4_s8")]] kernel void mk_m1_df_q4_verify_dspark_sk_t<4u, 8u>(
    device const float *, device const uchar *, device const uchar *, device const uchar *,
    device float *, constant MK &, uint, uint, uint);

template [[host_name("mk_m1_q4_verify_dspark_nt1_s4")]] kernel void mk_m1_q4_verify_dspark_sk_t<1u, 4u>(
    device const uchar *, device const uchar *, device const uchar *, device float *,
    constant MK &, uint, uint, uint);

template [[host_name("mk_m1_q4_verify_dspark_nt4_s4")]] kernel void mk_m1_q4_verify_dspark_sk_t<4u, 4u>(
    device const uchar *, device const uchar *, device const uchar *, device float *,
    constant MK &, uint, uint, uint);

template [[host_name("mk_m1_df_q4_verify_dspark_nt4_s4")]] kernel void mk_m1_df_q4_verify_dspark_sk_t<4u, 4u>(
    device const float *, device const uchar *, device const uchar *, device const uchar *,
    device float *, constant MK &, uint, uint, uint);

// Pure-FP32 BF16 verify weights-as-operand-A (dspark) MMA with 128-bit coalesced uint4 BF16 loads.
// Uses a 32-element K permutation per step so each lane loads 8 consecutive BF16 weights (uint4)
// and computes the exact FP32 dot product via hardware simdgroup_float8x8 MMA.
// Buffers: 0=w (BF16, 16-byte aligned), 1=arena. Requires p.n % 32 == 0, p.x/p.xs % 4 == 0, rows=2..8.
// Grid: ceil(p.m / (8 * NT)) * (S * 32), group S * 32.
template <uint NT, uint S, bool ROUND_IN>
kernel void mk_m1_bf16_verify_dspark_t(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * (8u * NT);
    if (n0 >= p.m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device ushort *W = reinterpret_cast<const device ushort *>(wb + p.w);
    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;

    simdgroup_float8x8 P[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += S * 32u) {
        uint4 wv[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            wv[t] = *reinterpret_cast<const device uint4 *>(W + ulong(nrow[t]) * p.n + k + fn * 4u);
        }
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        if constexpr (ROUND_IN) {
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

    threadgroup float part[S * NT * 64u];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = P[t].thread_elements()[0];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = P[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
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

template [[host_name("mk_m1_bf16_verify_dspark_nt1_s8")]] kernel void mk_m1_bf16_verify_dspark_t<1u, 8u, false>(
    device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_m1_bf16_verify_dspark_nt1_s8_rin")]] kernel void mk_m1_bf16_verify_dspark_t<1u, 8u, true>(
    device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_m1_bf16_verify_dspark_nt2_s8_rin")]] kernel void mk_m1_bf16_verify_dspark_t<2u, 8u, true>(
    device const uchar *, device float *, constant MK &, uint, uint, uint);

// 3-buffer (src, w, dst) pure-FP32 BF16 dspark MMA for DFlash2 BF16 projections (rows=2..8, K%32==0, al16).
template <uint NT, uint S, bool Al16 = true>
kernel void mk_m1_df_bf16_verify_dspark_t(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * (8u * NT);
    if (n0 >= p.m) return;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device ushort *W = reinterpret_cast<const device ushort *>(wb + p.w);
    const device float *x0 = src + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = src + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    simdgroup_float8x8 P[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += S * 32u) {
        uint4 wv[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const device uchar *wp = reinterpret_cast<const device uchar *>(W + ulong(nrow[t]) * p.n + k + fn * 4u);
            if constexpr (Al16) {
                wv[t] = *reinterpret_cast<const device uint4 *>(wp);
            } else {
                const device uint2 *p2 = reinterpret_cast<const device uint2 *>(wp);
                wv[t] = uint4(p2[0].x, p2[0].y, p2[1].x, p2[1].y);
            }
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

    threadgroup float part[S * NT * 64u];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = P[t].thread_elements()[0];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = P[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        if (round_out) v = mk_bf16(v);
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < p.m) dst[p.y + ulong(p.row0 + row_i) * p.ys + col] = v;
    }
}

template [[host_name("mk_m1_df_bf16_verify_dspark_nt1_s8")]] kernel void mk_m1_df_bf16_verify_dspark_t<1u, 8u, true>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_m1_df_bf16_verify_dspark_nt2_s8")]] kernel void mk_m1_df_bf16_verify_dspark_t<2u, 8u, true>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_m1_df_bf16_verify_dspark_nt1_s8_al8")]] kernel void mk_m1_df_bf16_verify_dspark_t<1u, 8u, false>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_m1_df_bf16_verify_dspark_nt2_s8_al8")]] kernel void mk_m1_df_bf16_verify_dspark_t<2u, 8u, false>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);


// Multi-projection Q4 group-64 verify MMA (rows=4..8, K%64==0, bf16 s/b, al16)
// Adapted from jundot/omlx (m1_verify_mma.py) & ARahim3/mlx-dspark (skinny_qmm.py).
// Templated over (NT, S): Grid = sum_i ceil(mat[i].m / (8*NT)) * (S*32), group S*32.
template <uint NT, uint S>
kernel void mk_m1_multi_q4_verify_dspark_t(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSTEP = 8u * NT;
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint t = (mx.mat[mi].m + NSTEP - 1u) / NSTEP;
        if (tile < t) break;
        tile -= t;
    }
    if (mi >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[mi];
    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tile * NSTEP;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, mt.m - 1u);

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + mt.w);

    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint g = simd; g < G; g += S) {
        simdgroup_float8x8 P[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) P[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint2 w[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            w[t] = *reinterpret_cast<const device uint2 *>(wq_base + ulong(nrow[t]) * WPR + 8u * g + fn);
            const ulong sbo = (ulong(nrow[t]) * G + g) * 2ul;
            sc[t] = m1_ld_bf16_al2(wb + mt.s + sbo);
            bi[t] = m1_ld_bf16_al2(wb + mt.b + sbo);
        }

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(w[t].x & mask);
                a.thread_elements()[1] = float(w[t].y & mask);
                simdgroup_multiply_accumulate(P[t], a, b, P[t]);
            }
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            acc0[t] = fma(bi[t], sum0, fma(sc[t], P[t].thread_elements()[0], acc0[t]));
            acc1[t] = fma(bi[t], sum1, fma(sc[t], P[t].thread_elements()[1], acc1[t]));
        }
    }

    threadgroup float part[S * NT * 64u];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        part[(simd * NT + t) * 64u + fm * 8u + fn + 0u] = acc0[t];
        part[(simd * NT + t) * 64u + fm * 8u + fn + 1u] = acc1[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32u + lane; i < NT * 64u; i += S * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) v += part[q * (NT * 64u) + i];
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows && col < mt.m) arena[mt.y + ulong(p.row0 + row_i) * mt.ys + col] = v;
    }
}

template [[host_name("mk_m1_multi_q4_verify_dspark_nt4_s4")]] kernel void mk_m1_multi_q4_verify_dspark_t<4u, 4u>(
    device const uchar *, device float *, constant MKX &, uint, uint, uint);

template [[host_name("mk_m1_multi_q4_verify_dspark_nt3_s4")]] kernel void mk_m1_multi_q4_verify_dspark_t<3u, 4u>(
    device const uchar *, device float *, constant MKX &, uint, uint, uint);

// Hyper-connection down_gate Q4 verify MMA (rows=4..8, K=8192, NT=1, S=8).
// Adapted from jundot/omlx (m1_verify_mma.py) & ARahim3/mlx-dspark (skinny_qmm.py).
// Grid: ceil(p.m / 8) * 256, group 256.
kernel void mk_m1_hyper_down_gate_dspark_nt1_s8(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint S = 8u;
    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * 8u;
    if (n0 >= p.m) return;
    const uint nrow = min(n0 + fm, p.m - 1u);

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + p.w) + ulong(nrow) * WPR;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = simd; g < G; g += S) {
        simdgroup_float8x8 P = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint2 w = *reinterpret_cast<const device uint2 *>(wq_base + 8u * g + fn);
        const ulong sbo = (ulong(nrow) * G + g) * 2ul;
        const float sc = m1_ld_bf16_al2(sb + p.s + sbo);
        const float bi = m1_ld_bf16_al2(bb + p.b + sbo);
        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 a, b;
            a.thread_elements()[0] = float(w.x & mask);
            a.thread_elements()[1] = float(w.y & mask);
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            simdgroup_multiply_accumulate(P, a, b, P);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        acc0 = fma(bi, sum0, fma(sc, P.thread_elements()[0], acc0));
        acc1 = fma(bi, sum1, fma(sc, P.thread_elements()[1], acc1));
    }

    threadgroup float part[S * 64u];
    part[simd * 64u + fm * 8u + fn + 0u] = acc0;
    part[simd * 64u + fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) sum += part[q * 64u + tid];
        const uint row_i = tid & 7u;
        const uint col = n0 + (tid >> 3u);
        if (row_i < rows && col < p.m) {
            const float v = sum / float(p.heads);
            arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
        }
    }
}

// Fused shared-expert GLU (silu(gate) * up) Q4 verify MMA (rows=4..8, K=2048, NT=1, S=8).
// Shares ONE X load per 64-element group across both gate and up weights!
// Grid: ceil(mat[0].m / 8) * 256, group 256.
kernel void mk_m1_glu_q4_verify_dspark_nt1_s8(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    constexpr uint S = 8u;
    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * 8u;
    if (n0 >= mg.m) return;
    const uint nrow = min(n0 + fm, mg.m - 1u);

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wg_base = reinterpret_cast<const device uint *>(wb + mg.w) + ulong(nrow) * WPR;
    const device uint *wu_base = reinterpret_cast<const device uint *>(wb + mu.w) + ulong(nrow) * WPR;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint g = simd; g < G; g += S) {
        simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint2 wg = *reinterpret_cast<const device uint2 *>(wg_base + 8u * g + fn);
        const uint2 wu = *reinterpret_cast<const device uint2 *>(wu_base + 8u * g + fn);

        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 ag, au, b;
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            ag.thread_elements()[0] = float(wg.x & mask);
            ag.thread_elements()[1] = float(wg.y & mask);
            au.thread_elements()[0] = float(wu.x & mask);
            au.thread_elements()[1] = float(wu.y & mask);
            simdgroup_multiply_accumulate(Pg, ag, b, Pg);
            simdgroup_multiply_accumulate(Pu, au, b, Pu);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        const ulong sbo = (ulong(nrow) * G + g) * 2ul;
        const float gsc = m1_ld_bf16_al2(wb + mg.s + sbo);
        const float gbi = m1_ld_bf16_al2(wb + mg.b + sbo);
        const float usc = m1_ld_bf16_al2(wb + mu.s + sbo);
        const float ubi = m1_ld_bf16_al2(wb + mu.b + sbo);
        ga0 = fma(gbi, sum0, fma(gsc, Pg.thread_elements()[0], ga0));
        ga1 = fma(gbi, sum1, fma(gsc, Pg.thread_elements()[1], ga1));
        ua0 = fma(ubi, sum0, fma(usc, Pu.thread_elements()[0], ua0));
        ua1 = fma(ubi, sum1, fma(usc, Pu.thread_elements()[1], ua1));
    }

    threadgroup float pg[S * 64u], pu[S * 64u];
    const uint off = simd * 64u + fm * 8u + fn;
    pg[off + 0u] = ga0; pg[off + 1u] = ga1;
    pu[off + 0u] = ua0; pu[off + 1u] = ua1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        float gv = 0.0f, uv = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < S; ++q) {
            gv += pg[q * 64u + tid];
            uv += pu[q * 64u + tid];
        }
        const uint row_i = tid & 7u;
        const uint col = n0 + (tid >> 3u);
        if (row_i < rows && col < mg.m) {
            arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = (gv * mk_sigmoid(gv)) * uv;
        }
    }
}

// ---- Fast Bit-Exact 512/1024-Thread QSA Top-K (8K-128K+ contexts) ----
// Combines jundot/omlx qsa_fast.py's (Apache-2.0) 1024-thread wide QSA selection and
// register-level simdgroup prefix-sum reduction with nanoattention's 4096-bin top-12-bit
// histogram (zero Pass-0 atomic contention). Cuts Pass-2 barriers by 6-12x, replaces
// 5 serial 4-bit stages with 3 parallel (7+6+6 bit) stages, and preserves bit-for-bit
// identical output order (including ties) to mk_qsa_topk_blocks.
template <uint TG>
static inline void mk_qsa_topk_exact_impl(
    device const float *scores, device uint *qsa_sel, constant MK &p,
    uint tgid, uint lid, uint simd, uint lane,
    threadgroup atomic_uint *slab, threadgroup uint *s_blk,
    threadgroup atomic_uint *h128, threadgroup uint *tg_off,
    threadgroup uint *meta) {
    if (tgid >= p.rows) return;
    const uint abs_pos = p.pos + p.row0 + tgid;
    const uint n_complete = (abs_pos + 1u) / p.every;
    const uint k_sel = min(p.n, n_complete);
    device uint *dst = qsa_sel + ulong(p.pad_r + tgid) * p.n;
    if (n_complete <= p.n) {
        for (uint i = lid; i < k_sel; i += TG) dst[i] = i;
        return;
    }
    if (k_sel == 0u) return;

    constexpr uint NSIMD = TG >> 5u;
    device const float *row_s = scores + ulong(tgid) * p.m;
    const bool aligned4 = (((ulong(tgid) * ulong(p.m)) & 3ul) == 0ul);

    for (uint i = lid; i < 4096u; i += TG) atomic_store_explicit(&slab[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: 4096-bin histogram on top 12 bits (bits >> 19), float4-vectorized across TG threads.
    if (aligned4) {
        const uint n4 = n_complete >> 2u;
        device const float4 *row_s4 = reinterpret_cast<device const float4 *>(row_s);
        for (uint i = lid; i < n4; i += TG) {
            const float4 fv = row_s4[i];
            const uint b0 = (fv.x > 0.0f && isfinite(fv.x)) ? (as_type<uint>(fv.x) >> 19u) : 0u;
            const uint b1 = (fv.y > 0.0f && isfinite(fv.y)) ? (as_type<uint>(fv.y) >> 19u) : 0u;
            const uint b2 = (fv.z > 0.0f && isfinite(fv.z)) ? (as_type<uint>(fv.z) >> 19u) : 0u;
            const uint b3 = (fv.w > 0.0f && isfinite(fv.w)) ? (as_type<uint>(fv.w) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b1], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b2], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b3], 1u, memory_order_relaxed);
        }
        if (lid < (n_complete & 3u)) {
            const float fv = row_s[(n4 << 2u) + lid];
            const uint b0 = (fv > 0.0f && isfinite(fv)) ? (as_type<uint>(fv) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
        }
    } else {
        for (uint b = lid; b < n_complete; b += TG) {
            const float fv = row_s[b];
            const uint b0 = (fv > 0.0f && isfinite(fv)) ? (as_type<uint>(fv) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction into 256 descending groups of 16 bins.
    if (lid < 256u) {
        const uint hi_bin = 4095u - lid * 16u;
        uint sum16 = 0u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) sum16 += atomic_load_explicit(&slab[hi_bin - j], memory_order_relaxed);
        s_blk[lid] = sum16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        uint running = 0u;
        uint found_g = 255u;
        for (uint cg = 0u; cg < 256u; cg += 32u) {
            const uint v = s_blk[cg + lane];
            const uint incl = simd_prefix_inclusive_sum(v);
            const uint tot = simd_sum(v);
            if (running + tot >= k_sel) {
                const uint hit_mask = uint(simd_vote::vote_t(simd_ballot(running + incl >= k_sel)));
                const uint hit_lane = ctz(hit_mask);
                found_g = cg + hit_lane;
                const uint prev_lane = (hit_lane > 0u) ? (hit_lane - 1u) : 0u;
                const uint prev_in_cg = simd_shuffle(incl, prev_lane);
                if (hit_lane > 0u) running += prev_in_cg;
                break;
            }
            running += tot;
        }
        if (lane == 0u) {
            const uint hi_bin = 4095u - found_g * 16u;
            uint rem = k_sel - running;
            uint chosen = hi_bin - 15u;
            uint eqc = 0u;
            for (uint j = 0u; j < 16u; ++j) {
                const uint c = atomic_load_explicit(&slab[hi_bin - j], memory_order_relaxed);
                if (c >= rem) { chosen = hi_bin - j; eqc = c; break; }
                rem -= c;
                running += c;
            }
            meta[0] = chosen;   // pref12
            meta[1] = running;  // gt12
            meta[2] = eqc;      // eq12
            meta[3] = 0u;       // cand_cnt
            meta[4] = 0u;       // tg_base
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pref12 = meta[0];
    const uint gt12 = meta[1];
    const uint tot_cand = gt12 + meta[2];

    if (tot_cand <= 2048u) {
        // Pass 2: Order-preserving float4 gather in TG*4 chunks (2 barriers/chunk via register simd prefix sum).
        const uint chunk_elems = TG * 4u;
        for (uint chunk = 0u; chunk < n_complete; chunk += chunk_elems) {
            const uint base_c = meta[3];
            const uint b0 = chunk + lid * 4u;
            uint bits4[4] = {0u, 0u, 0u, 0u};
            uint mask4 = 0u;
            if (aligned4 && b0 + 3u < n_complete) {
                const float4 fv = *reinterpret_cast<device const float4 *>(row_s + b0);
                bits4[0] = (fv.x > 0.0f && isfinite(fv.x)) ? as_type<uint>(fv.x) : 0u;
                bits4[1] = (fv.y > 0.0f && isfinite(fv.y)) ? as_type<uint>(fv.y) : 0u;
                bits4[2] = (fv.z > 0.0f && isfinite(fv.z)) ? as_type<uint>(fv.z) : 0u;
                bits4[3] = (fv.w > 0.0f && isfinite(fv.w)) ? as_type<uint>(fv.w) : 0u;
                mask4 = (uint((bits4[0] >> 19u) >= pref12))
                      | (uint((bits4[1] >> 19u) >= pref12) << 1u)
                      | (uint((bits4[2] >> 19u) >= pref12) << 2u)
                      | (uint((bits4[3] >> 19u) >= pref12) << 3u);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    if (b0 + j < n_complete) {
                        const float fv = row_s[b0 + j];
                        bits4[j] = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                        if ((bits4[j] >> 19u) >= pref12) mask4 |= (1u << j);
                    }
                }
            }
            const uint cnt = popcount(mask4);
            const uint loff = simd_prefix_exclusive_sum(cnt);
            const uint stot = simd_sum(cnt);
            if (lane == 0u) tg_off[simd] = stot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = (lane < NSIMD) ? tg_off[lane] : 0u;
            const uint sg_pref = simd_shuffle(simd_prefix_exclusive_sum(c), simd);
            const uint ctot = simd_sum(c);
            if (lid == 0u) meta[3] = base_c + ctot;
            if (mask4 != 0u) {
                uint pos = base_c + sg_pref + loff;
                if (mask4 & 1u) { atomic_store_explicit(&slab[pos], bits4[0], memory_order_relaxed); atomic_store_explicit(&slab[2048u + pos], b0 + 0u, memory_order_relaxed); pos++; }
                if (mask4 & 2u) { atomic_store_explicit(&slab[pos], bits4[1], memory_order_relaxed); atomic_store_explicit(&slab[2048u + pos], b0 + 1u, memory_order_relaxed); pos++; }
                if (mask4 & 4u) { atomic_store_explicit(&slab[pos], bits4[2], memory_order_relaxed); atomic_store_explicit(&slab[2048u + pos], b0 + 2u, memory_order_relaxed); pos++; }
                if (mask4 & 8u) { atomic_store_explicit(&slab[pos], bits4[3], memory_order_relaxed); atomic_store_explicit(&slab[2048u + pos], b0 + 3u, memory_order_relaxed); pos++; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Pass 3: Refine remaining 19 bits in 3 parallel stages (7 + 6 + 6 bits) over n_cand <= 2048 in TG SRAM.
        const uint n_cand = meta[3];
        if (lid == 0u) {
            meta[5] = pref12;
            meta[6] = k_sel - gt12;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shifts[3]  = { 12u, 6u, 0u };
        const uint masks[3]   = { 127u, 63u, 63u };
        const uint pshifts[3] = { 19u, 12u, 6u };
        const uint lshifts[3] = { 7u, 6u, 6u };
        for (uint st = 0u; st < 3u; ++st) {
            if (lid < 128u) atomic_store_explicit(&h128[lid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = meta[5];
            const uint sh = shifts[st];
            const uint psh = pshifts[st];
            const uint msk = masks[st];
            for (uint i = lid; i < n_cand; i += TG) {
                const uint bits = atomic_load_explicit(&slab[i], memory_order_relaxed);
                if ((bits >> psh) == pref) {
                    atomic_fetch_add_explicit(&h128[(bits >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint counts[4];
                uint owned = 0u;
                const uint per_lane = (msk + 1u) >> 5u;
                for (uint d = 0u; d < per_lane; ++d) {
                    counts[d] = atomic_load_explicit(&h128[per_lane * lane + d], memory_order_relaxed);
                    owned += counts[d];
                }
                const uint rem = meta[6];
                const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
                if (above < rem && rem <= above + owned) {
                    uint acc = above;
                    for (int d = int(per_lane) - 1; d >= 0; --d) {
                        if (acc + counts[d] >= rem) {
                            meta[5] = (pref << lshifts[st]) | (per_lane * lane + uint(d));
                            meta[6] = rem - acc;
                            break;
                        }
                        acc += counts[d];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Pass 4: Bit-exact emission (bits > thresh, then bits == thresh) in ascending order.
        const uint thresh = meta[5];
        for (uint pass = 0u; pass < 2u; ++pass) {
            for (uint chunk = 0u; chunk < n_cand; chunk += TG) {
                const uint base0 = meta[4];
                if (base0 >= k_sel) break;
                const uint idx = chunk + lid;
                uint take = 0u;
                if (idx < n_cand) {
                    const uint bits = atomic_load_explicit(&slab[idx], memory_order_relaxed);
                    take = ((pass == 0u) ? (bits > thresh) : (bits == thresh)) ? 1u : 0u;
                }
                const uint loff = simd_prefix_exclusive_sum(take);
                const uint stot = simd_sum(take);
                if (lane == 0u) tg_off[simd] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint c = (lane < NSIMD) ? tg_off[lane] : 0u;
                const uint sg_pref = simd_shuffle(simd_prefix_exclusive_sum(c), simd);
                const uint ctot = simd_sum(c);
                if (lid == 0u) meta[4] = base0 + ctot;
                if (take != 0u) {
                    const uint slot = base0 + sg_pref + loff;
                    if (slot < k_sel) dst[slot] = atomic_load_explicit(&slab[2048u + idx], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Fallback when tot_cand > 2048 (heavy ties): exact bit-identical 5-stage refine + 2-pass emit.
    if (lid == 0u) {
        meta[5] = pref12;
        meta[6] = k_sel - gt12;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[5] = { 16u, 12u, 8u, 4u, 0u };
    const uint masks[5] = { 7u, 15u, 15u, 15u, 15u };
    const uint pshifts[5] = { 19u, 16u, 12u, 8u, 4u };
    const uint lshifts[5] = { 3u, 4u, 4u, 4u, 4u };
    for (uint st = 0u; st < 5u; ++st) {
        if (lid < 16u) atomic_store_explicit(&h128[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pref = meta[5];
        const uint sh = shifts[st];
        const uint psh = pshifts[st];
        const uint msk = masks[st];
        for (uint b = lid; b < n_complete; b += TG) {
            const float fv = row_s[b];
            const uint bits = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
            if ((bits >> psh) == pref) {
                atomic_fetch_add_explicit(&h128[(bits >> sh) & msk], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            uint rem = meta[6];
            uint chosen = 0u;
            for (int d = int(msk); d >= 0; --d) {
                const uint c = atomic_load_explicit(&h128[d], memory_order_relaxed);
                if (c >= rem) { chosen = uint(d); break; }
                rem -= c;
            }
            meta[6] = rem;
            meta[5] = (pref << lshifts[st]) | chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = meta[5];
    for (uint pass = 0u; pass < 2u; ++pass) {
        for (uint chunk = 0u; chunk < n_complete; chunk += TG) {
            const uint base0 = meta[4];
            if (base0 >= k_sel) break;
            const uint b = chunk + lid;
            uint take = 0u;
            if (b < n_complete) {
                const float fv = row_s[b];
                const uint bits = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                take = ((pass == 0u) ? (bits > thresh) : (bits == thresh)) ? 1u : 0u;
            }
            const uint loff = simd_prefix_exclusive_sum(take);
            const uint stot = simd_sum(take);
            if (lane == 0u) tg_off[simd] = stot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c = (lane < NSIMD) ? tg_off[lane] : 0u;
            const uint sg_pref = simd_shuffle(simd_prefix_exclusive_sum(c), simd);
            const uint ctot = simd_sum(c);
            if (lid == 0u) meta[4] = base0 + ctot;
            if (take != 0u) {
                const uint slot = base0 + sg_pref + loff;
                if (slot < k_sel) dst[slot] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mk_qsa_topk_exact_512(device const float *scores [[buffer(0)]], device uint *qsa_sel [[buffer(1)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint lid [[thread_position_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint slab[4096], h128[128];
    threadgroup uint s_blk[256], tg_off[32], meta[8];
    mk_qsa_topk_exact_impl<512u>(scores, qsa_sel, p, tgid, lid, simd, lane, slab, s_blk, h128, tg_off, meta);
}

kernel void mk_qsa_topk_exact_1024(device const float *scores [[buffer(0)]], device uint *qsa_sel [[buffer(1)]],
                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                   uint lid [[thread_position_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint slab[4096], h128[128];
    threadgroup uint s_blk[256], tg_off[32], meta[8];
    mk_qsa_topk_exact_impl<1024u>(scores, qsa_sel, p, tgid, lid, simd, lane, slab, s_blk, h128, tg_off, meta);
}

// ---- Fused Verify Hyper-Up + Sigmoid + 4-Stream Mix (weights-as-operand-A dspark, pure FP32) ----
// Adapted from zouyee/dmlx q4_hc_up_f32 (MIT) + dspark/oMLX nibble-mask MMA.
// Eliminates TG staging and 3 K-loop barriers of mk_q4_g64_hyper_up_mix_regmma_4s (80x/verify step).
// 4 simdgroups = 4 HC streams (simd 0..3); K=256 (4 groups of 64), 8 output cols/TG, 1 barrier total.
// Grid: ceil(p.m / 8) * 128, group 128.
kernel void mk_m1_hyper_up_mix_dspark_s4(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 8u);
    const uint n0 = tgid * 8u;
    if (n0 >= p.m) return;
    const uint oc = n0 + fm;
    const uint oc_c = min(oc, p.m - 1u);
    const ulong orow = ulong(simd) * p.m + oc_c;

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows - 1u)) * p.xs;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + p.w) + orow * 32ul;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        simdgroup_float8x8 P = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint2 w = *reinterpret_cast<const device uint2 *>(wq_base + 8u * g + fn);
        const uint xo = 64u * g + 8u * fm;
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + xo);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + xo + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + xo);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + xo + 4u);
        float sum0 = (xa0.x + xa0.y) + (xa0.z + xa0.w) + (xa1.x + xa1.y) + (xa1.z + xa1.w);
        float sum1 = (xb0.x + xb0.y) + (xb0.z + xb0.w) + (xb1.x + xb1.y) + (xb1.z + xb1.w);

        const float xv0[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const float xv1[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 8u; ++s) {
            const uint mask = 0xFu << (4u * s);
            const float pre = as_type<float>((127u - 4u * s) << 23u);
            simdgroup_float8x8 a, b;
            a.thread_elements()[0] = float(w.x & mask);
            a.thread_elements()[1] = float(w.y & mask);
            b.thread_elements()[0] = xv0[s] * pre;
            b.thread_elements()[1] = xv1[s] * pre;
            simdgroup_multiply_accumulate(P, a, b, P);
        }
        sum0 += simd_shuffle_xor(sum0, ushort(2));
        sum0 += simd_shuffle_xor(sum0, ushort(4));
        sum0 += simd_shuffle_xor(sum0, ushort(16));
        sum1 += simd_shuffle_xor(sum1, ushort(2));
        sum1 += simd_shuffle_xor(sum1, ushort(4));
        sum1 += simd_shuffle_xor(sum1, ushort(16));

        const ulong sbo = (orow * 4ul + g) * 2ul;
        const float sc = m1_ld_bf16_al2(sb + p.s + sbo);
        const float bi = m1_ld_bf16_al2(bb + p.b + sbo);
        acc0 = fma(bi, sum0, fma(sc, P.thread_elements()[0], acc0));
        acc1 = fma(bi, sum1, fma(sc, P.thread_elements()[1], acc1));
    }

    float v0 = 0.0f, v1 = 0.0f;
    if (oc < p.m) {
        if (fn < rows) v0 = arena[p.z + ulong(p.row0 + fn) * p.zs + ulong(simd) * p.m + oc] * mk_sigmoid(acc0);
        if (fn + 1u < rows) v1 = arena[p.z + ulong(p.row0 + fn + 1u) * p.zs + ulong(simd) * p.m + oc] * mk_sigmoid(acc1);
    }

    threadgroup float2 part[4u * 32u];
    part[simd * 32u + lane] = float2(v0, v1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && oc < p.m) {
        const float2 s01 = part[lane] + part[32u + lane];
        const float2 s23 = part[64u + lane] + part[96u + lane];
        const float2 avg = (s01 + s23) * 0.25f;
        if (fn < rows) arena[p.y + ulong(p.row0 + fn) * p.ys + oc] = avg.x;
        if (fn + 1u < rows) arena[p.y + ulong(p.row0 + fn + 1u) * p.ys + oc] = avg.y;
    }
}
