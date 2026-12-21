// Fast pure MSL 3.2 kernels for Muse-Glimmer-1.5-30B (Q4 g=64 BF16-scale decode GEMV,
// fused multi-projection and SwiGLU decode GEMVs, and Metal BF16 KV cache store/attention).
// Relies on kernels.metal (MK, mk_bf16, mk_act), fused.metal (MKX), and qwen4.metal
// (mk_load_bf16_al2, mk_load_bf16_u, mk_load_u4_1lane).

inline float gl_q4_dot8(uint vw, float4 x0, float4 x1) {
    const float4 w0 = float4(
        float(vw & 0xfu), float((vw >> 4u) & 0xfu),
        float((vw >> 8u) & 0xfu), float((vw >> 12u) & 0xfu));
    const float4 w1 = float4(
        float((vw >> 16u) & 0xfu), float((vw >> 20u) & 0xfu),
        float((vw >> 24u) & 0xfu), float((vw >> 28u) & 0xfu));
    return dot(w0, x0) + dot(w1, x1);
}

inline uint4 gl_load_q4_u4_unaligned(device const uchar *wb, ulong wr) {
    const uint rem = uint(wr & 15ul);
    const uint ws = rem >> 2u;
    const uint sh = (rem & 3u) * 8u;
    const uint rsh = 32u - sh;
    return mk_load_u4_1lane(wb + (wr & ~15ul), 0ul, rem, ws, sh, rsh);
}

inline uint4 gl_load_q4_u4_al8(device const uchar *wb, ulong wr) {
    const uint2 lo = *reinterpret_cast<const device uint2 *>(wb + wr);
    const uint2 hi = *reinterpret_cast<const device uint2 *>(wb + wr + 8ul);
    return uint4(lo, hi);
}

template <uint R, uint W_ALIGN>
inline void gl_linear_q4_g64_core(
    device const uchar *wb,
    device const uchar *sb,
    device const uchar *bb,
    device const float *x_row,
    ulong w_off,
    ulong s_off,
    ulong b_off,
    uint n,
    uint m,
    uint col0,
    uint lane,
    thread float *out_vals) {
    const ulong rb = ulong(n >> 1u);
    const ulong ng = ulong(n >> 6u);
    float acc[R];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < R; ++rr) acc[rr] = 0.0f;

    const device float4 *x4 = reinterpret_cast<const device float4 *>(x_row);
    for (uint k0 = lane * 32u; k0 < n; k0 += 1024u) {
        const uint q4 = k0 >> 2u;
        const float4 xv0 = x4[q4 + 0u];
        const float4 xv1 = x4[q4 + 1u];
        const float4 xv2 = x4[q4 + 2u];
        const float4 xv3 = x4[q4 + 3u];
        const float4 xv4 = x4[q4 + 4u];
        const float4 xv5 = x4[q4 + 5u];
        const float4 xv6 = x4[q4 + 6u];
        const float4 xv7 = x4[q4 + 7u];
        const float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong g = ulong(k0 >> 6u);
        const ulong kb = ulong(k0 >> 1u);

        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < R; ++rr) {
            const uint col = col0 + rr;
            if (col < m) {
                const ulong wr = w_off + ulong(col) * rb + kb;
                const uint4 wv = (W_ALIGN == 8u)
                    ? gl_load_q4_u4_al8(wb, wr)
                    : gl_load_q4_u4_unaligned(wb, wr);
                const ulong sbi = (ulong(col) * ng + g) * 2ul;
                const float sw = (W_ALIGN == 8u) ? mk_load_bf16_al2(sb, s_off + sbi) : mk_load_bf16_u(sb, s_off + sbi);
                const float bw = (W_ALIGN == 8u) ? mk_load_bf16_al2(bb, b_off + sbi) : mk_load_bf16_u(bb, b_off + sbi);
                const float d =
                    (gl_q4_dot8(wv.x, xv0, xv1) + gl_q4_dot8(wv.y, xv2, xv3)) +
                    (gl_q4_dot8(wv.z, xv4, xv5) + gl_q4_dot8(wv.w, xv6, xv7));
                acc[rr] = fma(sw, d, fma(bw, xsum, acc[rr]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < R; ++rr) {
        out_vals[rr] = simd_sum(acc[rr]);
    }
}

kernel void mk_gl_linear_q4_g64_r4_al8(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid >> 5u) * 4u;
    if (col0 >= p.m || p.rows == 0u || (p.n & 63u) != 0u) return;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[4];
    gl_linear_q4_g64_core<4u, 8u>(wb, sb, bb, x_row, p.w, p.s, p.b, p.n, p.m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            if (col0 + rr < p.m) y_row[col0 + rr] = out_vals[rr];
        }
    }
}

kernel void mk_gl_linear_q4_g64_r4(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid >> 5u) * 4u;
    if (col0 >= p.m || p.rows == 0u || (p.n & 63u) != 0u) return;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[4];
    gl_linear_q4_g64_core<4u, 1u>(wb, sb, bb, x_row, p.w, p.s, p.b, p.n, p.m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            if (col0 + rr < p.m) y_row[col0 + rr] = out_vals[rr];
        }
    }
}

kernel void mk_gl_linear_q4_g64_r8_al8(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid >> 5u) * 8u;
    if (col0 >= p.m || p.rows == 0u || (p.n & 63u) != 0u) return;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[8];
    gl_linear_q4_g64_core<8u, 8u>(wb, sb, bb, x_row, p.w, p.s, p.b, p.n, p.m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 8u; ++rr) {
            if (col0 + rr < p.m) y_row[col0 + rr] = out_vals[rr];
        }
    }
}

// Fused multi-projection decode GEMV (rows==1, K%64==0, Q4 g=64 BF16 scales/biases, al8).
// Buffers: 0 = shared weight buffer (weights+scales+biases), 1 = arena.
kernel void mk_gl_q4_g64_multi_r4_al8(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    if (p.rows == 0u || (p.n & 63u) != 0u) return;
    uint local = gid >> 5u;
    uint which = 0u;
    for (; which < mx.count; ++which) {
        const uint groups_m = (mx.mat[which].m + 3u) >> 2u;
        if (local < groups_m) break;
        local -= groups_m;
    }
    if (which >= mx.count) return;
    const uint col0 = local * 4u;
    const uint m = mx.mat[which].m;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[4];
    gl_linear_q4_g64_core<4u, 8u>(wb, wb, wb, x_row, mx.mat[which].w, mx.mat[which].s, mx.mat[which].b, p.n, m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + mx.mat[which].y + ulong(p.row0) * mx.mat[which].ys;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            if (col0 + rr < m) y_row[col0 + rr] = out_vals[rr];
        }
    }
}

// Fused gate + up + activation binary (e.g. SwiGLU) decode GEMV (rows==1, K%64==0, Q4 g=64 al8).
// Reads x once and skips materializing intermediate gate/up vectors.
kernel void mk_gl_q4_g64_gate_up_swiglu_r4_al8(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint m = mx.mat[0].m;
    const uint col0 = (gid >> 5u) * 4u;
    if (col0 >= m || p.rows == 0u || (p.n & 63u) != 0u) return;

    const ulong rb = ulong(p.n >> 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w0 = mx.mat[0].w, s0 = mx.mat[0].s, b0 = mx.mat[0].b;
    const ulong w1 = mx.mat[1].w, s1 = mx.mat[1].s, b1 = mx.mat[1].b;
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    for (uint k0 = lane * 32u; k0 < p.n; k0 += 1024u) {
        const uint q4 = k0 >> 2u;
        const float4 xv0 = x4[q4 + 0u];
        const float4 xv1 = x4[q4 + 1u];
        const float4 xv2 = x4[q4 + 2u];
        const float4 xv3 = x4[q4 + 3u];
        const float4 xv4 = x4[q4 + 4u];
        const float4 xv5 = x4[q4 + 5u];
        const float4 xv6 = x4[q4 + 6u];
        const float4 xv7 = x4[q4 + 7u];
        const float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong g = ulong(k0 >> 6u);
        const ulong kb = ulong(k0 >> 1u);

        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint col = col0 + rr;
            if (col < m) {
                const ulong rrb = ulong(col) * rb + kb;
                const ulong sbi = (ulong(col) * ng + g) * 2ul;

                const uint4 gwv = gl_load_q4_u4_al8(wb, w0 + rrb);
                const float gsw = mk_load_bf16_al2(wb, s0 + sbi);
                const float gbw = mk_load_bf16_al2(wb, b0 + sbi);
                const float gd =
                    (gl_q4_dot8(gwv.x, xv0, xv1) + gl_q4_dot8(gwv.y, xv2, xv3)) +
                    (gl_q4_dot8(gwv.z, xv4, xv5) + gl_q4_dot8(gwv.w, xv6, xv7));
                gacc[rr] = fma(gsw, gd, fma(gbw, xsum, gacc[rr]));

                const uint4 uwv = gl_load_q4_u4_al8(wb, w1 + rrb);
                const float usw = mk_load_bf16_al2(wb, s1 + sbi);
                const float ubw = mk_load_bf16_al2(wb, b1 + sbi);
                const float ud =
                    (gl_q4_dot8(uwv.x, xv0, xv1) + gl_q4_dot8(uwv.y, xv2, xv3)) +
                    (gl_q4_dot8(uwv.z, xv4, xv5) + gl_q4_dot8(uwv.w, xv6, xv7));
                uacc[rr] = fma(usw, ud, fma(ubw, xsum, uacc[rr]));
            }
        }
    }

    float gsum[4], usum[4];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        gsum[rr] = simd_sum(gacc[rr]);
        usum[rr] = simd_sum(uacc[rr]);
    }
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            if (col0 + rr < m) {
                const float a = mk_act(gsum[rr], mx.act_a);
                const float b = mk_act(usum[rr], mx.act_b);
                y_row[col0 + rr] = (mx.kind == 0u) ? (a + b) : (a * b);
            }
        }
    }
}

// ---- Metal BF16 KV cache store + attention (13.0 KiB/tok on Glimmer 13 full layers) ----
kernel void mk_store_bf16(
    device const float *arena [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    const uint r = i / p.n;
    const uint c = i % p.n;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint slot = (p.pos + row) % p.capacity;
    const float v = mk_bf16(arena[p.x + ulong(row) * p.xs + c]);
    dst[ulong(slot) * p.n + c] = ushort(as_type<uint>(v) >> 16u);
}

kernel void mk_attention_bf16(
    device float *arena [[buffer(0)]],
    device const ushort *K [[buffer(1)]],
    device const ushort *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_ATT_SIMDS], sums[MK_ATT_SIMDS], outs[MK_ATT_SIMDS][256];
    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    const uint E = (p.dim + 31u) / 32u;
    float q[8], o[8];
    const device float *qp = arena + p.x + ulong(row) * p.xs + h * p.dim;
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const ulong kv_stride = ulong(p.kv_heads) * p.dim;
    for (uint t = start + simd; t <= position; t += MK_ATT_SIMDS) {
        const ulong base = ulong(t % p.capacity) * kv_stride + kvh * p.dim;
        float dotv = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) {
                const float kv = as_type<float>(uint(K[base + d]) << 16u);
                dotv += q[e] * kv;
            }
        }
        dotv = simd_sum(dotv);
        const float nm = max(m, dotv);
        const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dotv - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) {
                const float vv = as_type<float>(uint(V[base + d]) << 16u);
                o[e] = o[e] * f + es * vv;
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    float M = maxes[0];
    for (uint s = 1u; s < MK_ATT_SIMDS; ++s) M = max(M, maxes[s]);
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < MK_ATT_SIMDS; ++s) {
        const float f = (sums[s] == 0.0f) ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) acc[e] += outs[s][d] * f;
        }
    }
    device float *out = arena + p.y + ulong(row) * p.ys + h * p.dim;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) out[d] = acc[e] / total;
    }
}

kernel void mk_attention_bf16_gated(
    device float *arena [[buffer(0)]],
    device const ushort *K [[buffer(1)]],
    device const ushort *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_ATT_SIMDS], sums[MK_ATT_SIMDS], outs[MK_ATT_SIMDS][256];
    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    const uint E = (p.dim + 31u) / 32u;
    float q[8], o[8];
    const device float *qp = arena + p.x + ulong(row) * p.xs + h * p.dim;
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const ulong kv_stride = ulong(p.kv_heads) * p.dim;
    for (uint t = start + simd; t <= position; t += MK_ATT_SIMDS) {
        const ulong base = ulong(t % p.capacity) * kv_stride + kvh * p.dim;
        float dotv = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) {
                const float kv = as_type<float>(uint(K[base + d]) << 16u);
                dotv += q[e] * kv;
            }
        }
        dotv = simd_sum(dotv);
        const float nm = max(m, dotv);
        const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dotv - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) {
                const float vv = as_type<float>(uint(V[base + d]) << 16u);
                o[e] = o[e] * f + es * vv;
            }
        }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    float M = maxes[0];
    for (uint s = 1u; s < MK_ATT_SIMDS; ++s) M = max(M, maxes[s]);
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < MK_ATT_SIMDS; ++s) {
        const float f = (sums[s] == 0.0f) ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) acc[e] += outs[s][d] * f;
        }
    }
    device float *out = arena + p.y + ulong(row) * p.ys + h * p.dim;
    const device float *gp = arena + p.z + ulong(row) * p.zs + h * p.dim;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) out[d] = (acc[e] / total) * mk_act(gp[d], p.act_b);
    }
}

// ---- Stage A FP32 -> tight BF16 (ushort) packer for TG-shared NAX GEMM ----
kernel void mk_gl_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint n4 = p.n >> 2u;
    if ((p.n & 3u) == 0u && (p.x & 3u) == 0u && (p.xs & 3u) == 0u) {
        const uint total = p.rows * n4;
        if (gid >= total) return;
        const uint r = gid / n4;
        const uint c4 = gid % n4;
        const device float4 *sp = reinterpret_cast<const device float4 *>(
            src + p.x + ulong(p.row0 + r) * p.xs);
        const float4 fv = sp[c4];
        const ushort4 bv = ushort4(
            ushort(as_type<uint>(mk_bf16(fv.x)) >> 16u),
            ushort(as_type<uint>(mk_bf16(fv.y)) >> 16u),
            ushort(as_type<uint>(mk_bf16(fv.z)) >> 16u),
            ushort(as_type<uint>(mk_bf16(fv.w)) >> 16u));
        reinterpret_cast<device ushort4 *>(dst)[ulong(r) * n4 + c4] = bv;
    } else {
        const uint total = p.rows * p.n;
        if (gid >= total) return;
        const uint r = gid / p.n;
        const uint c = gid % p.n;
        const float v = src[p.x + ulong(p.row0 + r) * p.xs + c];
        dst[ulong(r) * p.n + c] = ushort(as_type<uint>(mk_bf16(v)) >> 16u);
    }
}

// ---- Wide strided vectorized RMSNorm & Add+RMSNorm for n > 1024 (e.g. 6656) ----
// group = 1024 (32 simdgroups). Register-caches up to 2 float4s/thread for n <= 8192
// (n4 <= 2048) to eliminate the second global read; strided loop handles n > 8192.
kernel void mk_gl_rmsnorm_vec_wide(
    device const uchar *w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    const uint r = tgid / p.heads;
    const uint g = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint n4 = p.n >> 2u;
    const device float4 *xp = reinterpret_cast<const device float4 *>(
        arena + p.x + ulong(row) * p.xs + ulong(g) * p.n);
    device float4 *yp = reinterpret_cast<device float4 *>(
        arena + p.y + ulong(row) * p.ys + ulong(g) * p.n);
    const bool has_w = (p.flags & MK_HAS_WEIGHT) != 0u;
    const bool add_one = (p.flags & MK_ADD_ONE) != 0u;
    const bool round_bf16 = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (n4 <= 2048u) {
        const float4 v0 = (lid < n4) ? xp[lid] : float4(0.0f);
        const uint i1 = lid + 1024u;
        const float4 v1 = (i1 < n4) ? xp[i1] : float4(0.0f);
        const float acc = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) partial[simd] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum(partial[lane]);
            if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[32];
        if (lid < n4) {
            float4 v = v0 * inv;
            if (round_bf16) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            if (has_w) {
                float4 wv = mk_fast_load4(w, p.w, p.dtype, lid);
                if (add_one) wv += float4(1.0f);
                v *= wv;
            }
            if (round_out) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            yp[lid] = v;
        }
        if (i1 < n4) {
            float4 v = v1 * inv;
            if (round_bf16) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            if (has_w) {
                float4 wv = mk_fast_load4(w, p.w, p.dtype, i1);
                if (add_one) wv += float4(1.0f);
                v *= wv;
            }
            if (round_out) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            yp[i1] = v;
        }
        return;
    }

    float acc = 0.0f;
    for (uint i = lid; i < n4; i += 1024u) {
        const float4 xv = xp[i];
        acc += dot(xv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint i = lid; i < n4; i += 1024u) {
        float4 v = xp[i] * inv;
        if (round_bf16) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (has_w) {
            float4 wv = mk_fast_load4(w, p.w, p.dtype, i);
            if (add_one) wv += float4(1.0f);
            v *= wv;
        }
        if (round_out) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        yp[i] = v;
    }
}

kernel void mk_gl_add_norm_vec_wide(
    device const uchar *w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    if (tgid >= p.rows) return;
    const uint row = p.row0 + tgid;
    const uint n4 = p.n >> 2u;
    const device float4 *ap = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs);
    const device float4 *bp = reinterpret_cast<const device float4 *>(arena + p.y + ulong(row) * p.ys);
    device float4 *rp = reinterpret_cast<device float4 *>(arena + p.z + ulong(row) * p.zs);
    device float4 *op = reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k);
    const bool round_res = (p.flags & 64u) != 0u;
    const bool has_w = (p.flags & MK_HAS_WEIGHT) != 0u;
    const bool add_one = (p.flags & MK_ADD_ONE) != 0u;
    const bool round_bf16 = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    if (n4 <= 2048u) {
        float4 rv0 = float4(0.0f);
        float4 rv1 = float4(0.0f);
        const uint i1 = lid + 1024u;
        if (lid < n4) {
            rv0 = ap[lid] + bp[lid];
            if (round_res) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) rv0[j] = mk_bf16(rv0[j]);
            }
            rp[lid] = rv0;
        }
        if (i1 < n4) {
            rv1 = ap[i1] + bp[i1];
            if (round_res) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) rv1[j] = mk_bf16(rv1[j]);
            }
            rp[i1] = rv1;
        }
        const float acc = simd_sum(dot(rv0, rv0) + dot(rv1, rv1));
        if (lane == 0u) partial[simd] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float tot = simd_sum(partial[lane]);
            if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = partial[32];
        if (lid < n4) {
            float4 v = rv0 * inv;
            if (round_bf16) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            if (has_w) {
                float4 wv = mk_fast_load4(w, p.w, p.dtype, lid);
                if (add_one) wv += float4(1.0f);
                v *= wv;
            }
            if (round_out) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            op[lid] = v;
        }
        if (i1 < n4) {
            float4 v = rv1 * inv;
            if (round_bf16) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            if (has_w) {
                float4 wv = mk_fast_load4(w, p.w, p.dtype, i1);
                if (add_one) wv += float4(1.0f);
                v *= wv;
            }
            if (round_out) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
            }
            op[i1] = v;
        }
        return;
    }

    float acc = 0.0f;
    for (uint i = lid; i < n4; i += 1024u) {
        float4 rv = ap[i] + bp[i];
        if (round_res) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) rv[j] = mk_bf16(rv[j]);
        }
        rp[i] = rv;
        acc += dot(rv, rv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint i = lid; i < n4; i += 1024u) {
        float4 v = rp[i] * inv;
        if (round_bf16) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (has_w) {
            float4 wv = mk_fast_load4(w, p.w, p.dtype, i);
            if (add_one) wv += float4(1.0f);
            v *= wv;
        }
        if (round_out) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        op[i] = v;
    }
}

// ---- GQA-16 (heads = 16 * kv_heads, dim = 128) split-K fused-gate decode attention ----
// Each TG (256 threads = 8 SGs) processes one (kv_head, split). Each SG holds 2 Q heads,
// while all 256 threads cooperatively load 4 KV tokens at a time into 4 KiB TG SRAM
// (supports both FP32 KV p.dtype==0 and BF16 KV p.dtype==1).
// When n_splits == 1 (p.taps == 1), normalizes and writes directly to arena[p.y].
// When n_splits > 1, writes [m, l, o[128]] (130 floats) to partials[(h * n_splits + split) * 130].
kernel void mk_gl_decode_attn_gqa16_part(
    device float *arena [[buffer(0)]],
    device const uchar *K_raw [[buffer(1)]],
    device const uchar *V_raw [[buffer(2)]],
    device float *partials [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_splits = max(p.taps, 1u);
    const uint kvh = tgid / n_splits;
    const uint split = tgid % n_splits;
    if (kvh >= p.kv_heads) return;

    const uint row = p.row0;
    const uint position = p.pos + row;
    const uint start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    const uint span = position + 1u - start;
    const uint chunk = (span + n_splits - 1u) / n_splits;
    const uint t0 = start + split * chunk;
    const uint t1 = min(t0 + chunk, position + 1u);

    const uint h0 = kvh * 16u + simd * 2u;
    const uint h1 = h0 + 1u;
    const device float *qp0 = arena + p.x + ulong(row) * p.xs + ulong(h0) * 128ul;
    const device float *qp1 = arena + p.x + ulong(row) * p.xs + ulong(h1) * 128ul;
    const uint d0 = lane * 4u;
    const float4 qv0 = *reinterpret_cast<const device float4 *>(qp0 + d0) * p.scale;
    const float4 qv1 = *reinterpret_cast<const device float4 *>(qp1 + d0) * p.scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    threadgroup float ks[4][128];
    threadgroup float vs[4][128];
    const ulong kv_stride = ulong(p.kv_heads) * 128ul;
    const uint tk = lid >> 6u;          // 0..3 tokens
    const uint dl = (lid & 63u) << 1u;  // 0, 2, ..., 126
    const bool is_bf16 = (p.dtype == 1u);
    const device float *Kf = reinterpret_cast<const device float *>(K_raw);
    const device float *Vf = reinterpret_cast<const device float *>(V_raw);
    const device ushort *Kb = reinterpret_cast<const device ushort *>(K_raw);
    const device ushort *Vb = reinterpret_cast<const device ushort *>(V_raw);

    for (uint tb = t0; tb < t1; tb += 4u) {
        const uint valid = min(4u, t1 - tb);
        if (tk < valid) {
            const ulong base = ulong((tb + tk) % p.capacity) * kv_stride + ulong(kvh) * 128ul + dl;
            if (is_bf16) {
                ks[tk][dl + 0u] = as_type<float>(uint(Kb[base + 0u]) << 16u);
                ks[tk][dl + 1u] = as_type<float>(uint(Kb[base + 1u]) << 16u);
                vs[tk][dl + 0u] = as_type<float>(uint(Vb[base + 0u]) << 16u);
                vs[tk][dl + 1u] = as_type<float>(uint(Vb[base + 1u]) << 16u);
            } else {
                const float2 k2 = *reinterpret_cast<const device float2 *>(Kf + base);
                const float2 v2 = *reinterpret_cast<const device float2 *>(Vf + base);
                ks[tk][dl + 0u] = k2.x; ks[tk][dl + 1u] = k2.y;
                vs[tk][dl + 0u] = v2.x; vs[tk][dl + 1u] = v2.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            const float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            const float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);

            const float s0 = simd_sum(dot(qv0, kv));
            const float nm0 = max(m0, s0);
            const float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
            const float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0;
            o0 = o0 * f0 + e0 * vv;

            const float s1 = simd_sum(dot(qv1, kv));
            const float nm1 = max(m1, s1);
            const float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
            const float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1;
            o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        const bool gated = (p.flags & MK_HAS_WEIGHT) != 0u;
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float4 y0 = o0 * inv0;
        float4 y1 = o1 * inv1;
        if (gated) {
            const device float *gp0 = arena + p.z + ulong(row) * p.zs + ulong(h0) * 128ul + d0;
            const device float *gp1 = arena + p.z + ulong(row) * p.zs + ulong(h1) * 128ul + d0;
            const float4 g0 = *reinterpret_cast<const device float4 *>(gp0);
            const float4 g1 = *reinterpret_cast<const device float4 *>(gp1);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                y0[c] *= mk_act(g0[c], p.act_b);
                y1[c] *= mk_act(g1[c], p.act_b);
            }
        }
        *reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h0) * 128ul + d0) = y0;
        *reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h1) * 128ul + d0) = y1;
    } else {
        device float *pb0 = partials + (ulong(h0) * n_splits + split) * 132ul;
        device float *pb1 = partials + (ulong(h1) * n_splits + split) * 132ul;
        if (lane == 0u) {
            pb0[0] = m0; pb0[1] = l0;
            pb1[0] = m1; pb1[1] = l1;
        }
        *reinterpret_cast<device float4 *>(pb0 + 4u + d0) = o0;
        *reinterpret_cast<device float4 *>(pb1 + 4u + d0) = o1;
    }
}

kernel void mk_gl_decode_attn_gqa16_reduce(
    device const float *partials [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tgid;
    if (h >= p.heads) return;
    const uint n_splits = max(p.taps, 1u);
    const uint d0 = lane * 4u;
    const device float *hbase = partials + ulong(h) * n_splits * 132ul;

    float gm = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        const float ls = hbase[ulong(s) * 132ul + 1ul];
        if (ls > 0.0f) gm = max(gm, hbase[ulong(s) * 132ul]);
    }
    float total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        const device float *sb = hbase + ulong(s) * 132ul;
        const float ls = sb[1];
        if (ls <= 0.0f) continue;
        const float f = metal::precise::exp(sb[0] - gm);
        total += ls * f;
        acc += (*reinterpret_cast<const device float4 *>(sb + 4u + d0)) * f;
    }
    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    float4 outv = acc * inv;
    const uint row = p.row0;
    if ((p.flags & MK_HAS_WEIGHT) != 0u) {
        const float4 gv = *reinterpret_cast<const device float4 *>(
            arena + p.z + ulong(row) * p.zs + ulong(h) * 128ul + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) outv[c] *= mk_act(gv[c], p.act_b);
    }
    *reinterpret_cast<device float4 *>(
        arena + p.y + ulong(row) * p.ys + ulong(h) * 128ul + d0) = outv;
}

// ---- R=2 Q4 g=64 decode GEMVs (verified 13.44 ms vs 14.60 r4 / 18.14 r8 on M5 Ultra) ----
kernel void mk_gl_linear_q4_g64_r2_al8(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid >> 5u) * 2u;
    if (col0 >= p.m || p.rows == 0u || (p.n & 63u) != 0u) return;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[2];
    gl_linear_q4_g64_core<2u, 8u>(wb, sb, bb, x_row, p.w, p.s, p.b, p.n, p.m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        if (col0 + 0u < p.m) y_row[col0 + 0u] = out_vals[0];
        if (col0 + 1u < p.m) y_row[col0 + 1u] = out_vals[1];
    }
}

kernel void mk_gl_linear_q4_g64_r2(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid >> 5u) * 2u;
    if (col0 >= p.m || p.rows == 0u || (p.n & 63u) != 0u) return;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[2];
    gl_linear_q4_g64_core<2u, 1u>(wb, sb, bb, x_row, p.w, p.s, p.b, p.n, p.m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        if (col0 + 0u < p.m) y_row[col0 + 0u] = out_vals[0];
        if (col0 + 1u < p.m) y_row[col0 + 1u] = out_vals[1];
    }
}

kernel void mk_gl_q4_g64_multi_r2_al8(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    if (p.rows == 0u || (p.n & 63u) != 0u) return;
    uint local = gid >> 5u;
    uint which = 0u;
    for (; which < mx.count; ++which) {
        const uint groups_m = (mx.mat[which].m + 1u) >> 1u;
        if (local < groups_m) break;
        local -= groups_m;
    }
    if (which >= mx.count) return;
    const uint col0 = local * 2u;
    const uint m = mx.mat[which].m;
    const device float *x_row = arena + p.x + ulong(p.row0) * p.xs;
    float out_vals[2];
    gl_linear_q4_g64_core<2u, 8u>(wb, wb, wb, x_row, mx.mat[which].w, mx.mat[which].s, mx.mat[which].b, p.n, m, col0, lane, out_vals);
    if (lane == 0u) {
        device float *y_row = arena + mx.mat[which].y + ulong(p.row0) * mx.mat[which].ys;
        if (col0 + 0u < m) y_row[col0 + 0u] = out_vals[0];
        if (col0 + 1u < m) y_row[col0 + 1u] = out_vals[1];
    }
}

kernel void mk_gl_q4_g64_gate_up_swiglu_r2_al8(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint m = mx.mat[0].m;
    const uint col0 = (gid >> 5u) * 2u;
    if (col0 >= m || p.rows == 0u || (p.n & 63u) != 0u) return;

    const ulong rb = ulong(p.n >> 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w0 = mx.mat[0].w, s0 = mx.mat[0].s, b0 = mx.mat[0].b;
    const ulong w1 = mx.mat[1].w, s1 = mx.mat[1].s, b1 = mx.mat[1].b;
    float gacc[2] = {0.0f, 0.0f};
    float uacc[2] = {0.0f, 0.0f};

    const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    for (uint k0 = lane * 32u; k0 < p.n; k0 += 1024u) {
        const uint q4 = k0 >> 2u;
        const float4 xv0 = x4[q4 + 0u];
        const float4 xv1 = x4[q4 + 1u];
        const float4 xv2 = x4[q4 + 2u];
        const float4 xv3 = x4[q4 + 3u];
        const float4 xv4 = x4[q4 + 4u];
        const float4 xv5 = x4[q4 + 5u];
        const float4 xv6 = x4[q4 + 6u];
        const float4 xv7 = x4[q4 + 7u];
        const float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong g = ulong(k0 >> 6u);
        const ulong kb = ulong(k0 >> 1u);

        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint col = col0 + rr;
            if (col < m) {
                const ulong rrb = ulong(col) * rb + kb;
                const ulong sbi = (ulong(col) * ng + g) * 2ul;

                const uint4 gwv = gl_load_q4_u4_al8(wb, w0 + rrb);
                const float gsw = mk_load_bf16_al2(wb, s0 + sbi);
                const float gbw = mk_load_bf16_al2(wb, b0 + sbi);
                const float gd =
                    (gl_q4_dot8(gwv.x, xv0, xv1) + gl_q4_dot8(gwv.y, xv2, xv3)) +
                    (gl_q4_dot8(gwv.z, xv4, xv5) + gl_q4_dot8(gwv.w, xv6, xv7));
                gacc[rr] = fma(gsw, gd, fma(gbw, xsum, gacc[rr]));

                const uint4 uwv = gl_load_q4_u4_al8(wb, w1 + rrb);
                const float usw = mk_load_bf16_al2(wb, s1 + sbi);
                const float ubw = mk_load_bf16_al2(wb, b1 + sbi);
                const float ud =
                    (gl_q4_dot8(uwv.x, xv0, xv1) + gl_q4_dot8(uwv.y, xv2, xv3)) +
                    (gl_q4_dot8(uwv.z, xv4, xv5) + gl_q4_dot8(uwv.w, xv6, xv7));
                uacc[rr] = fma(usw, ud, fma(ubw, xsum, uacc[rr]));
            }
        }
    }

    const float gs0 = simd_sum(gacc[0]), gs1 = simd_sum(gacc[1]);
    const float us0 = simd_sum(uacc[0]), us1 = simd_sum(uacc[1]);
    if (lane == 0u) {
        device float *y_row = arena + p.y + ulong(p.row0) * p.ys;
        if (col0 + 0u < m) {
            const float a = mk_act(gs0, mx.act_a);
            const float b = mk_act(us0, mx.act_b);
            y_row[col0 + 0u] = (mx.kind == 0u) ? (a + b) : (a * b);
        }
        if (col0 + 1u < m) {
            const float a = mk_act(gs1, mx.act_a);
            const float b = mk_act(us1, mx.act_b);
            y_row[col0 + 1u] = (mx.kind == 0u) ? (a + b) : (a * b);
        }
    }
}

// R=1 fused gate + up + activation binary (1 gate + 1 up = 2 rows/SG -> 1,154 GB/s on M5 Ultra).
kernel void mk_gl_q4_g64_gate_up_swiglu_r1_al8(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint m = mx.mat[0].m;
    const uint col = gid >> 5u;
    if (col >= m || p.rows == 0u || (p.n & 63u) != 0u) return;

    const ulong rb = ulong(p.n >> 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w0 = mx.mat[0].w + ulong(col) * rb;
    const ulong s0 = mx.mat[0].s + ulong(col) * ng * 2ul;
    const ulong b0 = mx.mat[0].b + ulong(col) * ng * 2ul;
    const ulong w1 = mx.mat[1].w + ulong(col) * rb;
    const ulong s1 = mx.mat[1].s + ulong(col) * ng * 2ul;
    const ulong b1 = mx.mat[1].b + ulong(col) * ng * 2ul;
    float gacc = 0.0f, uacc = 0.0f;

    const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    for (uint k0 = lane * 32u; k0 < p.n; k0 += 1024u) {
        const uint q4 = k0 >> 2u;
        const float4 xv0 = x4[q4 + 0u], xv1 = x4[q4 + 1u], xv2 = x4[q4 + 2u], xv3 = x4[q4 + 3u];
        const float4 xv4 = x4[q4 + 4u], xv5 = x4[q4 + 5u], xv6 = x4[q4 + 6u], xv7 = x4[q4 + 7u];
        const float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const ulong g2 = ulong(k0 >> 6u) * 2ul;
        const ulong kb = ulong(k0 >> 1u);

        const uint4 gw = gl_load_q4_u4_al8(wb, w0 + kb);
        const float gd =
            (gl_q4_dot8(gw.x, xv0, xv1) + gl_q4_dot8(gw.y, xv2, xv3)) +
            (gl_q4_dot8(gw.z, xv4, xv5) + gl_q4_dot8(gw.w, xv6, xv7));
        gacc = fma(mk_load_bf16_al2(wb, s0 + g2), gd, fma(mk_load_bf16_al2(wb, b0 + g2), xsum, gacc));

        const uint4 uw = gl_load_q4_u4_al8(wb, w1 + kb);
        const float ud =
            (gl_q4_dot8(uw.x, xv0, xv1) + gl_q4_dot8(uw.y, xv2, xv3)) +
            (gl_q4_dot8(uw.z, xv4, xv5) + gl_q4_dot8(uw.w, xv6, xv7));
        uacc = fma(mk_load_bf16_al2(wb, s1 + g2), ud, fma(mk_load_bf16_al2(wb, b1 + g2), xsum, uacc));
    }

    const float gs = simd_sum(gacc);
    const float us = simd_sum(uacc);
    if (lane == 0u) {
        const float a = mk_act(gs, mx.act_a);
        const float b = mk_act(us, mx.act_b);
        arena[p.y + ulong(p.row0) * p.ys + col] = (mx.kind == 0u) ? (a + b) : (a * b);
    }
}

// ---- Tiled FlashAttention (dim=128) for BF16 KV and elementwise-gated FP32/BF16 KV ----
// Mirrors mk_mlx_attention_tile (mlx.metal:268-425) line-for-line.
constant uint GL_MLXA_LDQ = 132u, GL_MLXA_LDK = 20u, GL_MLXA_LDV = 132u;

template <bool KV_BF16, bool GATED_ELEM>
inline void gl_mlx_attention_tile(
    device float *arena,
    device const uchar *Kc,
    device const uchar *Vc,
    constant MK &p,
    uint tgid,
    uint simd,
    uint lane,
    uint lid,
    threadgroup float *Qs,
    threadgroup float *KVs) {
    const uint NQ = (p.rows + 31u) / 32u;
    const uint q0 = (tgid % NQ) * 32u, h = tgid / NQ;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint first = p.pos + p.row0;
    const uint kL = first + p.rows;
    const uint origin = (p.window != 0u && first + 1u > p.window) ? first + 1u - p.window : 0u;
    const uint qpos0 = first + q0;
    const uint qlast = first + min(q0 + 32u, p.rows) - 1u;
    const ulong slot_words = ulong(p.kv_heads) * 128ul;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint tm = 8u * simd;
    const uint row_pos = qpos0 + tm + sm;

    for (uint i = lid; i < 32u * 128u; i += 128u) {
        const uint r = i / 128u, d = i % 128u;
        Qs[r * GL_MLXA_LDQ + d] = (q0 + r < p.rows)
            ? arena[p.x + ulong(p.row0 + q0 + r) * p.xs + ulong(h) * 128ul + d]
            : 0.0f;
    }

    uint kb_first = 0u;
    if (p.window != 0u && qpos0 + 1u > p.window) kb_first = (qpos0 + 1u - p.window - origin) / 16u;
    const uint kb_end = min((kL - origin + 15u) / 16u, (qlast + 1u - origin + 15u) / 16u);
    const float scale = p.scale * M_LOG2E_F;
    const float neg = -FLT_MAX;
    float max_score = neg, sum_score = 0.0f;
    simdgroup_float8x8 O[16];
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < 16u; ++id) O[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *Kf = reinterpret_cast<const device float *>(Kc);
    device const float *Vf = reinterpret_cast<const device float *>(Vc);
    device const ushort *Kb = reinterpret_cast<const device ushort *>(Kc);
    device const ushort *Vb = reinterpret_cast<const device ushort *>(Vc);

    for (uint kb = kb_first; kb < kb_end; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint j = lid / 8u, d0 = (lid % 8u) * 16u, key = origin + kb * 16u + j;
            if (key < kL) {
                const ulong base = ulong(key < p.capacity ? key : key % p.capacity) * slot_words + ulong(kvh) * 128ul + d0;
                if (KV_BF16) {
                    const device ushort4 *src = reinterpret_cast<const device ushort4 *>(Kb + base);
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 4u; ++e) {
                        const ushort4 u = src[e];
                        KVs[(d0 + 4u * e + 0u) * GL_MLXA_LDK + j] = as_type<float>(uint(u.x) << 16u);
                        KVs[(d0 + 4u * e + 1u) * GL_MLXA_LDK + j] = as_type<float>(uint(u.y) << 16u);
                        KVs[(d0 + 4u * e + 2u) * GL_MLXA_LDK + j] = as_type<float>(uint(u.z) << 16u);
                        KVs[(d0 + 4u * e + 3u) * GL_MLXA_LDK + j] = as_type<float>(uint(u.w) << 16u);
                    }
                } else {
                    const device float4 *src = reinterpret_cast<const device float4 *>(Kf + base);
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 4u; ++e) {
                        const float4 v = src[e];
                        KVs[(d0 + 4u * e + 0u) * GL_MLXA_LDK + j] = v.x;
                        KVs[(d0 + 4u * e + 1u) * GL_MLXA_LDK + j] = v.y;
                        KVs[(d0 + 4u * e + 2u) * GL_MLXA_LDK + j] = v.z;
                        KVs[(d0 + 4u * e + 3u) * GL_MLXA_LDK + j] = v.w;
                    }
                }
            } else {
                for (uint e = 0u; e < 16u; ++e) KVs[(d0 + e) * GL_MLXA_LDK + j] = 0.0f;
            }
        }
        simdgroup_float8x8 S[2];
        S[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        S[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint dd = 0u; dd < 16u; ++dd) {
            simdgroup_float8x8 Qf, Kfm[2];
            simdgroup_barrier(mem_flags::mem_none);
            threadgroup const float *qp = Qs + (tm + sm) * GL_MLXA_LDQ + dd * 8u + sn;
            Qf.thread_elements()[0] = qp[0];
            Qf.thread_elements()[1] = qp[1];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *kp = KVs + (dd * 8u + sm) * GL_MLXA_LDK + j * 8u + sn;
                Kfm[j].thread_elements()[0] = kp[0];
                Kfm[j].thread_elements()[1] = kp[1];
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(S[j], Qf, Kfm[j], S[j]);
        }
        const uint c0 = origin + kb * 16u;
        const bool all_visible = (c0 + 15u < kL) && (c0 + 15u <= qpos0) && (p.window == 0u || qlast < c0 + p.window);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            #pragma clang loop unroll(full)
            for (uint jj = 0u; jj < 2u; ++jj) {
                const float s = S[j].thread_elements()[jj] * scale;
                const uint col = c0 + j * 8u + sn + jj;
                const bool visible = all_visible || (col < kL && col <= row_pos && (p.window == 0u || row_pos < col + p.window));
                S[j].thread_elements()[jj] = visible ? s : neg;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint j = lid / 8u, d0 = (lid % 8u) * 16u, key = origin + kb * 16u + j;
            threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(KVs + j * GL_MLXA_LDV + d0);
            if (key < kL) {
                const ulong base = ulong(key < p.capacity ? key : key % p.capacity) * slot_words + ulong(kvh) * 128ul + d0;
                if (KV_BF16) {
                    const device ushort4 *src = reinterpret_cast<const device ushort4 *>(Vb + base);
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 4u; ++e) {
                        const ushort4 u = src[e];
                        dst[e] = float4(
                            as_type<float>(uint(u.x) << 16u),
                            as_type<float>(uint(u.y) << 16u),
                            as_type<float>(uint(u.z) << 16u),
                            as_type<float>(uint(u.w) << 16u));
                    }
                } else {
                    const device float4 *src = reinterpret_cast<const device float4 *>(Vf + base);
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 4u; ++e) dst[e] = src[e];
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint e = 0u; e < 4u; ++e) dst[e] = 0.0f;
            }
        }
        float new_max = max_score;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            const float thr = max(S[j].thread_elements()[0], S[j].thread_elements()[1]);
            const float qgr = max(thr, simd_shuffle_xor(thr, ushort(1)));
            const float sgr = max(qgr, simd_shuffle_xor(qgr, ushort(8)));
            new_max = max(new_max, sgr);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            #pragma clang loop unroll(full)
            for (uint jj = 0u; jj < 2u; ++jj) {
                S[j].thread_elements()[jj] = fast::exp2(S[j].thread_elements()[jj] - new_max);
            }
        }
        const float factor = fast::exp2(max_score - new_max);
        max_score = new_max;
        float sum_tmp = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            const float thr = S[j].thread_elements()[0] + S[j].thread_elements()[1];
            const float qgr = thr + simd_shuffle_xor(thr, ushort(1));
            const float sgr = qgr + simd_shuffle_xor(qgr, ushort(8));
            sum_tmp += sgr;
        }
        sum_score = sum_score * factor + sum_tmp;
        #pragma clang loop unroll(full)
        for (uint id = 0u; id < 16u; ++id) {
            O[id].thread_elements()[0] *= factor;
            O[id].thread_elements()[1] *= factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint id = 0u; id < 16u; ++id) {
            #pragma clang loop unroll(full)
            for (uint ik = 0u; ik < 2u; ++ik) {
                simdgroup_float8x8 Vfm;
                simdgroup_barrier(mem_flags::mem_none);
                threadgroup const float *vp = KVs + (ik * 8u + sm) * GL_MLXA_LDV + id * 8u + sn;
                Vfm.thread_elements()[0] = vp[0];
                Vfm.thread_elements()[1] = vp[1];
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(O[id], S[ik], Vfm, O[id]);
            }
        }
    }

    const uint r = q0 + tm + sm;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(h) * 128ul;
    const device float *gp = GATED_ELEM ? (arena + p.z + ulong(row) * p.zs + ulong(h) * 128ul) : out;
    const float inv = 1.0f / sum_score;
    #pragma clang loop unroll(full)
    for (uint id = 0u; id < 16u; ++id) {
        #pragma clang loop unroll(full)
        for (uint jj = 0u; jj < 2u; ++jj) {
            const uint d = id * 8u + sn + jj;
            const float a = O[id].thread_elements()[jj] * inv;
            out[d] = GATED_ELEM ? (a * mk_act(gp[d], p.act_b)) : a;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mk_gl_mlx_attention_bf16(
    device float *arena [[buffer(0)]],
    device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Qs[32u * GL_MLXA_LDQ], KVs[128u * GL_MLXA_LDK];
    gl_mlx_attention_tile<true, false>(arena, K, V, p, tgid, simd, lane, lid, Qs, KVs);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mk_gl_mlx_attention_bf16_gated_elem(
    device float *arena [[buffer(0)]],
    device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Qs[32u * GL_MLXA_LDQ], KVs[128u * GL_MLXA_LDK];
    gl_mlx_attention_tile<true, true>(arena, K, V, p, tgid, simd, lane, lid, Qs, KVs);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mk_gl_mlx_attention_f32_gated_elem(
    device float *arena [[buffer(0)]],
    device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float Qs[32u * GL_MLXA_LDQ], KVs[128u * GL_MLXA_LDK];
    gl_mlx_attention_tile<false, true>(arena, K, V, p, tgid, simd, lane, lid, Qs, KVs);
}

// ---- Zero-TG fused scale-free QK RMSNorm + optional half-split RoPE + KV cache store ----
// dim=128 specialized, 1 simdgroup (32 lanes) per (row, head_unit).
// units = p.heads (Q) + p.kv_heads (K) + p.kv_heads (V).
// Lane l holds (l, l+32, l+64, l+96) so both RMSNorm and half-split RoPE run shuffle-free.
// p.dtype == 0: FP32 KV cache, p.dtype == 1: BF16 KV cache. p.rot == 0 skips RoPE; p.rot == 128 applies RoPE.
kernel void mk_gl_attn_prep_noscale(
    device float *arena [[buffer(0)]],
    device const float *tables [[buffer(1)]],
    device uchar *Kc [[buffer(2)]],
    device uchar *Vc [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint units = p.heads + 2u * p.kv_heads;
    const uint sg_id = gid >> 5u;
    const uint r = sg_id / units;
    const uint u = sg_id % units;
    if (r >= p.rows) return;

    const uint row = p.row0 + r;
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;
    const uint slot = (p.pos + row) % p.capacity;
    const ulong kv_stride = ulong(p.kv_heads) * 128ul;

    if (u < p.heads) {
        device float *qp = arena + p.x + ulong(row) * p.xs + ulong(u) * 128ul;
        float a0 = qp[d0], a1 = qp[d1], b0 = qp[d2], b1 = qp[d3];
        const float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (p.rot == 128u) {
            const float posf = float(p.pos + row);
            const float th0 = posf * tables[p.n + d0];
            const float th1 = posf * tables[p.n + d1];
            const bool ft = (p.flags & MK_FAST_TRIG) != 0u;
            const float c0 = ft ? metal::fast::cos(th0) : metal::precise::cos(th0);
            const float s0 = ft ? metal::fast::sin(th0) : metal::precise::sin(th0);
            const float c1 = ft ? metal::fast::cos(th1) : metal::precise::cos(th1);
            const float s1 = ft ? metal::fast::sin(th1) : metal::precise::sin(th1);
            const float na0 = a0 * c0 - b0 * s0;
            const float nb0 = a0 * s0 + b0 * c0;
            const float na1 = a1 * c1 - b1 * s1;
            const float nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        qp[d0] = a0; qp[d1] = a1; qp[d2] = b0; qp[d3] = b1;
    } else if (u < p.heads + p.kv_heads) {
        const uint kvh = u - p.heads;
        device float *kp = arena + p.y + ulong(row) * p.ys + ulong(kvh) * 128ul;
        float a0 = kp[d0], a1 = kp[d1], b0 = kp[d2], b1 = kp[d3];
        const float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (p.rot == 128u) {
            const float posf = float(p.pos + row);
            const float th0 = posf * tables[p.n + d0];
            const float th1 = posf * tables[p.n + d1];
            const bool ft = (p.flags & MK_FAST_TRIG) != 0u;
            const float c0 = ft ? metal::fast::cos(th0) : metal::precise::cos(th0);
            const float s0 = ft ? metal::fast::sin(th0) : metal::precise::sin(th0);
            const float c1 = ft ? metal::fast::cos(th1) : metal::precise::cos(th1);
            const float s1 = ft ? metal::fast::sin(th1) : metal::precise::sin(th1);
            const float na0 = a0 * c0 - b0 * s0;
            const float nb0 = a0 * s0 + b0 * c0;
            const float na1 = a1 * c1 - b1 * s1;
            const float nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        kp[d0] = a0; kp[d1] = a1; kp[d2] = b0; kp[d3] = b1;
        const ulong base = ulong(slot) * kv_stride + ulong(kvh) * 128ul;
        if (p.dtype == 1u) {
            device ushort *kb = reinterpret_cast<device ushort *>(Kc) + base;
            kb[d0] = ushort(as_type<uint>(mk_bf16(a0)) >> 16u);
            kb[d1] = ushort(as_type<uint>(mk_bf16(a1)) >> 16u);
            kb[d2] = ushort(as_type<uint>(mk_bf16(b0)) >> 16u);
            kb[d3] = ushort(as_type<uint>(mk_bf16(b1)) >> 16u);
        } else {
            device float *kf = reinterpret_cast<device float *>(Kc) + base;
            kf[d0] = a0; kf[d1] = a1; kf[d2] = b0; kf[d3] = b1;
        }
    } else {
        const uint kvh = u - p.heads - p.kv_heads;
        const device float *vp = arena + p.z + ulong(row) * p.zs + ulong(kvh) * 128ul;
        const ulong base = ulong(slot) * kv_stride + ulong(kvh) * 128ul;
        if (p.dtype == 1u) {
            device ushort *vb = reinterpret_cast<device ushort *>(Vc) + base;
            vb[d0] = ushort(as_type<uint>(mk_bf16(vp[d0])) >> 16u);
            vb[d1] = ushort(as_type<uint>(mk_bf16(vp[d1])) >> 16u);
            vb[d2] = ushort(as_type<uint>(mk_bf16(vp[d2])) >> 16u);
            vb[d3] = ushort(as_type<uint>(mk_bf16(vp[d3])) >> 16u);
        } else {
            device float *vf = reinterpret_cast<device float *>(Vc) + base;
            vf[d0] = vp[d0]; vf[d1] = vp[d1]; vf[d2] = vp[d2]; vf[d3] = vp[d3];
        }
    }
}
