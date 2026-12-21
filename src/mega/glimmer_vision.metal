// Native Metal kernels for Muse Glimmer Vision (50-layer BF16 ViT-G/14,
// hidden=1536, heads=16, head_dim=96, window=32 vs full attention, 2D axial
// 1-indexed RoPE, bilinear 32x32 pos_embed with xy swap, 2x2 pixel shuffle,
// exact GELU VisionAdapter, projection, and scale-free perception_emb_norm).
// All activations stay FP32 for tight parity with MLX reference.

inline float glv_erf(float x) {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7).
    float ax = fabs(x);
    if (ax > 6.0f) return x < 0.0f ? -1.0f : 1.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::precise::exp(-ax * ax);
    return x < 0.0f ? -y : y;
}

inline float glv_gelu(float x) {
    return 0.5f * x * (1.0f + glv_erf(x * 0.70710678118654752440f));
}

// General FP32 matmul with BF16/F16/F32 weight [M, N], optional bias [M],
// optional GELU (p.kind == 1), optional residual add (p.kind == 2).
// Tile: 32 rows x 32 cols per threadgroup (4 simdgroups, each 16x16 = 2x2 of 8x8).
// p.x/p.xs: input float [R, N], p.w: weight byte offset, p.b: bias byte offset,
// p.y/p.ys: output float [R, M], p.flags: MK_HAS_WEIGHT if bias present.
kernel void mk_glv_linear_f32_32x32(device const float *x_buf [[buffer(0)]],
                                    device const uchar *w_buf [[buffer(1)]],
                                    device const uchar *b_buf [[buffer(2)]],
                                    device float *y_buf [[buffer(3)]],
                                    constant MK &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.m;
    uint N = p.n;
    uint R = p.rows;
    uint tiles_m = (M + 31u) / 32u;
    uint tm = tgid % tiles_m;
    uint tr = tgid / tiles_m;
    uint row_base = tr * 32u;
    uint col_base = tm * 32u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 1) * 16u;
    uint sg_c = (simd & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 32 x 32 floats into As and Bs per K step (8 floats/thread).
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];
    uint lr = lid >> 2;         // 0..31
    uint lk = (lid & 3u) << 3;  // 0, 8, 16, 24
    uint gr = row_base + lr;
    uint gm = col_base + lr;
    bool r_ok = gr < R;
    bool m_ok = gm < M;

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint gk = k0 + lk;
        if (r_ok && gk + 7u < N) {
            device const float *xp = x_buf + p.x + ulong(gr) * p.xs + gk;
            *(threadgroup float4 *)(&As[lr][lk + 0u]) = *(device const float4 *)(xp);
            *(threadgroup float4 *)(&As[lr][lk + 4u]) = *(device const float4 *)(xp + 4u);
        } else {
            for (uint t = 0u; t < 8u; ++t) {
                As[lr][lk + t] = (r_ok && gk + t < N) ? x_buf[p.x + ulong(gr) * p.xs + gk + t] : 0.0f;
            }
        }
        if (m_ok && gk + 7u < N) {
            ulong base = ulong(gm) * N + gk;
            if (p.dtype == 2u) {
                for (uint t = 0u; t < 8u; ++t) Bs[lr][lk + t] = mk_load(w_buf, p.w, 2u, base + t);
            } else {
                for (uint t = 0u; t < 8u; ++t) Bs[lr][lk + t] = mk_load(w_buf, p.w, p.dtype, base + t);
            }
        } else {
            for (uint t = 0u; t < 8u; ++t) {
                Bs[lr][lk + t] = (m_ok && gk + t < N) ? mk_load(w_buf, p.w, p.dtype, ulong(gm) * N + gk + t) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_r + 0u][kk], 36);
            simdgroup_load(a1, &As[sg_r + 8u][kk], 36);
            simdgroup_load(b0, &Bs[sg_c + 0u][kk], 36, ulong2(0), true);
            simdgroup_load(b1, &Bs[sg_c + 8u][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][32];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs[sg_r + i * 8u][sg_c + j * 8u], 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 1024u; idx += 128u) {
        uint rr = idx >> 5;
        uint cc = idx & 31u;
        uint out_r = row_base + rr;
        uint out_c = col_base + cc;
        if (out_r < R && out_c < M) {
            float v = Cs[rr][cc];
            if ((p.flags & MK_HAS_WEIGHT) != 0u) {
                v += mk_load(b_buf, p.b, p.bdtype, out_c);
            }
            if (p.kind == 1u) {
                v = glv_gelu(v);
            }
            ulong out_idx = p.y + ulong(out_r) * p.ys + out_c;
            if (p.kind == 2u) {
                y_buf[out_idx] += v;
            } else {
                y_buf[out_idx] = v;
            }
        }
    }
}

// Add bilinear 32x32 pos_embed (p.kind != 0: 1.5+ row-major ij; p.kind == 0: 1.0 xy swap).
// Grid: S * D threads.
kernel void mk_glv_add_pos(device float *h_buf [[buffer(0)]],
                           device const uchar *pos_buf [[buffer(1)]],
                           constant MK &p [[buffer(8)]],
                           uint gid [[thread_position_in_grid]]) {
    uint D = p.n;
    uint S = p.rows;
    uint r = gid / D;
    uint c = gid % D;
    if (r >= S) return;

    uint gh = p.heads;
    uint gw = p.kv_heads;
    uint side = p.m;
    // p.kind != 0: row-major ij order (Muse Glimmer 1.5+); else xy-swapped order (1.0).
    uint h_idx = (p.kind != 0u) ? (r / gw) : (r / gh);
    uint w_idx = (p.kind != 0u) ? (r % gw) : (r % gh);
    float h_grid = (p.kind != 0u)
        ? (float(h_idx) + 0.5f) * (float(side) / float(gh)) - 0.5f
        : (float(h_idx) + 0.5f) * (float(side) / float(gw)) - 0.5f;
    float w_grid = (p.kind != 0u)
        ? (float(w_idx) + 0.5f) * (float(side) / float(gw)) - 0.5f
        : (float(w_idx) + 0.5f) * (float(side) / float(gh)) - 0.5f;
    int h0 = int(floor(h_grid));
    int w0 = int(floor(w_grid));
    int h1 = h0 + 1;
    int w1 = w0 + 1;
    float dh = h_grid - float(h0);
    float dw = w_grid - float(w0);

    bool vh0 = (h0 >= 0 && h0 < int(side));
    bool vh1 = (h1 >= 0 && h1 < int(side));
    bool vw0 = (w0 >= 0 && w0 < int(side));
    bool vw1 = (w1 >= 0 && w1 < int(side));

    uint ch0 = uint(clamp(h0, 0, int(side) - 1));
    uint ch1 = uint(clamp(h1, 0, int(side) - 1));
    uint cw0 = uint(clamp(w0, 0, int(side) - 1));
    uint cw1 = uint(clamp(w1, 0, int(side) - 1));

    float sum = 0.0f;
    if (vh0 && vw0) sum += (1.0f - dh) * (1.0f - dw) * mk_load(pos_buf, p.w, p.dtype, ulong(ch0 * side + cw0) * D + c);
    if (vh0 && vw1) sum += (1.0f - dh) * dw * mk_load(pos_buf, p.w, p.dtype, ulong(ch0 * side + cw1) * D + c);
    if (vh1 && vw0) sum += dh * (1.0f - dw) * mk_load(pos_buf, p.w, p.dtype, ulong(ch1 * side + cw0) * D + c);
    if (vh1 && vw1) sum += dh * dw * mk_load(pos_buf, p.w, p.dtype, ulong(ch1 * side + cw1) * D + c);
    h_buf[p.x + ulong(r) * p.xs + c] += sum;
}

// General FP32 LayerNorm (with weight+bias when MK_HAS_WEIGHT is set).
// Grid: p.rows * 256 threads, threadgroup = 256.
kernel void mk_glv_layernorm(device const float *x_buf [[buffer(0)]],
                             device const uchar *w_buf [[buffer(1)]],
                             device const uchar *b_buf [[buffer(2)]],
                             device float *y_buf [[buffer(3)]],
                             constant MK &p [[buffer(8)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint lid [[thread_position_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows) return;
    threadgroup float partial[8];
    threadgroup float mean_s, inv_s;
    device const float *xr = x_buf + p.x + ulong(tgid) * p.xs;
    device float *yr = y_buf + p.y + ulong(tgid) * p.ys;
    uint n = p.n;
    float s = 0.0f;
    for (uint c = lid; c < n; c += 256u) s += xr[c];
    s = simd_sum(s);
    if (lane == 0u) partial[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) mean_s = v / float(n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = mean_s;
    float vs = 0.0f;
    for (uint c = lid; c < n; c += 256u) {
        float d = xr[c] - mean;
        vs += d * d;
    }
    vs = simd_sum(vs);
    if (lane == 0u) partial[simd] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / float(n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;
    for (uint c = lid; c < n; c += 256u) {
        float val = (xr[c] - mean) * inv;
        if ((p.flags & MK_HAS_WEIGHT) != 0u) {
            val = val * mk_load(w_buf, p.w, p.dtype, c) + mk_load(b_buf, p.b, p.bdtype, c);
        }
        yr[c] = val;
    }
}

// Reorder rows: dst[i, :] = src[map[i], :] (float, width p.n, p.rows rows).
kernel void mk_glv_gather_rows(device const float *src [[buffer(0)]],
                               device const uint *map_buf [[buffer(1)]],
                               device float *dst [[buffer(2)]],
                               constant MK &p [[buffer(8)]],
                               uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.n;
    if (gid >= total) return;
    uint r = gid / p.n;
    uint c = gid % p.n;
    uint sr = map_buf[r];
    dst[p.y + ulong(r) * p.ys + c] = src[p.x + ulong(sr) * p.xs + c];
}

// 1-indexed (col+1, row+1) 2D axial RoPE in-place on Q and K ([S, heads * hd], hd <= 128).
// freqs = cat(w*inv, h*inv, w*inv, h*inv), rotate_half: (-x[half:], x[:half]).
kernel void mk_glv_rope2d(device float *q_buf [[buffer(0)]],
                          device float *k_buf [[buffer(1)]],
                          device const uint *pos_ids [[buffer(2)]],
                          device const float *inv_freq [[buffer(3)]],
                          constant MK &p [[buffer(8)]],
                          uint gid [[thread_position_in_grid]]) {
    uint hd = p.dim;
    uint half_d = hd >> 1;
    uint quarter_d = hd >> 2;
    uint per_row = p.heads * half_d;
    uint total = p.rows * per_row;
    if (gid >= total) return;
    uint r = gid / per_row;
    uint rem = gid % per_row;
    uint h = rem / half_d;
    uint j = rem % half_d;
    float coord = (j < quarter_d) ? float(pos_ids[r * 2u + 0u]) : float(pos_ids[r * 2u + 1u]);
    float f = inv_freq[j % quarter_d];
    float angle = coord * f;
    float cs = metal::precise::cos(angle);
    float sn = metal::precise::sin(angle);
    ulong off = ulong(r) * p.xs + ulong(h) * hd;
    float q0 = q_buf[p.x + off + j];
    float q1 = q_buf[p.x + off + j + half_d];
    q_buf[p.x + off + j] = q0 * cs - q1 * sn;
    q_buf[p.x + off + j + half_d] = q1 * cs + q0 * sn;
    float k0 = k_buf[p.y + off + j];
    float k1 = k_buf[p.y + off + j + half_d];
    k_buf[p.y + off + j] = k0 * cs - k1 * sn;
    k_buf[p.y + off + j + half_d] = k1 * cs + k0 * sn;
}

// Bidirectional segmented attention (split points in seg_buf: seg_id[r] or [start, end] per row).
// Each threadgroup (128 threads = 4 simdgroups) handles one (query_row, head).
// seg_bounds[r*2 + 0] = lo, seg_bounds[r*2 + 1] = hi (exclusive).
kernel void mk_glv_attention(device const float *q_buf [[buffer(0)]],
                             device const float *k_buf [[buffer(1)]],
                             device const float *v_buf [[buffer(2)]],
                             device const uint *seg_bounds [[buffer(3)]],
                             device float *o_buf [[buffer(4)]],
                             constant MK &p [[buffer(8)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint H = p.heads;
    uint hd = p.dim;
    uint r = tgid / H;
    uint h = tgid % H;
    if (r >= p.rows) return;
    uint lo = seg_bounds[r * 2u + 0u];
    uint hi = seg_bounds[r * 2u + 1u];
    uint E = (hd + 31u) / 32u;
    float q[4], o[4];
    device const float *qp = q_buf + p.x + ulong(r) * p.xs + ulong(h) * hd;
    for (uint e = 0u; e < 4u; ++e) {
        uint d = lane + 32u * e;
        q[e] = (e < E && d < hd) ? p.scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = lo + simd; t < hi; t += 4u) {
        device const float *kp = k_buf + p.y + ulong(t) * p.xs + ulong(h) * hd;
        device const float *vp = v_buf + p.z + ulong(t) * p.xs + ulong(h) * hd;
        float dot = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < hd) dot += q[e] * kp[d];
        }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float beta = metal::precise::exp(dot - nm);
        l = l * alpha + beta;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            o[e] = o[e] * alpha + (d < hd ? beta * vp[d] : 0.0f);
        }
        m = nm;
    }
    threadgroup float maxes[4], sums[4], outs[4][128];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0u; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d < hd) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        device float *op = o_buf + p.pos + ulong(r) * p.xs + ulong(h) * hd;
        for (uint e = 0u; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < hd) {
                op[d] = (w0 * outs[0][d] + w1 * outs[1][d] + w2 * outs[2][d] + w3 * outs[3][d]) * inv_gs;
            }
        }
    }
}

// 2x2 pixel shuffle matching vision.py: (H/2, 2, W/2, 2, D) -> transpose(0,1,3,5,2,4) -> (n_vis, D*4).
// Grid: n_vis * (D * 4) threads.
kernel void mk_glv_pixel_shuffle(device const float *src [[buffer(0)]],
                                 device float *dst [[buffer(1)]],
                                 constant MK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint D = p.n;
    uint out_w = D * 4u;
    uint total = p.rows * out_w;
    if (gid >= total) return;
    uint vr = gid / out_w;
    uint vc = gid % out_w;
    uint gw = p.kv_heads;
    uint bw = gw >> 1;
    uint by = vr / bw;
    uint bx = vr % bw;
    uint d = vc >> 2;
    uint m = vc & 3u;
    uint my = m >> 1;
    uint mx = m & 1u;
    uint sr = (by * 2u + my) * gw + (bx * 2u + mx);
    dst[p.y + ulong(vr) * p.ys + vc] = src[p.x + ulong(sr) * p.xs + d];
}
