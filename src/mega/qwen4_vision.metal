// Native Metal kernels for Qwen4-35B-A3B Vision (27-layer ViT + 2D NeoX axial
// RoPE + bilinear 48x48 pos_embed + 2x2 spatial-merge GELU patch merger).
// Uses shared MK parameter block and mk_load / mk_load_bf16x4 / mk_bf16 helpers.

inline float4 q4v_load_bf16x4(device const uchar *buf, ulong byte_off, ulong elem_idx) {
    ulong addr = byte_off + elem_idx * 2ul;
    if ((addr & 3ul) == 0ul) {
        uint2 u = *(device const uint2 *)(buf + addr);
        return float4(
            as_type<float>((u.x & 0xFFFFu) << 16),
            as_type<float>(u.x & 0xFFFF0000u),
            as_type<float>((u.y & 0xFFFFu) << 16),
            as_type<float>(u.y & 0xFFFF0000u));
    }
    if ((addr & 1ul) == 0ul) {
        device const ushort *s = (device const ushort *)(buf + addr);
        return float4(
            as_type<float>(uint(s[0]) << 16),
            as_type<float>(uint(s[1]) << 16),
            as_type<float>(uint(s[2]) << 16),
            as_type<float>(uint(s[3]) << 16));
    }
    device const uchar *q = buf + addr;
    uint s0 = uint(q[0]) | (uint(q[1]) << 8);
    uint s1 = uint(q[2]) | (uint(q[3]) << 8);
    uint s2 = uint(q[4]) | (uint(q[5]) << 8);
    uint s3 = uint(q[6]) | (uint(q[7]) << 8);
    return float4(
        as_type<float>(s0 << 16),
        as_type<float>(s1 << 16),
        as_type<float>(s2 << 16),
        as_type<float>(s3 << 16));
}

inline float q4v_gelu_tanh(float x) {
    // clamp inner arg slightly below saturating range for metal::precise::tanh numerical safety
    float u = 0.79788456080286535588f * (x + 0.044715f * x * x * x);
    float t = (u > 10.0f) ? 1.0f : ((u < -10.0f) ? -1.0f : metal::precise::tanh(u));
    return 0.5f * x * (1.0f + t);
}

// ---- Pack BF16/F16/F32 weight buffer into 16-byte-aligned F16 -----------------
// p.w = src byte offset, p.y = dst half offset, p.rows = element count, p.dtype = src dtype.
kernel void mk_q4vis_bf16_to_f16(device const uchar *src [[buffer(0)]],
                                 device half *dst [[buffer(1)]],
                                 constant MK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    dst[p.y + gid] = half(mk_load(src, p.w, p.dtype, gid));
}

// ---- Add patch bias + bilinear (align_corners=True) 48x48 pos_embed in merge-block order ----
// Grid: S * D threads, where S = gh * gw, blocks_w = gw / merge.
// p.kind == 1 -> patch_proj is half; p.kind == 0 -> patch_proj is float.
// Output h_out is always float [S, D].
kernel void mk_q4vis_add_bias_pos(device const uchar *patch_proj_raw [[buffer(0)]],
                                  device const uchar *pos_buf [[buffer(1)]],
                                  device const uchar *bias_buf [[buffer(2)]],
                                  device float *out_buf [[buffer(3)]],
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
    uint merge = p.dim;
    uint blocks_w = gw / merge;
    uint m2 = merge * merge;

    uint sx = r % merge;
    uint sy = (r / merge) % merge;
    uint bx = (r / m2) % blocks_w;
    uint by = r / (m2 * blocks_w);
    uint py = by * merge + sy;
    uint px = bx * merge + sx;

    float sh = (gh > 1u) ? (float(py) * float(side - 1u) / float(gh - 1u)) : 0.0f;
    float sw = (gw > 1u) ? (float(px) * float(side - 1u) / float(gw - 1u)) : 0.0f;
    uint y0 = min(uint(floor(sh)), side - 1u);
    uint x0 = min(uint(floor(sw)), side - 1u);
    uint y1 = min(y0 + 1u, side - 1u);
    uint x1 = min(x0 + 1u, side - 1u);
    float wy = sh - float(y0);
    float wx = sw - float(x0);

    float p00 = mk_load(pos_buf, p.w, p.dtype, ulong(y0 * side + x0) * D + c);
    float p01 = mk_load(pos_buf, p.w, p.dtype, ulong(y0 * side + x1) * D + c);
    float p10 = mk_load(pos_buf, p.w, p.dtype, ulong(y1 * side + x0) * D + c);
    float p11 = mk_load(pos_buf, p.w, p.dtype, ulong(y1 * side + x1) * D + c);
    float pe = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);
    float b = (p.flags & MK_HAS_WEIGHT) ? mk_load(bias_buf, p.b, p.bdtype, c) : 0.0f;
    float proj_v = (p.kind == 1u)
        ? float(((device const half *)patch_proj_raw)[p.x + ulong(r) * p.xs + c])
        : ((device const float *)patch_proj_raw)[p.x + ulong(r) * p.xs + c];
    out_buf[p.y + ulong(r) * p.ys + c] = proj_v + b + pe;
}

// ---- Single-read register-cached LayerNorm for D = 1152 (288 threads/row) ----
// Grid: p.rows * 288 threads, threadgroup = 288 (9 simdgroups x 4 elems = 1152).
// p.kind == 1 -> writes half4 into y_raw; p.kind == 0 -> writes float4 into y_raw.
kernel void mk_q4vis_layernorm_1152(device const float *x_buf [[buffer(0)]],
                                    device const uchar *w_buf [[buffer(1)]],
                                    device const uchar *b_buf [[buffer(2)]],
                                    device uchar *y_raw [[buffer(3)]],
                                    constant MK &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows || p.n != 1152u) return;
    uint c = lid * 4u;
    device const float *xr = x_buf + p.x + ulong(tgid) * p.xs;

    float4 xv = *(device const float4 *)(xr + c);
    float s = simd_sum(xv.x + xv.y + xv.z + xv.w);
    threadgroup float partial[9];
    threadgroup float mean_s;
    threadgroup float inv_s;
    if (lane == 0u) partial[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = lane < 9u ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) mean_s = v / 1152.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = mean_s;

    float4 dv = xv - float4(mean);
    float vs = simd_sum(dot(dv, dv));
    if (lane == 0u) partial[simd] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v = lane < 9u ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) inv_s = metal::precise::rsqrt(v / 1152.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s;

    float4 gv = float4(mk_load(w_buf, p.w, p.dtype, c), mk_load(w_buf, p.w, p.dtype, c + 1u),
                       mk_load(w_buf, p.w, p.dtype, c + 2u), mk_load(w_buf, p.w, p.dtype, c + 3u));
    float4 bv = float4(mk_load(b_buf, p.b, p.bdtype, c), mk_load(b_buf, p.b, p.bdtype, c + 1u),
                       mk_load(b_buf, p.b, p.bdtype, c + 2u), mk_load(b_buf, p.b, p.bdtype, c + 3u));
    float4 out = dv * inv * gv + bv;
    if ((p.flags & MK_ROUND_OUT) != 0u) {
        out = float4(mk_bf16(out.x), mk_bf16(out.y), mk_bf16(out.z), mk_bf16(out.w));
    }
    if (p.kind == 1u) {
        device half *yh = (device half *)y_raw + p.y + ulong(tgid) * p.ys;
        *(device half4 *)(yh + c) = half4(out);
    } else {
        device float *yr = (device float *)y_raw + p.y + ulong(tgid) * p.ys;
        *(device float4 *)(yr + c) = out;
    }
}

// ---- High-throughput 64x64 coalesced half8 + hardware-transpose linear ----
// w_buf is 16-byte-aligned half [M, N] at half element offset p.w.
// (p.flags & 64u) != 0 -> x_raw is float (otherwise half at half offset p.x).
// p.kind == 0 -> writes half into y_raw at half offset p.y;
// p.kind == 1 -> writes float into y_raw at float offset p.y (supports act_a == 7 res_add, MK_ROUND_OUT).
// Grid: ceil(M/64) * ceil(rows/64) * 256 threads, threadgroup = 256.
kernel void mk_q4vis_linear_f16_64x64(device const uchar *x_raw [[buffer(0)]],
                                      device const half *w_buf [[buffer(1)]],
                                      device const uchar *b_buf [[buffer(2)]],
                                      device uchar *y_raw [[buffer(3)]],
                                      constant MK &p [[buffer(8)]],
                                      uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.m;
    uint N = p.n;
    uint R = p.rows;
    uint tiles_m = (M + 63u) / 64u;
    uint tm = tgid % tiles_m;
    uint tr = tgid / tiles_m;
    uint row_base = tr * 64u;
    uint col_base = tm * 64u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 1) * 16u;
    uint sg_c = (simd & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup half As[64][40];
    threadgroup half Bs[64][40];

    bool x_is_f32 = (p.flags & 64u) != 0u;
    bool full_k_n8 = (N % 8u == 0u);
    uint lr = lid >> 2;         // 0..63
    uint lk = (lid & 3u) << 3;  // 0, 8, 16, 24
    uint gr = row_base + lr;
    uint gm = col_base + lr;
    bool r_ok = (gr < R);
    bool m_ok = (gm < M);

    device const half *x_h = (device const half *)x_raw + p.x;
    device const float *x_f = (device const float *)x_raw + p.x;

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint gk = k0 + lk;
        if (full_k_n8) {
            if (r_ok && gk + 7u < N) {
                if (!x_is_f32) {
                    *(threadgroup uint4 *)(&As[lr][lk]) = *(device const uint4 *)(x_h + ulong(gr) * p.xs + gk);
                } else {
                    device const float *xp = x_f + ulong(gr) * p.xs + gk;
                    float4 f0 = *(device const float4 *)(xp);
                    float4 f1 = *(device const float4 *)(xp + 4u);
                    *(threadgroup half4 *)(&As[lr][lk + 0u]) = half4(f0);
                    *(threadgroup half4 *)(&As[lr][lk + 4u]) = half4(f1);
                }
            } else {
                *(threadgroup uint4 *)(&As[lr][lk]) = uint4(0u);
            }
            if (m_ok && gk + 7u < N) {
                *(threadgroup uint4 *)(&Bs[lr][lk]) = *(device const uint4 *)(w_buf + p.w + ulong(gm) * N + gk);
            } else {
                *(threadgroup uint4 *)(&Bs[lr][lk]) = uint4(0u);
            }
        } else {
            for (uint t = 0u; t < 8u; t++) {
                As[lr][lk + t] = (r_ok && gk + t < N)
                    ? (x_is_f32 ? half(x_f[ulong(gr) * p.xs + gk + t]) : x_h[ulong(gr) * p.xs + gk + t])
                    : half(0.0h);
                Bs[lr][lk + t] = (m_ok && gk + t < N) ? w_buf[p.w + ulong(gm) * N + gk + t] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_r + 0u][kk], 40);
            simdgroup_load(a1, &As[sg_r + 8u][kk], 40);
            simdgroup_load(b0, &Bs[sg_c + 0u][kk], 40, ulong2(0), true);
            simdgroup_load(b1, &Bs[sg_c + 8u][kk], 40, ulong2(0), true);
            simdgroup_load(b2, &Bs[sg_c + 16u][kk], 40, ulong2(0), true);
            simdgroup_load(b3, &Bs[sg_c + 24u][kk], 40, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint sm = (qid & 4u) + ((lane >> 1) & 3u);
    uint sn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    bool has_bias = (p.flags & MK_HAS_WEIGHT) != 0u;
    bool apply_gelu = (p.act_a == 4u);
    bool apply_gelu_tanh = (p.act_a == 6u);
    bool apply_res_add = (p.act_a == 7u);
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    bool out_f32 = (p.kind == 1u);

    for (uint j = 0u; j < 4u; j++) {
        uint gc0 = col_base + sg_c + j * 8u + sn;
        uint gc1 = gc0 + 1u;
        float b0 = (has_bias && gc0 < M) ? mk_load(b_buf, p.b, p.bdtype, gc0) : 0.0f;
        float b1 = (has_bias && gc1 < M) ? mk_load(b_buf, p.b, p.bdtype, gc1) : 0.0f;
        for (uint i = 0u; i < 2u; i++) {
            uint row_r = row_base + sg_r + i * 8u + sm;
            if (row_r >= R) continue;
            float v0 = acc[i][j].thread_elements()[0] + b0;
            float v1 = acc[i][j].thread_elements()[1] + b1;
            if (apply_gelu) {
                v0 = mk_gelu(v0);
                v1 = mk_gelu(v1);
            } else if (apply_gelu_tanh) {
                v0 = q4v_gelu_tanh(v0);
                v1 = q4v_gelu_tanh(v1);
            }
            ulong base_y = p.y + ulong(row_r) * p.ys;
            if (!out_f32) {
                device half *y_h = (device half *)y_raw;
                if (gc1 < M) {
                    *(device half2 *)(y_h + base_y + gc0) = half2(half(v0), half(v1));
                } else if (gc0 < M) {
                    y_h[base_y + gc0] = half(v0);
                }
            } else {
                device float *y_f = (device float *)y_raw;
                if (gc0 < M) {
                    if (apply_res_add) v0 = y_f[base_y + gc0] + v0;
                    if (round_out) v0 = mk_bf16(v0);
                    y_f[base_y + gc0] = v0;
                }
                if (gc1 < M) {
                    if (apply_res_add) v1 = y_f[base_y + gc1] + v1;
                    if (round_out) v1 = mk_bf16(v1);
                    y_f[base_y + gc1] = v1;
                }
            }
        }
    }
}

kernel void mk_q4vis_linear_f16_64x128(device const uchar *x_raw [[buffer(0)]],
                                       device const half *w_buf [[buffer(1)]],
                                       device const uchar *b_buf [[buffer(2)]],
                                       device uchar *y_raw [[buffer(3)]],
                                       constant MK &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint lid [[thread_position_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[64][40];
    threadgroup half Bs[128][40];

    uint M = p.m;
    uint N = p.n;
    uint R = p.rows;
    uint tiles_m = (M + 127u) / 128u;
    uint tiles_r = (R + 63u) / 64u;
    uint group_r = 8u;
    uint tiles_per_band = group_r * tiles_m;
    uint band = tgid / tiles_per_band;
    uint first_tr = band * group_r;
    if (first_tr >= tiles_r) return;
    uint band_r = min(group_r, tiles_r - first_tr);
    uint rem = tgid % tiles_per_band;
    uint tm = rem / band_r;
    uint tr = first_tr + (rem % band_r);
    uint row_base = tr * 64u;
    uint col_base = tm * 128u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 2) * 32u;
    uint sg_c = (simd & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool x_is_f32 = (p.flags & 64u) != 0u;
    bool full_k_n8 = (N % 8u == 0u);
    uint ar = lid >> 2;         // 0..63
    uint ak = (lid & 3u) << 3;  // 0, 8, 16, 24
    uint gr = row_base + ar;
    bool r_ok = (gr < R);

    device const half *x_row_h = (device const half *)x_raw + p.x + ulong(gr) * p.xs;
    device const float *x_row_f = (device const float *)x_raw + p.x + ulong(gr) * p.xs;
    bool m_ok[2] = { (col_base + ar) < M, (col_base + 64u + ar) < M };
    device const half *w_rows[2] = {
        w_buf + p.w + ulong(col_base + ar) * N,
        w_buf + p.w + ulong(col_base + 64u + ar) * N
    };

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        uint gk = k0 + ak;
        if (full_k_n8) {
            if (r_ok && gk + 7u < N) {
                if (!x_is_f32) {
                    *(threadgroup uint4 *)(&As[ar][ak]) = *(device const uint4 *)(x_row_h + gk);
                } else {
                    device const float *xp = x_row_f + gk;
                    float4 f0 = *(device const float4 *)(xp);
                    float4 f1 = *(device const float4 *)(xp + 4u);
                    *(threadgroup half4 *)(&As[ar][ak + 0u]) = half4(f0);
                    *(threadgroup half4 *)(&As[ar][ak + 4u]) = half4(f1);
                }
            } else {
                *(threadgroup uint4 *)(&As[ar][ak]) = uint4(0u);
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                if (m_ok[s] && gk + 7u < N) {
                    *(threadgroup uint4 *)(&Bs[br][ak]) = *(device const uint4 *)(w_rows[s] + gk);
                } else {
                    *(threadgroup uint4 *)(&Bs[br][ak]) = uint4(0u);
                }
            }
        } else {
            for (uint t = 0u; t < 8u; t++) {
                As[ar][ak + t] = (r_ok && gk + t < N)
                    ? (x_is_f32 ? half(x_row_f[gk + t]) : x_row_h[gk + t])
                    : half(0.0h);
            }
            #pragma unroll
            for (uint s = 0u; s < 2u; s++) {
                uint br = s * 64u + ar;
                for (uint t = 0u; t < 8u; t++) {
                    Bs[br][ak + t] = (m_ok[s] && gk + t < N) ? w_rows[s][gk + t] : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], &As[sg_r + i * 8u][kk], 40);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], &Bs[sg_c + j * 8u][kk], 40, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint sm = (qid & 4u) + ((lane >> 1) & 3u);
    uint sn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    bool has_bias = (p.flags & MK_HAS_WEIGHT) != 0u;
    bool apply_gelu = (p.act_a == 4u);
    bool apply_gelu_tanh = (p.act_a == 6u);
    bool apply_res_add = (p.act_a == 7u);
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    bool out_f32 = (p.kind == 1u);

    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        uint gc0 = col_base + sg_c + j * 8u + sn;
        uint gc1 = gc0 + 1u;
        float b0 = (has_bias && gc0 < M) ? mk_load(b_buf, p.b, p.bdtype, gc0) : 0.0f;
        float b1 = (has_bias && gc1 < M) ? mk_load(b_buf, p.b, p.bdtype, gc1) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
            uint row_r = row_base + sg_r + i * 8u + sm;
            if (row_r >= R) continue;
            float v0 = acc[i][j].thread_elements()[0] + b0;
            float v1 = acc[i][j].thread_elements()[1] + b1;
            if (apply_gelu) {
                v0 = mk_gelu(v0);
                v1 = mk_gelu(v1);
            } else if (apply_gelu_tanh) {
                v0 = q4v_gelu_tanh(v0);
                v1 = q4v_gelu_tanh(v1);
            }
            ulong base_y = p.y + ulong(row_r) * p.ys;
            if (!out_f32) {
                device half *y_h = (device half *)y_raw;
                if (gc1 < M) {
                    *(device half2 *)(y_h + base_y + gc0) = half2(half(v0), half(v1));
                } else if (gc0 < M) {
                    y_h[base_y + gc0] = half(v0);
                }
            } else {
                device float *y_f = (device float *)y_raw;
                if (gc0 < M) {
                    if (apply_res_add) v0 = y_f[base_y + gc0] + v0;
                    if (round_out) v0 = mk_bf16(v0);
                    y_f[base_y + gc0] = v0;
                }
                if (gc1 < M) {
                    if (apply_res_add) v1 = y_f[base_y + gc1] + v1;
                    if (round_out) v1 = mk_bf16(v1);
                    y_f[base_y + gc1] = v1;
                }
            }
        }
    }
}

// ---- High-throughput 64x64 FP16-input FP32-accum simdgroup_matrix linear ----
// Supports bias (MK_HAS_WEIGHT), exact GELU (act_a == 4), gelu_pytorch_tanh (act_a == 6),
// and plain residual add y += v + bias (act_a == 7).
// Grid: ceil(M/64) * ceil(rows/64) * 256 threads, threadgroup = 256.
kernel void mk_q4vis_linear_h64x64(device const float *x_buf [[buffer(0)]],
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
    uint tiles_m = (M + 63u) / 64u;
    uint tm = tgid % tiles_m;
    uint tr = tgid / tiles_m;
    uint row_base = tr * 64u;
    uint col_base = tm * 64u;
    if (row_base >= R || col_base >= M) return;

    uint sg_r = (simd >> 1) * 16u;
    uint sg_c = (simd & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup half As[64][40];
    threadgroup half Bs[32][72];

    bool is_bf16 = (p.dtype == 2u);
    bool x_vec4 = (p.xs % 4u == 0u) && (p.x % 4u == 0u);
    bool w_vec4 = is_bf16 && (N % 4u == 0u);

    for (uint k0 = 0u; k0 < N; k0 += 32u) {
        for (uint v = lid; v < 512u; v += 256u) {
            uint lr = v >> 3;
            uint lk = (v & 7u) << 2;
            uint gr = row_base + lr;
            uint gk = k0 + lk;

            float4 xv = float4(0.0f);
            if (gr < R) {
                if (x_vec4 && gk + 3u < N) {
                    xv = *(device const float4 *)(x_buf + p.x + ulong(gr) * p.xs + gk);
                } else {
                    if (gk + 0u < N) xv.x = x_buf[p.x + ulong(gr) * p.xs + gk + 0u];
                    if (gk + 1u < N) xv.y = x_buf[p.x + ulong(gr) * p.xs + gk + 1u];
                    if (gk + 2u < N) xv.z = x_buf[p.x + ulong(gr) * p.xs + gk + 2u];
                    if (gk + 3u < N) xv.w = x_buf[p.x + ulong(gr) * p.xs + gk + 3u];
                }
            }
            *(threadgroup half4 *)(&As[lr][lk]) = half4(xv);

            uint gm = col_base + lr;
            float4 wv = float4(0.0f);
            if (gm < M) {
                if (w_vec4 && gk + 3u < N) {
                    wv = q4v_load_bf16x4(w_buf, p.w, ulong(gm) * N + gk);
                } else {
                    if (gk + 0u < N) wv.x = mk_load(w_buf, p.w, p.dtype, ulong(gm) * N + gk + 0u);
                    if (gk + 1u < N) wv.y = mk_load(w_buf, p.w, p.dtype, ulong(gm) * N + gk + 1u);
                    if (gk + 2u < N) wv.z = mk_load(w_buf, p.w, p.dtype, ulong(gm) * N + gk + 2u);
                    if (gk + 3u < N) wv.w = mk_load(w_buf, p.w, p.dtype, ulong(gm) * N + gk + 3u);
                }
            }
            half4 wh = half4(wv);
            Bs[lk + 0u][lr] = wh.x;
            Bs[lk + 1u][lr] = wh.y;
            Bs[lk + 2u][lr] = wh.z;
            Bs[lk + 3u][lr] = wh.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_r + 0u][kk], 40);
            simdgroup_load(a1, &As[sg_r + 8u][kk], 40);
            simdgroup_load(b0, &Bs[kk][sg_c + 0u], 72);
            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 72);
            simdgroup_load(b2, &Bs[kk][sg_c + 16u], 72);
            simdgroup_load(b3, &Bs[kk][sg_c + 24u], 72);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint sm = (qid & 4u) + ((lane >> 1) & 3u);
    uint sn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    bool has_bias = (p.flags & MK_HAS_WEIGHT) != 0u;
    bool apply_gelu = (p.act_a == 4u);
    bool apply_gelu_tanh = (p.act_a == 6u);
    bool apply_res_add = (p.act_a == 7u);
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    for (uint j = 0u; j < 4u; j++) {
        uint gc0 = col_base + sg_c + j * 8u + sn;
        uint gc1 = gc0 + 1u;
        float b0 = (has_bias && gc0 < M) ? mk_load(b_buf, p.b, p.bdtype, gc0) : 0.0f;
        float b1 = (has_bias && gc1 < M) ? mk_load(b_buf, p.b, p.bdtype, gc1) : 0.0f;
        for (uint i = 0u; i < 2u; i++) {
            uint gr = row_base + sg_r + i * 8u + sm;
            if (gr >= R) continue;
            float v0 = acc[i][j].thread_elements()[0] + b0;
            float v1 = acc[i][j].thread_elements()[1] + b1;
            if (apply_gelu) {
                v0 = mk_gelu(v0);
                v1 = mk_gelu(v1);
            } else if (apply_gelu_tanh) {
                v0 = q4v_gelu_tanh(v0);
                v1 = q4v_gelu_tanh(v1);
            }
            ulong base_y = p.y + ulong(gr) * p.ys;
            if (gc0 < M) {
                if (apply_res_add) v0 = y_buf[base_y + gc0] + v0;
                if (round_out) v0 = mk_bf16(v0);
                y_buf[base_y + gc0] = v0;
            }
            if (gc1 < M) {
                if (apply_res_add) v1 = y_buf[base_y + gc1] + v1;
                if (round_out) v1 = mk_bf16(v1);
                y_buf[base_y + gc1] = v1;
            }
        }
    }
}

// ---- Split interleaved/fused QKV [S, 3*D] + apply NeoX 2D axial RoPE into head-major [H, S, hd] ----
// In PyTorch Conv/Linear QKV [S, 3*H*hd]: qkv[r, h, 0..hd-1] = Q, [r, h, hd..2*hd-1]? Wait: check checkpoint!
// Wait: qkv linear weight [3*D, D] in Qwen3.5/Qwen4 outputs Q[D] || K[D] || V[D]? Or [H, 3, hd]?
// Handled via p.kind: p.kind == 0 -> [S, 3, D] (Q=0..D, K=D..2D, V=2D..3D); p.kind == 1 -> [S, H, 3, hd]!
// rope_tbl layout: [gh + gw, hd/4, 2] floats (0..gh-1 = py, gh..gh+gw-1 = px).
// Half-split NeoX: 0..hd/4-1 uses py, hd/4..hd/2-1 uses px, pairs (d, d + hd/2).
// Grid: S * H * (hd / 2) threads.
kernel void mk_q4vis_rope_split_qkv(device const uchar *qkv_raw [[buffer(0)]],
                                    device uchar *q_raw [[buffer(1)]],
                                    device uchar *k_raw [[buffer(2)]],
                                    device uchar *v_raw [[buffer(3)]],
                                    device const float *rope_tbl [[buffer(4)]],
                                    constant MK &p [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]]) {
    uint hd = p.dim;
    uint half_hd = hd / 2u;
    uint axis_pairs = hd / 4u;
    uint H = p.heads;
    uint D = H * hd;
    uint per_row = H * half_hd;
    uint r = gid / per_row;
    if (r >= p.rows) return;
    uint rem = gid % per_row;
    uint h = rem / half_hd;
    uint d = rem % half_hd;

    uint gh = p.window;
    uint gw = p.capacity;
    uint merge = p.taps;
    uint blocks_w = gw / merge;
    uint m2 = merge * merge;
    uint sx = r % merge;
    uint sy = (r / merge) % merge;
    uint bx = (r / m2) % blocks_w;
    uint by = r / (m2 * blocks_w);
    uint py = by * merge + sy;
    uint px = bx * merge + sx;

    bool is_w = (d >= axis_pairs);
    uint k_idx = is_w ? (d - axis_pairs) : d;
    uint tbl_row = is_w ? (gh + px) : py;
    uint tbl_off = (tbl_row * axis_pairs + k_idx) * 2u;
    float cs = rope_tbl[tbl_off];
    float sn = rope_tbl[tbl_off + 1u];

    bool in_half = (p.flags & 64u) != 0u;
    ulong hm_off = ulong(h) * (ulong(p.rows) * hd) + ulong(r) * hd;
    float qa, qb, ka, kb, va, vb;
    if (in_half) {
        device const half *row = (device const half *)qkv_raw + p.x + ulong(r) * p.xs;
        device const half *q_in = (p.kind == 0u) ? (row + ulong(h) * hd) : (row + ulong(h) * (3u * hd));
        device const half *k_in = (p.kind == 0u) ? (row + D + ulong(h) * hd) : (row + ulong(h) * (3u * hd) + hd);
        device const half *v_in = (p.kind == 0u) ? (row + 2ul * D + ulong(h) * hd) : (row + ulong(h) * (3u * hd) + 2u * hd);
        qa = float(q_in[d]); qb = float(q_in[d + half_hd]);
        ka = float(k_in[d]); kb = float(k_in[d + half_hd]);
        va = float(v_in[d]); vb = float(v_in[d + half_hd]);
    } else {
        device const float *row = (device const float *)qkv_raw + p.x + ulong(r) * p.xs;
        device const float *q_in = (p.kind == 0u) ? (row + ulong(h) * hd) : (row + ulong(h) * (3u * hd));
        device const float *k_in = (p.kind == 0u) ? (row + D + ulong(h) * hd) : (row + ulong(h) * (3u * hd) + hd);
        device const float *v_in = (p.kind == 0u) ? (row + 2ul * D + ulong(h) * hd) : (row + ulong(h) * (3u * hd) + 2u * hd);
        qa = q_in[d]; qb = q_in[d + half_hd];
        ka = k_in[d]; kb = k_in[d + half_hd];
        va = v_in[d]; vb = v_in[d + half_hd];
    }

    float rq0 = qa * cs - qb * sn;
    float rq1 = qb * cs + qa * sn;
    float rk0 = ka * cs - kb * sn;
    float rk1 = kb * cs + ka * sn;

    if ((p.flags & 128u) != 0u) {
        device half *qh = (device half *)q_raw + p.y + hm_off;
        device half *kh = (device half *)k_raw + p.z + hm_off;
        device half *vh = (device half *)v_raw + p.pos + hm_off;
        qh[d] = half(rq0); qh[d + half_hd] = half(rq1);
        kh[d] = half(rk0); kh[d + half_hd] = half(rk1);
        vh[d] = half(va);  vh[d + half_hd] = half(vb);
    } else {
        device float *qf = (device float *)q_raw + p.y + hm_off;
        device float *kf = (device float *)k_raw + p.z + hm_off;
        device float *vf = (device float *)v_raw + p.pos + hm_off;
        qf[d] = rq0; qf[d + half_hd] = rq1;
        kf[d] = rk0; kf[d + half_hd] = rk1;
        vf[d] = va;  vf[d + half_hd] = vb;
    }
}

// ---- Scalar reference head-major bidirectional self-attention (output [S, D]) ----
kernel void mk_q4vis_attention_ref(device const float *q_hm [[buffer(0)]],
                                   device const float *k_hm [[buffer(1)]],
                                   device const float *v_hm [[buffer(2)]],
                                   device float *out_buf [[buffer(3)]],
                                   constant MK &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint task = gid / 32u;
    uint S = p.rows;
    if (task >= S * p.heads) return;
    uint r = task / p.heads;
    uint h = task % p.heads;
    uint hd = p.dim;
    ulong h_stride = ulong(S) * hd;
    device const float *qr = q_hm + p.x + ulong(h) * h_stride + ulong(r) * hd;

    float q_reg[3] = { 0.0f, 0.0f, 0.0f };
    float o_reg[3] = { 0.0f, 0.0f, 0.0f };
    uint iters = (hd + 31u) / 32u;
    for (uint u = 0u; u < iters; u++) {
        uint d = lane + u * 32u;
        if (d < hd) q_reg[u] = qr[d];
    }

    float m = -INFINITY;
    float l_sum = 0.0f;
    for (uint j = 0u; j < S; j++) {
        device const float *kj = k_hm + p.y + ulong(h) * h_stride + ulong(j) * hd;
        float dot = 0.0f;
        for (uint u = 0u; u < iters; u++) {
            uint d = lane + u * 32u;
            if (d < hd) dot += q_reg[u] * kj[d];
        }
        dot = simd_sum(dot) * p.scale;

        float m_new = max(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - m_new);
        float w = metal::precise::exp(dot - m_new);
        l_sum = l_sum * alpha + w;
        m = m_new;

        device const float *vj = v_hm + p.z + ulong(h) * h_stride + ulong(j) * hd;
        for (uint u = 0u; u < iters; u++) {
            uint d = lane + u * 32u;
            if (d < hd) o_reg[u] = o_reg[u] * alpha + w * vj[d];
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *orow = out_buf + p.pos + ulong(r) * p.window + ulong(h) * hd;
    for (uint u = 0u; u < iters; u++) {
        uint d = lane + u * 32u;
        if (d < hd) orow[d] = o_reg[u] * inv_l;
    }
}

// ---- FlashAttention tiled FP16-MMA / FP32-accum bidirectional MHA (D = 72) ----
// Head-major inputs Q, K, V [H, S, 72]; output [S, H * 72].
// BQ = 32, BK = 32, D = 72, 128 threads = 4 simdgroups (8 Q rows/sg).
// Grid: ceil(S/32) * H * 128 threads, threadgroup = 128.
kernel void mk_q4vis_attention_flash72(device const float *q_hm [[buffer(0)]],
                                       device const float *k_hm [[buffer(1)]],
                                       device const float *v_hm [[buffer(2)]],
                                       device float *out_buf [[buffer(3)]],
                                       constant MK &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint lid [[thread_position_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.rows;
    if (p.dim != 72u) return;
    uint q_blocks = (S + 31u) / 32u;
    uint qb = tgid % q_blocks;
    uint h = tgid / q_blocks;
    if (h >= p.heads) return;

    uint q_base = qb * 32u;
    ulong h_off = ulong(h) * (ulong(S) * 72u);
    uint sg_q = simd * 8u;

    threadgroup half K_smem[72][36];
    threadgroup half V_smem[32][76];
    threadgroup float S_smem[32][36];
    threadgroup float D_smem[4][8][8];

    // 32 * 72 = 2304 floats = 576 float4 loads.
    for (uint v = lid; v < 576u; v += 128u) {
        uint lr = v / 18u;
        uint ld = (v % 18u) * 4u;
        uint gr = q_base + lr;
        float4 qv = (gr < S)
            ? *(device const float4 *)(q_hm + p.x + h_off + ulong(gr) * 72u + ld)
            : float4(0.0f);
        *(threadgroup half4 *)(&V_smem[lr][ld]) = half4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 Q_frag[9];
    simdgroup_float8x8 O_frag[9];
    for (uint db = 0u; db < 9u; db++) {
        simdgroup_load(Q_frag[db], &V_smem[sg_q][db * 8u], 76);
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; r++) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const float scale_log2e = p.scale * 1.44269504088896340736f;

    for (uint k_base = 0u; k_base < S; k_base += 32u) {
        for (uint v = lid; v < 576u; v += 128u) {
            uint lr = v / 18u;
            uint ld = (v % 18u) * 4u;
            uint gk = k_base + lr;
            if (gk < S) {
                half4 kh = half4(*(device const float4 *)(k_hm + p.y + h_off + ulong(gk) * 72u + ld));
                K_smem[ld + 0u][lr] = kh.x;
                K_smem[ld + 1u][lr] = kh.y;
                K_smem[ld + 2u][lr] = kh.z;
                K_smem[ld + 3u][lr] = kh.w;
                *(threadgroup half4 *)(&V_smem[lr][ld]) = half4(*(device const float4 *)(v_hm + p.z + h_off + ulong(gk) * 72u + ld));
            } else {
                K_smem[ld + 0u][lr] = half(0.0h);
                K_smem[ld + 1u][lr] = half(0.0h);
                K_smem[ld + 2u][lr] = half(0.0h);
                K_smem[ld + 3u][lr] = half(0.0h);
                *(threadgroup half4 *)(&V_smem[lr][ld]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_frag[4];
        for (uint kb = 0u; kb < 4u; kb++) {
            S_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint db = 0u; db < 9u; db++) {
            for (uint kb = 0u; kb < 4u; kb++) {
                simdgroup_half8x8 k_m;
                simdgroup_load(k_m, &K_smem[db * 8u][kb * 8u], 36);
                simdgroup_multiply_accumulate(S_frag[kb], Q_frag[db], k_m, S_frag[kb]);
            }
        }
        for (uint kb = 0u; kb < 4u; kb++) {
            simdgroup_store(S_frag[kb], &S_smem[sg_q][kb * 8u], 36);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_k = (k_base + lane) < S;
        float s_row[8];
        for (uint r = 0u; r < 8u; r++) {
            s_row[r] = valid_k ? (S_smem[sg_q + r][lane] * scale_log2e) : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *P_sg = (threadgroup half *)(&S_smem[sg_q][0]);
        float alpha_row[8];
        bool need_rescale = false;
        for (uint r = 0u; r < 8u; r++) {
            float s_log2 = s_row[r];
            float bmax = simd_max(s_log2);
            float m_old = m_row[r];
            float m_new = max(m_old, bmax);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::fast::exp2(m_old - m_new);
            float pv = valid_k ? metal::fast::exp2(s_log2 - m_new) : 0.0f;
            float bsum = simd_sum(pv);
            l_row[r] = l_row[r] * alpha + bsum;
            m_row[r] = m_new;
            alpha_row[r] = alpha;
            if (k_base > 0u && alpha != 1.0f) need_rescale = true;
            P_sg[r * 36u + lane] = half(pv);
        }

        if (need_rescale) {
            uint r0 = lane >> 3;
            uint c0 = lane & 7u;
            D_smem[simd][r0][c0] = (r0 == c0) ? alpha_row[r0] : 0.0f;
            uint r1 = (lane + 32u) >> 3;
            uint c1 = (lane + 32u) & 7u;
            D_smem[simd][r1][c1] = (r1 == c1) ? alpha_row[r1] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 d_mat;
            simdgroup_load(d_mat, &D_smem[simd][0][0], 8);
            for (uint db = 0u; db < 9u; db++) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, d_mat, O_frag[db]);
                O_frag[db] = tmp;
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint kb = 0u; kb < 4u; kb++) {
            simdgroup_half8x8 p_m;
            simdgroup_load(p_m, &P_sg[kb * 8u], 36);
            for (uint db = 0u; db < 9u; db++) {
                simdgroup_half8x8 v_m;
                simdgroup_load(v_m, &V_smem[kb * 8u][db * 8u], 76);
                simdgroup_multiply_accumulate(O_frag[db], p_m, v_m, O_frag[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalization and coalesced float4 store into [S, H * 72].
    {
        uint r0 = lane >> 3;
        uint c0 = lane & 7u;
        D_smem[simd][r0][c0] = (r0 == c0) ? (l_row[r0] > 0.0f ? 1.0f / l_row[r0] : 0.0f) : 0.0f;
        uint r1 = (lane + 32u) >> 3;
        uint c1 = (lane + 32u) & 7u;
        D_smem[simd][r1][c1] = (r1 == c1) ? (l_row[r1] > 0.0f ? 1.0f / l_row[r1] : 0.0f) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 inv_mat;
        simdgroup_load(inv_mat, &D_smem[simd][0][0], 8);

        for (uint pass = 0u; pass < 3u; pass++) {
            uint db_start = pass * 4u;
            uint db_cnt = min(4u, 9u - db_start);
            for (uint db = 0u; db < db_cnt; db++) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, inv_mat, O_frag[db_start + db]);
                simdgroup_store(tmp, &S_smem[sg_q][db * 8u], 36);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_vec4 = db_cnt * 2u; // 8 or 2 float4s per row
            uint total_vec4 = 32u * n_vec4;
            for (uint v = lid; v < total_vec4; v += 128u) {
                uint lr = v / n_vec4;
                uint ld = (v % n_vec4) * 4u;
                uint gr = q_base + lr;
                if (gr < S) {
                    float4 ov = float4(S_smem[lr][ld + 0u], S_smem[lr][ld + 1u], S_smem[lr][ld + 2u], S_smem[lr][ld + 3u]);
                    *(device float4 *)(out_buf + p.pos + ulong(gr) * p.window + ulong(h) * 72u + db_start * 8u + ld) = ov;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Register-softmax BQ=64 BK=32 FP16 FlashAttention (D = 72) ------------
// Head-major half inputs Q, K, V [H, S, 72]; half output [S, H * 72].
// 256 threads = 8 simdgroups (8 Q rows/sg, Q cached in registers, zero S_smem/D_smem).
// Grid: ceil(S/64) * H * 256 threads, threadgroup = 256.
kernel void mk_q4vis_attention_flash72_h(device const half *q_hm [[buffer(0)]],
                                         device const half *k_hm [[buffer(1)]],
                                         device const half *v_hm [[buffer(2)]],
                                         device half *att_out [[buffer(3)]],
                                         constant MK &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint lid [[thread_position_in_threadgroup]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.rows;
    if (p.dim != 72u) return;
    uint q_blocks = (S + 63u) / 64u;
    uint qb = tgid % q_blocks;
    uint h = tgid / q_blocks;
    if (h >= p.heads) return;

    uint q_base = qb * 64u;
    ulong h_off = ulong(h) * (ulong(S) * 72u);

    uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    uint fn = ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u;
    uint gr = q_base + simd * 8u + fm;
    bool row_ok = (gr < S);

    simdgroup_half8x8 Q_frag[9];
    simdgroup_float8x8 O_frag[9];
    if (row_ok) {
        device const half *qp = q_hm + p.x + h_off + ulong(gr) * 72u + fn;
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            half2 qv = *(device const half2 *)(qp + db * 8u);
            Q_frag[db].thread_elements()[0] = qv.x;
            Q_frag[db].thread_elements()[1] = qv.y;
        }
    } else {
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            Q_frag[db].thread_elements()[0] = half(0.0h);
            Q_frag[db].thread_elements()[1] = half(0.0h);
        }
    }
    #pragma unroll
    for (uint db = 0u; db < 9u; db++) {
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup half Ks[32][76];
    threadgroup half Vs[32][76];

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    const float scale_log2e = p.scale * 1.44269504088896340736f;

    for (uint k_base = 0u; k_base < S; k_base += 32u) {
        for (uint v = lid; v < 576u; v += 256u) {
            uint lr = v / 18u;
            uint ld = (v % 18u) * 4u;
            uint gk = k_base + lr;
            if (gk < S) {
                *(threadgroup uint2 *)(&Ks[lr][ld]) = *(device const uint2 *)(k_hm + p.y + h_off + ulong(gk) * 72u + ld);
                *(threadgroup uint2 *)(&Vs[lr][ld]) = *(device const uint2 *)(v_hm + p.z + h_off + ulong(gk) * 72u + ld);
            } else {
                *(threadgroup uint2 *)(&Ks[lr][ld]) = uint2(0u);
                *(threadgroup uint2 *)(&Vs[lr][ld]) = uint2(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            S_frag[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint db = 0u; db < 9u; db++) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &Ks[kb * 8u][db * 8u], 76, ulong2(0), true);
                simdgroup_multiply_accumulate(S_frag[kb], Q_frag[db], k_frag, S_frag[kb]);
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float s = (row_ok && k_idx < S) ? (S_frag[kb].thread_elements()[e] * scale_log2e) : -INFINITY;
                S_frag[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = (row_max == -INFINITY) ? 0.0f : metal::fast::exp2(row_max - new_max);

        float tile_sum = 0.0f;
        simdgroup_half8x8 P_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float pv = (row_ok && k_idx < S) ? metal::fast::exp2(S_frag[kb].thread_elements()[e] - new_max) : 0.0f;
                P_frag[kb].thread_elements()[e] = half(pv);
                tile_sum += pv;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            O_frag[db].thread_elements()[0] *= factor;
            O_frag[db].thread_elements()[1] *= factor;
            #pragma unroll
            for (uint kb = 0u; kb < 4u; kb++) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &Vs[kb * 8u][db * 8u], 76);
                simdgroup_multiply_accumulate(O_frag[db], P_frag[kb], v_frag, O_frag[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
        device half *op = att_out + p.pos + ulong(gr) * p.window + ulong(h) * 72u;
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            *(device half2 *)(op + db * 8u + fn) = half2(
                half(O_frag[db].thread_elements()[0] * inv_sum),
                half(O_frag[db].thread_elements()[1] * inv_sum));
        }
    }
}

// ---- Register-softmax BQ=32 BK=32 4-SG half-score FlashAttention (D = 72) ----
// 128 threads = 4 simdgroups (2x TG occupancy), pre-scaled half Q_frag, simdgroup_half8x8 S_frag & simdgroup_float8x8 O_frag,
// 16-byte coalesced uint4 loads into Ks/Vs[32][80], precomputed tile load coords.
// Grid: ceil(S/32) * H * 128 threads, threadgroup = 128.
inline void q4v_load_kv32_tile(threadgroup half (*Ks)[80],
                               threadgroup half (*Vs)[80],
                               device const half *k_base_ptr,
                               device const half *v_base_ptr,
                               uint k_base,
                               uint S,
                               uint lr,
                               uint ld) {
    uint gk = k_base + lr;
    if (gk < S) {
        ulong off = ulong(gk) * 72u + ld;
        *(threadgroup uint4 *)(&Ks[lr][ld]) = *(device const uint4 *)(k_base_ptr + off);
        *(threadgroup uint4 *)(&Vs[lr][ld]) = *(device const uint4 *)(v_base_ptr + off);
    } else {
        *(threadgroup uint4 *)(&Ks[lr][ld]) = uint4(0u);
        *(threadgroup uint4 *)(&Vs[lr][ld]) = uint4(0u);
    }
}

kernel void mk_q4vis_attention_flash72_h32(device const half *q_hm [[buffer(0)]],
                                           device const half *k_hm [[buffer(1)]],
                                           device const half *v_hm [[buffer(2)]],
                                           device half *att_out [[buffer(3)]],
                                           constant MK &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]],
                                           uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    uint S = p.rows;
    if (p.dim != 72u) return;
    uint q_blocks = (S + 31u) / 32u;
    uint qb = tgid % q_blocks;
    uint h = tgid / q_blocks;
    if (h >= p.heads) return;

    uint q_base = qb * 32u;
    ulong h_off = ulong(h) * (ulong(S) * 72u);
    device const half *k_base_ptr = k_hm + p.y + h_off;
    device const half *v_base_ptr = v_hm + p.z + h_off;

    uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    uint fn = ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u;
    uint gr = q_base + simd * 8u + fm;
    bool row_ok = (gr < S);

    simdgroup_half8x8 Q_frag[9];
    simdgroup_float8x8 O_frag[9];
    const half scale_log2e_h = half(p.scale * 1.44269504088896340736f);
    if (row_ok) {
        device const half *qp = q_hm + p.x + h_off + ulong(gr) * 72u + fn;
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            half2 qv = *(device const half2 *)(qp + db * 8u) * scale_log2e_h;
            Q_frag[db].thread_elements()[0] = qv.x;
            Q_frag[db].thread_elements()[1] = qv.y;
        }
    } else {
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            Q_frag[db].thread_elements()[0] = half(0.0h);
            Q_frag[db].thread_elements()[1] = half(0.0h);
        }
    }
    #pragma unroll
    for (uint db = 0u; db < 9u; db++) {
        O_frag[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint v0 = lid;
    uint v1 = lid + 128u;
    uint v2 = lid + 256u;
    uint lr0 = v0 / 9u, ld0 = (v0 % 9u) * 8u;
    uint lr1 = v1 / 9u, ld1 = (v1 % 9u) * 8u;
    uint lr2 = v2 / 9u, ld2 = (v2 % 9u) * 8u;

    threadgroup half Ks[32][80];
    threadgroup half Vs[32][80];

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint k_base = 0u; k_base < S; k_base += 32u) {
        q4v_load_kv32_tile(Ks, Vs, k_base_ptr, v_base_ptr, k_base, S, lr0, ld0);
        q4v_load_kv32_tile(Ks, Vs, k_base_ptr, v_base_ptr, k_base, S, lr1, ld1);
        if (lid < 32u) {
            q4v_load_kv32_tile(Ks, Vs, k_base_ptr, v_base_ptr, k_base, S, lr2, ld2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 S_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            S_frag[kb] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            #pragma unroll
            for (uint db = 0u; db < 9u; db++) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &Ks[kb * 8u][db * 8u], 80, ulong2(0), true);
                simdgroup_multiply_accumulate(S_frag[kb], Q_frag[db], k_frag, S_frag[kb]);
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float s = (row_ok && k_idx < S) ? float(S_frag[kb].thread_elements()[e]) : -INFINITY;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = (row_max == -INFINITY) ? 0.0f : metal::fast::exp2(row_max - new_max);

        float tile_sum = 0.0f;
        simdgroup_half8x8 P_frag[4];
        #pragma unroll
        for (uint kb = 0u; kb < 4u; kb++) {
            #pragma unroll
            for (uint e = 0u; e < 2u; e++) {
                uint k_idx = k_base + kb * 8u + fn + e;
                float pv = (row_ok && k_idx < S) ? metal::fast::exp2(float(S_frag[kb].thread_elements()[e]) - new_max) : 0.0f;
                P_frag[kb].thread_elements()[e] = half(pv);
                tile_sum += pv;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            O_frag[db].thread_elements()[0] *= factor;
            O_frag[db].thread_elements()[1] *= factor;
            #pragma unroll
            for (uint kb = 0u; kb < 4u; kb++) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &Vs[kb * 8u][db * 8u], 80);
                simdgroup_multiply_accumulate(O_frag[db], P_frag[kb], v_frag, O_frag[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
        device half *op = att_out + p.pos + ulong(gr) * p.window + ulong(h) * 72u;
        #pragma unroll
        for (uint db = 0u; db < 9u; db++) {
            *(device half2 *)(op + db * 8u + fn) = half2(
                half(O_frag[db].thread_elements()[0] * inv_sum),
                half(O_frag[db].thread_elements()[1] * inv_sum));
        }
    }
}

// ---- GPU Bicubic Resize & Spatial-Merge Patchify ----

inline float q4v_bicubic_w(float x_in) {
    float x = metal::fabs(x_in);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

inline void q4v_store_patch_pixel(device half *dst,
                                  ulong dst_off,
                                  uint dx,
                                  uint dy,
                                  uint patch,
                                  uint merge,
                                  uint llm_w,
                                  float3 rgb) {
    uint gx = dx / patch;
    uint px = dx % patch;
    uint gy = dy / patch;
    uint py = dy % patch;
    uint bx = gx / merge;
    uint sx = gx % merge;
    uint by = gy / merge;
    uint sy = gy % merge;
    ulong row_idx = ((ulong(by) * llm_w + bx) * merge + sy) * merge + sx;
    ulong plane = ulong(patch) * patch;
    ulong spatial = ulong(py) * patch + px;
    ulong base = dst_off + row_idx * (3ul * plane) + spatial;
    const float scale = 2.0f / 255.0f;
    dst[base + 0ul * plane] = half(rgb.x * scale - 1.0f);
    dst[base + 1ul * plane] = half(rgb.y * scale - 1.0f);
    dst[base + 2ul * plane] = half(rgb.z * scale - 1.0f);
}

// Exact-size RGB/RGBA u8 -> spatial-merge-block CTHW half patches.
kernel void mk_q4vis_patchify_u8_h(device const uchar *src [[buffer(0)]],
                                   device half *dst [[buffer(1)]],
                                   constant MK &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint w = p.n;
    uint h = p.m;
    if (gid >= ulong(w) * h) return;
    uint dx = gid % w;
    uint dy = gid / w;
    ulong s = (ulong(dy) * w + dx) * p.dim;
    float3 rgb = float3(float(src[s + 0ul]), float(src[s + 1ul]), float(src[s + 2ul]));
    q4v_store_patch_pixel(dst, ulong(p.y), dx, dy, p.x, p.window, p.heads, rgb);
}

// Horizontal Keys cubic (a = -0.5) from u8 RGB/RGBA [sh, sw, ch] -> float4 [sh, dw].
kernel void mk_q4vis_bicubic_h(device const uchar *src [[buffer(0)]],
                               device float4 *tmp [[buffer(1)]],
                               constant MK &p [[buffer(8)]],
                               uint gid [[thread_position_in_grid]]) {
    uint sw = p.n;
    uint sh = p.m;
    uint ch = p.dim;
    uint dw = p.xs;
    if (gid >= ulong(dw) * sh) return;
    uint dx = gid % dw;
    uint y = gid / dw;

    float scale = float(sw) / float(dw);
    float filter_scale = max(1.0f, scale);
    float support = 2.0f * filter_scale;
    float inv_fs = 1.0f / filter_scale;
    float center = (float(dx) + 0.5f) * scale - 0.5f;
    int lo = max(0, int(floor(center - support)));
    int hi = min(int(sw) - 1, int(ceil(center + support)));

    device const uchar *src_row = src + ulong(y) * sw * ch;
    float3 acc = float3(0.0f);
    float w_sum = 0.0f;
    for (int s = lo; s <= hi; s++) {
        float wt = q4v_bicubic_w((float(s) - center) * inv_fs);
        ulong off = ulong(uint(s)) * ch;
        acc += float3(float(src_row[off + 0ul]), float(src_row[off + 1ul]), float(src_row[off + 2ul])) * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    tmp[ulong(y) * dw + dx] = float4(clamp(acc * inv_w, 0.0f, 255.0f), 0.0f);
}

// Vertical Keys cubic + clamp + round + patchify directly to CTHW half patches.
kernel void mk_q4vis_bicubic_v_patchify_h(device const float4 *tmp [[buffer(0)]],
                                          device half *dst [[buffer(1)]],
                                          constant MK &p [[buffer(8)]],
                                          uint gid [[thread_position_in_grid]]) {
    uint dw = p.n;
    uint sh = p.m;
    uint dh = p.rows;
    if (gid >= ulong(dw) * dh) return;
    uint dx = gid % dw;
    uint dy = gid / dw;

    float scale = float(sh) / float(dh);
    float filter_scale = max(1.0f, scale);
    float support = 2.0f * filter_scale;
    float inv_fs = 1.0f / filter_scale;
    float center = (float(dy) + 0.5f) * scale - 0.5f;
    int lo = max(0, int(floor(center - support)));
    int hi = min(int(sh) - 1, int(ceil(center + support)));

    float3 acc = float3(0.0f);
    float w_sum = 0.0f;
    for (int s = lo; s <= hi; s++) {
        float wt = q4v_bicubic_w((float(s) - center) * inv_fs);
        acc += tmp[ulong(uint(s)) * dw + dx].xyz * wt;
        w_sum += wt;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    float3 val = metal::round(clamp(acc * inv_w, 0.0f, 255.0f));
    q4v_store_patch_pixel(dst, ulong(p.y), dx, dy, p.x, p.window, p.heads, val);
}
