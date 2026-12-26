// Mistral 5 / NemoChonk chunkwise WY GDP prefill kernels (pure MSL 3).
// Compiled appended after kernels.metal and nemo_decode.metal in gpu.source.
// Reuses MKNemo, mk_load, mk_sigmoid. Pure Metal 3 (no extra headers or namespaces).
//
// Exact numerical parity with mk_nemo_gdp_step / mk_nemo_gdp_conv3_silu in nemo_decode.metal:
//   - causal conv1d tap indexing: batch_start = pos + row0, q < 0 -> 0, q < batch_start -> ring[q % cap]
//   - SiLU(x) = x * mk_sigmoid(x)
//   - softplus(xd) = xd > 20 ? xd : (xd < -20 ? exp(xd) : log(1 + exp(xd))) with metal::precise::exp
//   - log_g = -exp(A_log) * softplus(decay + dt_bias); if (decay_lb > -1e8 && log_g < decay_lb) log_g = decay_lb
//   - g = metal::precise::exp(log_g), k_inv = metal::precise::rsqrt(||k||^2 + eps)
//   - q_scale = metal::precise::rsqrt(||q||^2 + eps) * metal::precise::rsqrt(float(DK))
//   - Mamba2 gated RMSNorm order: rms_norm(y_raw * silu(gate)) * norm_w (eps = p.scale = op.norm_eps)

inline float nemo_gdp_wy_softplus(float xd) {
    return (xd > 20.0f) ? xd : ((xd < -20.0f) ? metal::precise::exp(xd) : log(1.0f + metal::precise::exp(xd)));
}

inline float nemo_gdp_wy_decay(float raw_d, float dt_b, float neg_exp_a, float decay_lb) {
    float log_g = neg_exp_a * nemo_gdp_wy_softplus(raw_d + dt_b);
    if (decay_lb > -1e8f && log_g < decay_lb) log_g = decay_lb;
    return metal::precise::exp(log_g);
}

inline ushort nemo_gdp_f32_to_bf16(float v) {
    return ushort(as_type<uint>(mk_bf16(v)) >> 16u);
}

inline float nemo_gdp_bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

inline float4 nemo_gdp_bf16x4_to_f32x4(ushort4 u) {
    return float4(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                  as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
}

// ---- 1. Race-free parallel causal conv1d + SiLU into BF16 conv_tmp -----------
// Buffers: [0=arena (ro), 1=q_ring (ro), 2=k_ring (ro), 3=v_ring (ro),
//           4=q_w, 5=k_w, 6=v_w, 7=conv_tmp ([rows, q_dim+k_dim+v_dim] BF16 bits as ushort), 8=MKNemo].
// Params: addr0=q_w_off, addr1=k_w_off, addr2=v_w_off, addr3=(q_cap<<32)|k_cap, addr4=v_cap,
//         rows, row0, pos, n=q_dim, m=k_dim, dim=v_dim, k=taps (1..8),
//         x_off/x_stride=q, y_off/y_stride=k, z_off/z_stride=v,
//         flags=(qw_dt)|(kw_dt<<2)|(vw_dt<<4).
// Grid: ((rows + 15) / 16) * total_c, group: min(grid, 256).
kernel void mk_nemo_gdp_conv3_silu_parallel(device const float *arena [[buffer(0)]],
                                            device const float *q_ring [[buffer(1)]],
                                            device const float *k_ring [[buffer(2)]],
                                            device const float *v_ring [[buffer(3)]],
                                            device const uchar *q_w [[buffer(4)]],
                                            device const uchar *k_w [[buffer(5)]],
                                            device const uchar *v_w [[buffer(6)]],
                                            device ushort *conv_tmp [[buffer(7)]],
                                            constant MKNemo &p [[buffer(8)]],
                                            uint gid [[thread_position_in_grid]]) {
    const uint q_dim = p.n, k_dim = p.m, v_dim = p.dim;
    const ulong total_cu = ulong(q_dim) + ulong(k_dim) + ulong(v_dim);
    if (total_cu == 0ul || total_cu > 0xfffffffful || p.rows == 0u || p.k == 0u || p.k > 8u) return;
    const uint total_c = uint(total_cu);
    const ulong tiles = (ulong(p.rows) + 15ul) / 16ul;
    if (ulong(gid) >= tiles * total_cu) return;

    const uint r_tile = gid / total_c;
    const uint c_all = gid % total_c;
    const uint r0 = r_tile * 16u;
    if (r0 >= p.rows) return;

    uint ch, dim, off, stride, cap, w_dt;
    ulong w_off;
    device const float *ring;
    device const uchar *conv_w;
    if (c_all < q_dim) {
        ch = c_all; dim = q_dim; off = p.x_off; stride = p.x_stride;
        cap = uint(p.addr3 >> 32u); w_off = p.addr0; w_dt = p.flags & 3u;
        ring = q_ring; conv_w = q_w;
    } else if (c_all < q_dim + k_dim) {
        ch = c_all - q_dim; dim = k_dim; off = p.y_off; stride = p.y_stride;
        cap = uint(p.addr3 & 0xfffffffful); w_off = p.addr1; w_dt = (p.flags >> 2u) & 3u;
        ring = k_ring; conv_w = k_w;
    } else {
        ch = c_all - q_dim - k_dim; dim = v_dim; off = p.z_off; stride = p.z_stride;
        cap = uint(p.addr4 & 0xfffffffful); w_off = p.addr2; w_dt = (p.flags >> 4u) & 3u;
        ring = v_ring; conv_w = v_w;
    }
    if (cap == 0u) return;

    const uint taps = p.k;
    const uint cnt = min(16u, p.rows - r0);
    const long batch_start = long(p.pos) + long(p.row0);
    const long tile_start = batch_start + long(r0);
    const ulong ch_w_base = ulong(ch) * ulong(taps);
    const ulong cap_u = ulong(cap);
    const ulong dim_u = ulong(dim);

    if (taps == 4u) {
        const float w0 = mk_load(conv_w, w_off, w_dt, ch_w_base + 0ul);
        const float w1 = mk_load(conv_w, w_off, w_dt, ch_w_base + 1ul);
        const float w2 = mk_load(conv_w, w_off, w_dt, ch_w_base + 2ul);
        const float w3 = mk_load(conv_w, w_off, w_dt, ch_w_base + 3ul);
        const long q0 = tile_start - 3l;
        const long q1 = tile_start - 2l;
        const long q2 = tile_start - 1l;
        float h0 = (q0 < 0l) ? 0.0f : ((q0 < batch_start) ? ring[(ulong(q0) % cap_u) * dim_u + ch]
                                                          : arena[ulong(off) + ulong(p.row0 + uint(q0 - batch_start)) * ulong(stride) + ch]);
        float h1 = (q1 < 0l) ? 0.0f : ((q1 < batch_start) ? ring[(ulong(q1) % cap_u) * dim_u + ch]
                                                          : arena[ulong(off) + ulong(p.row0 + uint(q1 - batch_start)) * ulong(stride) + ch]);
        float h2 = (q2 < 0l) ? 0.0f : ((q2 < batch_start) ? ring[(ulong(q2) % cap_u) * dim_u + ch]
                                                          : arena[ulong(off) + ulong(p.row0 + uint(q2 - batch_start)) * ulong(stride) + ch]);
        for (uint u = 0u; u < cnt; ++u) {
            const uint r_loc = r0 + u;
            const uint row = p.row0 + r_loc;
            const float cur = arena[ulong(off) + ulong(row) * ulong(stride) + ch];
            float sum = fma(w0, h0, 0.0f);
            sum = fma(w1, h1, sum);
            sum = fma(w2, h2, sum);
            sum = fma(w3, cur, sum);
            h0 = h1; h1 = h2; h2 = cur;
            conv_tmp[ulong(r_loc) * total_cu + c_all] = nemo_gdp_f32_to_bf16(sum * mk_sigmoid(sum));
        }
        return;
    }

    float wt[8], hist[8];
    for (uint t = 0u; t < taps; ++t) wt[t] = mk_load(conv_w, w_off, w_dt, ch_w_base + t);
    for (uint t = 0u; t + 1u < taps; ++t) {
        const long q = tile_start - long(taps - 1u - t);
        if (q < 0l) hist[t] = 0.0f;
        else if (q < batch_start) hist[t] = ring[(ulong(q) % cap_u) * dim_u + ch];
        else hist[t] = arena[ulong(off) + ulong(p.row0 + uint(q - batch_start)) * ulong(stride) + ch];
    }
    for (uint u = 0u; u < cnt; ++u) {
        const uint r_loc = r0 + u;
        const uint row = p.row0 + r_loc;
        const float cur = arena[ulong(off) + ulong(row) * ulong(stride) + ch];
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) sum = fma(wt[t], hist[t], sum);
        sum = fma(wt[taps - 1u], cur, sum);
        for (uint t = 0u; t + 2u < taps; ++t) hist[t] = hist[t + 1u];
        if (taps >= 2u) hist[taps - 2u] = cur;
        conv_tmp[ulong(r_loc) * total_cu + c_all] = nemo_gdp_f32_to_bf16(sum * mk_sigmoid(sum));
    }
}

// ---- 2. Conv ring tail update (raw pre-conv rows) ---------------------------
// Buffers: [0=arena (ro), 1=q_ring, 2=k_ring, 3=v_ring, 8=MKNemo].
// Copies the last min(rows, min(cap, tail_lim)) raw pre-conv arena rows into ring slot
// (pos + row) % cap. p.capacity > 0 clamps tail_lim (e.g. conv_taps - 1 for non-rewindable
// prefill); p.capacity == 0 preserves full-ring behavior.
// Grid: min(rows, min(max_cap, tail_lim)) * total_c, group: min(grid, 256).
kernel void mk_nemo_gdp_conv3_ring_tail(device const float *arena [[buffer(0)]],
                                        device float *q_ring [[buffer(1)]],
                                        device float *k_ring [[buffer(2)]],
                                        device float *v_ring [[buffer(3)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint gid [[thread_position_in_grid]]) {
    const uint q_dim = p.n, k_dim = p.m, v_dim = p.dim;
    const ulong total_cu = ulong(q_dim) + ulong(k_dim) + ulong(v_dim);
    if (total_cu == 0ul || total_cu > 0xfffffffful || p.rows == 0u) return;
    const uint total_c = uint(total_cu);
    const uint q_cap = uint(p.addr3 >> 32u);
    const uint k_cap = uint(p.addr3 & 0xfffffffful);
    const uint v_cap = uint(p.addr4 & 0xfffffffful);
    const uint max_cap = max(q_cap, max(k_cap, v_cap));
    const uint tail_lim = (p.capacity > 0u) ? p.capacity : max_cap;
    const uint max_tail = min(p.rows, min(max_cap, tail_lim));
    if (max_tail == 0u || ulong(gid) >= ulong(max_tail) * total_cu) return;

    const uint r_tail = gid / total_c;
    const uint c_all = gid % total_c;

    uint ch, dim, off, stride, cap;
    device float *ring;
    if (c_all < q_dim) {
        ch = c_all; dim = q_dim; off = p.x_off; stride = p.x_stride;
        cap = q_cap; ring = q_ring;
    } else if (c_all < q_dim + k_dim) {
        ch = c_all - q_dim; dim = k_dim; off = p.y_off; stride = p.y_stride;
        cap = k_cap; ring = k_ring;
    } else {
        ch = c_all - q_dim - k_dim; dim = v_dim; off = p.z_off; stride = p.z_stride;
        cap = v_cap; ring = v_ring;
    }
    if (cap == 0u) return;
    const uint tail_n = min(p.rows, min(cap, tail_lim));
    if (r_tail >= tail_n) return;

    const uint r = p.rows - tail_n + r_tail;
    const uint row = p.row0 + r;
    ring[((ulong(p.pos) + ulong(row)) % ulong(cap)) * ulong(dim) + ch] =
        arena[ulong(off) + ulong(row) * ulong(stride) + ch];
}

// ---- 3. 1-wave WY-like GDP recurrence (TB=8, DB=32, NT=256, BF16 k_s/q_s) ---
// Buffers: [0=conv_tmp (ro, BF16 bits as ushort), 1=arena (beta/decay ro, out w_off rw),
//           2=state (rw), 3=a_log, 4=dt_bias, 5=state_hist ([rows, v_heads, v_dim, 128] f32), 8=MKNemo].
// Preconditions: rows >= 2, dim == 128, v_dim > 0 && v_dim % 32 == 0, k == 3,
//                heads > 0, kv_heads > 0, kv_heads % heads == 0.
// Params: addr0=a_log_off, addr1=dt_bias_off, addr3=packView(beta), addr4=packView(decay),
//         rows, row0, heads=k_heads, kv_heads=v_heads, dim=128, v_dim=v_head_dim, k=3,
//         n=q_dim, m=k_dim, capacity=v_total, w_off/w_stride=out (writes raw y_raw),
//         flags=(a_log_dt)|(dt_bias_dt<<2)|(snapshot<<6), eps=op.eps, aux0=op.decay_lb.
// Grid: v_heads * (v_dim / 32) * 256, group: 256 (8 simdgroups, 8 lanes per v-row, 32 v-rows/TG).
// TG SRAM: k_s(6 KiB) + q_s(2 KiB) + v_s(3 KiB) + sc_s(0.5 KiB) + y_s(1 KiB) = 12.5 KiB.
kernel void mk_nemo_gdp_wy8(device const ushort *conv_tmp [[buffer(0)]],
                            device float *arena [[buffer(1)]],
                            device float *state [[buffer(2)]],
                            device const uchar *a_log_buf [[buffer(3)]],
                            device const uchar *dt_bias_buf [[buffer(4)]],
                            device float *state_hist [[buffer(5)]],
                            constant MKNemo &p [[buffer(8)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TB = 8u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;

    if (p.rows < 2u || p.dim != DK || p.v_dim == 0u || (p.v_dim & (DB - 1u)) != 0u ||
        p.k != HS || p.heads == 0u || p.kv_heads < p.heads || (p.kv_heads % p.heads) != 0u) return;
    const uint tiles_v = p.v_dim / DB;
    if (tgid >= p.kv_heads * tiles_v) return;

    alignas(16) threadgroup ushort k_s[TB][HS][DK];
    alignas(16) threadgroup ushort q_s[TB][DK];
    threadgroup float v_s[TB][HS][DB];
    threadgroup float sc_s[TB][16];
    threadgroup float y_s[TB][DB];

    const uint vh = tgid / tiles_v;
    const uint v0 = (tgid % tiles_v) * DB;
    const uint kh = vh / (p.kv_heads / p.heads);
    const uint v_loc = lid >> 3u;
    const uint l8 = lid & 7u;

    const ulong q_dim = ulong(p.heads) * DK;
    const ulong k_dim = ulong(p.heads) * (HS * DK);
    const ulong v_total = ulong(p.kv_heads) * ulong(HS) * ulong(p.v_dim);
    const ulong total_c = q_dim + k_dim + v_total;

    const uint a_dt = p.flags & 3u;
    const uint dt_dt = (p.flags >> 2u) & 3u;
    const bool snapshot = (p.flags & 64u) != 0u;
    const uint beta_off = uint(p.addr3 & 0xfffffffful), beta_stride = uint(p.addr3 >> 32u);
    const uint decay_off = uint(p.addr4 & 0xfffffffful), decay_stride = uint(p.addr4 >> 32u);

    const float neg_exp_a = -metal::precise::exp(mk_load(a_log_buf, p.addr0, a_dt, vh));
    const float dt_b = mk_load(dt_bias_buf, p.addr1, dt_dt, vh);
    const float q_dim_scale = metal::precise::rsqrt(float(DK));

    device const ushort *q_base = conv_tmp + ulong(kh) * DK;
    device const ushort *k_base = conv_tmp + q_dim + ulong(kh) * (HS * DK);
    device const ushort *v_base = conv_tmp + q_dim + k_dim + ulong(vh) * (HS * ulong(p.v_dim)) + v0;

    float4 st[4];
    device float4 *st_row4 = reinterpret_cast<device float4 *>(state + (ulong(vh) * ulong(p.v_dim) + ulong(v0 + v_loc)) * DK);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) st[i] = st_row4[l8 + 8u * i];

    const uint col4 = lane * 4u;
    for (uint t0 = 0u; t0 < p.rows; t0 += TB) {
        const uint tt = min(TB, p.rows - t0);

        // Stage 1 + Stage 2: 8 simdgroups handle 1 token each (r = simd, zero loop).
        // Loads q_s (1 pass), k_s (3 passes), and v_s (3 passes) coalesced from BF16 conv_tmp,
        // keeping qu/k0u/k1u/k2u in registers for immediate FP32 norm/Gram/decay/beta math.
        if (simd < tt) {
            const ulong tok_off = ulong(t0 + simd) * total_c;
            const ushort4 qu = *reinterpret_cast<device const ushort4 *>(q_base + tok_off + col4);
            const ushort4 k0u = *reinterpret_cast<device const ushort4 *>(k_base + tok_off + 0ul * DK + col4);
            const ushort4 k1u = *reinterpret_cast<device const ushort4 *>(k_base + tok_off + 1ul * DK + col4);
            const ushort4 k2u = *reinterpret_cast<device const ushort4 *>(k_base + tok_off + 2ul * DK + col4);
            *reinterpret_cast<threadgroup ushort4 *>(&q_s[simd][col4]) = qu;
            *reinterpret_cast<threadgroup ushort4 *>(&k_s[simd][0][col4]) = k0u;
            *reinterpret_cast<threadgroup ushort4 *>(&k_s[simd][1][col4]) = k1u;
            *reinterpret_cast<threadgroup ushort4 *>(&k_s[simd][2][col4]) = k2u;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < HS; ++m) {
                v_s[simd][m][lane] = nemo_gdp_bf16_to_f32(v_base[tok_off + ulong(m) * ulong(p.v_dim) + lane]);
            }

            const float4 a0 = nemo_gdp_bf16x4_to_f32x4(k0u);
            const float4 a1 = nemo_gdp_bf16x4_to_f32x4(k1u);
            const float4 a2 = nemo_gdp_bf16x4_to_f32x4(k2u);
            const float4 aq = nemo_gdp_bf16x4_to_f32x4(qu);
            const float n0 = simd_sum(fma(a0.x, a0.x, fma(a0.y, a0.y, fma(a0.z, a0.z, a0.w * a0.w))));
            const float n1 = simd_sum(fma(a1.x, a1.x, fma(a1.y, a1.y, fma(a1.z, a1.z, a1.w * a1.w))));
            const float n2 = simd_sum(fma(a2.x, a2.x, fma(a2.y, a2.y, fma(a2.z, a2.z, a2.w * a2.w))));
            const float nq = simd_sum(fma(aq.x, aq.x, fma(aq.y, aq.y, fma(aq.z, aq.z, aq.w * aq.w))));
            const float kq0 = simd_sum(fma(a0.x, aq.x, fma(a0.y, aq.y, fma(a0.z, aq.z, a0.w * aq.w))));
            const float kq1 = simd_sum(fma(a1.x, aq.x, fma(a1.y, aq.y, fma(a1.z, aq.z, a1.w * aq.w))));
            const float kq2 = simd_sum(fma(a2.x, aq.x, fma(a2.y, aq.y, fma(a2.z, aq.z, a2.w * aq.w))));
            const float g01 = simd_sum(fma(a0.x, a1.x, fma(a0.y, a1.y, fma(a0.z, a1.z, a0.w * a1.w))));
            const float g02 = simd_sum(fma(a0.x, a2.x, fma(a0.y, a2.y, fma(a0.z, a2.z, a0.w * a2.w))));
            const float g12 = simd_sum(fma(a1.x, a2.x, fma(a1.y, a2.y, fma(a1.z, a2.z, a1.w * a2.w))));
            if (lane == 0u) {
                const float i0 = metal::precise::rsqrt(n0 + p.eps);
                const float i1 = metal::precise::rsqrt(n1 + p.eps);
                const float i2 = metal::precise::rsqrt(n2 + p.eps);
                const float iq = metal::precise::rsqrt(nq + p.eps) * q_dim_scale;
                const uint row = p.row0 + t0 + simd;
                const ulong b_row = ulong(beta_off) + ulong(row) * ulong(beta_stride) + ulong(vh) * HS;
                sc_s[simd][0] = i0;
                sc_s[simd][1] = i1;
                sc_s[simd][2] = i2;
                sc_s[simd][3] = iq;
                sc_s[simd][4] = kq0 * i0 * iq;
                sc_s[simd][5] = kq1 * i1 * iq;
                sc_s[simd][6] = kq2 * i2 * iq;
                sc_s[simd][7] = g01 * i0 * i1;
                sc_s[simd][8] = g02 * i0 * i2;
                sc_s[simd][9] = g12 * i1 * i2;
                sc_s[simd][10] = nemo_gdp_wy_decay(arena[ulong(decay_off) + ulong(row) * ulong(decay_stride) + vh],
                                                   dt_b, neg_exp_a, p.aux0);
                sc_s[simd][11] = mk_sigmoid(arena[b_row + 0ul]);
                sc_s[simd][12] = mk_sigmoid(arena[b_row + 1ul]);
                sc_s[simd][13] = mk_sigmoid(arena[b_row + 2ul]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: fused 8-lane dot reduction + exact 3x3 triangular solve + fused rank-3 update.
        for (uint r = 0u; r < tt; ++r) {
            threadgroup const ushort4 *k0_tg = reinterpret_cast<threadgroup const ushort4 *>(k_s[r][0]);
            threadgroup const ushort4 *k1_tg = reinterpret_cast<threadgroup const ushort4 *>(k_s[r][1]);
            threadgroup const ushort4 *k2_tg = reinterpret_cast<threadgroup const ushort4 *>(k_s[r][2]);
            threadgroup const ushort4 *q_tg = reinterpret_cast<threadgroup const ushort4 *>(q_s[r]);
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), aq = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const uint idx4 = l8 + 8u * i;
                const float4 sv = st[i];
                a0 = fma(sv, nemo_gdp_bf16x4_to_f32x4(k0_tg[idx4]), a0);
                a1 = fma(sv, nemo_gdp_bf16x4_to_f32x4(k1_tg[idx4]), a1);
                a2 = fma(sv, nemo_gdp_bf16x4_to_f32x4(k2_tg[idx4]), a2);
                aq = fma(sv, nemo_gdp_bf16x4_to_f32x4(q_tg[idx4]), aq);
            }
            float d0 = (a0.x + a0.y) + (a0.z + a0.w);
            float d1 = (a1.x + a1.y) + (a1.z + a1.w);
            float d2 = (a2.x + a2.y) + (a2.z + a2.w);
            float dq = (aq.x + aq.y) + (aq.z + aq.w);
            #pragma clang loop unroll(full)
            for (uint off = 4u; off > 0u; off >>= 1u) {
                d0 += simd_shuffle_xor(d0, ushort(off));
                d1 += simd_shuffle_xor(d1, ushort(off));
                d2 += simd_shuffle_xor(d2, ushort(off));
                dq += simd_shuffle_xor(dq, ushort(off));
            }
            const float i0 = sc_s[r][0], i1 = sc_s[r][1], i2 = sc_s[r][2], iq = sc_s[r][3];
            const float kq0 = sc_s[r][4], kq1 = sc_s[r][5], kq2 = sc_s[r][6];
            const float g01 = sc_s[r][7], g02 = sc_s[r][8], g12 = sc_s[r][9];
            const float gt = sc_s[r][10];
            const float b0 = sc_s[r][11], b1 = sc_s[r][12], b2 = sc_s[r][13];

            const float u0 = b0 * (v_s[r][0][v_loc] - gt * d0 * i0);
            const float u1 = b1 * (v_s[r][1][v_loc] - gt * d1 * i1 - g01 * u0);
            const float u2 = b2 * (v_s[r][2][v_loc] - gt * d2 * i2 - g02 * u0 - g12 * u1);
            const float yv = gt * dq * iq + kq0 * u0 + kq1 * u1 + kq2 * u2;
            const float c0 = u0 * i0, c1 = u1 * i1, c2 = u2 * i2;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const uint idx4 = l8 + 8u * i;
                st[i] = fma(c2, nemo_gdp_bf16x4_to_f32x4(k2_tg[idx4]),
                            fma(c1, nemo_gdp_bf16x4_to_f32x4(k1_tg[idx4]),
                                fma(c0, nemo_gdp_bf16x4_to_f32x4(k0_tg[idx4]), st[i] * gt)));
            }
            if (l8 == 0u) y_s[r][v_loc] = yv;
            if (snapshot && (t0 + r + 1u) < p.rows) {
                device float4 *s_step = reinterpret_cast<device float4 *>(
                    state_hist + ((ulong(t0 + r) * ulong(p.kv_heads) + ulong(vh)) * ulong(p.v_dim) + ulong(v0 + v_loc)) * DK);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) s_step[l8 + 8u * i] = st[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 4: store raw y_raw to arena[w_off] in 1 single pass (tt * DB <= 256).
        if (lid < tt * DB) {
            const uint r = lid >> 5u;
            const uint vl = lid & 31u;
            arena[ulong(p.w_off) + ulong(p.row0 + t0 + r) * ulong(p.w_stride) + ulong(vh) * ulong(p.v_dim) + ulong(v0 + vl)] = y_s[r][vl];
        }
        if (t0 + TB < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) st_row4[l8 + 8u * i] = st[i];
}

// ---- 4. In-place Mamba2 SiLU-gated RMSNorm on arena[out] --------------------
// Buffers: [0=arena (w_off rw, z_off ro), 1=norm_w, 8=MKNemo].
// Order matches mk_nemo_gdp_step: out = rms_norm(y_raw * silu(gate)) * norm_w.
// Params: addr0=norm_w_off, rows, row0, kv_heads=v_heads, v_dim=v_head_dim (1..64),
//         z_off/z_stride=gate, w_off/w_stride=out (y_raw -> normed out),
//         flags & 3 = norm_w_dt, scale = op.norm_eps.
// Grid: rows * v_heads * 32, group: min(grid, 128) (1 simdgroup per (row, vh), zero TG SRAM).
kernel void mk_nemo_rms_norm_gated(device float *arena [[buffer(0)]],
                                   device const uchar *norm_w [[buffer(1)]],
                                   constant MKNemo &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (p.rows == 0u || p.kv_heads == 0u || p.v_dim == 0u || p.v_dim > 64u) return;
    const ulong sg_id = ulong(gid) / 32ul;
    if (sg_id >= ulong(p.rows) * ulong(p.kv_heads)) return;

    const uint r = uint(sg_id / ulong(p.kv_heads));
    const uint vh = uint(sg_id % ulong(p.kv_heads));
    const uint row = p.row0 + r;
    const uint nw_dt = p.flags & 3u;
    const ulong hv_off = ulong(vh) * ulong(p.v_dim);
    device float *y_p = arena + ulong(p.w_off) + ulong(row) * ulong(p.w_stride) + hv_off;
    device const float *gate_p = arena + ulong(p.z_off) + ulong(row) * ulong(p.z_stride) + hv_off;

    const uint c0 = lane;
    const uint c1 = lane + 32u;
    float g0 = 0.0f, g1 = 0.0f;
    if (c0 < p.v_dim) {
        const float gv = gate_p[c0];
        g0 = y_p[c0] * (gv * mk_sigmoid(gv));
    }
    if (c1 < p.v_dim) {
        const float gv = gate_p[c1];
        g1 = y_p[c1] * (gv * mk_sigmoid(gv));
    }
    const float inv_rms = metal::precise::rsqrt(simd_sum(fma(g1, g1, g0 * g0)) / float(p.v_dim) + p.scale);
    if (c0 < p.v_dim) y_p[c0] = g0 * inv_rms * mk_load(norm_w, p.addr0, nw_dt, hv_off + c0);
    if (c1 < p.v_dim) y_p[c1] = g1 * inv_rms * mk_load(norm_w, p.addr0, nw_dt, hv_off + c1);
}
