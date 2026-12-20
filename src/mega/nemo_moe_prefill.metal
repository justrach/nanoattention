// Grouped/sorted MXFP4 MoE prefill support (pure MSL 3, zero MPP headers).
// Appended into gpu.source after nemo_decode.metal; reuses MKNemo, NemoPtr,
// nemo_load16_ptr, nemo_load_f4_arena, nemo_bf16_round4, nemo_e8m0_scale,
// nemo_clamped_relu2_val.
//
// Meta buffer layout (uint words, E = p.k <= 2048, max_tiles = p.capacity):
//   meta[0]                       = total_tiles (clamped to max_tiles)
//   meta[1]                       = bm (16, 32, or 64 via p.u_off)
//   meta[2]                       = total_valid_routes
//   meta[4 .. 4 + E)              = offsets[E]
//   meta[4 + E .. 4 + 2*E)        = cursor[E] (initialized to offsets[e])
//   tile_base                     = (4u + 2u * E + 3u) & ~3u
//   meta[tile_base + 4*t + 0..3]  = { row_start, eid, tile_rows, 0 }
// Indirect buffer layout (32 B = uint[8]):
//   indirect[0..2] = { total_tiles * ceil(p.m / 64), 1, 1 } (w1, byte off 0)
//   indirect[4..6] = { total_tiles * ceil(p.n / 64), 1, 1 } (w2, byte off 16)

inline float4 nemo_mxfp4_scale4(float4 d, uint e) {
    // Split e == 0 (2^-127) into two normal powers of two to avoid FTZ flushing.
    if (e == 0u) return (d * 0x1p-64f) * 0x1p-63f;
    return d * nemo_e8m0_scale(e);
}

inline void nemo_mxfp4_unpack8_f32(uint cw, uint e, threadgroup float4 *dst) {
    const uint4 n0(cw & 15u, (cw >> 4u) & 15u, (cw >> 8u) & 15u, (cw >> 12u) & 15u);
    const uint4 n1((cw >> 16u) & 15u, (cw >> 20u) & 15u, (cw >> 24u) & 15u, (cw >> 28u) & 15u);
    const ushort4 h0 = ushort4(((n0 & 7u) << 9u) | ((n0 & 8u) << 12u));
    const ushort4 h1 = ushort4(((n1 & 7u) << 9u) | ((n1 & 8u) << 12u));
    const float4 d0 = float4(as_type<half4>(h0) * half(16384.0h));
    const float4 d1 = float4(as_type<half4>(h1) * half(16384.0h));
    dst[0] = nemo_mxfp4_scale4(d0, e);
    dst[1] = nemo_mxfp4_scale4(d1, e);
}

inline void nemo_mxfp4_unpack32_f32(uint4 cw, uint e, threadgroup float *dst) {
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(dst);
    nemo_mxfp4_unpack8_f32(cw.x, e, dst4 + 0);
    nemo_mxfp4_unpack8_f32(cw.y, e, dst4 + 2);
    nemo_mxfp4_unpack8_f32(cw.z, e, dst4 + 4);
    nemo_mxfp4_unpack8_f32(cw.w, e, dst4 + 6);
}

// ---- 1. Route histogram, exclusive scan, tile descriptors, indirect args ----
// Buffers: [0=arena, 1=meta, 2=indirect, 8=MKNemo]. Grid: 512, group: 512.
// Params: rows, row0, n=hidden, m=inter, k=experts, topk, capacity=max_tiles, z_off, z_stride.
kernel void mk_nemo_moe_sort_setup(device const float *arena [[buffer(0)]],
                                   device uint *meta [[buffer(1)]],
                                   device uint *indirect [[buffer(2)]],
                                   constant MKNemo &p [[buffer(8)]],
                                   uint lid [[thread_position_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tg_hist[2048];
    threadgroup uint tg_r_sum[16];
    threadgroup uint tg_t_sum[16];
    threadgroup uint tg_r_carry;
    threadgroup uint tg_t_carry;

    const uint E = p.k;
    if (E == 0u || E > 2048u) {
        if (lid == 0u) {
            meta[0] = 0u;
            meta[1] = 0u;
            meta[2] = 0u;
            meta[3] = 0u;
            indirect[0] = 0u;
            indirect[1] = 1u;
            indirect[2] = 1u;
            indirect[3] = 0u;
            indirect[4] = 0u;
            indirect[5] = 1u;
            indirect[6] = 1u;
            indirect[7] = 0u;
        }
        return;
    }

    for (uint e = lid; e < E; e += 512u)
        atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.topk > 0u) {
        const ulong m_r = ulong(p.rows) * ulong(p.topk);
        for (ulong idx = lid; idx < m_r; idx += 512ul) {
            const uint r = uint(idx / ulong(p.topk));
            const uint slot = uint(idx % ulong(p.topk));
            const float rid = arena[ulong(p.z_off) + ulong(p.row0 + r) * ulong(p.z_stride) + slot];
            if (rid >= 0.0f && rid < float(E)) {
                const uint eid = uint(rid);
                if (eid < E) atomic_fetch_add_explicit(&tg_hist[eid], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_base = (4u + 2u * E + 3u) & ~3u;
    const uint bm = (p.u_off == 64u) ? 64u : ((p.u_off == 32u) ? 32u : 16u);
    uint r_carry = 0u;
    uint t_carry = 0u;
    for (uint base = 0u; base < E; base += 512u) {
        const uint e = base + lid;
        const uint h = (e < E) ? atomic_load_explicit(&tg_hist[e], memory_order_relaxed) : 0u;
        const uint nt = (h + bm - 1u) / bm;
        const uint r_ex = simd_prefix_exclusive_sum(h);
        const uint t_ex = simd_prefix_exclusive_sum(nt);
        if (lane == 31u) {
            tg_r_sum[simd] = r_ex + h;
            tg_t_sum[simd] = t_ex + nt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint sr = (lane < 16u) ? tg_r_sum[lane] : 0u;
            const uint st = (lane < 16u) ? tg_t_sum[lane] : 0u;
            const uint pr = simd_prefix_exclusive_sum(sr);
            const uint pt = simd_prefix_exclusive_sum(st);
            if (lane < 16u) {
                tg_r_sum[lane] = pr;
                tg_t_sum[lane] = pt;
            }
            if (lane == 15u) {
                tg_r_carry = pr + sr;
                tg_t_carry = pt + st;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (e < E) {
            const uint row_off = r_carry + tg_r_sum[simd] + r_ex;
            const uint t_off = t_carry + tg_t_sum[simd] + t_ex;
            meta[4u + e] = row_off;
            meta[4u + E + e] = row_off;
            for (uint j = 0u; j < nt; ++j) {
                const uint tid_out = t_off + j;
                if (tid_out < p.capacity) {
                    const uint meta_i = tile_base + tid_out * 4u;
                    meta[meta_i + 0u] = row_off + j * bm;
                    meta[meta_i + 1u] = e;
                    meta[meta_i + 2u] = min(bm, h - j * bm);
                    meta[meta_i + 3u] = 0u;
                }
            }
        }
        r_carry += tg_r_carry;
        t_carry += tg_t_carry;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        const uint total_tiles = min(t_carry, p.capacity);
        meta[0] = total_tiles;
        meta[1] = bm;
        meta[2] = r_carry;
        meta[3] = 0u;
        const uint w1_n_tiles = (p.m + 63u) >> 6u;
        const uint w2_n_tiles = ((p.flags & 2u) != 0u) ? ((p.n + 127u) >> 7u) : ((p.n + 63u) >> 6u);
        indirect[0] = total_tiles * w1_n_tiles;
        indirect[1] = 1u;
        indirect[2] = 1u;
        indirect[3] = 0u;
        indirect[4] = total_tiles * w2_n_tiles;
        indirect[5] = 1u;
        indirect[6] = 1u;
        indirect[7] = 0u;
    }
}

// ---- 2. Scatter route indices into expert-sorted order ----------------------
// Buffers: [0=arena, 1=meta (atomic_uint*), 2=row_map, 3=inv_pos, 8=MKNemo].
// Grid: rows * topk, group: min(grid, 256).
kernel void mk_nemo_moe_sort_scatter(device const float *arena [[buffer(0)]],
                                     device atomic_uint *meta [[buffer(1)]],
                                     device uint *row_map [[buffer(2)]],
                                     device uint *inv_pos [[buffer(3)]],
                                     constant MKNemo &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]]) {
    const uint E = p.k;
    const ulong m_r = ulong(p.rows) * ulong(p.topk);
    if (p.topk == 0u || ulong(gid) >= m_r) return;
    const uint r = gid / p.topk;
    const uint slot = gid % p.topk;
    const float rid = arena[ulong(p.z_off) + ulong(p.row0 + r) * ulong(p.z_stride) + slot];
    if (E > 0u && E <= 2048u && rid >= 0.0f && rid < float(E)) {
        const uint eid = uint(rid);
        if (eid < E) {
            const uint dst = atomic_fetch_add_explicit(&meta[4u + E + eid], 1u, memory_order_relaxed);
            if (ulong(dst) < m_r) {
                row_map[dst] = r;
                inv_pos[gid] = dst;
            } else {
                inv_pos[gid] = 0xFFFFFFFFu;
            }
            return;
        }
    }
    inv_pos[gid] = 0xFFFFFFFFu;
}

// ---- 2b. Pre-cast FP32 arena rows -> contiguous raw BF16 (ushort) -----------
// Buffers: [0=arena (const float*), 1=dst_bf16 (ushort*), 8=MKNemo].
// Params: rows, row0, n=hidden, x_off, x_stride.
// Grid: rows * (hidden / 4) when ((hidden | x_off | x_stride) & 3) == 0, else rows * hidden.
// Group: min(grid, 256).
kernel void mk_nemo_f32_to_bf16(device const float *arena [[buffer(0)]],
                                device ushort *dst_bf16 [[buffer(1)]],
                                constant MKNemo &p [[buffer(8)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint h = p.n;
    if (p.rows == 0u || h == 0u) return;
    if (((h | p.x_off | p.x_stride) & 3u) == 0u) {
        const uint h4 = h >> 2u;
        if (ulong(gid) >= ulong(p.rows) * ulong(h4)) return;
        const uint r = gid / h4;
        const uint c4 = gid % h4;
        const ulong c = ulong(c4 << 2u);
        const ulong src_idx = ulong(p.x_off) + ulong(p.row0 + r) * ulong(p.x_stride) + c;
        const float4 v = *reinterpret_cast<device const float4 *>(arena + src_idx);
        const ushort4 out(
            ushort(as_type<uint>(mk_bf16(v.x)) >> 16u),
            ushort(as_type<uint>(mk_bf16(v.y)) >> 16u),
            ushort(as_type<uint>(mk_bf16(v.z)) >> 16u),
            ushort(as_type<uint>(mk_bf16(v.w)) >> 16u));
        *reinterpret_cast<device ushort4 *>(dst_bf16 + ulong(r) * ulong(h) + c) = out;
    } else {
        if (ulong(gid) >= ulong(p.rows) * ulong(h)) return;
        const uint r = gid / h;
        const uint c = gid % h;
        const float v = arena[ulong(p.x_off) + ulong(p.row0 + r) * ulong(p.x_stride) + ulong(c)];
        dst_bf16[ulong(r) * ulong(h) + ulong(c)] = ushort(as_type<uint>(mk_bf16(v)) >> 16u);
    }
}

// ---- 3. Deterministic slot-ordered weighted sum over expert outputs ---------
// Buffers: [0=y_sorted, 1=inv_pos, 2=arena, 8=MKNemo].
// Grid: rows * hidden (p.m), group: min(grid, 256).
kernel void mk_nemo_moe_weighted_sum(device const float *y_sorted [[buffer(0)]],
                                     device const uint *inv_pos [[buffer(1)]],
                                     device float *arena [[buffer(2)]],
                                     constant MKNemo &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]]) {
    const uint hidden = p.m;
    if (hidden == 0u || ulong(gid) >= ulong(p.rows) * ulong(hidden)) return;
    const uint r = gid / hidden;
    const uint c = gid % hidden;
    const uint row = p.row0 + r;
    const uint tk = min(p.topk, 32u);
    device const uint *inv_row = inv_pos + ulong(r) * ulong(p.topk);
    device const float *routes = arena + ulong(p.z_off) + ulong(row) * ulong(p.z_stride);
    float acc = 0.0f;
    for (uint slot = 0u; slot < tk; ++slot) {
        const uint pos = inv_row[slot];
        if (pos == 0xFFFFFFFFu) continue;
        acc += y_sorted[ulong(pos) * ulong(hidden) + c] * routes[p.topk + slot];
    }
    arena[ulong(p.y_off) + ulong(row) * ulong(p.y_stride) + c] = acc;
}

// ---- 4. MSL 3 fallback: grouped MXFP4 up + clamped ReLU^2 -> mid_bf16 -------
// Indirect dispatch (byte offset 0), BM=16, BN=64, BK=32, group=64 (2 simdgroups).
// Buffers: [0=arena, 1=weight_ptrs, 2=scale_ptrs, 3=weight_vas, 4=meta, 5=row_map, 6=mid_bf16, 8=MKNemo].
kernel void mk_nemo_mxfp4_up_grouped_fb(device const float *arena [[buffer(0)]],
                                        device const NemoPtr *weight_ptrs [[buffer(1)]],
                                        device const NemoPtr *scale_ptrs [[buffer(2)]],
                                        device const ulong *weight_vas [[buffer(3)]],
                                        device const uint *meta [[buffer(4)]],
                                        device const uint *row_map [[buffer(5)]],
                                        device bfloat *mid_bf16 [[buffer(6)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lid [[thread_position_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u || p.k == 0u || p.k > 2048u || (p.n & 31u) != 0u) return;
    const uint n_tiles = (p.m + 63u) >> 6u;
    const uint tile_id = tgid / n_tiles;
    const uint n_tile = tgid % n_tiles;
    if (tile_id >= meta[0]) return;

    const uint tile_base = (4u + 2u * p.k + 3u) & ~3u;
    const uint row_start = meta[tile_base + 4u * tile_id + 0u];
    const uint eid = meta[tile_base + 4u * tile_id + 1u];
    const uint tile_rows = min(meta[tile_base + 4u * tile_id + 2u], 16u);
    if (tile_rows == 0u || eid >= p.k) return;

    alignas(16) threadgroup float As[16][36];
    alignas(16) threadgroup float Bs[64][36];

    const uint n_base = n_tile * 64u;
    const uint n_idx = n_base + lid;
    const bool n_ok = (n_idx < p.m);
    const ulong row_w_stride = ulong(p.n >> 1u);
    const ulong row_s_stride = ulong(p.n >> 5u);
    device const uchar *w_row = n_ok ? (weight_ptrs[eid].p + ulong(n_idx) * row_w_stride) : nullptr;
    device const uchar *s_row = n_ok ? (scale_ptrs[eid].p + ulong(n_idx) * row_s_stride) : nullptr;
    const uint w_al16 = uint(weight_vas[eid] & 15ul);

    if (!n_ok) {
        threadgroup float4 *bs4 = reinterpret_cast<threadgroup float4 *>(&Bs[lid][0]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) bs4[j] = float4(0.0f);
    }

    const uint ar0 = lid >> 3u;
    const uint ar1 = ar0 + 8u;
    const uint ac = (lid & 7u) * 4u;
    const ulong x_row0 = (ar0 < tile_rows) ? (ulong(p.x_off) + ulong(p.row0 + row_map[row_start + ar0]) * ulong(p.x_stride)) : 0ul;
    const ulong x_row1 = (ar1 < tile_rows) ? (ulong(p.x_off) + ulong(p.row0 + row_map[row_start + ar1]) * ulong(p.x_stride)) : 0ul;
    const bool x_al4 = ((p.x_off | p.x_stride) & 3u) == 0u;

    const uint n0 = sg * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma clang loop unroll(full)
        for (uint nj = 0u; nj < 4u; ++nj)
            acc[mi][nj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        threadgroup float4 *a0_dst = reinterpret_cast<threadgroup float4 *>(&As[ar0][ac]);
        threadgroup float4 *a1_dst = reinterpret_cast<threadgroup float4 *>(&As[ar1][ac]);
        if (ar0 < tile_rows) {
            const float4 v0 = x_al4 ? *reinterpret_cast<device const float4 *>(arena + x_row0 + k0 + ac)
                                    : nemo_load_f4_arena(arena, x_row0 + k0 + ac);
            *a0_dst = nemo_bf16_round4(v0);
        } else {
            *a0_dst = float4(0.0f);
        }
        if (ar1 < tile_rows) {
            const float4 v1 = x_al4 ? *reinterpret_cast<device const float4 *>(arena + x_row1 + k0 + ac)
                                    : nemo_load_f4_arena(arena, x_row1 + k0 + ac);
            *a1_dst = nemo_bf16_round4(v1);
        } else {
            *a1_dst = float4(0.0f);
        }
        if (n_ok) {
            const uint4 cw = nemo_load16_ptr(w_row + ulong(k0 >> 1u), w_al16);
            nemo_mxfp4_unpack32_f32(cw, uint(s_row[k0 >> 5u]), &Bs[lid][0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 af[2];
            simdgroup_load(af[0], &As[0][kk], 36ul);
            simdgroup_load(af[1], &As[8][kk], 36ul);
            #pragma clang loop unroll(full)
            for (uint nj = 0u; nj < 4u; ++nj) {
                simdgroup_float8x8 bf;
                simdgroup_load(bf, &Bs[n0 + nj * 8u][kk], 36ul, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[0][nj], af[0], bf, acc[0][nj]);
                simdgroup_multiply_accumulate(acc[1][nj], af[1], bf, acc[1][nj]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cs = &Bs[0][0];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma clang loop unroll(full)
        for (uint nj = 0u; nj < 4u; ++nj)
            simdgroup_store(acc[mi][nj], Cs + (mi * 8u) * 64u + n0 + nj * 8u, 64ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool round_bf16 = (p.flags & 1u) != 0u;
    for (uint e = lid; e < tile_rows * 64u; e += 64u) {
        const uint r = e >> 6u;
        const uint c = e & 63u;
        if (n_base + c < p.m) {
            const float y = nemo_clamped_relu2_val(Cs[e], p.aux0, round_bf16);
            mid_bf16[ulong(row_start + r) * ulong(p.m) + n_base + c] = bfloat(y);
        }
    }
}

// ---- 5. MSL 3 fallback: grouped MXFP4 down -> y_sorted (FP32) ---------------
// Indirect dispatch (byte offset 16), BM=16, BN=64, BK=32, group=64 (2 simdgroups).
// Buffers: [0=mid_bf16, 1=weight_ptrs, 2=scale_ptrs, 3=weight_vas, 4=meta, 5=y_sorted, 8=MKNemo].
kernel void mk_nemo_mxfp4_down_grouped_fb(device const bfloat *mid_bf16 [[buffer(0)]],
                                          device const NemoPtr *weight_ptrs [[buffer(1)]],
                                          device const NemoPtr *scale_ptrs [[buffer(2)]],
                                          device const ulong *weight_vas [[buffer(3)]],
                                          device const uint *meta [[buffer(4)]],
                                          device float *y_sorted [[buffer(5)]],
                                          constant MKNemo &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]],
                                          uint lid [[thread_position_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u || p.k == 0u || p.k > 2048u || (p.n & 31u) != 0u) return;
    const uint n_tiles = (p.m + 63u) >> 6u;
    const uint tile_id = tgid / n_tiles;
    const uint n_tile = tgid % n_tiles;
    if (tile_id >= meta[0]) return;

    const uint tile_base = (4u + 2u * p.k + 3u) & ~3u;
    const uint row_start = meta[tile_base + 4u * tile_id + 0u];
    const uint eid = meta[tile_base + 4u * tile_id + 1u];
    const uint tile_rows = min(meta[tile_base + 4u * tile_id + 2u], 16u);
    if (tile_rows == 0u || eid >= p.k) return;

    alignas(16) threadgroup float As[16][36];
    alignas(16) threadgroup float Bs[64][36];

    const uint n_base = n_tile * 64u;
    const uint n_idx = n_base + lid;
    const bool n_ok = (n_idx < p.m);
    const ulong row_w_stride = ulong(p.n >> 1u);
    const ulong row_s_stride = ulong(p.n >> 5u);
    device const uchar *w_row = n_ok ? (weight_ptrs[eid].p + ulong(n_idx) * row_w_stride) : nullptr;
    device const uchar *s_row = n_ok ? (scale_ptrs[eid].p + ulong(n_idx) * row_s_stride) : nullptr;
    const uint w_al16 = uint(weight_vas[eid] & 15ul);

    if (!n_ok) {
        threadgroup float4 *bs4 = reinterpret_cast<threadgroup float4 *>(&Bs[lid][0]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) bs4[j] = float4(0.0f);
    }

    const uint ar0 = lid >> 3u;
    const uint ar1 = ar0 + 8u;
    const uint ac = (lid & 7u) * 4u;
    device const bfloat *a_row0 = (ar0 < tile_rows) ? (mid_bf16 + ulong(row_start + ar0) * ulong(p.n)) : nullptr;
    device const bfloat *a_row1 = (ar1 < tile_rows) ? (mid_bf16 + ulong(row_start + ar1) * ulong(p.n)) : nullptr;

    const uint n0 = sg * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma clang loop unroll(full)
        for (uint nj = 0u; nj < 4u; ++nj)
            acc[mi][nj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        threadgroup float4 *a0_dst = reinterpret_cast<threadgroup float4 *>(&As[ar0][ac]);
        threadgroup float4 *a1_dst = reinterpret_cast<threadgroup float4 *>(&As[ar1][ac]);
        *a0_dst = (ar0 < tile_rows) ? float4(*reinterpret_cast<device const bfloat4 *>(a_row0 + k0 + ac)) : float4(0.0f);
        *a1_dst = (ar1 < tile_rows) ? float4(*reinterpret_cast<device const bfloat4 *>(a_row1 + k0 + ac)) : float4(0.0f);
        if (n_ok) {
            const uint4 cw = nemo_load16_ptr(w_row + ulong(k0 >> 1u), w_al16);
            nemo_mxfp4_unpack32_f32(cw, uint(s_row[k0 >> 5u]), &Bs[lid][0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 af[2];
            simdgroup_load(af[0], &As[0][kk], 36ul);
            simdgroup_load(af[1], &As[8][kk], 36ul);
            #pragma clang loop unroll(full)
            for (uint nj = 0u; nj < 4u; ++nj) {
                simdgroup_float8x8 bf;
                simdgroup_load(bf, &Bs[n0 + nj * 8u][kk], 36ul, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[0][nj], af[0], bf, acc[0][nj]);
                simdgroup_multiply_accumulate(acc[1][nj], af[1], bf, acc[1][nj]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cs = &Bs[0][0];
    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma clang loop unroll(full)
        for (uint nj = 0u; nj < 4u; ++nj)
            simdgroup_store(acc[mi][nj], Cs + (mi * 8u) * 64u + n0 + nj * 8u, 64ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lid; e < tile_rows * 64u; e += 64u) {
        const uint r = e >> 6u;
        const uint c = e & 63u;
        if (n_base + c < p.m)
            y_sorted[ulong(row_start + r) * ulong(p.m) + n_base + c] = Cs[e];
    }
}
