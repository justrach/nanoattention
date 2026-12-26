// BF16 KV/indexer DSA kernels for Mistral 5 / NemoChonk (pure MSL 3).
// Appended into gpu.source after nemo_decode.metal (reuses MKNemo, mk_bf16,
// nemo_load_f4_arena). Stores BF16 as raw IEEE-754 RNE ushort bits so Apple7+
// / aarch64-ios compiles without MSL 4 headers or the bfloat keyword.

// ---- BF16 bit & radix helpers -----------------------------------------------

inline ushort nemo_dsa_f32_to_bf16_bits(float v) {
    return ushort(as_type<uint>(mk_bf16(v)) >> 16u);
}

inline ushort nemo_dsa_score_to_bf16_bits(float v) {
    if (!isfinite(v)) return 0xFF7Fu; // BF16 finfo min (-3.3895314e38)
    const ushort b = nemo_dsa_f32_to_bf16_bits(v);
    if (b == 0x8000u) return 0x0000u; // -0.0 -> +0.0
    if (b == 0x7F80u) return 0x7F7Fu; // finite overflow -> finfo max
    if (b == 0xFF80u) return 0xFF7Fu; // finite underflow -> finfo min
    return b;
}

inline float4 nemo_dsa_bf16x4_to_f4(ushort4 b) {
    return as_type<float4>(uint4(uint(b.x), uint(b.y), uint(b.z), uint(b.w)) << 16u);
}

// Ascending uint radix key for IEEE-754 BF16 bits: NaN -> lowest, -0.0 -> +0.0.
inline uint nemo_bf16_asc_key(ushort b) {
    if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u) return 0x0000u;
    if (b == 0x8000u) b = 0x0000u;
    return (b & 0x8000u) ? uint((~b) & 0xFFFFu) : uint(b | 0x8000u);
}

inline float4 nemo_dsa_ld_f4(device const float *arena, ulong off, bool al4) {
    return al4 ? *reinterpret_cast<device const float4 *>(arena + off) : nemo_load_f4_arena(arena, off);
}

inline ushort nemo_dsa_h4_pack(float d0, float d1, float d2, float d3,
                               float w0, float w1, float w2, float w3, float scale) {
    if (!isfinite(d0) || !isfinite(d1) || !isfinite(d2) || !isfinite(d3) ||
        !isfinite(w0) || !isfinite(w1) || !isfinite(w2) || !isfinite(w3)) return 0xFF7Fu;
    float t = fma(d0 > 0.0f ? d0 : 0.0f, w0 * scale, 0.0f);
    t = fma(d1 > 0.0f ? d1 : 0.0f, w1 * scale, t);
    t = fma(d2 > 0.0f ? d2 : 0.0f, w2 * scale, t);
    t = fma(d3 > 0.0f ? d3 : 0.0f, w3 * scale, t);
    return nemo_dsa_score_to_bf16_bits(t);
}

// ---- 1. BF16 KV + indexer-K cache append ------------------------------------
// Buffers: [0=arena, 1=k_cache, 2=v_cache, 3=idx_k_cache, 8=MKNemo].
// Grid: rows * max(p.n, p.m), group: min(grid, 256).
kernel void mk_nemo_dsa_append_bf16(device const float *arena [[buffer(0)]],
                                    device ushort *k_cache [[buffer(1)]],
                                    device ushort *v_cache [[buffer(2)]],
                                    device ushort *idx_k_cache [[buffer(3)]],
                                    constant MKNemo &p [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]]) {
    const uint width = max(p.n, p.m);
    if (width == 0u || ulong(gid) >= ulong(p.rows) * ulong(width)) return;
    const uint r = gid / width, c = gid % width, row = p.row0 + r, cache_row = p.pos + row;
    if (c < p.n) {
        const ulong dst = ulong(cache_row) * p.n + c;
        k_cache[dst] = nemo_dsa_f32_to_bf16_bits(arena[p.x_off + ulong(row) * p.x_stride + c]);
        v_cache[dst] = nemo_dsa_f32_to_bf16_bits(arena[p.y_off + ulong(row) * p.y_stride + c]);
    }
    if (c < p.m) {
        idx_k_cache[ulong(cache_row) * p.m + c] =
            nemo_dsa_f32_to_bf16_bits(arena[p.z_off + ulong(row) * p.z_stride + c]);
    }
}

// ---- 2. BF16 DSA indexer scorer (decode / verify / fallback) ----------------
// Buffers: [0=arena, 1=idx_k_cache, 2=scores_bf16, 8=MKNemo].
// Grid: ((p.n + 15) / 16) * 32, group: min(grid, 128) (1 simdgroup per 16 keys).
kernel void mk_nemo_dsa_score_h4_d128_bf16(device const float *arena [[buffer(0)]],
                                           device const ushort *idx_k_cache [[buffer(1)]],
                                           device ushort *scores_bf16 [[buffer(2)]],
                                           constant MKNemo &p [[buffer(8)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint k_start = (gid / 32u) * 16u;
    if (k_start >= p.n || p.rows == 0u || p.dim == 0u || (p.dim & 3u) != 0u) return;
    const uint ih = min(p.idx_heads, 8u);
    if (ih == 0u) return;
    const uint k_end = min(k_start + 16u, p.n);
    const uint q_pos_last = p.pos + p.row0 + (p.rows - 1u);
    if (k_start > q_pos_last) {
        if (lane == 0u) {
            for (uint r = 0u; r < p.rows; ++r) {
                for (uint kp = k_start; kp < k_end; ++kp) scores_bf16[ulong(r) * p.capacity + kp] = 0xFF7Fu;
            }
        }
        return;
    }

    if (ih == 4u && p.dim == 128u) {
        const uint d_off = lane * 4u;
        const bool q_al4 = ((p.x_off | p.x_stride) & 3u) == 0u;
        if (p.rows == 1u) {
            const uint row = p.row0, q_pos = p.pos + row;
            const ulong qb = ulong(p.x_off) + ulong(row) * p.x_stride + d_off;
            const float4 q0 = nemo_dsa_ld_f4(arena, qb + 0ul, q_al4), q1 = nemo_dsa_ld_f4(arena, qb + 128ul, q_al4);
            const float4 q2 = nemo_dsa_ld_f4(arena, qb + 256ul, q_al4), q3 = nemo_dsa_ld_f4(arena, qb + 384ul, q_al4);
            const ulong wb = ulong(p.y_off) + ulong(row) * p.y_stride;
            const float w0 = arena[wb], w1 = arena[wb + 1ul], w2 = arena[wb + 2ul], w3 = arena[wb + 3ul];
            for (uint kp = k_start; kp < k_end; ++kp) {
                if (kp > q_pos) { if (lane == 0u) scores_bf16[kp] = 0xFF7Fu; continue; }
                const float4 kf = nemo_dsa_bf16x4_to_f4(*reinterpret_cast<device const ushort4 *>(idx_k_cache + ulong(kp) * 128ul + d_off));
                const float d0 = simd_sum(dot(q0, kf)), d1 = simd_sum(dot(q1, kf));
                const float d2 = simd_sum(dot(q2, kf)), d3 = simd_sum(dot(q3, kf));
                if (lane == 0u) scores_bf16[kp] = nemo_dsa_h4_pack(d0, d1, d2, d3, w0, w1, w2, w3, p.scale);
            }
            return;
        }
        for (uint kp = k_start; kp < k_end; ++kp) {
            const float4 kf = nemo_dsa_bf16x4_to_f4(*reinterpret_cast<device const ushort4 *>(idx_k_cache + ulong(kp) * 128ul + d_off));
            for (uint r = 0u; r < p.rows; ++r) {
                const uint row = p.row0 + r;
                if (kp > p.pos + row) { if (lane == 0u) scores_bf16[ulong(r) * p.capacity + kp] = 0xFF7Fu; continue; }
                const ulong qb = ulong(p.x_off) + ulong(row) * p.x_stride + d_off;
                const float d0 = simd_sum(dot(nemo_dsa_ld_f4(arena, qb + 0ul, q_al4), kf));
                const float d1 = simd_sum(dot(nemo_dsa_ld_f4(arena, qb + 128ul, q_al4), kf));
                const float d2 = simd_sum(dot(nemo_dsa_ld_f4(arena, qb + 256ul, q_al4), kf));
                const float d3 = simd_sum(dot(nemo_dsa_ld_f4(arena, qb + 384ul, q_al4), kf));
                if (lane == 0u) {
                    const ulong wb = ulong(p.y_off) + ulong(row) * p.y_stride;
                    scores_bf16[ulong(r) * p.capacity + kp] = nemo_dsa_h4_pack(
                        d0, d1, d2, d3, arena[wb], arena[wb + 1ul], arena[wb + 2ul], arena[wb + 3ul], p.scale);
                }
            }
        }
        return;
    }

    const uint d4_cnt = p.dim >> 2u;
    const bool cache_k = (d4_cnt <= 64u);
    for (uint kp = k_start; kp < k_end; ++kp) {
        device const ushort4 *kr4 = reinterpret_cast<device const ushort4 *>(idx_k_cache + ulong(kp) * p.dim);
        float4 k_reg[2];
        if (cache_k) {
            for (uint i = 0u, d4 = lane; d4 < d4_cnt; d4 += 32u, ++i) k_reg[i] = nemo_dsa_bf16x4_to_f4(kr4[d4]);
        }
        for (uint r = 0u; r < p.rows; ++r) {
            const uint row = p.row0 + r;
            if (kp > p.pos + row) { if (lane == 0u) scores_bf16[ulong(r) * p.capacity + kp] = 0xFF7Fu; continue; }
            const ulong q_row = ulong(p.x_off) + ulong(row) * p.x_stride;
            device const float *w_row = arena + p.y_off + ulong(row) * p.y_stride;
            float total = 0.0f;
            for (uint h = 0u; h < ih; ++h) {
                const ulong qh = q_row + ulong(h) * p.dim;
                float acc = 0.0f;
                for (uint i = 0u, d4 = lane; d4 < d4_cnt; d4 += 32u, ++i) {
                    const float4 kv = cache_k ? k_reg[i] : nemo_dsa_bf16x4_to_f4(kr4[d4]);
                    acc += dot(nemo_load_f4_arena(arena, qh + ulong(d4) * 4ul), kv);
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    if (!isfinite(acc) || !isfinite(w_row[h])) total = NAN;
                    else total = fma(acc > 0.0f ? acc : 0.0f, w_row[h] * p.scale, total);
                }
            }
            if (lane == 0u) scores_bf16[ulong(r) * p.capacity + kp] = nemo_dsa_score_to_bf16_bits(total);
        }
    }
}

// ---- 3. Deterministic 16-bit 2-pass radix top-k -----------------------------
// Buffers: [0=scores_bf16, 1=selected, 8=MKNemo]. Grid: p.rows * 512, group: 512.
// Strictly-greater in [0, greater_total), ties in [greater_total, topk), lowest-index-first.
kernel void mk_nemo_dsa_topk_16bit(device const ushort *scores_bf16 [[buffer(0)]],
                                   device uint *selected [[buffer(1)]],
                                   constant MKNemo &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint lid [[thread_position_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = 512u, SIMDS = THREADS / 32u;
    threadgroup atomic_uint hist[256];
    threadgroup uint state[4], tg_g[SIMDS], tg_t[SIMDS];

    if (tgid >= p.rows || p.topk == 0u) return;
    const uint r = tgid, valid_len = min(p.pos + p.row0 + r + 1u, p.n);
    device const ushort *s_row = scores_bf16 + ulong(r) * p.capacity;
    device uint *out = selected + ulong(r) * p.topk;
    if (valid_len <= p.topk) {
        for (uint i = lid; i < p.topk; i += THREADS) out[i] = (i < valid_len) ? i : 0u;
        return;
    }

    if (lid < 256u) atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < valid_len; i += THREADS)
        atomic_fetch_add_explicit(&hist[nemo_bf16_asc_key(s_row[i]) >> 8u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint greater = 0u, thr_hi = 0u;
        for (int h = 255; h >= 0; --h) {
            const uint c = atomic_load_explicit(&hist[h], memory_order_relaxed);
            if (greater + c >= p.topk) { thr_hi = uint(h); break; }
            greater += c;
        }
        state[0] = thr_hi; state[1] = greater;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 256u) atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thr_hi = state[0];
    for (uint i = lid; i < valid_len; i += THREADS) {
        const uint key = nemo_bf16_asc_key(s_row[i]);
        if ((key >> 8u) == thr_hi) atomic_fetch_add_explicit(&hist[key & 0xFFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint greater = state[1], thr_lo = 0u;
        for (int l = 255; l >= 0; --l) {
            const uint c = atomic_load_explicit(&hist[l], memory_order_relaxed);
            if (greater + c >= p.topk) { thr_lo = uint(l); break; }
            greater += c;
        }
        state[2] = (thr_hi << 8u) | thr_lo; state[3] = greater;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr_key = state[2], greater_total = state[3];
    const uint seg = (valid_len + THREADS - 1u) / THREADS;
    const uint s0 = lid * seg, s1 = (s0 < valid_len) ? (min(valid_len - s0, seg) + s0) : s0;
    uint local_g = 0u, local_t = 0u;
    for (uint i = s0; i < s1; ++i) {
        const uint key = nemo_bf16_asc_key(s_row[i]);
        local_g += (key > thr_key) ? 1u : 0u;
        local_t += (key == thr_key) ? 1u : 0u;
    }
    const uint pre_g = simd_prefix_exclusive_sum(local_g), pre_t = simd_prefix_exclusive_sum(local_t);
    if (lane == 31u) { tg_g[simd] = pre_g + local_g; tg_t[simd] = pre_t + local_t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint sg = simd_prefix_exclusive_sum((lane < SIMDS) ? tg_g[lane] : 0u);
        const uint st = simd_prefix_exclusive_sum((lane < SIMDS) ? tg_t[lane] : 0u);
        if (lane < SIMDS) { tg_g[lane] = sg; tg_t[lane] = st; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos_g = tg_g[simd] + pre_g, pos_t = greater_total + tg_t[simd] + pre_t;
    if (local_g > 0u || (local_t > 0u && pos_t < p.topk)) {
        for (uint j = s0; j < s1; ++j) {
            const uint key = nemo_bf16_asc_key(s_row[j]);
            if (key > thr_key) { if (pos_g < p.topk) out[pos_g++] = j; }
            else if (key == thr_key) { if (pos_t < p.topk) out[pos_t++] = j; }
        }
    }
}

// ---- 4. Multi-block 1M decode radix top-k (rows == 1, nb in 1..64) ----------
// Fixed rp_scratch layout (uint indices, 33,424 uints = 133,696 B):
//   [0..255] hist_hi, [256..511] hist_lo, [512..527] state (0=thr_hi, 1=gr_hi, 2=thr_key, 3=gr_tot),
//   [528..655] block_counts[64*2], [656..33423] thread_counts[64*256*2].
constant uint NEMO_DSA_RP_HIST_HI = 0u;
constant uint NEMO_DSA_RP_HIST_LO = 256u;
constant uint NEMO_DSA_RP_STATE = 512u;
constant uint NEMO_DSA_RP_BLK_CNT = 528u;
constant uint NEMO_DSA_RP_THR_CNT = 656u;
constant uint NEMO_DSA_RP_MAX_NB = 64u;
constant uint NEMO_DSA_RP_THREADS = 256u;

inline uint nemo_dsa_rp_valid_len(constant MKNemo &p) { return min(p.pos + p.row0 + 1u, p.n); }

inline void nemo_dsa_rp_range(uint block, uint nb, uint valid_len, thread uint &start, thread uint &end) {
    const uint block_size = (valid_len + nb - 1u) / nb;
    start = block * block_size;
    end = (start < valid_len) ? (min(valid_len - start, block_size) + start) : start;
}

// Buffers: [0=rp_scratch, 8=MKNemo]. Grid: 256, group: 256.
kernel void mk_nemo_dsa_topk_rp_clear(device uint *rp_scratch [[buffer(0)]],
                                      constant MKNemo &p [[buffer(8)]],
                                      uint lid [[thread_position_in_threadgroup]]) {
    (void)p;
    rp_scratch[NEMO_DSA_RP_HIST_HI + lid] = 0u;
    rp_scratch[NEMO_DSA_RP_HIST_LO + lid] = 0u;
    if (lid < 16u) rp_scratch[NEMO_DSA_RP_STATE + lid] = 0u;
    if (lid < NEMO_DSA_RP_MAX_NB * 2u) rp_scratch[NEMO_DSA_RP_BLK_CNT + lid] = 0u;
}

// Buffers: [0=scores_bf16, 1=rp_scratch, 8=MKNemo]. Grid: nb * 256, group: 256 (nb = p.m).
kernel void mk_nemo_dsa_topk_rp_hist_hi(device const ushort *scores_bf16 [[buffer(0)]],
                                        device atomic_uint *rp_scratch [[buffer(1)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lid [[thread_position_in_threadgroup]]) {
    const uint nb = clamp(p.m, 1u, NEMO_DSA_RP_MAX_NB);
    if (p.rows != 1u || p.topk == 0u || tgid >= nb) return;
    const uint valid_len = nemo_dsa_rp_valid_len(p);
    if (valid_len <= p.topk) return;
    uint start, end;
    nemo_dsa_rp_range(tgid, nb, valid_len, start, end);
    if (start >= end) return;
    threadgroup atomic_uint local_hist[256];
    atomic_store_explicit(&local_hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = start + lid; i < end; i += NEMO_DSA_RP_THREADS)
        atomic_fetch_add_explicit(&local_hist[nemo_bf16_asc_key(scores_bf16[i]) >> 8u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&local_hist[lid], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&rp_scratch[NEMO_DSA_RP_HIST_HI + lid], c, memory_order_relaxed);
}

// Buffers: [0=rp_scratch, 8=MKNemo]. Grid: 256, group: 256.
kernel void mk_nemo_dsa_topk_rp_reduce_hi(device uint *rp_scratch [[buffer(0)]],
                                          constant MKNemo &p [[buffer(8)]],
                                          uint lid [[thread_position_in_threadgroup]]) {
    if (p.rows != 1u || p.topk == 0u || lid != 0u || nemo_dsa_rp_valid_len(p) <= p.topk) return;
    uint greater = 0u, thr_hi = 0u;
    for (int h = 255; h >= 0; --h) {
        const uint c = rp_scratch[NEMO_DSA_RP_HIST_HI + uint(h)];
        if (greater + c >= p.topk) { thr_hi = uint(h); break; }
        greater += c;
    }
    rp_scratch[NEMO_DSA_RP_STATE + 0u] = thr_hi;
    rp_scratch[NEMO_DSA_RP_STATE + 1u] = greater;
}

// Buffers: [0=scores_bf16, 1=rp_scratch, 8=MKNemo]. Grid: nb * 256, group: 256 (nb = p.m).
kernel void mk_nemo_dsa_topk_rp_hist_lo(device const ushort *scores_bf16 [[buffer(0)]],
                                        device atomic_uint *rp_scratch [[buffer(1)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lid [[thread_position_in_threadgroup]]) {
    const uint nb = clamp(p.m, 1u, NEMO_DSA_RP_MAX_NB);
    if (p.rows != 1u || p.topk == 0u || tgid >= nb) return;
    const uint valid_len = nemo_dsa_rp_valid_len(p);
    if (valid_len <= p.topk) return;
    uint start, end;
    nemo_dsa_rp_range(tgid, nb, valid_len, start, end);
    if (start >= end) return;
    threadgroup atomic_uint local_hist[256];
    atomic_store_explicit(&local_hist[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thr_hi = atomic_load_explicit(&rp_scratch[NEMO_DSA_RP_STATE + 0u], memory_order_relaxed);
    for (uint i = start + lid; i < end; i += NEMO_DSA_RP_THREADS) {
        const uint key = nemo_bf16_asc_key(scores_bf16[i]);
        if ((key >> 8u) == thr_hi) atomic_fetch_add_explicit(&local_hist[key & 0xFFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&local_hist[lid], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&rp_scratch[NEMO_DSA_RP_HIST_LO + lid], c, memory_order_relaxed);
}

// Buffers: [0=rp_scratch, 8=MKNemo]. Grid: 256, group: 256.
kernel void mk_nemo_dsa_topk_rp_reduce_lo(device uint *rp_scratch [[buffer(0)]],
                                          constant MKNemo &p [[buffer(8)]],
                                          uint lid [[thread_position_in_threadgroup]]) {
    if (p.rows != 1u || p.topk == 0u || lid != 0u || nemo_dsa_rp_valid_len(p) <= p.topk) return;
    const uint thr_hi = rp_scratch[NEMO_DSA_RP_STATE + 0u];
    uint greater = rp_scratch[NEMO_DSA_RP_STATE + 1u], thr_lo = 0u;
    for (int l = 255; l >= 0; --l) {
        const uint c = rp_scratch[NEMO_DSA_RP_HIST_LO + uint(l)];
        if (greater + c >= p.topk) { thr_lo = uint(l); break; }
        greater += c;
    }
    rp_scratch[NEMO_DSA_RP_STATE + 2u] = (thr_hi << 8u) | thr_lo;
    rp_scratch[NEMO_DSA_RP_STATE + 3u] = greater;
}

// Buffers: [0=scores_bf16, 1=rp_scratch, 8=MKNemo]. Grid: nb * 256, group: 256 (nb = p.m).
kernel void mk_nemo_dsa_topk_rp_count(device const ushort *scores_bf16 [[buffer(0)]],
                                      device uint *rp_scratch [[buffer(1)]],
                                      constant MKNemo &p [[buffer(8)]],
                                      uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SIMDS = NEMO_DSA_RP_THREADS / 32u;
    threadgroup uint tg_g[SIMDS], tg_t[SIMDS];
    const uint nb = clamp(p.m, 1u, NEMO_DSA_RP_MAX_NB);
    if (p.rows != 1u || p.topk == 0u || tgid >= nb) return;
    const uint valid_len = nemo_dsa_rp_valid_len(p);
    if (valid_len <= p.topk) return;
    uint start, end;
    nemo_dsa_rp_range(tgid, nb, valid_len, start, end);
    const uint thr_key = rp_scratch[NEMO_DSA_RP_STATE + 2u];
    uint local_g = 0u, local_t = 0u;
    if (start < end) {
        const uint seg = (end - start + NEMO_DSA_RP_THREADS - 1u) / NEMO_DSA_RP_THREADS;
        const uint s0 = start + lid * seg, s1 = (s0 < end) ? (min(end - s0, seg) + s0) : s0;
        for (uint i = s0; i < s1; ++i) {
            const uint key = nemo_bf16_asc_key(scores_bf16[i]);
            local_g += (key > thr_key) ? 1u : 0u;
            local_t += (key == thr_key) ? 1u : 0u;
        }
    }
    const uint tc_base = NEMO_DSA_RP_THR_CNT + (tgid * NEMO_DSA_RP_THREADS + lid) * 2u;
    rp_scratch[tc_base + 0u] = local_g;
    rp_scratch[tc_base + 1u] = local_t;
    const uint sg = simd_sum(local_g), st = simd_sum(local_t);
    if (lane == 0u) { tg_g[simd] = sg; tg_t[simd] = st; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint sum_g = simd_sum((lane < SIMDS) ? tg_g[lane] : 0u);
        const uint sum_t = simd_sum((lane < SIMDS) ? tg_t[lane] : 0u);
        if (lane == 0u) {
            const uint bc_base = NEMO_DSA_RP_BLK_CNT + tgid * 2u;
            rp_scratch[bc_base + 0u] = sum_g;
            rp_scratch[bc_base + 1u] = sum_t;
        }
    }
}

// Buffers: [0=scores_bf16, 1=selected, 2=rp_scratch, 8=MKNemo]. Grid: nb * 256, group: 256 (nb = p.m).
kernel void mk_nemo_dsa_topk_rp_emit(device const ushort *scores_bf16 [[buffer(0)]],
                                     device uint *selected [[buffer(1)]],
                                     device const uint *rp_scratch [[buffer(2)]],
                                     constant MKNemo &p [[buffer(8)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint lid [[thread_position_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SIMDS = NEMO_DSA_RP_THREADS / 32u;
    threadgroup uint tg_g[SIMDS], tg_t[SIMDS];
    const uint nb = clamp(p.m, 1u, NEMO_DSA_RP_MAX_NB);
    if (p.rows != 1u || p.topk == 0u || tgid >= nb) return;
    const uint valid_len = nemo_dsa_rp_valid_len(p);
    if (valid_len <= p.topk) {
        if (tgid == 0u) {
            for (uint i = lid; i < p.topk; i += NEMO_DSA_RP_THREADS) selected[i] = (i < valid_len) ? i : 0u;
        }
        return;
    }
    uint start, end;
    nemo_dsa_rp_range(tgid, nb, valid_len, start, end);
    if (start >= end) return;
    const uint thr_key = rp_scratch[NEMO_DSA_RP_STATE + 2u];
    const uint greater_total = rp_scratch[NEMO_DSA_RP_STATE + 3u];
    uint blk_g = 0u, blk_t = 0u;
    for (uint b = 0u; b < tgid; ++b) {
        blk_g += rp_scratch[NEMO_DSA_RP_BLK_CNT + b * 2u + 0u];
        blk_t += rp_scratch[NEMO_DSA_RP_BLK_CNT + b * 2u + 1u];
    }
    const uint tc_base = NEMO_DSA_RP_THR_CNT + (tgid * NEMO_DSA_RP_THREADS + lid) * 2u;
    const uint local_g = rp_scratch[tc_base + 0u], local_t = rp_scratch[tc_base + 1u];
    const uint pre_g = simd_prefix_exclusive_sum(local_g), pre_t = simd_prefix_exclusive_sum(local_t);
    if (lane == 31u) { tg_g[simd] = pre_g + local_g; tg_t[simd] = pre_t + local_t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint sg = simd_prefix_exclusive_sum((lane < SIMDS) ? tg_g[lane] : 0u);
        const uint st = simd_prefix_exclusive_sum((lane < SIMDS) ? tg_t[lane] : 0u);
        if (lane < SIMDS) { tg_g[lane] = sg; tg_t[lane] = st; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos_g = blk_g + tg_g[simd] + pre_g, pos_t = greater_total + blk_t + tg_t[simd] + pre_t;
    if (local_g > 0u || (local_t > 0u && pos_t < p.topk)) {
        const uint seg = (end - start + NEMO_DSA_RP_THREADS - 1u) / NEMO_DSA_RP_THREADS;
        const uint s0 = start + lid * seg, s1 = (s0 < end) ? (min(end - s0, seg) + s0) : s0;
        for (uint j = s0; j < s1; ++j) {
            const uint key = nemo_bf16_asc_key(scores_bf16[j]);
            if (key > thr_key) { if (pos_g < p.topk) selected[pos_g++] = j; }
            else if (key == thr_key) { if (pos_t < p.topk) selected[pos_t++] = j; }
        }
    }
}

// ---- 5. Zero-TG-SRAM BF16 sparse / dense MQA attention (dim == 256) ---------
// Buffers: [0=arena, 1=k_cache, 2=v_cache, 3=selected, 4=partials, 8=MKNemo].
// Grid: rows * kv_heads * q_groups * splits * (q_tg * 32), group: q_tg * 32.
kernel void mk_nemo_sparse_mqa_bf16_d256(device float *arena [[buffer(0)]],
                                         device const ushort *k_cache [[buffer(1)]],
                                         device const ushort *v_cache [[buffer(2)]],
                                         device const uint *selected [[buffer(3)]],
                                         device float *partials [[buffer(4)]],
                                         constant MKNemo &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    if (p.dim != 256u || p.heads == 0u || p.kv_heads == 0u || p.heads < p.kv_heads || (p.heads % p.kv_heads) != 0u) return;
    const uint splits = max(min(p.k, 32u), 1u), q_per_kv = p.heads / p.kv_heads;
    const uint q_tg = min(q_per_kv, min((p.u_off > 0u) ? p.u_off : 16u, 16u));
    const uint q_groups = (q_per_kv + q_tg - 1u) / q_tg;
    uint tmp = tgid;
    const uint s = tmp % splits; tmp /= splits;
    const uint qg = tmp % q_groups; tmp /= q_groups;
    const uint kvh = tmp % p.kv_heads; tmp /= p.kv_heads;
    const uint r_local = tmp;
    if (r_local >= p.rows) return;

    const uint row = p.row0 + r_local, valid_len = p.pos + row + 1u;
    const bool use_sparse = ((p.flags & 1u) != 0u) && (valid_len > p.topk);
    const uint eff_len = use_sparse ? p.topk : valid_len;
    const uint chunk = (eff_len + splits - 1u) / splits;
    const uint s_lo = min(s * chunk, eff_len), s_hi = min(s_lo + chunk, eff_len);
    const uint q_in_kv = qg * q_tg + simd;
    const bool active_q = (q_in_kv < q_per_kv);
    const uint qh = kvh * q_per_kv + min(q_in_kv, q_per_kv - 1u);

    if (s_lo >= s_hi) {
        if (active_q) {
            if (splits == 1u) {
                device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(qh) * 256ul;
                for (uint i = 0u; i < 8u; ++i) yp[lane + i * 32u] = 0.0f;
            } else {
                device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * 258ul;
                if (lane == 0u) { pp[0] = -INFINITY; pp[1] = 0.0f; }
                for (uint i = 0u; i < 8u; ++i) pp[2u + lane + i * 32u] = 0.0f;
            }
        }
        return;
    }
    if (!active_q) return;

    const ulong q_row_off = ulong(p.x_off) + ulong(row) * p.x_stride + ulong(qh) * 256ul;
    const float4 q0 = nemo_load_f4_arena(arena, q_row_off + ulong(lane) * 4ul);
    const float4 q1 = nemo_load_f4_arena(arena, q_row_off + 128ul + ulong(lane) * 4ul);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    const ulong kv_stride = ulong(p.kv_heads) * 256ul;
    for (uint pos_idx = s_lo; pos_idx < s_hi; ++pos_idx) {
        const uint k_pos = use_sparse ? selected[ulong(r_local) * p.topk + pos_idx] : pos_idx;
        if (k_pos >= valid_len) continue;
        const ulong kv_off = ulong(k_pos) * kv_stride + ulong(kvh) * 256ul;
        device const ushort4 *kp4 = reinterpret_cast<device const ushort4 *>(k_cache + kv_off);
        device const ushort4 *vp4 = reinterpret_cast<device const ushort4 *>(v_cache + kv_off);
        const float dot_v = simd_sum(dot(q0, nemo_dsa_bf16x4_to_f4(kp4[lane])) +
                                     dot(q1, nemo_dsa_bf16x4_to_f4(kp4[32u + lane]))) * p.scale;
        if (!isfinite(dot_v)) continue;
        const float m_new = max(m_i, dot_v);
        if (m_new > -INFINITY) {
            const float alpha = isfinite(m_i) ? fast::exp2((m_i - m_new) * 1.4426950408889634f) : 0.0f;
            const float p_v = fast::exp2((dot_v - m_new) * 1.4426950408889634f);
            l_i = fma(l_i, alpha, p_v);
            a0 = fma(a0, alpha, p_v * nemo_dsa_bf16x4_to_f4(vp4[lane]));
            a1 = fma(a1, alpha, p_v * nemo_dsa_bf16x4_to_f4(vp4[32u + lane]));
            m_i = m_new;
        }
    }
    if (splits == 1u) {
        const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;
        const float4 o0 = a0 * inv_l, o1 = a1 * inv_l;
        const ulong y_row_off = ulong(p.y_off) + ulong(row) * p.y_stride + ulong(qh) * 256ul;
        if ((y_row_off & 3ul) == 0ul) {
            *reinterpret_cast<device float4 *>(arena + y_row_off + ulong(lane) * 4ul) = o0;
            *reinterpret_cast<device float4 *>(arena + y_row_off + 128ul + ulong(lane) * 4ul) = o1;
        } else {
            device float *y0 = arena + y_row_off + ulong(lane) * 4ul, *y1 = y0 + 128ul;
            y0[0] = o0.x; y0[1] = o0.y; y0[2] = o0.z; y0[3] = o0.w;
            y1[0] = o1.x; y1[1] = o1.y; y1[2] = o1.z; y1[3] = o1.w;
        }
    } else {
        device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * 258ul;
        if (lane == 0u) { pp[0] = m_i; pp[1] = l_i; }
        device float *p0 = pp + 2u + ulong(lane) * 4ul, *p1 = pp + 130u + ulong(lane) * 4ul;
        p0[0] = a0.x; p0[1] = a0.y; p0[2] = a0.z; p0[3] = a0.w;
        p1[0] = a1.x; p1[1] = a1.y; p1[2] = a1.z; p1[3] = a1.w;
    }
}
