// Pure MSL 3.2 dynamic Tree-DFlash2 and LFM3 tree-verify kernels.
// Concatenated after d1.metal in gpu.source; reuses MK, mk_load, mk_bf16,
// MK_ROUND_BF16, MK_FAST_TRIG (kernels.metal) and df_to_bf16_bits (dflash2.metal).

inline void dft_trig(float ang, uint flags, thread float &c, thread float &s) {
    if (flags & MK_FAST_TRIG) {
        c = metal::fast::cos(ang);
        s = metal::fast::sin(ang);
    } else {
        c = metal::precise::cos(ang);
        s = metal::precise::sin(ang);
    }
}

inline float4 dft_load_w4_al8(device const uchar *w, ulong w_off, uint dtype, uint lane) {
    if (dtype == 2u && ((w_off & 7ul) == 0ul)) {
        const ushort4 wh = reinterpret_cast<device const ushort4 *>(w + w_off)[lane];
        return as_type<float4>(uint4(wh) << 16u);
    }
    const uint base = lane * 4u;
    return float4(
        mk_load(w, w_off, dtype, base + 0u),
        mk_load(w, w_off, dtype, base + 1u),
        mk_load(w, w_off, dtype, base + 2u),
        mk_load(w, w_off, dtype, base + 3u));
}

inline float dft_logsumexp_pair(thread const float *vals, uint count) {
    float mx = -INFINITY;
    for (uint i = 0u; i < count; ++i) mx = max(mx, vals[i]);
    if (mx == -INFINITY) return -INFINITY;
    if (mx == INFINITY) return INFINITY;
    float s = 0.0f;
    for (uint i = 0u; i < count; ++i) {
        if (vals[i] > -INFINITY) s += metal::precise::exp(vals[i] - mx);
    }
    return (s > 0.0f) ? (mx + metal::precise::log(s)) : -INFINITY;
}

inline float dft_lse_diff(float lse_top, float lse_all) {
    if (lse_all == -INFINITY) return (lse_top == -INFINITY) ? 0.0f : -INFINITY;
    if (lse_all == INFINITY) return (lse_top == INFINITY) ? 0.0f : -INFINITY;
    if (lse_top == -INFINITY) return -INFINITY;
    return min(0.0f, lse_top - lse_all);
}

// ---- 1. Interleaved RoPE (rope_is_neox_style == false) ----------------------
// Buffers: 0=arena, 1=freqs.
// MK: rows, row0, pos, x, xs, z (freq_off), heads, dim, rot, flags (MK_FAST_TRIG).
// Grid: rows * heads * (rot / 2).
kernel void df_rope_interleaved(
    device float *arena [[buffer(0)]],
    device const float *freqs [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint half_rot = p.rot >> 1u;
    if (half_rot == 0u) return;
    const uint per_row = p.heads * half_rot;
    if (gid >= p.rows * per_row) return;
    const uint r = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_rot;
    const uint i = rem % half_rot;
    const uint row = p.row0 + r;
    const float ang = float(p.pos + row) * freqs[ulong(p.z) + i];
    float c, s;
    dft_trig(ang, p.flags, c, s);
    device float *hp = arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * p.dim;
    const float x0 = hp[2u * i];
    const float x1 = hp[2u * i + 1u];
    hp[2u * i]      = x0 * c - x1 * s;
    hp[2u * i + 1u] = x0 * s + x1 * c;
}

// ---- 2. Fused RMSNorm + interleaved RoPE (in-place in arena) ----------------
// Buffers: 0=norm_w, 1=arena, 2=freqs.
// MK: rows, row0, pos, x, xs, z (freq_off), heads, dim, rot, w (w_off), dtype, eps, flags.
// Grid: rows * heads * grp (1 TG per (r, h); register-resident fast path for grp=32, dim=128).
kernel void df_rmsnorm_rope_il(
    device const uchar *norm_w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    device const float *freqs [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint total_heads = p.rows * p.heads;
    if (tgid >= total_heads || p.dim == 0u || p.dim > 256u || tg > 256u || p.heads == 0u) return;
    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    const uint row = p.row0 + r;
    const uint pos = p.pos + row;
    const uint half_rot = p.rot >> 1u;
    device float *hp = arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * p.dim;

    // Fast 1-SIMD register-resident path for dim == 128 (each lane owns 2 interleaved pairs).
    if (tg == 32u && p.dim == 128u && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
        device float4 *xp4 = reinterpret_cast<device float4 *>(hp);
        const float4 xv = xp4[lane];
        const float tot = simd_sum(dot(xv, xv));
        const float inv = metal::precise::rsqrt(tot / 128.0f + p.eps);
        const float4 wv = dft_load_w4_al8(norm_w, p.w, p.dtype, lane);
        float4 nv = xv * inv * wv;
        const uint i0 = 2u * lane;
        const uint i1 = i0 + 1u;
        if (i0 < half_rot) {
            float c0, s0;
            dft_trig(float(pos) * freqs[ulong(p.z) + i0], p.flags, c0, s0);
            const float x0 = nv.x, x1 = nv.y;
            nv.x = x0 * c0 - x1 * s0;
            nv.y = x0 * s0 + x1 * c0;
        }
        if (i1 < half_rot) {
            float c1, s1;
            dft_trig(float(pos) * freqs[ulong(p.z) + i1], p.flags, c1, s1);
            const float x0 = nv.z, x1 = nv.w;
            nv.z = x0 * c1 - x1 * s1;
            nv.w = x0 * s1 + x1 * c1;
        }
        xp4[lane] = nv;
        return;
    }

    // Generic path for any dim <= 256, even rot <= dim, and any TG size (32..256, multiple of 32).
    threadgroup float partial[9];
    threadgroup float tg_norm[256];
    float acc = 0.0f;
    for (uint d = lid; d < p.dim; d += tg) {
        const float v = hp[d];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0u && simd < 8u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint nsimd = (tg + 31u) >> 5u;
        const float s = simd_sum(lane < nsimd ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(s / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[8];
    for (uint d = lid; d < p.dim; d += tg) {
        tg_norm[d] = mk_load(norm_w, p.w, p.dtype, d) * (hp[d] * inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < half_rot; i += tg) {
        float c, s;
        dft_trig(float(pos) * freqs[ulong(p.z) + i], p.flags, c, s);
        const float x0 = tg_norm[2u * i];
        const float x1 = tg_norm[2u * i + 1u];
        hp[2u * i]      = x0 * c - x1 * s;
        hp[2u * i + 1u] = x0 * s + x1 * c;
    }
    for (uint d = 2u * half_rot + lid; d < p.dim; d += tg) {
        hp[d] = tg_norm[d];
    }
}

// ---- 3. Fused RMSNorm + interleaved RoPE + BF16 ring store ------------------
// Buffers: 0=norm_w, 1=arena, 2=freqs, 3=k_ring (BF16 ushort*, matches df_rmsnorm_rope_ring_store).
// MK: rows, row0, pos, x, xs, z (freq_off), heads, dim, rot, w (w_off), dtype, eps, capacity, flags.
// Always writes k_ring[(pos % capacity) * (heads * dim) + h * dim + d].
// Also writes back to arena when (p.flags & 1u) != 0u.
kernel void df_rmsnorm_rope_il_ring_store(
    device const uchar *norm_w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    device const float *freqs [[buffer(2)]],
    device ushort *k_ring [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint total_heads = p.rows * p.heads;
    if (tgid >= total_heads || p.dim == 0u || p.dim > 256u || tg > 256u || p.heads == 0u || p.capacity == 0u) return;
    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    const uint row = p.row0 + r;
    const uint pos = p.pos + row;
    const uint half_rot = p.rot >> 1u;
    const uint slot = pos % p.capacity;
    const ulong kv_width = ulong(p.heads) * p.dim;
    const ulong ring_base = ulong(slot) * kv_width + ulong(h) * p.dim;
    const bool write_arena = (p.flags & 1u) != 0u;
    device float *hp = arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * p.dim;

    if (tg == 32u && p.dim == 128u && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
        device float4 *xp4 = reinterpret_cast<device float4 *>(hp);
        const float4 xv = xp4[lane];
        const float tot = simd_sum(dot(xv, xv));
        const float inv = metal::precise::rsqrt(tot / 128.0f + p.eps);
        const float4 wv = dft_load_w4_al8(norm_w, p.w, p.dtype, lane);
        float4 nv = xv * inv * wv;
        const uint i0 = 2u * lane;
        const uint i1 = i0 + 1u;
        if (i0 < half_rot) {
            float c0, s0;
            dft_trig(float(pos) * freqs[ulong(p.z) + i0], p.flags, c0, s0);
            const float x0 = nv.x, x1 = nv.y;
            nv.x = x0 * c0 - x1 * s0;
            nv.y = x0 * s0 + x1 * c0;
        }
        if (i1 < half_rot) {
            float c1, s1;
            dft_trig(float(pos) * freqs[ulong(p.z) + i1], p.flags, c1, s1);
            const float x0 = nv.z, x1 = nv.w;
            nv.z = x0 * c1 - x1 * s1;
            nv.w = x0 * s1 + x1 * c1;
        }
        device ushort4 *kp4 = reinterpret_cast<device ushort4 *>(k_ring + ring_base);
        kp4[lane] = ushort4(
            df_to_bf16_bits(nv.x), df_to_bf16_bits(nv.y),
            df_to_bf16_bits(nv.z), df_to_bf16_bits(nv.w));
        if (write_arena) xp4[lane] = nv;
        return;
    }

    threadgroup float partial[9];
    threadgroup float tg_norm[256];
    float acc = 0.0f;
    for (uint d = lid; d < p.dim; d += tg) {
        const float v = hp[d];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0u && simd < 8u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint nsimd = (tg + 31u) >> 5u;
        const float s = simd_sum(lane < nsimd ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(s / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[8];
    for (uint d = lid; d < p.dim; d += tg) {
        tg_norm[d] = mk_load(norm_w, p.w, p.dtype, d) * (hp[d] * inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < half_rot; i += tg) {
        float c, s;
        dft_trig(float(pos) * freqs[ulong(p.z) + i], p.flags, c, s);
        const float x0 = tg_norm[2u * i];
        const float x1 = tg_norm[2u * i + 1u];
        const float y0 = x0 * c - x1 * s;
        const float y1 = x0 * s + x1 * c;
        k_ring[ring_base + 2u * i]      = df_to_bf16_bits(y0);
        k_ring[ring_base + 2u * i + 1u] = df_to_bf16_bits(y1);
        if (write_arena) {
            hp[2u * i]      = y0;
            hp[2u * i + 1u] = y1;
        }
    }
    for (uint d = 2u * half_rot + lid; d < p.dim; d += tg) {
        const float v = tg_norm[d];
        k_ring[ring_base + d] = df_to_bf16_bits(v);
        if (write_arena) hp[d] = v;
    }
}

// ---- 4. Exact Top-K (K <= 16) + FP32 LSE Stage 1 ----------------------------
// Buffers: 0=logits_arena, 1=part_vals, 2=part_ids, 3=part_lse.
// MK: rows (P = B - 1), row0, n (vocab), x (logits_off), xs (logits_stride),
//     pad_r (shards), m (SK <= 16).
// Grid: P * shards * 256, group 256.
kernel void df2_top16_lse_part(
    device const float *logits_arena [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device uint *part_ids [[buffer(2)]],
    device float *part_lse [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint shards = p.pad_r;
    const uint vocab = p.n;
    const uint top_k = p.m;
    if (shards == 0u || top_k == 0u || top_k > 16u) return;
    const uint r = tgid / shards;
    const uint sh = tgid % shards;
    if (r >= p.rows) return;

    const uint chunk = (vocab + shards - 1u) / shards;
    const uint lo = sh * chunk;
    const uint hi = min(vocab, lo + chunk);
    const uint n_shard = (hi > lo) ? (hi - lo) : 0u;
    device const float *row_p = logits_arena + ulong(p.x) + ulong(p.row0 + r) * p.xs;
    const ulong lse_idx = ulong(r) * shards + sh;
    const ulong out_base = lse_idx * top_k;

    if (n_shard == 0u) {
        if (tid < top_k) {
            part_vals[out_base + tid] = -INFINITY;
            part_ids[out_base + tid] = 0xffffffffu;
        }
        if (tid == 0u) part_lse[lse_idx] = -INFINITY;
        return;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_s[8];
    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];

    // Fast single-pass register-resident path when shard <= 2048 logits.
    if (n_shard <= 2048u) {
        float lv[8];
        uint alive = 0u;
        float tm = -INFINITY;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = lo + tid + j * 256u;
            const bool ok = idx < hi;
            const float val = ok ? row_p[idx] : -INFINITY;
            lv[j] = val;
            if (ok) {
                alive |= (1u << j);
                tm = max(tm, val);
            }
        }

        // Exact FP32 local LSE across threadgroup.
        const float sm = simd_max(tm);
        if (lane == 0u) tg_m[simd] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float rm = simd_max(lane < 8u ? tg_m[lane] : -INFINITY);
            if (lane == 0u) tg_s[0] = rm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float shard_max = tg_s[0];
        float lsum = 0.0f;
        if (shard_max > -INFINITY && shard_max < INFINITY) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if ((alive & (1u << j)) != 0u && lv[j] > -INFINITY) {
                    lsum += metal::precise::exp(lv[j] - shard_max);
                }
            }
        }
        const float ssum = simd_sum(lsum);
        if (lane == 0u) tg_m[simd] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (shard_max == -INFINITY) {
                part_lse[lse_idx] = -INFINITY;
            } else if (shard_max == INFINITY) {
                part_lse[lse_idx] = INFINITY;
            } else {
                float tot = 0.0f;
                for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
                part_lse[lse_idx] = (tot > 0.0f) ? (shard_max + metal::precise::log(tot)) : -INFINITY;
            }
        }

        // Exact local top-k (descending value, tie-break lower id).
        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                const uint idx = lo + tid + j * 256u;
                if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                    best_v = lv[j];
                    best_i = idx;
                    best_j = j;
                }
            }
        }
        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const uint win_id = simd_broadcast_first(bi);
            if (lane == 0u) {
                tg_cand_v[simd * top_k + k] = bv;
                tg_cand_i[simd * top_k + k] = bi;
            }
            if (best_i == win_id && best_j < 8u) {
                alive &= ~(1u << best_j);
                best_v = -INFINITY;
                best_i = 0xffffffffu;
                best_j = 0xffffffffu;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        const uint idx = lo + tid + j * 256u;
                        if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                            best_v = lv[j];
                            best_i = idx;
                            best_j = j;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                        cbv = cv[j];
                        cbi = ci[j];
                        cbj = j;
                    }
                }
            }
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                const uint win_id = simd_broadcast_first(bi);
                if (lane == 0u) {
                    part_vals[out_base + k] = bv;
                    part_ids[out_base + k] = bi;
                }
                if (cbi == win_id && cbj < 4u) {
                    calive &= ~(1u << cbj);
                    cbv = -INFINITY;
                    cbi = 0xffffffffu;
                    cbj = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u) {
                            if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                                cbv = cv[j];
                                cbi = ci[j];
                                cbj = j;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // General fallback for arbitrarily large shards.
    float tm = -INFINITY, ts = 0.0f;
    for (uint idx = lo + tid; idx < hi; idx += 256u) {
        const float val = row_p[idx];
        if (val > tm) {
            ts = (tm == -INFINITY) ? 1.0f : (ts * metal::precise::exp(tm - val) + 1.0f);
            tm = val;
        } else if (val > -INFINITY && tm < INFINITY) {
            ts += metal::precise::exp(val - tm);
        }
    }
    const float sm = simd_max(tm);
    if (lane == 0u) tg_m[simd] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float rm = simd_max(lane < 8u ? tg_m[lane] : -INFINITY);
        if (lane == 0u) tg_s[0] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float shard_max = tg_s[0];
    const float scaled = (ts > 0.0f && shard_max > -INFINITY && shard_max < INFINITY)
        ? (ts * metal::precise::exp(tm - shard_max))
        : 0.0f;
    const float ssum = simd_sum(scaled);
    if (lane == 0u) tg_m[simd] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (shard_max == -INFINITY) {
            part_lse[lse_idx] = -INFINITY;
        } else if (shard_max == INFINITY) {
            part_lse[lse_idx] = INFINITY;
        } else {
            float tot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
            part_lse[lse_idx] = (tot > 0.0f) ? (shard_max + metal::precise::log(tot)) : -INFINITY;
        }
    }

    threadgroup float tg_cut_v;
    threadgroup uint tg_cut_i;
    float cut_v = INFINITY;
    uint cut_i = 0u;
    for (uint k = 0u; k < top_k; ++k) {
        const bool has_cut = (k > 0u);
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint idx = lo + tid; idx < hi; idx += 256u) {
            const float val = row_p[idx];
            if (has_cut && !(val < cut_v || (val == cut_v && idx > cut_i))) continue;
            if (val > bv || (val == bv && idx < bi)) {
                bv = val;
                bi = idx;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_cand_v[simd] = bv;
            tg_cand_i[simd] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                if (tg_cand_v[w] > mv || (tg_cand_v[w] == mv && tg_cand_i[w] < mi)) {
                    mv = tg_cand_v[w];
                    mi = tg_cand_i[w];
                }
            }
            part_vals[out_base + k] = mv;
            part_ids[out_base + k] = mi;
            tg_cut_v = mv;
            tg_cut_i = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut_v = tg_cut_v;
        cut_i = tg_cut_i;
    }
}

// ---- 5. Exact Top-K (K <= 16) + LSE Merge + tail correction mass ------------
// Buffers: 0=part_vals, 1=part_ids, 2=part_lse, 3=out_vals, 4=out_ids, 5=out_cm.
// MK: rows (P), heads (shards), m (SK <= 16).
// Grid: P * 256, group 256.
kernel void df2_top16_lse_merge(
    device const float *part_vals [[buffer(0)]],
    device const uint *part_ids [[buffer(1)]],
    device const float *part_lse [[buffer(2)]],
    device float *out_vals [[buffer(3)]],
    device uint *out_ids [[buffer(4)]],
    device float *out_cm [[buffer(5)]],
    constant MK &p [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (r >= p.rows) return;
    const uint shards = p.heads;
    const uint top_k = p.m;
    if (shards == 0u || top_k == 0u || top_k > 16u) return;
    const uint total = shards * top_k;
    const ulong in_base = ulong(r) * total;
    const ulong out_base = ulong(r) * top_k;
    const ulong lse_base = ulong(r) * shards;

    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];
    threadgroup uint tg_cand_s[128];
    threadgroup float tg_top_v[16];
    threadgroup float tg_m[8];
    threadgroup float tg_s[8];

    // Reduce lse_all across all 256 threads in parallel.
    float lm = -INFINITY, ls = 0.0f;
    for (uint s = tid; s < shards; s += 256u) {
        const float lv = part_lse[lse_base + s];
        if (lv > lm) {
            ls = (lm == -INFINITY) ? 1.0f : (ls * metal::precise::exp(lm - lv) + 1.0f);
            lm = lv;
        } else if (lv > -INFINITY && lm < INFINITY) {
            ls += metal::precise::exp(lv - lm);
        }
    }
    const float slm = simd_max(lm);
    if (lane == 0u) tg_m[simd] = slm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float rm = simd_max(lane < 8u ? tg_m[lane] : -INFINITY);
        if (lane == 0u) tg_s[0] = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float all_max = tg_s[0];
    const float lscaled = (ls > 0.0f && all_max > -INFINITY && all_max < INFINITY)
        ? (ls * metal::precise::exp(lm - all_max))
        : 0.0f;
    const float sls = simd_sum(lscaled);
    if (lane == 0u) tg_m[simd] = sls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (all_max == -INFINITY) {
            tg_s[1] = -INFINITY;
        } else if (all_max == INFINITY) {
            tg_s[1] = INFINITY;
        } else {
            float tot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) tot += tg_m[w];
            tg_s[1] = (tot > 0.0f) ? (all_max + metal::precise::log(tot)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total <= 2048u) {
        float lv[8];
        uint li[8];
        uint alive = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx < total) {
                lv[j] = part_vals[in_base + idx];
                li[j] = part_ids[in_base + idx];
                alive |= (1u << j);
            } else {
                lv[j] = -INFINITY;
                li[j] = 0xffffffffu;
            }
        }

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                    best_v = lv[j];
                    best_i = li[j];
                    best_j = j;
                }
            }
        }

        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            uint bs = (best_j < 8u) ? (tid + best_j * 256u) : 0xffffffffu;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                const uint os = simd_shuffle_down(bs, off);
                if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            const uint win_slot = simd_broadcast_first(bs);
            if (lane == 0u) {
                const uint slot = simd * top_k + k;
                tg_cand_v[slot] = bv;
                tg_cand_i[slot] = bi;
                tg_cand_s[slot] = bs;
            }
            if (best_j < 8u && (tid + best_j * 256u) == win_slot) {
                alive &= ~(1u << best_j);
                best_v = -INFINITY;
                best_i = 0xffffffffu;
                best_j = 0xffffffffu;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                            best_v = lv[j];
                            best_i = li[j];
                            best_j = j;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint cs[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    cs[j] = tg_cand_s[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                    cs[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbs = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && (ci[j] < cbi || (ci[j] == cbi && cs[j] < cbs)))) {
                        cbv = cv[j];
                        cbi = ci[j];
                        cbs = cs[j];
                        cbj = j;
                    }
                }
            }
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                uint bs = cbs;
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    const uint os = simd_shuffle_down(bs, off);
                    if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                        bv = ov;
                        bi = oi;
                        bs = os;
                    }
                }
                const uint win_slot = simd_broadcast_first(bs);
                if (lane == 0u) {
                    out_vals[out_base + k] = bv;
                    out_ids[out_base + k] = bi;
                    tg_top_v[k] = bv;
                }
                if (cbj < 4u && cbs == win_slot) {
                    calive &= ~(1u << cbj);
                    cbv = -INFINITY;
                    cbi = 0xffffffffu;
                    cbs = 0xffffffffu;
                    cbj = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u) {
                            if (cv[j] > cbv || (cv[j] == cbv && (ci[j] < cbi || (ci[j] == cbi && cs[j] < cbs)))) {
                                cbv = cv[j];
                                cbi = ci[j];
                                cbs = cs[j];
                                cbj = j;
                            }
                        }
                    }
                }
            }
            if (lane == 0u) {
                float tv[16];
                for (uint k = 0u; k < top_k; ++k) tv[k] = tg_top_v[k];
                const float lse_top = dft_logsumexp_pair(tv, top_k);
                out_cm[r] = dft_lse_diff(lse_top, tg_s[1]);
            }
        }
        return;
    }

    // General fallback for arbitrarily large shards * top_k.
    threadgroup float tg_cut_v;
    threadgroup uint tg_cut_i;
    threadgroup uint tg_cut_s;
    float cut_v = INFINITY;
    uint cut_i = 0u;
    uint cut_s = 0u;
    for (uint k = 0u; k < top_k; ++k) {
        const bool has_cut = (k > 0u);
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bs = 0xffffffffu;
        for (uint idx = tid; idx < total; idx += 256u) {
            const float val = part_vals[in_base + idx];
            const uint id = part_ids[in_base + idx];
            if (has_cut && !(val < cut_v || (val == cut_v && (id > cut_i || (id == cut_i && idx > cut_s))))) continue;
            if (val > bv || (val == bv && (id < bi || (id == bi && idx < bs)))) {
                bv = val;
                bi = id;
                bs = idx;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            const uint os = simd_shuffle_down(bs, off);
            if (ov > bv || (ov == bv && (oi < bi || (oi == bi && os < bs)))) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == 0u) {
            tg_cand_v[simd] = bv;
            tg_cand_i[simd] = bi;
            tg_cand_s[simd] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            uint ms = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                const float wv = tg_cand_v[w];
                const uint wi = tg_cand_i[w];
                const uint ws = tg_cand_s[w];
                if (wv > mv || (wv == mv && (wi < mi || (wi == mi && ws < ms)))) {
                    mv = wv;
                    mi = wi;
                    ms = ws;
                }
            }
            out_vals[out_base + k] = mv;
            out_ids[out_base + k] = mi;
            tg_top_v[k] = mv;
            tg_cut_v = mv;
            tg_cut_i = mi;
            tg_cut_s = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut_v = tg_cut_v;
        cut_i = tg_cut_i;
        cut_s = tg_cut_s;
    }
    if (tid == 0u) {
        float tv[16];
        for (uint k = 0u; k < top_k; ++k) tv[k] = tg_top_v[k];
        const float lse_top = dft_logsumexp_pair(tv, top_k);
        out_cm[r] = dft_lse_diff(lse_top, tg_s[1]);
    }
}

// ---- 6. Dynamic Tree Lattice Scoring (log-softmax + correction mass) --------
// Buffers: 0=pred_cb, 1=succ_cb, 2=hsel_arena, 3=cand_ids, 4=cand_vals, 5=cand_cm, 6=out_lpo.
// MK: rows (P), n (R, e.g. 256), m (SK, e.g. 16), x (hsel_off), xs (hsel_stride),
//     w (pred_off), s (succ_off), dtype (cb_dtype), pad_k (anchor_token).
// Grid: P * 256, group 256 (1 TG per draft position k = 0..P-1).
// Note: hsel holds proposal rows 0..P-1 directly.
kernel void df2_lattice_tree(
    device const uchar *pred_cb [[buffer(0)]],
    device const uchar *succ_cb [[buffer(1)]],
    device const float *hsel_arena [[buffer(2)]],
    device const uint *cand_ids [[buffer(3)]],
    device const float *cand_vals [[buffer(4)]],
    device const float *cand_cm [[buffer(5)]],
    device float *out_lpo [[buffer(6)]],
    constant MK &p [[buffer(8)]],
    uint k [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (k >= p.rows) return;
    const uint R = p.n;
    const uint SK = p.m;
    if (R == 0u || SK == 0u) return;
    const float cm = cand_cm[k];
    const ulong lpo_pos_base = ulong(k) * SK * SK;
    const ulong h_row_off = ulong(p.x) + ulong(k) * p.xs;
    device const float *hr = hsel_arena + h_row_off;

    // Fast TG-tiled path for R == 256 and SK <= 16 (premultiplies succ_cb[c] * h once).
    if (R == 256u && SK <= 16u) {
        threadgroup float tg_succ_h[16][256];
        threadgroup float tg_cval[16];
        threadgroup uint tg_cvalid[16];

        const float h_val = hr[tid];
        if (tid < SK) {
            const float cv = cand_vals[ulong(k) * SK + tid];
            const uint cid = cand_ids[ulong(k) * SK + tid];
            tg_cval[tid] = cv;
            tg_cvalid[tid] = (cv > -INFINITY && cid != 0xffffffffu) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < SK; ++c) {
            if (tg_cvalid[c] != 0u) {
                const uint succ = cand_ids[ulong(k) * SK + c];
                tg_succ_h[c][tid] = mk_load(succ_cb, p.s, p.dtype, ulong(succ) * 256ul + tid) * h_val;
            } else {
                tg_succ_h[c][tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pi = simd; pi < SK; pi += 8u) {
            const ulong out_row = lpo_pos_base + ulong(pi) * SK;
            if (k == 0u && pi > 0u) {
                if (lane < SK) out_lpo[out_row + lane] = -INFINITY;
                continue;
            }
            const uint pred = (k == 0u) ? p.pad_k : cand_ids[ulong(k - 1u) * SK + pi];
            const bool pred_ok = (pred != 0xffffffffu);
            float pr[8];
            if (pred_ok) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    pr[j] = mk_load(pred_cb, p.w, p.dtype, ulong(pred) * 256ul + lane + 32u * j);
                }
            }
            float my_score = -INFINITY;
            for (uint c = 0u; c < SK; ++c) {
                float sc = -INFINITY;
                if (pred_ok && tg_cvalid[c] != 0u) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        acc = fma(pr[j], tg_succ_h[c][lane + 32u * j], acc);
                    }
                    sc = tg_cval[c] + simd_sum(acc);
                }
                if (lane == c) my_score = sc;
            }
            const float mx = simd_max(lane < SK ? my_score : -INFINITY);
            if (mx == -INFINITY || cm == -INFINITY) {
                if (lane < SK) out_lpo[out_row + lane] = -INFINITY;
            } else if (mx == INFINITY) {
                if (lane < SK) out_lpo[out_row + lane] = (my_score == INFINITY) ? cm : -INFINITY;
            } else {
                const float e = (lane < SK && my_score > -INFINITY) ? metal::precise::exp(my_score - mx) : 0.0f;
                const float z = simd_sum(e);
                const float lse = (z > 0.0f) ? (mx + metal::precise::log(z)) : -INFINITY;
                if (lane < SK) {
                    out_lpo[out_row + lane] = (my_score > -INFINITY && lse > -INFINITY)
                        ? ((my_score - lse) + cm)
                        : -INFINITY;
                }
            }
        }
        return;
    }

    // Generic scalar fallback for arbitrary R and SK.
    threadgroup float tg_sc[8][32];
    for (uint pi = simd; pi < SK; pi += 8u) {
        const ulong out_row = lpo_pos_base + ulong(pi) * SK;
        if (k == 0u && pi > 0u) {
            for (uint c = lane; c < SK; c += 32u) out_lpo[out_row + c] = -INFINITY;
            continue;
        }
        const uint pred = (k == 0u) ? p.pad_k : cand_ids[ulong(k - 1u) * SK + pi];
        const bool pred_ok = (pred != 0xffffffffu);
        if (SK <= 32u) {
            float my_score = -INFINITY;
            for (uint c = 0u; c < SK; ++c) {
                const float cv = cand_vals[ulong(k) * SK + c];
                const uint succ = cand_ids[ulong(k) * SK + c];
                float sc = -INFINITY;
                if (pred_ok && cv > -INFINITY && succ != 0xffffffffu) {
                    float acc = 0.0f;
                    for (uint d = lane; d < R; d += 32u) {
                        const float pr = mk_load(pred_cb, p.w, p.dtype, ulong(pred) * R + d);
                        const float su = mk_load(succ_cb, p.s, p.dtype, ulong(succ) * R + d);
                        acc = fma(pr * hr[d], su, acc);
                    }
                    sc = cv + simd_sum(acc);
                }
                if (lane == c) my_score = sc;
            }
            const float mx = simd_max(lane < SK ? my_score : -INFINITY);
            if (mx == -INFINITY || cm == -INFINITY) {
                if (lane < SK) out_lpo[out_row + lane] = -INFINITY;
            } else if (mx == INFINITY) {
                if (lane < SK) out_lpo[out_row + lane] = (my_score == INFINITY) ? cm : -INFINITY;
            } else {
                const float e = (lane < SK && my_score > -INFINITY) ? metal::precise::exp(my_score - mx) : 0.0f;
                const float z = simd_sum(e);
                const float lse = (z > 0.0f) ? (mx + metal::precise::log(z)) : -INFINITY;
                if (lane < SK) {
                    out_lpo[out_row + lane] = (my_score > -INFINITY && lse > -INFINITY)
                        ? ((my_score - lse) + cm)
                        : -INFINITY;
                }
            }
        } else {
            // Very large SK (> 32): compute score -> out_lpo, then two-pass log-softmax in place.
            float local_m = -INFINITY;
            for (uint c = 0u; c < SK; ++c) {
                const float cv = cand_vals[ulong(k) * SK + c];
                const uint succ = cand_ids[ulong(k) * SK + c];
                float sc = -INFINITY;
                if (pred_ok && cv > -INFINITY && succ != 0xffffffffu) {
                    float acc = 0.0f;
                    for (uint d = lane; d < R; d += 32u) {
                        const float pr = mk_load(pred_cb, p.w, p.dtype, ulong(pred) * R + d);
                        const float su = mk_load(succ_cb, p.s, p.dtype, ulong(succ) * R + d);
                        acc = fma(pr * hr[d], su, acc);
                    }
                    sc = cv + simd_sum(acc);
                }
                if (lane == 0u) out_lpo[out_row + c] = sc;
                local_m = max(local_m, sc);
            }
            if (lane == 0u) tg_sc[simd][0] = local_m;
            simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            const float mx = tg_sc[simd][0];
            if (mx == -INFINITY || cm == -INFINITY) {
                for (uint c = lane; c < SK; c += 32u) out_lpo[out_row + c] = -INFINITY;
            } else if (mx == INFINITY) {
                for (uint c = lane; c < SK; c += 32u) {
                    const float sc = out_lpo[out_row + c];
                    out_lpo[out_row + c] = (sc == INFINITY) ? cm : -INFINITY;
                }
            } else {
                float ls = 0.0f;
                for (uint c = lane; c < SK; c += 32u) {
                    const float sc = out_lpo[out_row + c];
                    if (sc > -INFINITY) ls += metal::precise::exp(sc - mx);
                }
                const float z = simd_sum(ls);
                const float lse = (z > 0.0f) ? (mx + metal::precise::log(z)) : -INFINITY;
                for (uint c = lane; c < SK; c += 32u) {
                    const float sc = out_lpo[out_row + c];
                    out_lpo[out_row + c] = (sc > -INFINITY && lse > -INFINITY) ? ((sc - lse) + cm) : -INFINITY;
                }
            }
        }
    }
}

// ---- 7. Connected Best-First Dynamic Top-N Tree Builder ---------------------
// Buffers: 0=lpo, 1=cand_ids, 2=out_tokens, 3=out_parent, 4=out_depth,
//          5=out_anc_mask, 6=out_prob.
// MK: rows (B = 1 + P), m (SK <= 16), pad_r (N tree nodes, 1..31), pad_k (anchor_token).
// Grid: 32, group 32 (1 simdgroup).
kernel void df2_tree_build(
    device const float *lpo [[buffer(0)]],
    device const uint *cand_ids [[buffer(1)]],
    device uint *out_tokens [[buffer(2)]],
    device int *out_parent [[buffer(3)]],
    device uint *out_depth [[buffer(4)]],
    device uint *out_anc_mask [[buffer(5)]],
    device float *out_prob [[buffer(6)]],
    constant MK &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint P = (p.rows > 1u) ? (p.rows - 1u) : 0u;
    const uint SK = p.m;
    const uint N = min(p.pad_r, 31u);
    if (SK == 0u || SK > 16u) return;

    threadgroup float frontier[32u * 16u];
    threadgroup uint node_depth[32u];
    threadgroup uint node_pc[32u];
    threadgroup uint node_mask[32u];

    if (lane == 0u) {
        out_tokens[0] = p.pad_k;
        out_parent[0] = -1;
        out_depth[0] = 0u;
        out_anc_mask[0] = 1u;
        out_prob[0] = 1.0f;
        node_depth[0] = 0u;
        node_pc[0] = 0u;
        node_mask[0] = 1u;
    }
    if (lane < SK) {
        frontier[lane] = (P > 0u) ? lpo[lane] : -INFINITY;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint n = 1u; n <= N; ++n) {
        const uint total_f = n * SK;
        float best_v = -INFINITY;
        uint best_idx = 0xffffffffu;
        for (uint idx = lane; idx < total_f; idx += 32u) {
            const float v = frontier[idx];
            if (v > -INFINITY && (v > best_v || (v == best_v && idx < best_idx))) {
                best_v = v;
                best_idx = idx;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, off);
            const uint oi = simd_shuffle_xor(best_idx, off);
            if (ov > best_v || (ov == best_v && oi < best_idx)) {
                best_v = ov;
                best_idx = oi;
            }
        }

        if (best_idx == 0xffffffffu) {
            if (lane == 0u) {
                const uint mask = 1u | (1u << n);
                out_tokens[n] = p.pad_k;
                out_parent[n] = 0;
                out_depth[n] = 1u;
                out_anc_mask[n] = mask;
                out_prob[n] = 0.0f;
                node_depth[n] = 1u;
                node_pc[n] = 0u;
                node_mask[n] = mask;
            }
            if (lane < SK) frontier[n * SK + lane] = -INFINITY;
        } else {
            const uint pa = best_idx / SK;
            const uint c = best_idx % SK;
            const uint k = node_depth[pa];
            const uint pc = node_pc[pa];
            const uint d = k + 1u;
            const float cond_lp = lpo[(ulong(k) * SK + pc) * SK + c];
            if (lane == 0u) {
                frontier[best_idx] = -INFINITY;
                const uint mask = node_mask[pa] | (1u << n);
                out_tokens[n] = cand_ids[ulong(k) * SK + c];
                out_parent[n] = int(pa);
                out_depth[n] = d;
                out_anc_mask[n] = mask;
                out_prob[n] = clamp(metal::precise::exp(cond_lp), 0.0f, 1.0f);
                node_depth[n] = d;
                node_pc[n] = c;
                node_mask[n] = mask;
            }
            if (lane < SK) {
                if (d < P) {
                    const float child_lp = lpo[(ulong(d) * SK + c) * SK + lane];
                    frontier[n * SK + lane] = (child_lp > -INFINITY) ? (best_v + child_lp) : -INFINITY;
                } else {
                    frontier[n * SK + lane] = -INFINITY;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 8. LFM3 Short-Conv Tree Verify (does NOT modify conv_ring) -------------
// Buffers: 0=conv_ring, 1=w, 2=arena, 3=parent, 4=depth, 5=gated.
// MK: rows (M = 1 + N), pos (pos0), x (u_in_off), xs (u_in_stride),
//     y (out_off), ys (out_stride), w (w_off), dtype (w_dtype),
//     n (H), taps (KW), capacity (ring_cap).
// Grid: M * H, group 256.
kernel void mk_lfm3_conv_tree_verify(
    device const float *conv_ring [[buffer(0)]],
    device const uchar *w [[buffer(1)]],
    device float *arena [[buffer(2)]],
    device const int *parent [[buffer(3)]],
    device const uint *depth [[buffer(4)]],
    device float *gated [[buffer(5)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.rows) * p.n;
    if (gid >= total) return;
    const uint t = uint(gid / p.n);
    const uint c = uint(gid % p.n);
    const float self_val = arena[ulong(p.x) + ulong(t) * p.xs + c];
    gated[ulong(t) * p.n + c] = self_val;

    const uint d = depth[t];
    float acc = 0.0f;
    if (p.taps <= 16u) {
        float win[16];
        int node = int(t);
        for (uint i = 0u; i < p.taps; ++i) {
            const uint j = p.taps - 1u - i;
            if (node >= 0) {
                win[j] = (node == int(t)) ? self_val : arena[ulong(p.x) + ulong(node) * p.xs + c];
                node = parent[node];
            } else {
                const uint back = i - d - 1u;
                win[j] = (back >= p.pos)
                    ? 0.0f
                    : conv_ring[ulong((p.pos - 1u - back) % p.capacity) * p.n + c];
            }
        }
        for (uint j = 0u; j < p.taps; ++j) {
            acc = fma(mk_load(w, p.w, p.dtype, ulong(c) * p.taps + j), win[j], acc);
        }
    } else {
        for (uint j = 0u; j < p.taps; ++j) {
            const uint back_steps = p.taps - 1u - j;
            float u = 0.0f;
            if (back_steps <= d) {
                int node = int(t);
                for (uint s = 0u; s < back_steps && node >= 0; ++s) node = parent[node];
                if (node >= 0) u = arena[ulong(p.x) + ulong(node) * p.xs + c];
            } else {
                const uint back = back_steps - d - 1u;
                u = (back >= p.pos)
                    ? 0.0f
                    : conv_ring[ulong((p.pos - 1u - back) % p.capacity) * p.n + c];
            }
            acc = fma(mk_load(w, p.w, p.dtype, ulong(c) * p.taps + j), u, acc);
        }
    }
    arena[ulong(p.y) + ulong(t) * p.ys + c] = acc;
}

// ---- 9. LFM3 Short-Conv Tree Commit -----------------------------------------
// Buffers: 0=conv_ring, 1=gated, 2=path.
// MK: rows (kept), pos (pos0), n (H), capacity (ring_cap).
// Grid: kept * H, group 256.
kernel void mk_lfm3_conv_tree_commit(
    device float *conv_ring [[buffer(0)]],
    device const float *gated [[buffer(1)]],
    device const uint *path [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.rows) * p.n;
    if (gid >= total) return;
    const uint i = uint(gid / p.n);
    const uint c = uint(gid % p.n);
    const uint slot = (p.pos + i) % p.capacity;
    conv_ring[ulong(slot) * p.n + c] = gated[ulong(path[i]) * p.n + c];
}

// ---- 10. LFM3 Tree Rotate-Half Partial RoPE ---------------------------------
// Buffers: 0=arena, 1=freqs, 2=depth.
// MK: rows (M), pos (pos0), x, xs, z (freq_off), heads, dim, rot, flags (MK_FAST_TRIG).
// Grid: M * heads * (rot / 2), group 64.
kernel void mk_lfm3_rope_tree(
    device float *arena [[buffer(0)]],
    device const float *freqs [[buffer(1)]],
    device const uint *depth [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint half_rot = p.rot >> 1u;
    if (half_rot == 0u) return;
    const uint per_row = p.heads * half_rot;
    if (gid >= p.rows * per_row) return;
    const uint r = gid / per_row;
    const uint rem = gid % per_row;
    const uint h = rem / half_rot;
    const uint j = rem % half_rot;
    const float theta = float(p.pos + depth[r]) * freqs[ulong(p.z) + j];
    float c, s;
    dft_trig(theta, p.flags, c, s);
    device float *hp = arena + ulong(p.x) + ulong(r) * p.xs + ulong(h) * p.dim;
    const float a = hp[j];
    const float b = hp[j + half_rot];
    hp[j] = a * c - b * s;
    hp[j + half_rot] = a * s + b * c;
}

// ---- 11. LFM3 Tree-Masked Attention Verify ----------------------------------
// Buffers: 0=arena, 1=K_cache, 2=V_cache, 3=anc_mask, 4=depth.
// MK: rows (M <= 32), pos (pos0), x (q_off), xs (q_stride), y (o_off), ys (o_stride),
//     heads, kv_heads, dim, window (0=full, >0=sliding), capacity (kv_cap), scale, flags.
// Grid: M * heads * 256, group 256 (8 simdgroups per (r, h)).
constant uint DFT_ATT_SIMDS = 8u;
kernel void mk_lfm3_attn_tree_verify(
    device float *arena [[buffer(0)]],
    device const float *K_cache [[buffer(1)]],
    device const float *V_cache [[buffer(2)]],
    device const uint *anc_mask [[buffer(3)]],
    device const uint *depth [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[DFT_ATT_SIMDS];
    threadgroup float sums[DFT_ATT_SIMDS];
    alignas(16) threadgroup float outs[DFT_ATT_SIMDS][256];

    const bool is_ring = (p.window > 0u) || ((p.flags & 1u) != 0u);
    if (p.rows == 0u || p.heads == 0u || p.kv_heads == 0u || (p.heads % p.kv_heads) != 0u ||
        p.dim == 0u || p.dim > 256u || (is_ring && p.capacity == 0u)) return;

    const uint r = tgid / p.heads;
    const uint h = tgid % p.heads;
    if (r >= p.rows) return;

    const uint kvh = h / (p.heads / p.kv_heads);
    const uint q_abs = p.pos + depth[r];
    const uint min_k = (p.window > 0u && q_abs + 1u > p.window) ? (q_abs + 1u - p.window) : 0u;
    const uint mask = anc_mask[r];
    const uint tree_m = min(p.rows, 32u);
    const ulong kv_dim = ulong(p.kv_heads) * p.dim;
    const ulong kvh_off = ulong(kvh) * p.dim;

    // Fast float4 path for dim == 128.
    if (p.dim == 128u && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) &&
        ((p.y & 3u) == 0u) && ((p.ys & 3u) == 0u)) {
        const device float4 *qp4 = reinterpret_cast<const device float4 *>(
            arena + ulong(p.x) + ulong(r) * p.xs + ulong(h) * 128u);
        const device float4 *K4 = reinterpret_cast<const device float4 *>(K_cache);
        const device float4 *V4 = reinterpret_cast<const device float4 *>(V_cache);
        const ulong kv_dim4 = kv_dim >> 2u;
        const ulong kvh4 = ulong(kvh) * 32u;
        const float4 q4 = p.scale * qp4[lane];
        float4 o4 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        if (min_k < p.pos) {
            for (uint kp = min_k + simd; kp < p.pos; kp += DFT_ATT_SIMDS) {
                const uint slot = is_ring ? (kp % p.capacity) : kp;
                const ulong base4 = ulong(slot) * kv_dim4 + kvh4;
                const float dot_v = simd_sum(dot(q4, K4[base4 + lane]));
                const float4 vv = V4[base4 + lane];
                if (dot_v > m) {
                    const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                    m = dot_v;
                    l = l * f + 1.0f;
                    o4 = o4 * f + vv;
                } else if (isfinite(dot_v)) {
                    const float es = metal::precise::exp(dot_v - m);
                    l += es;
                    o4 += es * vv;
                }
            }
        }
        for (uint t = simd; t < tree_m; t += DFT_ATT_SIMDS) {
            if ((mask & (1u << t)) == 0u) continue;
            if (p.window > 0u && (p.pos + depth[t]) < min_k) continue;
            const uint kp = p.pos + t;
            const uint slot = is_ring ? (kp % p.capacity) : kp;
            const ulong base4 = ulong(slot) * kv_dim4 + kvh4;
            const float dot_v = simd_sum(dot(q4, K4[base4 + lane]));
            const float4 vv = V4[base4 + lane];
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v;
                l = l * f + 1.0f;
                o4 = o4 * f + vv;
            } else if (isfinite(dot_v)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                o4 += es * vv;
            }
        }

        if (lane == 0u) {
            maxes[simd] = m;
            sums[simd] = l;
        }
        reinterpret_cast<threadgroup float4 *>(outs[simd])[lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0u) return;

        float M = -INFINITY;
        for (uint s = 0u; s < DFT_ATT_SIMDS; ++s) {
            if (sums[s] > 0.0f) M = max(M, maxes[s]);
        }
        float total = 0.0f;
        float4 acc4 = float4(0.0f);
        if (isfinite(M)) {
            for (uint s = 0u; s < DFT_ATT_SIMDS; ++s) {
                if (sums[s] > 0.0f) {
                    const float f = metal::precise::exp(maxes[s] - M);
                    total += sums[s] * f;
                    acc4 += reinterpret_cast<threadgroup float4 *>(outs[s])[lane] * f;
                }
            }
        }
        const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
        device float4 *op4 = reinterpret_cast<device float4 *>(
            arena + ulong(p.y) + ulong(r) * p.ys + ulong(h) * 128u);
        op4[lane] = acc4 * inv_t;
        return;
    }

    // Generic path for any head dim <= 256.
    const uint E = (p.dim + 31u) >> 5u;
    float q[8], o[8];
    device const float *qp = arena + ulong(p.x) + ulong(r) * p.xs + ulong(h) * p.dim;
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    if (min_k < p.pos) {
        for (uint kp = min_k + simd; kp < p.pos; kp += DFT_ATT_SIMDS) {
            const uint slot = is_ring ? (kp % p.capacity) : kp;
            const ulong base = ulong(slot) * kv_dim + kvh_off;
            float dot_v = 0.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) dot_v += q[e] * K_cache[base + d];
            }
            dot_v = simd_sum(dot_v);
            if (dot_v > m) {
                const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
                m = dot_v;
                l = l * f + 1.0f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < p.dim) o[e] = o[e] * f + V_cache[base + d];
                }
            } else if (isfinite(dot_v)) {
                const float es = metal::precise::exp(dot_v - m);
                l += es;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < p.dim) o[e] += es * V_cache[base + d];
                }
            }
        }
    }
    for (uint t = simd; t < tree_m; t += DFT_ATT_SIMDS) {
        if ((mask & (1u << t)) == 0u) continue;
        if (p.window > 0u && (p.pos + depth[t]) < min_k) continue;
        const uint kp = p.pos + t;
        const uint slot = is_ring ? (kp % p.capacity) : kp;
        const ulong base = ulong(slot) * kv_dim + kvh_off;
        float dot_v = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint d = lane + 32u * e;
            if (d < p.dim) dot_v += q[e] * K_cache[base + d];
        }
        dot_v = simd_sum(dot_v);
        if (dot_v > m) {
            const float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - dot_v);
            m = dot_v;
            l = l * f + 1.0f;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) o[e] = o[e] * f + V_cache[base + d];
            }
        } else if (isfinite(dot_v)) {
            const float es = metal::precise::exp(dot_v - m);
            l += es;
            for (uint e = 0u; e < E; ++e) {
                const uint d = lane + 32u * e;
                if (d < p.dim) o[e] += es * V_cache[base + d];
            }
        }
    }

    if (lane == 0u) {
        maxes[simd] = m;
        sums[simd] = l;
    }
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) outs[simd][d] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;

    float M = -INFINITY;
    for (uint s = 0u; s < DFT_ATT_SIMDS; ++s) {
        if (sums[s] > 0.0f) M = max(M, maxes[s]);
    }
    float total = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (isfinite(M)) {
        for (uint s = 0u; s < DFT_ATT_SIMDS; ++s) {
            if (sums[s] > 0.0f) {
                const float f = metal::precise::exp(maxes[s] - M);
                total += sums[s] * f;
                for (uint e = 0u; e < E; ++e) {
                    const uint d = lane + 32u * e;
                    if (d < p.dim) acc[e] += outs[s][d] * f;
                }
            }
        }
    }
    const float inv_t = (total > 0.0f) ? (1.0f / total) : 0.0f;
    device float *op = arena + ulong(p.y) + ulong(r) * p.ys + ulong(h) * p.dim;
    for (uint e = 0u; e < E; ++e) {
        const uint d = lane + 32u * e;
        if (d < p.dim) op[d] = acc[e] * inv_t;
    }
}

// ---- 12. LFM3 KV Cache Tree Commit ------------------------------------------
// Buffers: 0=K_cache, 1=V_cache, 2=path.
// MK: rows (kept), pos (pos0), n (kv_dim), capacity (kv_cap), pad_r (is_ring).
// Grid: n (1 thread per column, sequential ascending d = 1..kept-1).
kernel void mk_lfm3_kv_tree_commit(
    device float *K_cache [[buffer(0)]],
    device float *V_cache [[buffer(1)]],
    device const uint *path [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    const uint kept = p.rows;
    const bool is_ring = (p.pad_r != 0u);
    const ulong n = p.n;
    for (uint d = 1u; d < kept; ++d) {
        const uint src_t = path[d];
        if (src_t == d) continue;
        const uint src_slot = is_ring ? ((p.pos + src_t) % p.capacity) : (p.pos + src_t);
        const uint dst_slot = is_ring ? ((p.pos + d) % p.capacity) : (p.pos + d);
        K_cache[ulong(dst_slot) * n + gid] = K_cache[ulong(src_slot) * n + gid];
        V_cache[ulong(dst_slot) * n + gid] = V_cache[ulong(src_slot) * n + gid];
    }
}

// ---- 13. LFM3 Tap Buffer Tree Commit ----------------------------------------
// Buffers: 0=tap_buf, 1=path.
// MK: rows (kept), n (tap_width).
// Grid: n (1 thread per column, sequential ascending d = 1..kept-1).
kernel void mk_lfm3_tap_tree_commit(
    device float *tap_buf [[buffer(0)]],
    device const uint *path [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    const uint kept = p.rows;
    const ulong n = p.n;
    for (uint d = 1u; d < kept; ++d) {
        const uint src_t = path[d];
        if (src_t == d) continue;
        tap_buf[ulong(d) * n + gid] = tap_buf[ulong(src_t) * n + gid];
    }
}

// ============================================================================
// Wave 4A-2: Zero-TG-staging dspark M<=16 Q4 g=64 (BF16/F16) & BF16 MMA,
// 4-byte-aligned F16 prefill, and fused add+sandwich RMSNorm.
// Pure MSL 3.2 kernels only.
// ============================================================================

template <uint SDTYPE>
inline float dft_load_sb_f32(device const uchar *buf, ulong byte_off) {
    const ushort h = *reinterpret_cast<const device ushort *>(buf + byte_off);
    return (SDTYPE == 1u)
        ? float(as_type<half>(h))
        : as_type<float>(uint(h) << 16u);
}

// ---- 14. Zero-TG-staging dspark M<=16 Q4 g=64 GEMM (2 row-banks) -----------
// Same exact pure-FP32 weights-as-operand-A algorithm as mk_m1_q4_verify_dspark_sk_t,
// extended to rows <= 16 by reusing each loaded weight/scale/bias across both
// row banks (0..7 and 8..15). Uses 4-byte-aligned uint loads so d1-2B (p.w % 16 == 4)
// works with zero UB alongside LFM3 (p.w % 16 == 0).
// Buffers: 0=wb, 1=sb, 2=bb, 3=src, 4=dst, 8=MK (src and dst may alias arena).
// Requires: p.n % 64 == 0, p.w % 4 == 0, p.s % 2 == 0, p.b % 2 == 0, p.x % 4 == 0, p.xs % 4 == 0.
// Grid: ceil(p.m / (8 * NT)) * (S * 32), group S * 32.
template <uint NT, uint S, uint SDTYPE>
kernel void mk_lfm3_q4_dspark_m16_t(
    device const uchar *wb [[buffer(0)]],
    device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]],
    device const float *src [[buffer(3)]],
    device float *dst [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tgid * (8u * NT);
    if (p.rows == 0u || p.m == 0u || p.n == 0u || n0 >= p.m) return;
    threadgroup float part[S * NT * 128u];

    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const bool has_r1 = (rows > 8u);
    const uint rows1 = has_r1 ? (rows - 8u) : 1u;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device float *x0 = src + p.x + ulong(p.row0 + min(fn, rows0 - 1u)) * p.xs;
    const device float *x1 = src + p.x + ulong(p.row0 + min(fn + 1u, rows0 - 1u)) * p.xs;
    const device float *x2 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn, rows1 - 1u)) * p.xs) : x0;
    const device float *x3 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn + 1u, rows1 - 1u)) * p.xs) : x1;
    const device uint *wq_base = reinterpret_cast<const device uint *>(wb + p.w);

    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
        acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    for (uint g = simd; g < G; g += S) {
        uint2 w[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            const ulong wo = ulong(nrow[t]) * WPR + 8ul * g + fn;
            w[t] = uint2(wq_base[wo], wq_base[wo + 1u]);
            const ulong sbo = (ulong(nrow[t]) * G + g) * 2ul;
            sc[t] = dft_load_sb_f32<SDTYPE>(sb, p.s + sbo);
            bi[t] = dft_load_sb_f32<SDTYPE>(bb, p.b + sbo);
        }

        const uint xo = 64u * g + 8u * fm;
        simdgroup_float8x8 P0[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) P0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        {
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
                    simdgroup_multiply_accumulate(P0[t], a, b, P0[t]);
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
                acc0[t] = fma(bi[t], sum0, fma(sc[t], P0[t].thread_elements()[0], acc0[t]));
                acc1[t] = fma(bi[t], sum1, fma(sc[t], P0[t].thread_elements()[1], acc1[t]));
            }
        }

        if (has_r1) {
            simdgroup_float8x8 P1[NT];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) P1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const float4 xc0 = *reinterpret_cast<const device float4 *>(x2 + xo);
            const float4 xc1 = *reinterpret_cast<const device float4 *>(x2 + xo + 4u);
            const float4 xd0 = *reinterpret_cast<const device float4 *>(x3 + xo);
            const float4 xd1 = *reinterpret_cast<const device float4 *>(x3 + xo + 4u);
            float sum2 = (xc0.x + xc0.y) + (xc0.z + xc0.w) + (xc1.x + xc1.y) + (xc1.z + xc1.w);
            float sum3 = (xd0.x + xd0.y) + (xd0.z + xd0.w) + (xd1.x + xd1.y) + (xd1.z + xd1.w);
            const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
            const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
            _Pragma("clang loop unroll(full)")
            for (uint s = 0u; s < 8u; ++s) {
                const uint mask = 0xFu << (4u * s);
                const float pre = as_type<float>((127u - 4u * s) << 23u);
                simdgroup_float8x8 b;
                b.thread_elements()[0] = xv2[s] * pre;
                b.thread_elements()[1] = xv3[s] * pre;
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_float8x8 a;
                    a.thread_elements()[0] = float(w[t].x & mask);
                    a.thread_elements()[1] = float(w[t].y & mask);
                    simdgroup_multiply_accumulate(P1[t], a, b, P1[t]);
                }
            }
            sum2 += simd_shuffle_xor(sum2, ushort(2));
            sum2 += simd_shuffle_xor(sum2, ushort(4));
            sum2 += simd_shuffle_xor(sum2, ushort(16));
            sum3 += simd_shuffle_xor(sum3, ushort(2));
            sum3 += simd_shuffle_xor(sum3, ushort(4));
            sum3 += simd_shuffle_xor(sum3, ushort(16));
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                acc2[t] = fma(bi[t], sum2, fma(sc[t], P1[t].thread_elements()[0], acc2[t]));
                acc3[t] = fma(bi[t], sum3, fma(sc[t], P1[t].thread_elements()[1], acc3[t]));
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint base = (simd * NT + t) * 128u + fm * 8u + fn;
        part[base + 0u] = acc0[t];
        part[base + 1u] = acc1[t];
        if (has_r1) {
            part[base + 64u + 0u] = acc2[t];
            part[base + 64u + 1u] = acc3[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < NT * 64u; i += S * 32u) {
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows0 && col < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S; ++q) v += part[(q * NT + t) * 128u + e];
            dst[p.y + ulong(p.row0 + row_i) * p.ys + col] = v;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < rows && col < p.m) {
                float v = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S; ++q) v += part[(q * NT + t) * 128u + 64u + e];
                dst[p.y + ulong(p.row0 + row_j) * p.ys + col] = v;
            }
        }
    }
}

template [[host_name("mk_lfm3_q4_dspark_m16_bf16_nt4_s4")]] kernel void mk_lfm3_q4_dspark_m16_t<4u, 4u, 2u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_q4_dspark_m16_bf16_nt2_s8")]] kernel void mk_lfm3_q4_dspark_m16_t<2u, 8u, 2u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_q4_dspark_m16_bf16_nt1_s8")]] kernel void mk_lfm3_q4_dspark_m16_t<1u, 8u, 2u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_q4_dspark_m16_f16_nt4_s4")]] kernel void mk_lfm3_q4_dspark_m16_t<4u, 4u, 1u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_q4_dspark_m16_f16_nt2_s8")]] kernel void mk_lfm3_q4_dspark_m16_t<2u, 8u, 1u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_q4_dspark_m16_f16_nt1_s8")]] kernel void mk_lfm3_q4_dspark_m16_t<1u, 8u, 1u>(
    device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant MK &, uint, uint, uint);

// ---- 15. Fused dspark M<=16 Q4 g=64 SwiGLU (NT=1, S=4, 2 row-banks) --------
// Buffers: 0=wb, 1=arena, 8=MKX.
// Grid: ceil(mg.m / 8) * 128, group 128.
template <uint SDTYPE>
kernel void mk_lfm3_glu_q4_dspark_m16_t(
    device const uchar *wb [[buffer(0)]],
    device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    constexpr uint S = 4u;
    const uint n0 = tgid * 8u;
    if (p.rows == 0u || mg.m == 0u || p.n == 0u || n0 >= mg.m) return;
    threadgroup float pg[S * 128u];
    threadgroup float pu[S * 128u];

    const uint G = p.n >> 6u;
    const uint WPR = p.n >> 3u;
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const bool has_r1 = (rows > 8u);
    const uint rows1 = has_r1 ? (rows - 8u) : 1u;
    const uint nrow = min(n0 + fm, mg.m - 1u);

    const device float *x0 = arena + p.x + ulong(p.row0 + min(fn, rows0 - 1u)) * p.xs;
    const device float *x1 = arena + p.x + ulong(p.row0 + min(fn + 1u, rows0 - 1u)) * p.xs;
    const device float *x2 = has_r1 ? (arena + p.x + ulong(p.row0 + 8u + min(fn, rows1 - 1u)) * p.xs) : x0;
    const device float *x3 = has_r1 ? (arena + p.x + ulong(p.row0 + 8u + min(fn + 1u, rows1 - 1u)) * p.xs) : x1;
    const device uint *wg_base = reinterpret_cast<const device uint *>(wb + mg.w) + ulong(nrow) * WPR;
    const device uint *wu_base = reinterpret_cast<const device uint *>(wb + mu.w) + ulong(nrow) * WPR;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
    for (uint g = simd; g < G; g += S) {
        const ulong wo = 8ul * g + fn;
        const uint2 wg = uint2(wg_base[wo], wg_base[wo + 1u]);
        const uint2 wu = uint2(wu_base[wo], wu_base[wo + 1u]);
        const ulong sbo = (ulong(nrow) * G + g) * 2ul;
        const float gsc = dft_load_sb_f32<SDTYPE>(wb, mg.s + sbo);
        const float gbi = dft_load_sb_f32<SDTYPE>(wb, mg.b + sbo);
        const float usc = dft_load_sb_f32<SDTYPE>(wb, mu.s + sbo);
        const float ubi = dft_load_sb_f32<SDTYPE>(wb, mu.b + sbo);

        const uint xo = 64u * g + 8u * fm;
        {
            simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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

        if (has_r1) {
            simdgroup_float8x8 Pg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 Pu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const float4 xc0 = *reinterpret_cast<const device float4 *>(x2 + xo);
            const float4 xc1 = *reinterpret_cast<const device float4 *>(x2 + xo + 4u);
            const float4 xd0 = *reinterpret_cast<const device float4 *>(x3 + xo);
            const float4 xd1 = *reinterpret_cast<const device float4 *>(x3 + xo + 4u);
            float sum2 = (xc0.x + xc0.y) + (xc0.z + xc0.w) + (xc1.x + xc1.y) + (xc1.z + xc1.w);
            float sum3 = (xd0.x + xd0.y) + (xd0.z + xd0.w) + (xd1.x + xd1.y) + (xd1.z + xd1.w);
            const float xv2[8] = { xc0.x, xc0.y, xc0.z, xc0.w, xc1.x, xc1.y, xc1.z, xc1.w };
            const float xv3[8] = { xd0.x, xd0.y, xd0.z, xd0.w, xd1.x, xd1.y, xd1.z, xd1.w };
            _Pragma("clang loop unroll(full)")
            for (uint s = 0u; s < 8u; ++s) {
                const uint mask = 0xFu << (4u * s);
                const float pre = as_type<float>((127u - 4u * s) << 23u);
                simdgroup_float8x8 ag, au, b;
                b.thread_elements()[0] = xv2[s] * pre;
                b.thread_elements()[1] = xv3[s] * pre;
                ag.thread_elements()[0] = float(wg.x & mask);
                ag.thread_elements()[1] = float(wg.y & mask);
                au.thread_elements()[0] = float(wu.x & mask);
                au.thread_elements()[1] = float(wu.y & mask);
                simdgroup_multiply_accumulate(Pg, ag, b, Pg);
                simdgroup_multiply_accumulate(Pu, au, b, Pu);
            }
            sum2 += simd_shuffle_xor(sum2, ushort(2));
            sum2 += simd_shuffle_xor(sum2, ushort(4));
            sum2 += simd_shuffle_xor(sum2, ushort(16));
            sum3 += simd_shuffle_xor(sum3, ushort(2));
            sum3 += simd_shuffle_xor(sum3, ushort(4));
            sum3 += simd_shuffle_xor(sum3, ushort(16));
            ga2 = fma(gbi, sum2, fma(gsc, Pg.thread_elements()[0], ga2));
            ga3 = fma(gbi, sum3, fma(gsc, Pg.thread_elements()[1], ga3));
            ua2 = fma(ubi, sum2, fma(usc, Pu.thread_elements()[0], ua2));
            ua3 = fma(ubi, sum3, fma(usc, Pu.thread_elements()[1], ua3));
        }
    }

    const uint base = simd * 128u + fm * 8u + fn;
    pg[base + 0u] = ga0; pg[base + 1u] = ga1;
    pu[base + 0u] = ua0; pu[base + 1u] = ua1;
    if (has_r1) {
        pg[base + 64u + 0u] = ga2; pg[base + 64u + 1u] = ga3;
        pu[base + 64u + 0u] = ua2; pu[base + 64u + 1u] = ua3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    for (uint e = tid; e < 64u; e += S * 32u) {
        const uint row_i = e & 7u;
        const uint col = n0 + (e >> 3u);
        if (row_i < rows0 && col < mg.m) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S; ++q) { gv += pg[q * 128u + e]; uv += pu[q * 128u + e]; }
            arena[p.y + ulong(p.row0 + row_i) * p.ys + col] = (gv * mk_sigmoid(gv)) * uv;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < rows && col < mg.m) {
                float gv = 0.0f, uv = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S; ++q) { gv += pg[q * 128u + 64u + e]; uv += pu[q * 128u + 64u + e]; }
                arena[p.y + ulong(p.row0 + row_j) * p.ys + col] = (gv * mk_sigmoid(gv)) * uv;
            }
        }
    }
}

template [[host_name("mk_lfm3_glu_q4_dspark_m16_bf16_nt1_s4")]] kernel void mk_lfm3_glu_q4_dspark_m16_t<2u>(
    device const uchar *, device float *, constant MKX &, uint, uint, uint);
template [[host_name("mk_lfm3_glu_q4_dspark_m16_f16_nt1_s4")]] kernel void mk_lfm3_glu_q4_dspark_m16_t<1u>(
    device const uchar *, device float *, constant MKX &, uint, uint, uint);

// ---- 16. Fused Register-Resident Add + Sandwich RMSNorm (H=2048, M<=32) ----
// Computes: r = res + w1 * rmsnorm(branch); out = w2 * rmsnorm(r).
// Buffers: 0=w1, 1=w2, 2=arena, 8=MK.
// Grid: p.rows * 256, group 256.
kernel void mk_lfm3_tree_add_norm(
    device const uchar *w1 [[buffer(0)]],
    device const uchar *w2 [[buffer(1)]],
    device float *arena [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows || p.n != 2048u) return;
    threadgroup float partial1[9];
    threadgroup float partial2[9];
    const uint row = p.row0 + tgid;
    const device float4 *yp4 = reinterpret_cast<const device float4 *>(arena + ulong(p.x) + ulong(row) * p.xs);
    device float4 *rp4 = reinterpret_cast<device float4 *>(arena + ulong(p.y) + ulong(row) * p.ys);
    device float4 *op4 = reinterpret_cast<device float4 *>(arena + ulong(p.z) + ulong(row) * p.zs);

    const uint i0 = lid;
    const uint i1 = lid + 256u;
    const float4 y0 = yp4[i0];
    const float4 y1 = yp4[i1];
    const float4 x0 = rp4[i0];
    const float4 x1 = rp4[i1];

    float s1 = simd_sum(dot(y0, y0) + dot(y1, y1));
    if (lane == 0u) partial1[simd] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(lane < 8u ? partial1[lane] : 0.0f);
        if (lane == 0u) partial1[8] = metal::precise::rsqrt(tot / 2048.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv1 = partial1[8];

    const float4 w1_0 = dft_load_w4_al8(w1, p.w, p.dtype, i0);
    const float4 w1_1 = dft_load_w4_al8(w1, p.w, p.dtype, i1);
    const float4 r0 = x0 + w1_0 * (y0 * inv1);
    const float4 r1 = x1 + w1_1 * (y1 * inv1);
    rp4[i0] = r0;
    rp4[i1] = r1;

    float s2 = simd_sum(dot(r0, r0) + dot(r1, r1));
    if (lane == 0u) partial2[simd] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(lane < 8u ? partial2[lane] : 0.0f);
        if (lane == 0u) partial2[8] = metal::precise::rsqrt(tot / 2048.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = partial2[8];

    const float4 w2_0 = dft_load_w4_al8(w2, p.s, p.sdtype, i0);
    const float4 w2_1 = dft_load_w4_al8(w2, p.s, p.sdtype, i1);
    op4[i0] = w2_0 * (r0 * inv2);
    op4[i1] = w2_1 * (r1 * inv2);
}

// ---- 18. Zero-TG-staging dspark M<=16 BF16 GEMM (2 row-banks) --------------
// Same exact pure-FP32 128-bit uint4 BF16 algorithm as mk_m1_df_bf16_verify_dspark_t,
// extended to rows <= 16 by reusing each loaded weight across both row banks.
// Buffers: 0=src, 1=wb, 2=dst, 8=MK.
// Requires: p.n % 32 == 0, p.w % 16 == 0, p.x % 4 == 0, p.xs % 4 == 0.
// Grid: ceil(p.m / (8 * NT)) * (S * 32), group S * 32.
template <uint NT, uint S>
kernel void mk_lfm3_df_bf16_dspark_m16_t(
    device const float *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tgid * (8u * NT);
    if (p.rows == 0u || p.m == 0u || p.n == 0u || n0 >= p.m) return;
    threadgroup float part[S * NT * 128u];

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const bool has_r1 = (rows > 8u);
    const uint rows1 = has_r1 ? (rows - 8u) : 1u;

    uint nrow[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) nrow[t] = min(n0 + 8u * t + fm, p.m - 1u);

    const device ushort *W = reinterpret_cast<const device ushort *>(wb + p.w);
    const device float *x0 = src + p.x + ulong(p.row0 + min(fn, rows0 - 1u)) * p.xs;
    const device float *x1 = src + p.x + ulong(p.row0 + min(fn + 1u, rows0 - 1u)) * p.xs;
    const device float *x2 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn, rows1 - 1u)) * p.xs) : x0;
    const device float *x3 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn + 1u, rows1 - 1u)) * p.xs) : x1;

    simdgroup_float8x8 P0[NT], P1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        P0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        P1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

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
        const float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        const float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };

        float xv2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float xv3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (has_r1) {
            const float4 xc0 = *reinterpret_cast<const device float4 *>(x2 + k + x_sub);
            const float4 xc1 = *reinterpret_cast<const device float4 *>(x2 + k + x_sub + 4u);
            const float4 xd0 = *reinterpret_cast<const device float4 *>(x3 + k + x_sub);
            const float4 xd1 = *reinterpret_cast<const device float4 *>(x3 + k + x_sub + 4u);
            xv2[0] = x_par ? xc0.y : xc0.x; xv2[1] = x_par ? xc0.w : xc0.z;
            xv2[2] = x_par ? xc1.y : xc1.x; xv2[3] = x_par ? xc1.w : xc1.z;
            xv3[0] = x_par ? xd0.y : xd0.x; xv3[1] = x_par ? xd0.w : xd0.z;
            xv3[2] = x_par ? xd1.y : xd1.x; xv3[3] = x_par ? xd1.w : xd1.z;
        }

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b0;
            b0.thread_elements()[0] = xv0[s];
            b0.thread_elements()[1] = xv1[s];
            simdgroup_float8x8 b1;
            if (has_r1) {
                b1.thread_elements()[0] = xv2[s];
                b1.thread_elements()[1] = xv3[s];
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                const uint packed = wv[t][s];
                simdgroup_float8x8 a;
                a.thread_elements()[0] = as_type<float>((packed & 0xffffu) << 16u);
                a.thread_elements()[1] = as_type<float>(packed & 0xffff0000u);
                simdgroup_multiply_accumulate(P0[t], a, b0, P0[t]);
                if (has_r1) simdgroup_multiply_accumulate(P1[t], a, b1, P1[t]);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint base = (simd * NT + t) * 128u + fm * 8u + fn;
        part[base + 0u] = P0[t].thread_elements()[0];
        part[base + 1u] = P0[t].thread_elements()[1];
        if (has_r1) {
            part[base + 64u + 0u] = P1[t].thread_elements()[0];
            part[base + 64u + 1u] = P1[t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < NT * 64u; i += S * 32u) {
        const uint t = i >> 6u;
        const uint e = i & 63u;
        const uint row_i = e & 7u;
        const uint col = n0 + 8u * t + (e >> 3u);
        if (row_i < rows0 && col < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S; ++q) v += part[(q * NT + t) * 128u + e];
            dst[p.y + ulong(p.row0 + row_i) * p.ys + col] = round_out ? mk_bf16(v) : v;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < rows && col < p.m) {
                float v = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S; ++q) v += part[(q * NT + t) * 128u + 64u + e];
                dst[p.y + ulong(p.row0 + row_j) * p.ys + col] = round_out ? mk_bf16(v) : v;
            }
        }
    }
}

template [[host_name("mk_lfm3_df_bf16_dspark_m16_nt2_s4")]] kernel void mk_lfm3_df_bf16_dspark_m16_t<2u, 4u>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);
template [[host_name("mk_lfm3_df_bf16_dspark_m16_nt4_s4")]] kernel void mk_lfm3_df_bf16_dspark_m16_t<4u, 4u>(
    device const float *, device const uchar *, device float *, constant MK &, uint, uint, uint);

// ---- 19. Fused dspark M<=16 BF16 SwiGLU (gate p.w + up p.s, NT=1, S=4) -----
// Buffers: 0=src, 1=wb, 2=dst, 8=MK.
// Grid: ceil(p.m / 8) * 128, group 128.
kernel void mk_lfm3_df_bf16_swiglu_dspark_m16_nt1_s4(
    device const float *src [[buffer(0)]],
    device const uchar *wb [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint S = 4u;
    const uint n0 = tgid * 8u;
    if (p.rows == 0u || p.m == 0u || p.n == 0u || n0 >= p.m) return;
    threadgroup float pg[S * 128u];
    threadgroup float pu[S * 128u];

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint rows = min(p.rows, 16u);
    const uint rows0 = min(rows, 8u);
    const bool has_r1 = (rows > 8u);
    const uint rows1 = has_r1 ? (rows - 8u) : 1u;
    const uint nrow = min(n0 + fm, p.m - 1u);

    const device ushort *Wg = reinterpret_cast<const device ushort *>(wb + p.w) + ulong(nrow) * p.n;
    const device ushort *Wu = reinterpret_cast<const device ushort *>(wb + p.s) + ulong(nrow) * p.n;
    const device float *x0 = src + p.x + ulong(p.row0 + min(fn, rows0 - 1u)) * p.xs;
    const device float *x1 = src + p.x + ulong(p.row0 + min(fn + 1u, rows0 - 1u)) * p.xs;
    const device float *x2 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn, rows1 - 1u)) * p.xs) : x0;
    const device float *x3 = has_r1 ? (src + p.x + ulong(p.row0 + 8u + min(fn + 1u, rows1 - 1u)) * p.xs) : x1;

    simdgroup_float8x8 Pg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Pu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Pg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Pu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_sub = (fm >> 1u) * 8u;
    const uint x_par = fm & 1u;
    for (uint k = simd * 32u; k < p.n; k += S * 32u) {
        const uint4 wg = *reinterpret_cast<const device uint4 *>(Wg + k + fn * 4u);
        const uint4 wu = *reinterpret_cast<const device uint4 *>(Wu + k + fn * 4u);
        const float4 xa0 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub);
        const float4 xa1 = *reinterpret_cast<const device float4 *>(x0 + k + x_sub + 4u);
        const float4 xb0 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub);
        const float4 xb1 = *reinterpret_cast<const device float4 *>(x1 + k + x_sub + 4u);
        const float xv0[4] = { x_par ? xa0.y : xa0.x, x_par ? xa0.w : xa0.z, x_par ? xa1.y : xa1.x, x_par ? xa1.w : xa1.z };
        const float xv1[4] = { x_par ? xb0.y : xb0.x, x_par ? xb0.w : xb0.z, x_par ? xb1.y : xb1.x, x_par ? xb1.w : xb1.z };
        float xv2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float xv3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (has_r1) {
            const float4 xc0 = *reinterpret_cast<const device float4 *>(x2 + k + x_sub);
            const float4 xc1 = *reinterpret_cast<const device float4 *>(x2 + k + x_sub + 4u);
            const float4 xd0 = *reinterpret_cast<const device float4 *>(x3 + k + x_sub);
            const float4 xd1 = *reinterpret_cast<const device float4 *>(x3 + k + x_sub + 4u);
            xv2[0] = x_par ? xc0.y : xc0.x; xv2[1] = x_par ? xc0.w : xc0.z;
            xv2[2] = x_par ? xc1.y : xc1.x; xv2[3] = x_par ? xc1.w : xc1.z;
            xv3[0] = x_par ? xd0.y : xd0.x; xv3[1] = x_par ? xd0.w : xd0.z;
            xv3[2] = x_par ? xd1.y : xd1.x; xv3[3] = x_par ? xd1.w : xd1.z;
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            simdgroup_float8x8 b0, b1, ag, au;
            b0.thread_elements()[0] = xv0[s];
            b0.thread_elements()[1] = xv1[s];
            const uint pg_w = wg[s];
            const uint pu_w = wu[s];
            ag.thread_elements()[0] = as_type<float>((pg_w & 0xffffu) << 16u);
            ag.thread_elements()[1] = as_type<float>(pg_w & 0xffff0000u);
            au.thread_elements()[0] = as_type<float>((pu_w & 0xffffu) << 16u);
            au.thread_elements()[1] = as_type<float>(pu_w & 0xffff0000u);
            simdgroup_multiply_accumulate(Pg0, ag, b0, Pg0);
            simdgroup_multiply_accumulate(Pu0, au, b0, Pu0);
            if (has_r1) {
                b1.thread_elements()[0] = xv2[s];
                b1.thread_elements()[1] = xv3[s];
                simdgroup_multiply_accumulate(Pg1, ag, b1, Pg1);
                simdgroup_multiply_accumulate(Pu1, au, b1, Pu1);
            }
        }
    }

    const uint base = simd * 128u + fm * 8u + fn;
    pg[base + 0u] = Pg0.thread_elements()[0]; pg[base + 1u] = Pg0.thread_elements()[1];
    pu[base + 0u] = Pu0.thread_elements()[0]; pu[base + 1u] = Pu0.thread_elements()[1];
    if (has_r1) {
        pg[base + 64u + 0u] = Pg1.thread_elements()[0]; pg[base + 64u + 1u] = Pg1.thread_elements()[1];
        pu[base + 64u + 0u] = Pu1.thread_elements()[0]; pu[base + 64u + 1u] = Pu1.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint tid = simd * 32u + lane;
    for (uint e = tid; e < 64u; e += S * 32u) {
        const uint row_i = e & 7u;
        const uint col = n0 + (e >> 3u);
        if (row_i < rows0 && col < p.m) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S; ++q) { gv += pg[q * 128u + e]; uv += pu[q * 128u + e]; }
            const float rv = (gv * mk_sigmoid(gv)) * uv;
            dst[p.y + ulong(p.row0 + row_i) * p.ys + col] = round_out ? mk_bf16(rv) : rv;
        }
        if (has_r1) {
            const uint row_j = 8u + row_i;
            if (row_j < rows && col < p.m) {
                float gv = 0.0f, uv = 0.0f;
                #pragma unroll
                for (uint q = 0u; q < S; ++q) { gv += pg[q * 128u + 64u + e]; uv += pu[q * 128u + 64u + e]; }
                const float rv = (gv * mk_sigmoid(gv)) * uv;
                dst[p.y + ulong(p.row0 + row_j) * p.ys + col] = round_out ? mk_bf16(rv) : rv;
            }
        }
    }
}
