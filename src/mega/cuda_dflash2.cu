#include "cuda_abi.cuh"
#include <string.h>

__device__ __forceinline__ float4 mk_load4(const uint8_t* base, uint64_t offset, uint32_t dtype, uint64_t i4) {
    if (dtype == 2u) return mk_load_bf16_4(base, offset, i4);
    if (dtype == 0u && ((offset + i4 * 16ull) & 15ull) == 0ull) {
        return reinterpret_cast<const float4*>(base + offset)[i4];
    }
    uint64_t base_idx = i4 * 4ull;
    return make_float4(
        mk_load(base, offset, dtype, base_idx + 0ull),
        mk_load(base, offset, dtype, base_idx + 1ull),
        mk_load(base, offset, dtype, base_idx + 2ull),
        mk_load(base, offset, dtype, base_idx + 3ull));
}

__global__ void k_df_grouped_dyn_conv(float* arena, const uint8_t* base_w, MK p) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    uint32_t stage = p.kind;
    uint32_t g = c / p.dim;
    float acc = 0.0f;
    for (uint32_t off = 0u; off < p.taps; ++off) {
        if (r >= off) {
            float v = arena[p.x + (uint64_t)(p.row0 + r - off) * p.xs + c];
            float bw = mk_load(base_w, p.w, p.dtype, ((uint64_t)stage * p.taps + off) * p.n + c);
            uint32_t dyn_idx = (stage * p.taps + off) * p.heads + g;
            float dw = arena[p.z + (uint64_t)(p.row0 + r) * p.zs + dyn_idx];
            acc += bw * v + dw * v;
        }
    }
    if (stage == 1u) acc += arena[p.pad_r + (uint64_t)(p.row0 + r) * p.pad_k + c];
    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + c] = acc;
}

__global__ void k_df_grouped_dyn_conv_vec4(float* arena, const uint8_t* base_w, MK p) {
    uint32_t n4 = p.n >> 2;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * n4;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / n4);
    uint32_t c4 = (uint32_t)(gid % n4);
    uint32_t stage = p.kind;
    uint32_t g = (c4 * 4u) / p.dim;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t off = 0u; off < p.taps; ++off) {
        if (r >= off) {
            float4 v = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)(p.row0 + r - off) * p.xs)[c4];
            uint64_t base_idx4 = (((uint64_t)stage * p.taps + off) * p.n) >> 2;
            float4 bw = mk_load4(base_w, p.w, p.dtype, base_idx4 + c4);
            uint32_t dyn_idx = (stage * p.taps + off) * p.heads + g;
            float dw = arena[p.z + (uint64_t)(p.row0 + r) * p.zs + dyn_idx];
            acc.x += bw.x * v.x + dw * v.x;
            acc.y += bw.y * v.y + dw * v.y;
            acc.z += bw.z * v.z + dw * v.z;
            acc.w += bw.w * v.w + dw * v.w;
        }
    }
    if (stage == 1u) {
        float4 res = reinterpret_cast<const float4*>(arena + p.pad_r + (uint64_t)(p.row0 + r) * p.pad_k)[c4];
        acc.x += res.x; acc.y += res.y; acc.z += res.z; acc.w += res.w;
    }
    reinterpret_cast<float4*>(arena + p.y + (uint64_t)(p.row0 + r) * p.ys)[c4] = acc;
}

__global__ void k_df_swiglu_mul(float* arena, MK p) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    uint32_t row = p.row0 + r;
    float g = arena[p.x + (uint64_t)row * p.xs + c];
    float u = arena[p.y + (uint64_t)row * p.ys + c];
    arena[p.z + (uint64_t)row * p.zs + c] = (g * mk_sigmoid(g)) * u;
}

__device__ __forceinline__ uint32_t df_resolve_pos(uint32_t p_pos, const uint32_t* d_pos) {
    return d_pos ? *d_pos : p_pos;
}

__global__ void k_df_accept_and_prepare(
    const uint32_t* __restrict__ target_arena,
    const uint32_t* __restrict__ prev_out_tokens,
    uint32_t* __restrict__ draft_arena,
    uint32_t* __restrict__ pipe_state,
    MK p, const uint32_t* __restrict__ d_pos) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t base_pos = df_resolve_pos(p.pos, d_pos);
    uint32_t acc = 0u;
    while (acc + 1u < p.rows) {
        uint32_t expected = target_arena[(uint64_t)p.x + (uint64_t)acc * p.xs];
        if (prev_out_tokens[1u + acc] != expected) break;
        ++acc;
    }
    uint32_t kept = acc + 1u;
    uint32_t bonus = target_arena[(uint64_t)p.x + (uint64_t)acc * p.xs];
    uint32_t safe_bonus = (bonus < p.m) ? bonus : 0u;
    pipe_state[0] = base_pos + kept;
    pipe_state[1] = safe_bonus;
    pipe_state[2] = acc;
    pipe_state[3] = kept;
    draft_arena[p.y] = safe_bonus;
    for (uint32_t i = 1u; i < p.n; ++i) {
        draft_arena[p.y + i] = p.pad_k;
    }
}

__global__ void k_df_kv_ring_store(const float* arena, uint16_t* ring, MK p, const uint32_t* __restrict__ d_pos) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    uint32_t slot = (df_resolve_pos(p.pos, d_pos) + r) % p.capacity;
    float v = arena[p.x + (uint64_t)(p.row0 + r) * p.xs + c];
    ring[(uint64_t)slot * p.n + c] = mk_f32_to_bf16_rne(v);
}

__global__ void k_df_kv_ring_store_vec4(const float* arena, uint16_t* ring, MK p, const uint32_t* __restrict__ d_pos) {
    uint32_t n4 = p.n >> 2;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * n4;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / n4);
    uint32_t c4 = (uint32_t)(gid % n4);
    uint32_t slot = (df_resolve_pos(p.pos, d_pos) + r) % p.capacity;
    float4 v = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)(p.row0 + r) * p.xs)[c4];
    uint32_t lo = (uint32_t)mk_f32_to_bf16_rne(v.x) | ((uint32_t)mk_f32_to_bf16_rne(v.y) << 16);
    uint32_t hi = (uint32_t)mk_f32_to_bf16_rne(v.z) | ((uint32_t)mk_f32_to_bf16_rne(v.w) << 16);
    reinterpret_cast<uint2*>(ring + (uint64_t)slot * p.n)[c4] = make_uint2(lo, hi);
}

__device__ __forceinline__ float4 df_rope_step(
    float4 nv, uint32_t row, uint32_t pos, const float* tables, uint32_t tab_off, uint32_t lane) {
    float4 peer = make_float4(
        __shfl_xor_sync(FULL_MASK, nv.x, 16),
        __shfl_xor_sync(FULL_MASK, nv.y, 16),
        __shfl_xor_sync(FULL_MASK, nv.z, 16),
        __shfl_xor_sync(FULL_MASK, nv.w, 16));
    bool lo = (lane < 16u);
    float4 a = lo ? nv : peer;
    float4 b = lo ? peer : nv;
    float4 fr = reinterpret_cast<const float4*>(tables + tab_off)[lane & 15u];
    float tpos = (float)(pos + row);
    float th_x = tpos * fr.x, th_y = tpos * fr.y, th_z = tpos * fr.z, th_w = tpos * fr.w;
    float cx = cosf(th_x), cy = cosf(th_y), cz = cosf(th_z), cw = cosf(th_w);
    float sx = sinf(th_x), sy = sinf(th_y), sz = sinf(th_z), sw = sinf(th_w);
    return lo
        ? make_float4(a.x * cx - b.x * sx, a.y * cy - b.y * sy, a.z * cz - b.z * sz, a.w * cw - b.w * sw)
        : make_float4(a.x * sx + b.x * cx, a.y * sy + b.y * cy, a.z * sz + b.z * cz, a.w * sw + b.w * cw);
}

template <bool Dyn>
__global__ void k_df_rmsnorm_rope(const uint8_t* w, float* arena, const float* tables, const uint32_t* __restrict__ pipe_state, MK p) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t head_idx = blockIdx.x * 4u + warp;
    if (head_idx >= p.rows * p.heads) return;
    uint32_t r = head_idx / p.heads;
    uint32_t h = head_idx % p.heads;
    uint32_t row = p.row0 + r;
    float4* xp = reinterpret_cast<float4*>(arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * 128u);
    float4 xv = xp[lane];
    float tot = warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    float inv = rsqrtf(tot / 128.0f + p.eps);
    float4 wv = mk_load4(w, p.w, p.dtype, lane);
    float4 nv = make_float4(wv.x * xv.x * inv, wv.y * xv.y * inv, wv.z * xv.z * inv, wv.w * xv.w * inv);
    uint32_t base_pos = Dyn ? pipe_state[0] : p.pos;
    xp[lane] = df_rope_step(nv, row, base_pos, tables, p.z, lane);
}

__global__ void k_df_rmsnorm_rope_ring_store(
    const uint8_t* w, const float* arena, const float* tables, uint16_t* ring, MK p, const uint32_t* __restrict__ d_pos) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t head_idx = blockIdx.x * 4u + warp;
    if (head_idx >= p.rows * p.heads) return;
    uint32_t r = head_idx / p.heads;
    uint32_t h = head_idx % p.heads;
    uint32_t row = p.row0 + r;
    const float4* xp = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * 128u);
    float4 xv = xp[lane];
    float tot = warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    float inv = rsqrtf(tot / 128.0f + p.eps);
    float4 wv = mk_load4(w, p.w, p.dtype, lane);
    float4 nv = make_float4(wv.x * xv.x * inv, wv.y * xv.y * inv, wv.z * xv.z * inv, wv.w * xv.w * inv);
    uint32_t base_pos = df_resolve_pos(p.pos, d_pos);
    float4 out = df_rope_step(nv, row, base_pos, tables, p.z, lane);
    uint32_t slot = (base_pos + row) % p.capacity;
    uint32_t kv_width = p.heads * 128u;
    uint2* kp = reinterpret_cast<uint2*>(ring + (uint64_t)slot * kv_width + (uint64_t)h * 128u);
    uint32_t lo = (uint32_t)mk_f32_to_bf16_rne(out.x) | ((uint32_t)mk_f32_to_bf16_rne(out.y) << 16);
    uint32_t hi = (uint32_t)mk_f32_to_bf16_rne(out.z) | ((uint32_t)mk_f32_to_bf16_rne(out.w) << 16);
    kp[lane] = make_uint2(lo, hi);
}

template <bool Dyn>
__global__ void k_df_attention_gqa4(float* arena, const uint16_t* k_ring, const uint16_t* v_ring, const uint32_t* __restrict__ pipe_state, MK p) {
    __shared__ float maxes[32], sums[32];
    __shared__ float4 outs[32 * 32];
    uint32_t r = blockIdx.x / p.kv_heads;
    uint32_t kvh = blockIdx.x % p.kv_heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t ctx_pos = Dyn ? pipe_state[0] : p.pos;
    uint32_t q_pos = ctx_pos + r;
    uint32_t kv_width = p.kv_heads * 128u;
    uint32_t ctx_start = (p.window != 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    if (ctx_start > ctx_pos) ctx_start = ctx_pos;
    uint32_t total_keys = (ctx_pos - ctx_start) + p.rows;
    uint32_t h0 = kvh * 4u;

    float4 qv[4], ov[4];
    float m_s[4], l_s[4];
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(
            arena + p.x + (uint64_t)(p.row0 + r) * p.xs + (uint64_t)(h0 + g) * 128u);
        qv[g] = qp[lane];
        ov[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_s[g] = -INFINITY;
        l_s[g] = 0.0f;
    }

    for (uint32_t idx = warp; idx < total_keys; idx += 8u) {
        uint32_t k_pos = ctx_start + idx;
        float4 kv, vv;
        if (k_pos < ctx_pos) {
            uint32_t slot = k_pos % p.capacity;
            uint64_t base = (uint64_t)slot * kv_width + (uint64_t)kvh * 128u;
            uint2 kr = reinterpret_cast<const uint2*>(k_ring + base)[lane];
            uint2 vr = reinterpret_cast<const uint2*>(v_ring + base)[lane];
            kv = make_float4(
                mk_bf16_u16_to_f32((uint16_t)(kr.x & 0xffffu)),
                mk_bf16_u16_to_f32((uint16_t)(kr.x >> 16)),
                mk_bf16_u16_to_f32((uint16_t)(kr.y & 0xffffu)),
                mk_bf16_u16_to_f32((uint16_t)(kr.y >> 16)));
            vv = make_float4(
                mk_bf16_u16_to_f32((uint16_t)(vr.x & 0xffffu)),
                mk_bf16_u16_to_f32((uint16_t)(vr.x >> 16)),
                mk_bf16_u16_to_f32((uint16_t)(vr.y & 0xffffu)),
                mk_bf16_u16_to_f32((uint16_t)(vr.y >> 16)));
        } else {
            uint32_t nr = k_pos - ctx_pos;
            kv = reinterpret_cast<const float4*>(arena + p.y + (uint64_t)(p.row0 + nr) * p.ys + (uint64_t)kvh * 128u)[lane];
            vv = reinterpret_cast<const float4*>(arena + p.z + (uint64_t)(p.row0 + nr) * p.zs + (uint64_t)kvh * 128u)[lane];
        }
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            float dot = qv[g].x * kv.x + qv[g].y * kv.y + qv[g].z * kv.z + qv[g].w * kv.w;
            float score = warp_sum(dot) * p.scale;
            float m_next = fmaxf(m_s[g], score);
            float alpha = (m_s[g] == -INFINITY) ? 0.0f : expf(m_s[g] - m_next);
            float beta = expf(score - m_next);
            l_s[g] = l_s[g] * alpha + beta;
            ov[g].x = ov[g].x * alpha + beta * vv.x;
            ov[g].y = ov[g].y * alpha + beta * vv.y;
            ov[g].z = ov[g].z * alpha + beta * vv.z;
            ov[g].w = ov[g].w * alpha + beta * vv.w;
            m_s[g] = m_next;
        }
    }

    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (lane == 0u) {
            maxes[g * 8u + warp] = m_s[g];
            sums[g * 8u + warp] = l_s[g];
        }
        outs[(g * 8u + warp) * 32u + lane] = ov[g];
    }
    __syncthreads();

    if (warp < 4u) {
        uint32_t g = warp;
        float m_all = -INFINITY;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) m_all = fmaxf(m_all, maxes[g * 8u + s]);
        float denom = 0.0f;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            uint32_t gs = g * 8u + s;
            if (sums[gs] == 0.0f) continue;
            float scale_o = expf(maxes[gs] - m_all);
            denom += sums[gs] * scale_o;
            float4 ovs = outs[gs * 32u + lane];
            acc.x += scale_o * ovs.x;
            acc.y += scale_o * ovs.y;
            acc.z += scale_o * ovs.z;
            acc.w += scale_o * ovs.w;
        }
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float4* op = reinterpret_cast<float4*>(
            arena + p.every + (uint64_t)(p.row0 + r) * p.pad_k + (uint64_t)(h0 + g) * 128u);
        op[lane] = make_float4(acc.x * inv_d, acc.y * inv_d, acc.z * inv_d, acc.w * inv_d);
    }
}

template <bool Dyn>
__global__ void k_df_attention(float* arena, const uint16_t* k_ring, const uint16_t* v_ring, const uint32_t* pipe_state, MK p) {
    __shared__ float maxes[8], sums[8], outs[8][256];
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t ctx_pos = Dyn ? df_resolve_pos(p.pos, pipe_state) : p.pos;
    uint32_t q_pos = ctx_pos + r;
    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t kv_width = p.kv_heads * p.dim;
    uint32_t ctx_start = (p.window != 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    if (ctx_start > ctx_pos) ctx_start = ctx_pos;
    uint32_t total_keys = (ctx_pos - ctx_start) + p.rows;

    uint32_t E = (p.dim + 31u) >> 5;
    float qv[8], ov[8];
    const float* qp = arena + p.x + (uint64_t)(p.row0 + r) * p.xs + (uint64_t)h * p.dim;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        qv[e] = (c < p.dim) ? qp[c] : 0.0f;
        ov[e] = 0.0f;
    }

    float m_s = -INFINITY, l_s = 0.0f;
    for (uint32_t idx = warp; idx < total_keys; idx += 8u) {
        uint32_t k_pos = ctx_start + idx;
        float dot_acc = 0.0f;
        float vv[8];
        if (k_pos < ctx_pos) {
            uint32_t slot = k_pos % p.capacity;
            uint64_t base = (uint64_t)slot * kv_width + (uint64_t)kvh * p.dim;
            for (uint32_t e = 0u; e < E; ++e) {
                uint32_t c = E * lane + e;
                float kv = (c < p.dim) ? mk_bf16_u16_to_f32(k_ring[base + c]) : 0.0f;
                vv[e] = (c < p.dim) ? mk_bf16_u16_to_f32(v_ring[base + c]) : 0.0f;
                dot_acc += qv[e] * kv;
            }
        } else {
            uint32_t nr = k_pos - ctx_pos;
            const float* kp = arena + p.y + (uint64_t)(p.row0 + nr) * p.ys + (uint64_t)kvh * p.dim;
            const float* vp = arena + p.z + (uint64_t)(p.row0 + nr) * p.zs + (uint64_t)kvh * p.dim;
            for (uint32_t e = 0u; e < E; ++e) {
                uint32_t c = E * lane + e;
                float kv = (c < p.dim) ? kp[c] : 0.0f;
                vv[e] = (c < p.dim) ? vp[c] : 0.0f;
                dot_acc += qv[e] * kv;
            }
        }
        float score = warp_sum(dot_acc) * p.scale;
        float m_next = fmaxf(m_s, score);
        float alpha = (m_s == -INFINITY) ? 0.0f : expf(m_s - m_next);
        float beta = expf(score - m_next);
        l_s = l_s * alpha + beta;
        for (uint32_t e = 0u; e < E; ++e) ov[e] = ov[e] * alpha + beta * vv[e];
        m_s = m_next;
    }

    if (lane == 0u) { maxes[warp] = m_s; sums[warp] = l_s; }
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        if (c < p.dim) outs[warp][c] = ov[e];
    }
    __syncthreads();
    if (warp == 0u) {
        float m_all = -INFINITY;
        for (uint32_t s = 0u; s < 8u; ++s) m_all = fmaxf(m_all, maxes[s]);
        float denom = 0.0f;
        float acc[8];
        for (uint32_t e = 0u; e < E; ++e) acc[e] = 0.0f;
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (sums[s] == 0.0f) continue;
            float sc = expf(maxes[s] - m_all);
            denom += sums[s] * sc;
            for (uint32_t e = 0u; e < E; ++e) {
                uint32_t c = E * lane + e;
                if (c < p.dim) acc[e] += sc * outs[s][c];
            }
        }
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* op = arena + p.every + (uint64_t)(p.row0 + r) * p.pad_k + (uint64_t)h * p.dim;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t c = E * lane + e;
            if (c < p.dim) op[c] = acc[e] * inv_d;
        }
    }
}

__global__ void k_df_top16_part(const float* logits, float* part_vals, uint32_t* part_ids, MK p) {
    __shared__ float tg_v[8], tg_s[8];
    __shared__ uint32_t tg_i[8], chosen_id;

    uint32_t shards = p.heads;
    uint32_t top_k = p.n;
    uint32_t r = blockIdx.x / shards;
    uint32_t s = blockIdx.x % shards;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t chunk = (p.m + shards - 1u) / shards;
    uint32_t lo = s * chunk;
    uint32_t hi = min(p.m, lo + chunk);
    const float* row_p = logits + p.x + (uint64_t)(p.row0 + r) * p.xs;

    float lv[24];
    uint32_t li[24];
    uint32_t count = 0u;
    for (uint32_t idx = lo + tid; idx < hi; idx += 256u) {
        if (count < 24u) {
            lv[count] = row_p[idx];
            li[count] = idx;
            ++count;
        }
    }

    if (p.kind != 0u) {
        float lmax = -INFINITY;
        for (uint32_t j = 0u; j < count; ++j) {
            float v = (p.eps > 0.0f) ? (p.eps * tanhf(lv[j] / p.eps)) : lv[j];
            lmax = fmaxf(lmax, v);
        }
        float smax = warp_max(lmax);
        if (lane == 0u) tg_v[warp] = smax;
        __syncthreads();
        if (warp == 0u) {
            float rmax = warp_max(lane < 8u ? tg_v[lane] : -INFINITY);
            if (lane == 0u) tg_s[0] = rmax;
        }
        __syncthreads();
        float shard_max = tg_s[0];
        float lsum = 0.0f;
        if (shard_max > -1e30f) {
            for (uint32_t j = 0u; j < count; ++j) {
                float v = (p.eps > 0.0f) ? (p.eps * tanhf(lv[j] / p.eps)) : lv[j];
                lsum += expf(v - shard_max);
            }
        }
        float ssum = warp_sum(lsum);
        if (lane == 0u) tg_v[warp] = ssum;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_v[w];
            uint64_t stat_base = (uint64_t)p.rows * shards * top_k + ((uint64_t)r * shards + s) * 2ull;
            part_vals[stat_base] = shard_max;
            part_vals[stat_base + 1ull] = tot;
        }
        __syncthreads();
    }

    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (uint32_t j = 0u; j < count; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(FULL_MASK, bv, off);
            uint32_t oi = __shfl_down_sync(FULL_MASK, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) { tg_v[warp] = bv; tg_i[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float mv = -INFINITY;
            uint32_t mi = 0xffffffffu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                    mv = tg_v[w];
                    mi = tg_i[w];
                }
            }
            uint64_t out_idx = ((uint64_t)r * shards + s) * top_k + k;
            part_vals[out_idx] = mv;
            part_ids[out_idx] = mi;
            chosen_id = mi;
        }
        __syncthreads();
        uint32_t mask_id = chosen_id;
        for (uint32_t j = 0u; j < count; ++j) {
            if (li[j] == mask_id) lv[j] = -INFINITY;
        }
    }
}

__global__ void k_df_top16_merge(
    const float* part_vals, const uint32_t* part_ids, float* out_vals, uint32_t* out_ids, MK p) {
    __shared__ float tg_v[8];
    __shared__ uint32_t tg_i[8], chosen_id;

    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t shards = p.heads;
    uint32_t top_k = p.n;
    uint32_t total = shards * top_k;
    uint64_t row_base = (uint64_t)r * total;

    float lv[8];
    uint32_t li[8];
    uint32_t count = 0u;
    for (uint32_t idx = tid; idx < total; idx += 256u) {
        if (count < 8u) {
            lv[count] = part_vals[row_base + idx];
            li[count] = part_ids[row_base + idx];
            ++count;
        }
    }

    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (uint32_t j = 0u; j < count; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(FULL_MASK, bv, off);
            uint32_t oi = __shfl_down_sync(FULL_MASK, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) { tg_v[warp] = bv; tg_i[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float mv = -INFINITY;
            uint32_t mi = 0xffffffffu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                    mv = tg_v[w];
                    mi = tg_i[w];
                }
            }
            uint64_t out_idx = (uint64_t)r * top_k + k;
            out_vals[out_idx] = mv;
            out_ids[out_idx] = mi;
            chosen_id = mi;
        }
        __syncthreads();
        uint32_t mask_id = chosen_id;
        for (uint32_t j = 0u; j < count; ++j) {
            if (li[j] == mask_id) lv[j] = -INFINITY;
        }
    }

    if (p.kind != 0u) {
        __syncthreads();
        float smax_local = -INFINITY, ssum_local = 0.0f;
        uint64_t part_stat_base = (uint64_t)p.rows * shards * top_k + (uint64_t)r * shards * 2ull;
        for (uint32_t s = tid; s < shards; s += 256u) {
            float m = part_vals[part_stat_base + (uint64_t)s * 2ull];
            float l = part_vals[part_stat_base + (uint64_t)s * 2ull + 1ull];
            if (l > 0.0f) {
                if (m > smax_local) {
                    ssum_local = ssum_local * expf(smax_local - m) + l;
                    smax_local = m;
                } else {
                    ssum_local += l * expf(m - smax_local);
                }
            }
        }
        float sm_s = warp_max(smax_local);
        if (lane == 0u) tg_v[warp] = sm_s;
        __syncthreads();
        if (warp == 0u) {
            float gmax = warp_max(lane < 8u ? tg_v[lane] : -INFINITY);
            if (lane == 0u) tg_v[0] = gmax;
        }
        __syncthreads();
        float row_max = tg_v[0];
        float scaled_sum = (ssum_local > 0.0f && row_max > -1e30f) ? (ssum_local * expf(smax_local - row_max)) : 0.0f;
        float s_tot = warp_sum(scaled_sum);
        if (lane == 0u) tg_v[warp] = s_tot;
        __syncthreads();
        if (tid == 0u) {
            float z_total = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) z_total += tg_v[w];
            float z_top = 0.0f;
            if (row_max > -1e30f) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float raw_v = out_vals[(uint64_t)r * top_k + k];
                    float cap_v = (p.eps > 0.0f) ? (p.eps * tanhf(raw_v / p.eps)) : raw_v;
                    z_top += expf(cap_v - row_max);
                }
            }
            float z_tail = fmaxf(z_total - z_top, 0.0f);
            out_vals[(uint64_t)p.rows * top_k + r] = (z_tail > 1e-30f && row_max > -1e30f)
                ? (row_max + logf(z_tail))
                : -1e30f;
        }
    }
}

template <bool Dyn>
__global__ void k_df_select_path(
    const float* h_sel, const uint8_t* pred_cb, const uint8_t* succ_cb,
    const float* top_vals, const uint32_t* top_ids, uint32_t* out_tokens, const uint32_t* __restrict__ pipe_state, MK p) {
    __shared__ float tg_scores[32];
    __shared__ uint32_t tg_cands[32], tg_prev;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t top_k = p.m;
    uint32_t rank = p.n;
    if (tid == 0u) {
        uint32_t anchor = Dyn ? pipe_state[1] : p.pos;
        tg_prev = anchor;
        out_tokens[0] = anchor;
    }
    __syncthreads();

    for (uint32_t pos = 0u; pos < p.rows; ++pos) {
        uint32_t prev = tg_prev;
        if (warp < top_k) {
            uint32_t cand = top_ids[(uint64_t)pos * top_k + warp];
            float dot_acc = 0.0f;
            for (uint32_t d = lane; d < rank; d += 32u) {
                float pr = mk_load(pred_cb, p.w, p.dtype, (uint64_t)prev * rank + d);
                float hs = h_sel[(uint64_t)pos * p.xs + p.x + d];
                float sc = mk_load(succ_cb, p.s, p.dtype, (uint64_t)cand * rank + d);
                dot_acc += pr * hs * sc;
            }
            float edge = warp_sum(dot_acc);
            if (lane == 0u) {
                float raw = top_vals[(uint64_t)pos * top_k + warp] + edge;
                tg_scores[warp] = (p.eps > 0.0f) ? (p.eps * tanhf(raw / p.eps)) : raw;
                tg_cands[warp] = cand;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_s = -INFINITY;
            uint32_t best_c = 0u;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float s = tg_scores[k];
                uint32_t c = tg_cands[k];
                if (s > best_s || (s == best_s && c < best_c)) {
                    best_s = s;
                    best_c = c;
                }
            }
            if (p.kind != 0u) {
                float tail_lse = top_vals[(uint64_t)p.rows * top_k + pos];
                float m = best_s;
                if (tail_lse > -1e29f && tail_lse > m) m = tail_lse;
                float z = (tail_lse > -1e29f) ? expf(tail_lse - m) : 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    z += expf(tg_scores[k] - m);
                }
                float conf = (z > 0.0f) ? fminf(fmaxf(expf(best_s - m) / z, 0.0f), 1.0f) : 0.0f;
                out_tokens[p.rows + 1u + pos] = __float_as_uint(conf);
            }
            tg_prev = best_c;
            out_tokens[1u + pos] = best_c;
        }
        __syncthreads();
    }
}

template <bool Dyn>
__global__ void k_df_select_greedy(
    const float* top_vals, const uint32_t* top_ids, uint32_t* out_tokens,
    const uint32_t* __restrict__ pipe_state, MK p) {
    if (threadIdx.x != 0u) return;
    uint32_t top_k = p.m;
    out_tokens[0] = Dyn ? pipe_state[1] : p.pos;
    for (uint32_t pos = 0u; pos < p.rows; ++pos) {
        float best_s = -INFINITY;
        uint32_t best_c = 0u;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float raw = top_vals[(uint64_t)pos * top_k + k];
            float s = (p.eps > 0.0f) ? (p.eps * tanhf(raw / p.eps)) : raw;
            uint32_t c = top_ids[(uint64_t)pos * top_k + k];
            if (s > best_s || (s == best_s && c < best_c)) {
                best_s = s;
                best_c = c;
            }
        }
        if (p.kind != 0u) {
            float tail_lse = top_vals[(uint64_t)p.rows * top_k + pos];
            float m = best_s;
            if (tail_lse > -1e29f && tail_lse > m) m = tail_lse;
            float z = (tail_lse > -1e29f) ? expf(tail_lse - m) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float raw = top_vals[(uint64_t)pos * top_k + k];
                float s = (p.eps > 0.0f) ? (p.eps * tanhf(raw / p.eps)) : raw;
                z += expf(s - m);
            }
            float conf = (z > 0.0f) ? fminf(fmaxf(expf(best_s - m) / z, 0.0f), 1.0f) : 0.0f;
            out_tokens[p.rows + 1u + pos] = __float_as_uint(conf);
        }
        out_tokens[1u + pos] = best_c;
    }
}


// ---- Wave C2 DFlash 2 Quantization (Q4 / Q8) & Fused Multi/GLU Kernels ----

template <bool IsQ8>
__global__ void k_df_quantize_bf16(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_s, MK p) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t g_idx = gid >> 5;
    uint32_t groups_per_row = p.n >> 5;
    uint32_t row = (uint32_t)(g_idx / groups_per_row);
    if (row >= p.pad_r) return;
    uint32_t g = (uint32_t)(g_idx % groups_per_row);
    float wv = (row < p.m)
        ? mk_bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(src + p.w)[(uint64_t)row * p.n + (g << 5) + lane])
        : 0.0f;
    float amax = warp_max(fabsf(wv));
    if constexpr (IsQ8) {
        __half sc_h = (amax > 0.0f) ? __float2half(amax / 127.0f) : __float2half(0.0f);
        float sc_f = __half2float(sc_h);
        float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        int q = __float2int_rn(wv * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        reinterpret_cast<int8_t*>(dst_q + p.s)[g_idx * 32ull + lane] = (int8_t)q;
        if (lane == 0u) reinterpret_cast<__half*>(dst_s + p.b)[g_idx] = sc_h;
    } else {
        __half sc_h = (amax > 0.0f) ? __float2half(amax / 7.0f) : __float2half(0.0f);
        float sc_f = __half2float(sc_h);
        float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        int q = __float2int_rn(wv * inv);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        uint32_t u = (uint32_t)(q + 8);
        uint32_t u_hi = __shfl_down_sync(FULL_MASK, u, 1);
        if ((lane & 1u) == 0u) {
            dst_q[p.s + g_idx * 16ull + (lane >> 1)] = (uint8_t)((u & 15u) | ((u_hi & 15u) << 4));
        }
        if (lane == 0u) reinterpret_cast<__half*>(dst_s + p.b)[g_idx] = sc_h;
    }
}

template <bool IsQ8>
__device__ __forceinline__ void df_decode8_q(
    const uint8_t* __restrict__ qb, uint64_t g_idx, uint32_t w_word,
    float& w0, float& w1, float& w2, float& w3,
    float& w4, float& w5, float& w6, float& w7) {
    if constexpr (IsQ8) {
        uint64_t off = g_idx * 32ull + (uint64_t)w_word * 8ull;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(qb + off));
        uint32_t a = raw.x, b = raw.y;
        w0 = (float)(int8_t)(a & 255u);
        w1 = (float)(int8_t)((a >> 8) & 255u);
        w2 = (float)(int8_t)((a >> 16) & 255u);
        w3 = (float)(int8_t)(a >> 24);
        w4 = (float)(int8_t)(b & 255u);
        w5 = (float)(int8_t)((b >> 8) & 255u);
        w6 = (float)(int8_t)((b >> 16) & 255u);
        w7 = (float)(int8_t)(b >> 24);
    } else {
        uint64_t off = g_idx * 16ull + (uint64_t)w_word * 4ull;
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(qb + off));
        w0 = (float)((int)(raw & 15u) - 8);
        w1 = (float)((int)((raw >> 4) & 15u) - 8);
        w2 = (float)((int)((raw >> 8) & 15u) - 8);
        w3 = (float)((int)((raw >> 12) & 15u) - 8);
        w4 = (float)((int)((raw >> 16) & 15u) - 8);
        w5 = (float)((int)((raw >> 20) & 15u) - 8);
        w6 = (float)((int)((raw >> 24) & 15u) - 8);
        w7 = (float)((int)((raw >> 28) & 15u) - 8);
    }
}

__device__ __forceinline__ float df_dot8_f32(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    float4 x0, float4 x1) {
    float acc = 0.0f;
    acc = fmaf(x0.x, w0, acc);
    acc = fmaf(x0.y, w1, acc);
    acc = fmaf(x0.z, w2, acc);
    acc = fmaf(x0.w, w3, acc);
    acc = fmaf(x1.x, w4, acc);
    acc = fmaf(x1.y, w5, acc);
    acc = fmaf(x1.z, w6, acc);
    acc = fmaf(x1.w, w7, acc);
    return acc;
}

template <bool IsQ8>
__device__ __forceinline__ float df_dot8_q(
    const uint8_t* __restrict__ qb, uint64_t g_idx, uint32_t w_word,
    float4 x0, float4 x1) {
    if constexpr (IsQ8) {
        uint64_t off = g_idx * 32ull + (uint64_t)w_word * 8ull;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(qb + off));
        uint32_t a = raw.x, b = raw.y;
        float acc = 0.0f;
        acc = fmaf(x0.x, (float)(int8_t)(a & 255u), acc);
        acc = fmaf(x0.y, (float)(int8_t)((a >> 8) & 255u), acc);
        acc = fmaf(x0.z, (float)(int8_t)((a >> 16) & 255u), acc);
        acc = fmaf(x0.w, (float)(int8_t)(a >> 24), acc);
        acc = fmaf(x1.x, (float)(int8_t)(b & 255u), acc);
        acc = fmaf(x1.y, (float)(int8_t)((b >> 8) & 255u), acc);
        acc = fmaf(x1.z, (float)(int8_t)((b >> 16) & 255u), acc);
        acc = fmaf(x1.w, (float)(int8_t)(b >> 24), acc);
        return acc;
    } else {
        uint64_t off = g_idx * 16ull + (uint64_t)w_word * 4ull;
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(qb + off));
        float acc = 0.0f;
        acc = fmaf(x0.x, (float)((int)(raw & 15u) - 8), acc);
        acc = fmaf(x0.y, (float)((int)((raw >> 4) & 15u) - 8), acc);
        acc = fmaf(x0.z, (float)((int)((raw >> 8) & 15u) - 8), acc);
        acc = fmaf(x0.w, (float)((int)((raw >> 12) & 15u) - 8), acc);
        acc = fmaf(x1.x, (float)((int)((raw >> 16) & 15u) - 8), acc);
        acc = fmaf(x1.y, (float)((int)((raw >> 20) & 15u) - 8), acc);
        acc = fmaf(x1.z, (float)((int)((raw >> 24) & 15u) - 8), acc);
        acc = fmaf(x1.w, (float)((int)((raw >> 28) & 15u) - 8), acc);
        return acc;
    }
}

template <int ROWS>
__device__ __forceinline__ void df_load_sx128(
    const float* __restrict__ src, uint32_t x_off, uint32_t xs, uint32_t row0,
    uint32_t k, uint32_t tid, bool x16, float (&sx)[ROWS][144]) {
    if constexpr (ROWS == 1) {
        if (tid < 32u) {
            uint32_t g4 = tid >> 3;
            uint32_t v4 = tid & 7u;
            const float* xp = src + x_off + (uint64_t)row0 * xs + k + tid * 4u;
            *reinterpret_cast<float4*>(&sx[0][g4 * 36u + v4 * 4u]) =
                x16 ? *reinterpret_cast<const float4*>(xp) : make_float4(xp[0], xp[1], xp[2], xp[3]);
        }
    } else {
        for (uint32_t idx = tid; idx < (uint32_t)(ROWS * 32); idx += 256u) {
            uint32_t r = idx >> 5;
            uint32_t col4 = idx & 31u;
            uint32_t g4 = col4 >> 3;
            uint32_t v4 = col4 & 7u;
            const float* xp = src + x_off + (uint64_t)(row0 + r) * xs + k + col4 * 4u;
            *reinterpret_cast<float4*>(&sx[r][g4 * 36u + v4 * 4u]) =
                x16 ? *reinterpret_cast<const float4*>(xp) : make_float4(xp[0], xp[1], xp[2], xp[3]);
        }
    }
}

template <bool IsQ8, int ROWS>
__global__ void k_df_q_gemm_small_m16(
    const float* __restrict__ src, const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ s_buf,
    float* __restrict__ dst, MK p) {
    __shared__ float sx[ROWS][144];
    uint32_t tid = threadIdx.x;
    uint32_t row_local = tid >> 4;
    uint32_t sub = tid & 15u;
    uint32_t g_local = sub >> 2;
    uint32_t w_word = sub & 3u;

    uint32_t c = blockIdx.x * 16u + row_local;
    uint32_t splits = p.taps > 0u ? p.taps : 1u;
    uint32_t split = blockIdx.y;
    bool row_ok = (c < p.m);
    uint32_t k_blocks = p.n >> 7;
    uint32_t kb0 = (k_blocks * split) / splits;
    uint32_t kb1 = (k_blocks * (split + 1u)) / splits;
    bool x16 = ((((uintptr_t)(src + p.x + (uint64_t)p.row0 * p.xs)) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    const uint8_t* qb = q_buf + p.w;
    const __half* sb = reinterpret_cast<const __half*>(s_buf + p.s);
    uint64_t g_row_base = (uint64_t)(row_ok ? c : 0u) * (p.n >> 5);

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t kb = kb0; kb < kb1; ++kb) {
        df_load_sx128<ROWS>(src, p.x, p.xs, p.row0, kb << 7, tid, x16, sx);
        __syncthreads();

        if (row_ok) {
            uint64_t g_idx = g_row_base + (uint64_t)kb * 4ull + g_local;
            float sc = __half2float(__ldg(sb + g_idx));
            float w0, w1, w2, w3, w4, w5, w6, w7;
            df_decode8_q<IsQ8>(qb, g_idx, w_word, w0, w1, w2, w3, w4, w5, w6, w7);
            uint32_t sx_off = g_local * 36u + w_word * 8u;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4* sp = reinterpret_cast<const float4*>(&sx[r][sx_off]);
                acc[r] = fmaf(df_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, sp[0], sp[1]), sc, acc[r]);
            }
        }
        __syncthreads();
    }

    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
        if (row_ok && sub == 0u) {
            if (splits == 1u) {
                dst[p.y + (uint64_t)(p.row0 + r) * p.ys + c] = round_out ? mk_bf16(v) : v;
            } else {
                dst[((uint64_t)split * ROWS + r) * p.m + c] = v;
            }
        }
    }
}

template <bool IsQ8, int ROWS>
__global__ void k_df_q_gemm_small_m32(
    const float* __restrict__ src, const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ s_buf,
    float* __restrict__ dst, MK p) {
    __shared__ float sx[ROWS][144];
    uint32_t tid = threadIdx.x;
    uint32_t row_local = tid >> 3;
    uint32_t sub = tid & 7u;
    uint32_t g_local = sub >> 1;
    uint32_t w_half = sub & 1u;

    uint32_t c = blockIdx.x * 32u + row_local;
    uint32_t splits = p.taps > 0u ? p.taps : 1u;
    uint32_t split = blockIdx.y;
    bool row_ok = (c < p.m);
    uint32_t k_blocks = p.n >> 7;
    uint32_t kb0 = (k_blocks * split) / splits;
    uint32_t kb1 = (k_blocks * (split + 1u)) / splits;
    bool x16 = ((((uintptr_t)(src + p.x + (uint64_t)p.row0 * p.xs)) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    const uint8_t* qb = q_buf + p.w;
    const __half* sb = reinterpret_cast<const __half*>(s_buf + p.s);
    uint64_t g_row_base = (uint64_t)(row_ok ? c : 0u) * (p.n >> 5);

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t kb = kb0; kb < kb1; ++kb) {
        df_load_sx128<ROWS>(src, p.x, p.xs, p.row0, kb << 7, tid, x16, sx);
        __syncthreads();

        if (row_ok) {
            uint64_t g_idx = g_row_base + (uint64_t)kb * 4ull + g_local;
            float sc = __half2float(__ldg(sb + g_idx));
            uint32_t sx_off = g_local * 36u + w_half * 16u;
            float w0, w1, w2, w3, w4, w5, w6, w7;
            df_decode8_q<IsQ8>(qb, g_idx, w_half * 2u, w0, w1, w2, w3, w4, w5, w6, w7);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4* sp = reinterpret_cast<const float4*>(&sx[r][sx_off]);
                acc[r] = fmaf(df_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, sp[0], sp[1]), sc, acc[r]);
            }
            df_decode8_q<IsQ8>(qb, g_idx, w_half * 2u + 1u, w0, w1, w2, w3, w4, w5, w6, w7);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4* sp = reinterpret_cast<const float4*>(&sx[r][sx_off]);
                acc[r] = fmaf(df_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, sp[2], sp[3]), sc, acc[r]);
            }
        }
        __syncthreads();
    }

    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
        if (row_ok && sub == 0u) {
            if (splits == 1u) {
                dst[p.y + (uint64_t)(p.row0 + r) * p.ys + c] = round_out ? mk_bf16(v) : v;
            } else {
                dst[((uint64_t)split * ROWS + r) * p.m + c] = v;
            }
        }
    }
}

template <bool IsQ8, int ROWS>
__global__ void k_df_multi_q_small_m(
    const float* __restrict__ src, const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ s_buf,
    float* __restrict__ dst, MKX x) {
    __shared__ float sx[ROWS][144];
    const MK& p = x.p;
    uint32_t which = 0u;
    uint32_t local_blk = blockIdx.x;
    for (; which < x.count; ++which) {
        uint32_t blks = (x.mat[which].m + 15u) >> 4;
        if (local_blk < blks) break;
        local_blk -= blks;
    }
    if (which >= x.count) return;

    const MKMat& mat = x.mat[which];
    uint32_t tid = threadIdx.x;
    uint32_t row_local = tid >> 4;
    uint32_t sub = tid & 15u;
    uint32_t g_local = sub >> 2;
    uint32_t w_word = sub & 3u;
    uint32_t c = local_blk * 16u + row_local;
    bool row_ok = (c < mat.m);
    bool x16 = ((((uintptr_t)(src + p.x + (uint64_t)p.row0 * p.xs)) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    const uint8_t* qb = q_buf + mat.w;
    const __half* sb = reinterpret_cast<const __half*>(s_buf + mat.s);
    uint64_t g_row_base = (uint64_t)(row_ok ? c : 0u) * (p.n >> 5);
    uint32_t k_blocks = p.n >> 7;

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        df_load_sx128<ROWS>(src, p.x, p.xs, p.row0, kb << 7, tid, x16, sx);
        __syncthreads();

        if (row_ok) {
            uint64_t g_idx = g_row_base + (uint64_t)kb * 4ull + g_local;
            float sc = __half2float(__ldg(sb + g_idx));
            float w0, w1, w2, w3, w4, w5, w6, w7;
            df_decode8_q<IsQ8>(qb, g_idx, w_word, w0, w1, w2, w3, w4, w5, w6, w7);
            uint32_t sx_off = g_local * 36u + w_word * 8u;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4* sp = reinterpret_cast<const float4*>(&sx[r][sx_off]);
                acc[r] = fmaf(df_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, sp[0], sp[1]), sc, acc[r]);
            }
        }
        __syncthreads();
    }

    bool round_out = ((p.flags & MK_ROUND_OUT) != 0u) || (((x.kind >> which) & 1u) != 0u);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
        if (row_ok && sub == 0u) {
            dst[mat.y + (uint64_t)(p.row0 + r) * mat.ys + c] = round_out ? mk_bf16(v) : v;
        }
    }
}

template <bool IsQ8, int ROWS>
__global__ void k_df_q_gate_up_swiglu(
    const float* __restrict__ src, const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ s_buf,
    float* __restrict__ dst, MKX x) {
    __shared__ float sx[ROWS][144];
    const MK& p = x.p;
    uint32_t m = x.mat[0].m;
    uint32_t tid = threadIdx.x;
    uint32_t row_local = tid >> 4;
    uint32_t sub = tid & 15u;
    uint32_t g_local = sub >> 2;
    uint32_t w_word = sub & 3u;
    uint32_t c = blockIdx.x * 16u + row_local;
    bool row_ok = (c < m);
    bool x16 = ((((uintptr_t)(src + p.x + (uint64_t)p.row0 * p.xs)) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    const uint8_t* qg = q_buf + x.mat[0].w;
    const __half* sg = reinterpret_cast<const __half*>(s_buf + x.mat[0].s);
    const uint8_t* qu = q_buf + x.mat[1].w;
    const __half* su = reinterpret_cast<const __half*>(s_buf + x.mat[1].s);
    uint64_t g_row_base = (uint64_t)(row_ok ? c : 0u) * (p.n >> 5);
    uint32_t k_blocks = p.n >> 7;

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        df_load_sx128<ROWS>(src, p.x, p.xs, p.row0, kb << 7, tid, x16, sx);
        __syncthreads();

        if (row_ok) {
            uint64_t g_idx = g_row_base + (uint64_t)kb * 4ull + g_local;
            float sc_g = __half2float(__ldg(sg + g_idx));
            float sc_u = __half2float(__ldg(su + g_idx));
            float gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            float uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            df_decode8_q<IsQ8>(qg, g_idx, w_word, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7);
            df_decode8_q<IsQ8>(qu, g_idx, w_word, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7);
            uint32_t sx_off = g_local * 36u + w_word * 8u;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4* sp = reinterpret_cast<const float4*>(&sx[r][sx_off]);
                ag[r] = fmaf(df_dot8_f32(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, sp[0], sp[1]), sc_g, ag[r]);
                au[r] = fmaf(df_dot8_f32(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, sp[0], sp[1]), sc_u, au[r]);
            }
        }
        __syncthreads();
    }

    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float vg = ag[r], vu = au[r];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vg += __shfl_xor_sync(FULL_MASK, vg, off);
            vu += __shfl_xor_sync(FULL_MASK, vu, off);
        }
        if (row_ok && sub == 0u) {
            float res = (vg * mk_sigmoid(vg)) * vu;
            dst[x.mat[0].y + (uint64_t)(p.row0 + r) * x.mat[0].ys + c] = round_out ? mk_bf16(res) : res;
        }
    }
}

__global__ void k_df_bf16_splitk_reduce(const float* __restrict__ partials, float* __restrict__ dst, MK p) {
    uint32_t cols4 = p.m >> 2;
    uint32_t rows = p.rows < 8u ? p.rows : 8u;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = (uint32_t)(gid / cols4);
    uint32_t c4 = (uint32_t)(gid % cols4);
    if (r >= rows) return;
    uint32_t splits = p.taps > 0u ? p.taps : 1u;
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < splits; ++s) {
        float4 v = p4[((uint64_t)s * rows + r) * cols4 + c4];
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    if (p.flags & MK_ROUND_OUT) {
        sum.x = mk_bf16(sum.x); sum.y = mk_bf16(sum.y); sum.z = mk_bf16(sum.z); sum.w = mk_bf16(sum.w);
    }
    reinterpret_cast<float4*>(dst + p.y + (uint64_t)(p.row0 + r) * p.ys)[c4] = sum;
}

template <int ROWS>
__global__ void k_df_bf16_gate_up_swiglu(
    const float* __restrict__ src, const uint8_t* __restrict__ w_base, float* __restrict__ dst, MK p) {
    uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (c >= p.m) return;
    const uint4* wg = reinterpret_cast<const uint4*>(w_base + p.w + (uint64_t)c * p.n * 2ull);
    const uint4* wu = reinterpret_cast<const uint4*>(w_base + p.s + (uint64_t)c * p.n * 2ull);
    const float* xr_base = src + p.x + (uint64_t)p.row0 * p.xs;
    uint32_t n8 = p.n >> 3;
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint32_t idx = lane; idx < n8; idx += 32u) {
        uint4 g_u = __ldg(wg + idx), u_u = __ldg(wu + idx);
        float g0 = mk_bf16_u16_to_f32((uint16_t)(g_u.x & 0xffffu)), g1 = mk_bf16_u16_to_f32((uint16_t)(g_u.x >> 16));
        float g2 = mk_bf16_u16_to_f32((uint16_t)(g_u.y & 0xffffu)), g3 = mk_bf16_u16_to_f32((uint16_t)(g_u.y >> 16));
        float g4 = mk_bf16_u16_to_f32((uint16_t)(g_u.z & 0xffffu)), g5 = mk_bf16_u16_to_f32((uint16_t)(g_u.z >> 16));
        float g6 = mk_bf16_u16_to_f32((uint16_t)(g_u.w & 0xffffu)), g7 = mk_bf16_u16_to_f32((uint16_t)(g_u.w >> 16));
        float u0 = mk_bf16_u16_to_f32((uint16_t)(u_u.x & 0xffffu)), u1 = mk_bf16_u16_to_f32((uint16_t)(u_u.x >> 16));
        float u2 = mk_bf16_u16_to_f32((uint16_t)(u_u.y & 0xffffu)), u3 = mk_bf16_u16_to_f32((uint16_t)(u_u.y >> 16));
        float u4 = mk_bf16_u16_to_f32((uint16_t)(u_u.z & 0xffffu)), u5 = mk_bf16_u16_to_f32((uint16_t)(u_u.z >> 16));
        float u6 = mk_bf16_u16_to_f32((uint16_t)(u_u.w & 0xffffu)), u7 = mk_bf16_u16_to_f32((uint16_t)(u_u.w >> 16));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * p.xs);
            float4 x0 = xvr[idx * 2u + 0u], x1 = xvr[idx * 2u + 1u];
            ag[r] = fmaf(x0.x, g0, ag[r]); ag[r] = fmaf(x0.y, g1, ag[r]); ag[r] = fmaf(x0.z, g2, ag[r]); ag[r] = fmaf(x0.w, g3, ag[r]);
            ag[r] = fmaf(x1.x, g4, ag[r]); ag[r] = fmaf(x1.y, g5, ag[r]); ag[r] = fmaf(x1.z, g6, ag[r]); ag[r] = fmaf(x1.w, g7, ag[r]);
            au[r] = fmaf(x0.x, u0, au[r]); au[r] = fmaf(x0.y, u1, au[r]); au[r] = fmaf(x0.z, u2, au[r]); au[r] = fmaf(x0.w, u3, au[r]);
            au[r] = fmaf(x1.x, u4, au[r]); au[r] = fmaf(x1.y, u5, au[r]); au[r] = fmaf(x1.z, u6, au[r]); au[r] = fmaf(x1.w, u7, au[r]);
        }
    }
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float vg = warp_sum(ag[r]), vu = warp_sum(au[r]);
        if (lane == 0u) {
            float res = (vg * mk_sigmoid(vg)) * vu;
            dst[p.y + (uint64_t)(p.row0 + r) * p.ys + c] = round_out ? mk_bf16(res) : res;
        }
    }
}

template <int ROWS>
__global__ void k_df_multi_bf16(
    const float* __restrict__ src, const uint8_t* __restrict__ w_base, float* __restrict__ dst, MKX x) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t which = 0u, lw = warp_id;
    for (; which < x.count; ++which) {
        uint32_t wm = (x.mat[which].m + 1u) >> 1;
        if (lw < wm) break;
        lw -= wm;
    }
    if (which >= x.count) return;
    const MK& p = x.p;
    const MKMat& mat = x.mat[which];
    uint32_t out0 = lw * 2u, out1 = out0 + 1u;
    bool has1 = (out1 < mat.m);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_base + mat.w + (uint64_t)out0 * p.n * 2ull);
    const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(w_base + mat.w + (uint64_t)out1 * p.n * 2ull) : nullptr;
    const float* xr_base = src + p.x + (uint64_t)p.row0 * p.xs;
    uint32_t n8 = p.n >> 3;
    float acc0[ROWS], acc1[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint32_t idx = lane; idx < n8; idx += 32u) {
        uint4 wu0 = __ldg(wv0 + idx);
        float w0_0 = mk_bf16_u16_to_f32((uint16_t)(wu0.x & 0xffffu)), w0_1 = mk_bf16_u16_to_f32((uint16_t)(wu0.x >> 16));
        float w0_2 = mk_bf16_u16_to_f32((uint16_t)(wu0.y & 0xffffu)), w0_3 = mk_bf16_u16_to_f32((uint16_t)(wu0.y >> 16));
        float w0_4 = mk_bf16_u16_to_f32((uint16_t)(wu0.z & 0xffffu)), w0_5 = mk_bf16_u16_to_f32((uint16_t)(wu0.z >> 16));
        float w0_6 = mk_bf16_u16_to_f32((uint16_t)(wu0.w & 0xffffu)), w0_7 = mk_bf16_u16_to_f32((uint16_t)(wu0.w >> 16));
        uint4 wu1 = has1 ? __ldg(wv1 + idx) : make_uint4(0u, 0u, 0u, 0u);
        float w1_0 = mk_bf16_u16_to_f32((uint16_t)(wu1.x & 0xffffu)), w1_1 = mk_bf16_u16_to_f32((uint16_t)(wu1.x >> 16));
        float w1_2 = mk_bf16_u16_to_f32((uint16_t)(wu1.y & 0xffffu)), w1_3 = mk_bf16_u16_to_f32((uint16_t)(wu1.y >> 16));
        float w1_4 = mk_bf16_u16_to_f32((uint16_t)(wu1.z & 0xffffu)), w1_5 = mk_bf16_u16_to_f32((uint16_t)(wu1.z >> 16));
        float w1_6 = mk_bf16_u16_to_f32((uint16_t)(wu1.w & 0xffffu)), w1_7 = mk_bf16_u16_to_f32((uint16_t)(wu1.w >> 16));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * p.xs);
            float4 x0 = xvr[idx * 2u + 0u], x1 = xvr[idx * 2u + 1u];
            acc0[r] = fmaf(x0.x, w0_0, acc0[r]); acc0[r] = fmaf(x0.y, w0_1, acc0[r]);
            acc0[r] = fmaf(x0.z, w0_2, acc0[r]); acc0[r] = fmaf(x0.w, w0_3, acc0[r]);
            acc0[r] = fmaf(x1.x, w0_4, acc0[r]); acc0[r] = fmaf(x1.y, w0_5, acc0[r]);
            acc0[r] = fmaf(x1.z, w0_6, acc0[r]); acc0[r] = fmaf(x1.w, w0_7, acc0[r]);
            if (has1) {
                acc1[r] = fmaf(x0.x, w1_0, acc1[r]); acc1[r] = fmaf(x0.y, w1_1, acc1[r]);
                acc1[r] = fmaf(x0.z, w1_2, acc1[r]); acc1[r] = fmaf(x0.w, w1_3, acc1[r]);
                acc1[r] = fmaf(x1.x, w1_4, acc1[r]); acc1[r] = fmaf(x1.y, w1_5, acc1[r]);
                acc1[r] = fmaf(x1.z, w1_6, acc1[r]); acc1[r] = fmaf(x1.w, w1_7, acc1[r]);
            }
        }
    }
    bool round_out = ((p.flags & MK_ROUND_OUT) != 0u) || (((x.kind >> which) & 1u) != 0u);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float s0 = warp_sum(acc0[r]);
        if (lane == 0u) dst[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out0] = round_out ? mk_bf16(s0) : s0;
        if (has1) {
            float s1 = warp_sum(acc1[r]);
            if (lane == 0u) dst[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out1] = round_out ? mk_bf16(s1) : s1;
        }
    }
}


template <bool IsQ8>
static int dispatch_df_q_gemm(CudaCtx* ctx, const float* src, const uint8_t* qb, const uint8_t* sb, float* dst, const MK& p) {
    if (p.rows == 0u || p.m == 0u) return 1;
    uint32_t splits = p.taps > 0u ? p.taps : 1u;
    uint32_t rows = p.rows < 8u ? p.rows : 8u;
    if (p.m >= 16384u) {
        dim3 gdim((p.m + 31u) >> 5, splits);
        switch (rows) {
            case 1: k_df_q_gemm_small_m32<IsQ8, 1><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 2: k_df_q_gemm_small_m32<IsQ8, 2><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 3: k_df_q_gemm_small_m32<IsQ8, 3><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 4: k_df_q_gemm_small_m32<IsQ8, 4><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 5: k_df_q_gemm_small_m32<IsQ8, 5><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 6: k_df_q_gemm_small_m32<IsQ8, 6><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 7: k_df_q_gemm_small_m32<IsQ8, 7><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 8: k_df_q_gemm_small_m32<IsQ8, 8><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
        }
    } else {
        dim3 gdim((p.m + 15u) >> 4, splits);
        switch (rows) {
            case 1: k_df_q_gemm_small_m16<IsQ8, 1><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 2: k_df_q_gemm_small_m16<IsQ8, 2><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 3: k_df_q_gemm_small_m16<IsQ8, 3><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 4: k_df_q_gemm_small_m16<IsQ8, 4><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 5: k_df_q_gemm_small_m16<IsQ8, 5><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 6: k_df_q_gemm_small_m16<IsQ8, 6><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 7: k_df_q_gemm_small_m16<IsQ8, 7><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
            case 8: k_df_q_gemm_small_m16<IsQ8, 8><<<gdim, 256, 0, ctx->stream>>>(src, qb, sb, dst, p); break;
        }
    }
    CUDA_OK(cudaGetLastError());
    return 1;
}

template <bool IsQ8>
static int dispatch_df_multi_q(CudaCtx* ctx, const float* src, const uint8_t* qb, const uint8_t* sb, float* dst, const MKX& x) {
    if (x.p.rows == 0u || x.count == 0u) return 1;
    uint32_t blks = 0u;
    for (uint32_t k = 0u; k < x.count; ++k) blks += (x.mat[k].m + 15u) >> 4;
    if (blks == 0u) return 1;
    uint32_t rows = x.p.rows < 8u ? x.p.rows : 8u;
    switch (rows) {
        case 1: k_df_multi_q_small_m<IsQ8, 1><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 2: k_df_multi_q_small_m<IsQ8, 2><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 3: k_df_multi_q_small_m<IsQ8, 3><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 4: k_df_multi_q_small_m<IsQ8, 4><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 5: k_df_multi_q_small_m<IsQ8, 5><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 6: k_df_multi_q_small_m<IsQ8, 6><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 7: k_df_multi_q_small_m<IsQ8, 7><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 8: k_df_multi_q_small_m<IsQ8, 8><<<blks, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
    }
    CUDA_OK(cudaGetLastError());
    return 1;
}

template <bool IsQ8>
static int dispatch_df_q_glu(CudaCtx* ctx, const float* src, const uint8_t* qb, const uint8_t* sb, float* dst, const MKX& x) {
    if (x.p.rows == 0u || x.mat[0].m == 0u) return 1;
    uint32_t grid = (x.mat[0].m + 15u) >> 4;
    uint32_t rows = x.p.rows < 8u ? x.p.rows : 8u;
    switch (rows) {
        case 1: k_df_q_gate_up_swiglu<IsQ8, 1><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 2: k_df_q_gate_up_swiglu<IsQ8, 2><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 3: k_df_q_gate_up_swiglu<IsQ8, 3><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 4: k_df_q_gate_up_swiglu<IsQ8, 4><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 5: k_df_q_gate_up_swiglu<IsQ8, 5><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 6: k_df_q_gate_up_swiglu<IsQ8, 6><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 7: k_df_q_gate_up_swiglu<IsQ8, 7><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
        case 8: k_df_q_gate_up_swiglu<IsQ8, 8><<<grid, 256, 0, ctx->stream>>>(src, qb, sb, dst, x); break;
    }
    CUDA_OK(cudaGetLastError());
    return 1;
}


#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

__device__ __forceinline__ float4 df_ld_f4_safe(const float* p) {
    if ((((uintptr_t)p) & 15ull) == 0ull) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void df_st_f4_safe(float* p, float4 v) {
    if ((((uintptr_t)p) & 15ull) == 0ull) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

__device__ __forceinline__ uint32_t df_pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void df_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// Tensor Core (m16n8k16) GQA4 keys kernel for DFlash 2 (rows <= 8, 4 warps = 128 threads, 1 warp/head).
// Shared KV tile s_k[16][136] & s_vt[128][26] (~10.75 KB), zero barrier softmax in registers.
template <bool Dyn, uint32_t Ratio>
__global__ void k_df_attention_gqa_mma_keys(
    const float* __restrict__ arena, const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring, float* __restrict__ att_partials, const uint32_t* __restrict__ pipe_state, MK p) {
    constexpr uint32_t D = 128u, BK = 16u;
    __align__(16) __shared__ uint16_t s_k[BK][136];
    __align__(16) __shared__ uint16_t s_vt[D][26];

    uint32_t stripes = p.taps;
    uint32_t tgid = blockIdx.x;
    uint32_t kvh = tgid / stripes;
    uint32_t stripe = tgid % stripes;
    if (kvh >= p.kv_heads || stripe >= stripes) return;

    uint32_t rows = min(p.rows, 8u);
    uint32_t ctx_pos = Dyn ? pipe_state[0] : p.pos;
    uint32_t min_ctx_start_raw = (p.window != 0u && ctx_pos + 1u > p.window) ? (ctx_pos + 1u - p.window) : 0u;
    uint32_t min_ctx_start = min(ctx_pos, min_ctx_start_raw);
    uint32_t span = (ctx_pos - min_ctx_start) + rows;
    uint32_t num_tiles = (span + 15u) >> 4;
    uint32_t tile_start = (stripe * num_tiles) / stripes;
    uint32_t tile_end = ((stripe + 1u) * num_tiles) / stripes;

    uint32_t tid = threadIdx.x;
    uint32_t simd = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t h = kvh * Ratio + simd;
    bool row_ok = (groupID < rows);
    uint32_t q_pos_fm = ctx_pos + groupID;
    uint32_t first_r_raw = (p.window != 0u && q_pos_fm + 1u > p.window) ? (q_pos_fm + 1u - p.window) : 0u;
    uint32_t first_r = min(ctx_pos, first_r_raw);
    uint64_t stride = (uint64_t)p.kv_heads * D;
    float qscale = p.scale * M_LOG2E_F;

    uint32_t q_frag[8][4];
    const float* qb = row_ok ? (arena + p.x + (uint64_t)(p.row0 + groupID) * p.xs + (uint64_t)h * D) : nullptr;
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
        q_frag[db][0] = row_ok ? df_pack_bf16x2_rn(qb[c0], qb[c0 + 1u]) : 0u;
        q_frag[db][1] = 0u;
        q_frag[db][2] = row_ok ? df_pack_bf16x2_rn(qb[c0 + 8u], qb[c0 + 9u]) : 0u;
        q_frag[db][3] = 0u;
    }

    float acc[16][4];
    #pragma unroll
    for (int db = 0; db < 16; ++db) { acc[db][0] = 0.0f; acc[db][1] = 0.0f; acc[db][2] = 0.0f; acc[db][3] = 0.0f; }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint32_t tile = tile_start; tile < tile_end; ++tile) {
        uint32_t t0 = min_ctx_start + tile * 16u;
        // Stage both K and V (256 tiles across Ratio*32 threads).
        for (uint32_t id = tid; id < 256u; id += Ratio * 32u) {
            uint32_t rk = id >> 4;
            uint32_t col = (id & 15u) << 3;
            uint32_t k_pos = t0 + rk;
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u), vv4 = make_uint4(0u, 0u, 0u, 0u);
            if (k_pos < ctx_pos) {
                uint32_t slot = k_pos % p.capacity;
                uint64_t off = (uint64_t)slot * stride + (uint64_t)kvh * D + col;
                kv4 = __ldg(reinterpret_cast<const uint4*>(k_ring + off));
                vv4 = __ldg(reinterpret_cast<const uint4*>(v_ring + off));
            } else if (k_pos < ctx_pos + rows) {
                uint32_t nr = k_pos - ctx_pos;
                const float* kpf = arena + p.y + (uint64_t)(p.row0 + nr) * p.ys + (uint64_t)kvh * D + col;
                const float* vpf = arena + p.z + (uint64_t)(p.row0 + nr) * p.zs + (uint64_t)kvh * D + col;
                float4 kf0 = df_ld_f4_safe(kpf), kf1 = df_ld_f4_safe(kpf + 4u);
                float4 vf0 = df_ld_f4_safe(vpf), vf1 = df_ld_f4_safe(vpf + 4u);
                kv4 = make_uint4(df_pack_bf16x2_rn(kf0.x, kf0.y), df_pack_bf16x2_rn(kf0.z, kf0.w),
                                 df_pack_bf16x2_rn(kf1.x, kf1.y), df_pack_bf16x2_rn(kf1.z, kf1.w));
                vv4 = make_uint4(df_pack_bf16x2_rn(vf0.x, vf0.y), df_pack_bf16x2_rn(vf0.z, vf0.w),
                                 df_pack_bf16x2_rn(vf1.x, vf1.y), df_pack_bf16x2_rn(vf1.z, vf1.w));
            }
            *reinterpret_cast<uint4*>(&s_k[rk][col]) = kv4;
            s_vt[col + 0u][rk] = (uint16_t)(vv4.x & 0xffffu);
            s_vt[col + 1u][rk] = (uint16_t)(vv4.x >> 16);
            s_vt[col + 2u][rk] = (uint16_t)(vv4.y & 0xffffu);
            s_vt[col + 3u][rk] = (uint16_t)(vv4.y >> 16);
            s_vt[col + 4u][rk] = (uint16_t)(vv4.z & 0xffffu);
            s_vt[col + 5u][rk] = (uint16_t)(vv4.z >> 16);
            s_vt[col + 6u][rk] = (uint16_t)(vv4.w & 0xffffu);
            s_vt[col + 7u][rk] = (uint16_t)(vv4.w >> 16);
        }
        __syncthreads();

        float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
            uint32_t bk0[2], bk1[2];
            bk0[0] = *reinterpret_cast<const uint32_t*>(&s_k[groupID][c0]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&s_k[groupID][c0 + 8u]);
            df_mma_m16n8k16_bf16(s0, q_frag[db], bk0, s0);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&s_k[8u + groupID][c0]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&s_k[8u + groupID][c0 + 8u]);
            df_mma_m16n8k16_bf16(s1, q_frag[db], bk1, s1);
        }

        uint32_t c_a = tid_in_grp * 2u;
        uint32_t kp00 = t0 + c_a, kp01 = kp00 + 1u, kp10 = t0 + 8u + c_a, kp11 = kp10 + 1u;
        bool v00 = row_ok && (kp00 >= first_r) && (kp00 < ctx_pos + rows);
        bool v01 = row_ok && (kp01 >= first_r) && (kp01 < ctx_pos + rows);
        bool v10 = row_ok && (kp10 >= first_r) && (kp10 < ctx_pos + rows);
        bool v11 = row_ok && (kp11 >= first_r) && (kp11 < ctx_pos + rows);
        float sc00 = v00 ? (s0[0] * qscale) : -INFINITY;
        float sc01 = v01 ? (s0[1] * qscale) : -INFINITY;
        float sc10 = v10 ? (s1[0] * qscale) : -INFINITY;
        float sc11 = v11 ? (s1[1] * qscale) : -INFINITY;
        uint32_t vm = (v00?1u:0u) | (v01?2u:0u) | (v10?4u:0u) | (v11?8u:0u);
        uint32_t rm = vm;
        rm |= __shfl_xor_sync(FULL_MASK, rm, 1);
        rm |= __shfl_xor_sync(FULL_MASK, rm, 2);
        bool tile_has = (rm != 0u);
        float tile_max = fmaxf(fmaxf(sc00, sc01), fmaxf(sc10, sc11));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(FULL_MASK, tile_max, 1));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(FULL_MASK, tile_max, 2));

        float new_max = tile_has ? ((row_sum > 0.0f) ? fmaxf(row_max, tile_max) : tile_max) : row_max;
        float factor = tile_has ? ((row_sum > 0.0f) ? exp2f(row_max - new_max) : 0.0f) : 1.0f;
        float p00 = v00 ? exp2f(sc00 - new_max) : 0.0f;
        float p01 = v01 ? exp2f(sc01 - new_max) : 0.0f;
        float p10 = v10 ? exp2f(sc10 - new_max) : 0.0f;
        float p11 = v11 ? exp2f(sc11 - new_max) : 0.0f;
        float tile_sum = (p00 + p01) + (p10 + p11);
        tile_sum += __shfl_xor_sync(FULL_MASK, tile_sum, 1);
        tile_sum += __shfl_xor_sync(FULL_MASK, tile_sum, 2);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        uint32_t p_a[4] = { df_pack_bf16x2_rn(p00, p01), 0u, df_pack_bf16x2_rn(p10, p11), 0u };
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            acc[db][0] *= factor; acc[db][1] *= factor;
            uint32_t c_idx = (uint32_t)db * 8u + groupID;
            uint32_t bv[2];
            bv[0] = *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][tid_in_grp * 2u]);
            bv[1] = *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][tid_in_grp * 2u + 8u]);
            df_mma_m16n8k16_bf16(acc[db], p_a, bv, acc[db]);
        }
        __syncthreads();
    }

    if (row_ok) {
        float* dst = att_partials + (((uint64_t)groupID * p.heads + h) * stripes + stripe) * 132u;
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            dst[db * 8 + tid_in_grp * 2u + 0u] = acc[db][0];
            dst[db * 8 + tid_in_grp * 2u + 1u] = acc[db][1];
        }
        if (tid_in_grp == 0u) { dst[128] = row_max; dst[129] = row_sum; }
    }
}

__global__ void k_df_attention_gqa4_mma_merge(
    float* __restrict__ arena, const float* __restrict__ att_partials, MK p) {
    uint32_t simd_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = simd_id / p.heads;
    uint32_t h = simd_id % p.heads;
    if (r >= p.rows) return;

    uint32_t stripes = p.taps;
    const float* src = att_partials + ((uint64_t)r * p.heads + h) * stripes * 132u;
    float ls = (lane < stripes) ? src[(uint64_t)lane * 132u + 129u] : 0.0f;
    float ms = (ls > 0.0f) ? src[(uint64_t)lane * 132u + 128u] : -INFINITY;
    float m_all = warp_max(ms);
    float scale = (ls > 0.0f) ? exp2f(ms - m_all) : 0.0f;
    float denom = warp_sum(ls * scale);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < stripes; ++s) {
        float fk = __shfl_sync(FULL_MASK, scale, s);
        if (fk != 0.0f) {
            float4 av = df_ld_f4_safe(src + (uint64_t)s * 132u + lane * 4u);
            acc.x = fmaf(fk, av.x, acc.x);
            acc.y = fmaf(fk, av.y, acc.y);
            acc.z = fmaf(fk, av.z, acc.z);
            acc.w = fmaf(fk, av.w, acc.w);
        }
    }
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    df_st_f4_safe(
        arena + p.every + (uint64_t)(p.row0 + r) * p.pad_k + (uint64_t)h * 128u + lane * 4u,
        make_float4(acc.x * inv_d, acc.y * inv_d, acc.z * inv_d, acc.w * inv_d));
}

int dispatch_dflash2_kernel(
    CudaCtx* ctx, const char* name, CudaBuf** bufs, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group) {
    (void)threads; (void)group;
    if (psize == sizeof(MKX)) {
        MKX x{};
        memcpy(&x, params, sizeof(MKX));
        if (strcmp(name, "df_multi_q4_mma_m8n16") == 0 && nbufs >= 4) {
            return dispatch_df_multi_q<false>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, x);
        }
        if (strcmp(name, "df_multi_q8_mma_m8n16") == 0 && nbufs >= 4) {
            return dispatch_df_multi_q<true>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, x);
        }
        if (strcmp(name, "df_q4_gate_up_swiglu_mma") == 0 && nbufs >= 4) {
            return dispatch_df_q_glu<false>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, x);
        }
        if (strcmp(name, "df_q8_gate_up_swiglu_mma") == 0 && nbufs >= 4) {
            return dispatch_df_q_glu<true>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, x);
        }
        if (strcmp(name, "df_multi_bf16_mma_m8n16_direct") == 0 && nbufs >= 3) {
            uint32_t warps = 0u;
            for (uint32_t k = 0u; k < x.count; ++k) warps += (x.mat[k].m + 1u) >> 1;
            uint32_t grid = (warps + 7u) >> 3;
            if (grid > 0u && x.p.rows >= 1u && x.p.rows <= 8u) {
                switch (x.p.rows) {
                    case 1: k_df_multi_bf16<1><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 2: k_df_multi_bf16<2><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 3: k_df_multi_bf16<3><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 4: k_df_multi_bf16<4><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 5: k_df_multi_bf16<5><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 6: k_df_multi_bf16<6><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 7: k_df_multi_bf16<7><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                    case 8: k_df_multi_bf16<8><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, x); break;
                }
                CUDA_OK(cudaGetLastError());
            }
            return 1;
        }
        return -1;
    }
    if (psize != sizeof(MK)) return -1;
    MK p{};
    memcpy(&p, params, sizeof(MK));

    if (strcmp(name, "df_quantize_bf16_to_q4") == 0 && nbufs >= 3) {
        uint64_t total = (uint64_t)p.pad_r * p.n;
        uint32_t grid = (uint32_t)((total + 255ull) >> 8);
        if (grid > 0u) k_df_quantize_bf16<false><<<grid, 256, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (uint8_t*)bufs[1]->dev, (uint8_t*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_quantize_bf16_to_q8") == 0 && nbufs >= 3) {
        uint64_t total = (uint64_t)p.pad_r * p.n;
        uint32_t grid = (uint32_t)((total + 255ull) >> 8);
        if (grid > 0u) k_df_quantize_bf16<true><<<grid, 256, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (uint8_t*)bufs[1]->dev, (uint8_t*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if ((strcmp(name, "df_q4_mma_m8n16") == 0 || strcmp(name, "df_q4_mma_m8n32") == 0) && nbufs >= 4) {
        return dispatch_df_q_gemm<false>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, p);
    }
    if ((strcmp(name, "df_q8_mma_m8n16") == 0 || strcmp(name, "df_q8_mma_m8n32") == 0) && nbufs >= 4) {
        return dispatch_df_q_gemm<true>(ctx, (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, p);
    }
    if (strcmp(name, "df_bf16_splitk_reduce") == 0 && nbufs >= 2) {
        uint32_t rows = p.rows < 8u ? p.rows : 8u;
        uint64_t total = (uint64_t)rows * (p.m >> 2);
        uint32_t grid = (uint32_t)((total + 255ull) >> 8);
        if (grid > 0u) k_df_bf16_splitk_reduce<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_bf16_gate_up_swiglu_mma") == 0 && nbufs >= 3) {
        uint32_t grid = (p.m + 7u) >> 3;
        if (grid > 0u && p.rows >= 1u && p.rows <= 8u) {
            switch (p.rows) {
                case 1: k_df_bf16_gate_up_swiglu<1><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 2: k_df_bf16_gate_up_swiglu<2><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 3: k_df_bf16_gate_up_swiglu<3><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 4: k_df_bf16_gate_up_swiglu<4><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 5: k_df_bf16_gate_up_swiglu<5><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 6: k_df_bf16_gate_up_swiglu<6><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 7: k_df_bf16_gate_up_swiglu<7><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
                case 8: k_df_bf16_gate_up_swiglu<8><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p); break;
            }
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if ((strcmp(name, "df_bf16_linear") == 0 ||
         strcmp(name, "df_bf16_linear_splitk_rows") == 0 ||
         strcmp(name, "df_bf16_linear_splitk_rows_vec8") == 0 ||
         strcmp(name, "df_bf16_mma_m8n32_direct") == 0 ||
         strcmp(name, "df_bf16_mma_m8n16_direct") == 0 ||
         strcmp(name, "df_bf16_mma_m8n16") == 0 ||
         strcmp(name, "df_bf16_linear_2xR_vec") == 0 ||
         strcmp(name, "df_bf16_matrix32") == 0 ||
         strcmp(name, "df_bf16_linear_tile") == 0) && nbufs >= 3) {
        return cuda_bf16_linear(
            ctx, (const float*)bufs[0]->dev, p.x, p.xs,
            (const uint8_t*)bufs[1]->dev, p.w,
            (float*)bufs[2]->dev, p.y, p.ys,
            p.rows, p.row0, p.m, p.n, p.flags);
    }
    if (strcmp(name, "df_grouped_dyn_conv") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0) k_df_grouped_dyn_conv<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_grouped_dyn_conv_vec4") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * (p.n >> 2) + 255ull) >> 8);
        if (grid > 0) k_df_grouped_dyn_conv_vec4<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_swiglu_mul") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0) k_df_swiglu_mul<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_accept_and_prepare") == 0 && nbufs >= 4) {
        k_df_accept_and_prepare<<<1, 32, 0, ctx->stream>>>(
            (const uint32_t*)bufs[0]->dev, (const uint32_t*)bufs[1]->dev,
            (uint32_t*)bufs[2]->dev, (uint32_t*)bufs[3]->dev, p,
            ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_kv_ring_store") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0) k_df_kv_ring_store<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (uint16_t*)bufs[1]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_kv_ring_store_vec4") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * (p.n >> 2) + 255ull) >> 8);
        if (grid > 0) k_df_kv_ring_store_vec4<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (uint16_t*)bufs[1]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_rmsnorm_rope") == 0 && nbufs >= 3) {
        uint32_t grid = (p.rows * p.heads + 3u) >> 2;
        if (grid > 0) k_df_rmsnorm_rope<false><<<grid, 128, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, (const float*)bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_rmsnorm_rope_dyn") == 0 && nbufs >= 4) {
        uint32_t grid = (p.rows * p.heads + 3u) >> 2;
        if (grid > 0) k_df_rmsnorm_rope<true><<<grid, 128, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, (const float*)bufs[2]->dev, (const uint32_t*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_rmsnorm_rope_ring_store") == 0 && nbufs >= 4) {
        uint32_t grid = (p.rows * p.heads + 3u) >> 2;
        if (grid > 0) k_df_rmsnorm_rope_ring_store<<<grid, 128, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (const float*)bufs[1]->dev, (const float*)bufs[2]->dev, (uint16_t*)bufs[3]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa4_mma_keys") == 0 && nbufs >= 4) {
        uint32_t grid = p.kv_heads * p.taps;
        if (grid > 0u) k_df_attention_gqa_mma_keys<false, 4u><<<grid, 128, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa4_mma_keys_dyn") == 0 && nbufs >= 5) {
        uint32_t grid = p.kv_heads * p.taps;
        if (grid > 0u) k_df_attention_gqa_mma_keys<true, 4u><<<grid, 128, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint32_t*)bufs[4]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa8_mma_keys") == 0 && nbufs >= 4) {
        uint32_t grid = p.kv_heads * p.taps;
        if (grid > 0u) k_df_attention_gqa_mma_keys<false, 8u><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa8_mma_keys_dyn") == 0 && nbufs >= 5) {
        uint32_t grid = p.kv_heads * p.taps;
        if (grid > 0u) k_df_attention_gqa_mma_keys<true, 8u><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint32_t*)bufs[4]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa4_mma_merge") == 0 && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0u) k_df_attention_gqa4_mma_merge<<<grid, 32, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa4") == 0 && nbufs >= 3) {
        uint32_t grid = p.rows * p.kv_heads;
        if (grid > 0) k_df_attention_gqa4<false><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_gqa4_dyn") == 0 && nbufs >= 4) {
        uint32_t grid = p.rows * p.kv_heads;
        if (grid > 0) k_df_attention_gqa4<true><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (const uint32_t*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention") == 0 && nbufs >= 3) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0) k_df_attention<false><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_attention_dyn") == 0 && nbufs >= 4) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0) k_df_attention<true><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (const uint32_t*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_top16_part") == 0 && nbufs >= 3) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0) k_df_top16_part<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, (uint32_t*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_top16_merge") == 0 && nbufs >= 4) {
        if (p.rows > 0) k_df_top16_merge<<<p.rows, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint32_t*)bufs[1]->dev, (float*)bufs[2]->dev, (uint32_t*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_select_path") == 0 && nbufs >= 6) {
        k_df_select_path<false><<<1, 512, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
            (const float*)bufs[3]->dev, (const uint32_t*)bufs[4]->dev, (uint32_t*)bufs[5]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_select_path_dyn") == 0 && nbufs >= 7) {
        k_df_select_path<true><<<1, 512, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
            (const float*)bufs[3]->dev, (const uint32_t*)bufs[4]->dev, (uint32_t*)bufs[5]->dev, (const uint32_t*)bufs[6]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_select_greedy") == 0 && nbufs >= 3) {
        k_df_select_greedy<false><<<1, 32, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (const uint32_t*)bufs[1]->dev, (uint32_t*)bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "df_select_greedy_dyn") == 0 && nbufs >= 4) {
        k_df_select_greedy<true><<<1, 32, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (const uint32_t*)bufs[1]->dev, (uint32_t*)bufs[2]->dev, (const uint32_t*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    return -1;
}


