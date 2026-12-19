#include <metal_stdlib>
using namespace metal;

struct MGParams {
    uint u[16];
};

struct MGLinearDesc {
    device const uint2 *wp;
    device const half  *ws;
    device const half  *wo;
    uint N;
    uint K;
};

struct MGKvDesc {
    device bfloat *kc;
    device bfloat *vc;
    uint is_sliding;
    uint pad;
};

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float q4_f4_dot_u32(uint a, float sc, float sc_off, float4 x0, float4 x1) {
    const float4 w0 = fma(float4(
        float(a & 0x0Fu),
        float((a >> 4) & 0x0Fu),
        float((a >> 8) & 0x0Fu),
        float((a >> 12) & 0x0Fu)), sc, sc_off);
    const float4 w1 = fma(float4(
        float((a >> 16) & 0x0Fu),
        float((a >> 20) & 0x0Fu),
        float((a >> 24) & 0x0Fu),
        float((a >> 28) & 0x0Fu)), sc, sc_off);
    return dot(x0, w0) + dot(x1, w1);
}

// ============================================================================
// 1. Embeddings: fractional_q4 (gs=256) and BF16 fallback
// ============================================================================
kernel void mg_embed_q4(
    device const uint  *tok_ids  [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const half  *w_scale  [[buffer(2)]],
    device const half  *w_offset [[buffer(3)]],
    device float       *out_h    [[buffer(4)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint half_h = H >> 1;
    const uint groups = H >> 8;
    const uint64_t p_base = uint64_t(tok) * uint64_t(half_h);
    const uint64_t g_base = uint64_t(tok) * uint64_t(groups);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint j = tid; j < half_h; j += 256u) {
        const uchar b = w_packed[p_base + j];
        const uint col = j << 1;
        const uint g = col >> 8;
        const float sc = float(w_scale[g_base + g]);
        const float off = float(w_offset[g_base + g]);
        const float v0 = (float(b & 0x0Fu) + off) * sc;
        const float v1 = (float(b >> 4) + off) * sc;
        out_h[o_base + col] = v0;
        out_h[o_base + col + 1u] = v1;
        sum_sq = fma(v0, v0, fma(v1, v1, sum_sq));
    }

    if (norm_flag != 0u) {
        float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_buf[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) sg_buf[8] = rsqrt(tot / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

kernel void mg_embed_bf16(
    device const uint   *tok_ids [[buffer(0)]],
    device const bfloat *w       [[buffer(1)]],
    device float        *out_h   [[buffer(2)]],
    constant MGParams   &p       [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint64_t w_base = uint64_t(tok) * uint64_t(H);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const float v = float(w[w_base + c]);
        out_h[o_base + c] = v;
        sum_sq = fma(v, v, sum_sq);
    }

    if (norm_flag != 0u) {
        float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_buf[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) sg_buf[8] = rsqrt(tot / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

// ============================================================================
// 2. Single-Pass Register-Cached RMSNorm (reads src ONCE, writes BF16 + optional F32)
//    Climb 4: tx=512 (16 SGs, 13 floats/thread = 6656 exact, 2x occupancy, 2 fewer barriers!)
//    gx = M, tx = 512
// ============================================================================
kernel void mg_rmsnorm_bf16(
    device const float  *src      [[buffer(0)]],
    device const bfloat *w        [[buffer(1)]],
    device bfloat       *out_bf16 [[buffer(2)]],
    device float        *out_f32  [[buffer(3)]],
    device float        *x_sum    [[buffer(4)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const uint centered = p.u[3];
    const uint write_f32 = p.u[4];
    threadgroup float sg_buf[16];
    threadgroup float sg_gsum[13][16];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        device const float  *sr = src + r0;
        device bfloat       *ob = out_bf16 + r0;
        device float        *of = out_f32 + r0;

        float xv[13];
        float sum_sq = 0.0f;
        for (uint i = 0u; i < 13u; ++i) {
            const float v = sr[i * 512u + tid];
            xv[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }

        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) tot += sg_buf[k];
        const float inv = rsqrt(tot * (1.0f / 6656.0f) + eps);

        for (uint i = 0u; i < 13u; ++i) {
            const uint idx = i * 512u + tid;
            float wt = float(w[idx]);
            if (centered != 0u) wt += 1.0f;
            const float y = xv[i] * inv * wt;
            const bfloat ov = bfloat(y);
            ob[idx] = ov;
            if (write_f32 != 0u) of[idx] = y;
            const float gs = simd_sum(float(ov));
            if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 26u) {
            const uint ii = tid >> 1;
            const uint sg0 = (tid & 1u) << 3;
            x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                 (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                 (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += 512u) {
            const float v = src[row_off + d];
            sum_sq = fma(v, v, sum_sq);
        }
        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) tot += sg_buf[k];
        const float inv = rsqrt(tot / float(H) + eps);
        for (uint d = tid; d < H; d += 512u) {
            const float wt = (centered != 0u) ? (1.0f + float(w[d])) : float(w[d]);
            const float y = src[row_off + d] * inv * wt;
            out_bf16[row_off + d] = bfloat(y);
            if (write_f32 != 0u) out_f32[row_off + d] = y;
        }
    }
}

// ============================================================================
// 3. Fused Post-Norm + Residual Add (+ optional BF16 Trace) + Next Pre-Norm -> BF16
//    Climb 4: tx=512 (16 SGs, 13 floats/thread = 6656 exact, 2x occupancy, 2 fewer barriers!)
// ============================================================================
kernel void mg_post_res_prenorm_f32(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint SK = (p.u[9] > 1u) ? p.u[9] : 1u;
    threadgroup float sg_buf1[16];
    threadgroup float sg_buf2[16];
    threadgroup float sg_gsum[13][16];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        const uint64_t plane = uint64_t(M) * 6656u;
        device float        *hr = h + r0;
        device const float  *xr = x_in + r0;
        device bfloat       *ob = out_bf16 + r0;
        device bfloat       *tr = trace_buf +
            (uint64_t(trace_row_off + gid) * 5u + uint64_t(trace_slot)) * 6656u;

        float reg[13];
        float sum_sq1 = 0.0f;
        if (SK == 1u) {
            for (uint i = 0u; i < 13u; ++i) {
                const float v = xr[i * 512u + tid];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        } else {
            for (uint i = 0u; i < 13u; ++i) {
                const uint idx = i * 512u + tid;
                float v = xr[idx];
                for (uint sk = 1u; sk < SK; ++sk) {
                    v += xr[uint64_t(sk) * plane + idx];
                }
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        }

        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) tot1 += sg_buf1[k];
        const float inv1 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);

        float sum_sq2 = 0.0f;
        for (uint i = 0u; i < 13u; ++i) {
            const uint idx = i * 512u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[i] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            reg[i] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }

        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot2 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) tot2 += sg_buf2[k];
            const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);

            for (uint i = 0u; i < 13u; ++i) {
                const uint idx = i * 512u + tid;
                float w2 = float(w_next[idx]);
                if (centered2 != 0u) w2 += 1.0f;
                const bfloat ov = bfloat(reg[i] * inv2 * w2);
                ob[idx] = ov;
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 26u) {
                const uint ii = tid >> 1;
                const uint sg0 = (tid & 1u) << 3;
                x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                    ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                     (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                    ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                     (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        const uint64_t t_base = uint64_t(trace_row_off + gid) * uint64_t(5u * H) + uint64_t(trace_slot) * uint64_t(H);
        float sum_sq1 = 0.0f;
        for (uint d = tid; d < H; d += 512u) {
            const float v = x_in[row_off + d];
            sum_sq1 = fma(v, v, sum_sq1);
        }
        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) tot1 += sg_buf1[k];
        const float inv1 = rsqrt(tot1 / float(H) + eps1);

        float sum_sq2 = 0.0f;
        for (uint d = tid; d < H; d += 512u) {
            const float wt1 = (centered1 != 0u) ? (1.0f + float(w_post[d])) : float(w_post[d]);
            const float hn = h[row_off + d] + x_in[row_off + d] * inv1 * wt1;
            h[row_off + d] = hn;
            if (trace_slot < 5u) trace_buf[t_base + d] = bfloat(hn);
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot2 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) tot2 += sg_buf2[k];
            const float inv2 = rsqrt(tot2 / float(H) + eps2);
            for (uint d = tid; d < H; d += 512u) {
                const float wt2 = (centered2 != 0u) ? (1.0f + float(w_next[d])) : float(w_next[d]);
                out_bf16[row_off + d] = bfloat(h[row_off + d] * inv2 * wt2);
            }
        }
    }
}

// ============================================================================
// 4. Zero-Barrier Vectorized Q4 Decode (M=1): 32 lanes/row (uint = 4B/lane = 128B/SG),
//    2 rows/SG = 8 rows/TG, low-reg g+=2 half2 unrolled, hardware simd_sum!
//    gx = (N + 7) / 8, gy = 1, tx = 128
// ============================================================================
kernel void mg_q4_gemv_m1(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y      [[buffer(2)]],
    constant MGParams         &p      [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint r0 = gid * 8u + (simd_id << 1);
    const uint r1 = r0 + 1u;
    if (r0 >= N) return;
    const bool has_r1 = (r1 < N);

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    device const uint *wp0 = reinterpret_cast<device const uint *>(d.wp) + uint64_t(r0) * uint64_t(k_u32);
    device const uint *wp1 = has_r1 ? (wp0 + uint64_t(k_u32)) : wp0;
    device const half *ws0 = d.ws + uint64_t(r0) * uint64_t(G);
    device const half *ws1 = has_r1 ? (ws0 + uint64_t(G)) : ws0;
    device const half *wo0 = d.wo + uint64_t(r0) * uint64_t(G);
    device const half *wo1 = has_r1 ? (wo0 + uint64_t(G)) : wo0;
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint g = 0u;
    for (; g + 1u < G; g += 2u) {
        const float2 sc0 = float2(*reinterpret_cast<device const half2 *>(ws0 + g));
        const float2 of0 = float2(*reinterpret_cast<device const half2 *>(wo0 + g)) * sc0;
        const float2 sc1 = has_r1 ? float2(*reinterpret_cast<device const half2 *>(ws1 + g)) : float2(0.0f);
        const float2 of1 = has_r1 ? (float2(*reinterpret_cast<device const half2 *>(wo1 + g)) * sc1) : float2(0.0f);
        const uint wi_a = (g << 5) + simd_lane;
        const uint wi_b = wi_a + 32u;
        {
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            acc0 += q4_f4_dot_u32(wp0[wi_a], sc0.x, of0.x, x0, x1);
            if (has_r1) acc1 += q4_f4_dot_u32(wp1[wi_a], sc1.x, of1.x, x0, x1);
        }
        {
            const uint col4 = ((g + 1u) << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            acc0 += q4_f4_dot_u32(wp0[wi_b], sc0.y, of0.y, x0, x1);
            if (has_r1) acc1 += q4_f4_dot_u32(wp1[wi_b], sc1.y, of1.y, x0, x1);
        }
    }
    if (g < G) {
        const uint col4 = (g << 6) + (simd_lane << 1);
        const uint wi = (g << 5) + simd_lane;
        const float sc0 = float(ws0[g]);
        const float4 x0 = float4(X4[col4 + 0u]);
        const float4 x1 = float4(X4[col4 + 1u]);
        acc0 += q4_f4_dot_u32(wp0[wi], sc0, sc0 * float(wo0[g]), x0, x1);
        if (has_r1) {
            const float sc1 = float(ws1[g]);
            acc1 += q4_f4_dot_u32(wp1[wi], sc1, sc1 * float(wo1[g]), x0, x1);
        }
    }

    float t0 = simd_sum(acc0);
    float t1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (simd_lane == 0u) {
        if (apply_softcap != 0u) {
            t0 = softcap * tanh(clamp((t0 * mult) / softcap, -20.0f, 20.0f));
            if (has_r1) t1 = softcap * tanh(clamp((t1 * mult) / softcap, -20.0f, 20.0f));
        }
        Y[r0] = t0;
        if (has_r1) Y[r1] = t1;
    }
}

// ============================================================================
// 5. Fused Multi-Projection Q4 Decode (M=1): 32 lanes/row, 2 rows/SG = 8 rows/TG
// ============================================================================
kernel void mg_q4_multi_m1(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    constant MGParams         &p      [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint t0 = (descs[desc_base + 0u].N + 7u) >> 3;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 7u) >> 3) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 7u) >> 3) : 0u;

    uint proj_i;
    uint tile_x;
    device float *Y_ptr;
    if (gid < t0) {
        proj_i = 0u; tile_x = gid; Y_ptr = Y0;
    } else if (gid < t0 + t1) {
        proj_i = 1u; tile_x = gid - t0; Y_ptr = Y1;
    } else if (gid < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; tile_x = gid - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint r0 = tile_x * 8u + (simd_id << 1);
    const uint r1 = r0 + 1u;
    if (r0 >= N) return;
    const bool has_r1 = (r1 < N);

    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    device const uint *wp0 = reinterpret_cast<device const uint *>(d.wp) + uint64_t(r0) * uint64_t(k_u32);
    device const uint *wp1 = has_r1 ? (wp0 + uint64_t(k_u32)) : wp0;
    device const half *ws0 = d.ws + uint64_t(r0) * uint64_t(G);
    device const half *ws1 = has_r1 ? (ws0 + uint64_t(G)) : ws0;
    device const half *wo0 = d.wo + uint64_t(r0) * uint64_t(G);
    device const half *wo1 = has_r1 ? (wo0 + uint64_t(G)) : wo0;
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint g = 0u;
    for (; g + 1u < G; g += 2u) {
        const float2 sc0 = float2(*reinterpret_cast<device const half2 *>(ws0 + g));
        const float2 of0 = float2(*reinterpret_cast<device const half2 *>(wo0 + g)) * sc0;
        const float2 sc1 = has_r1 ? float2(*reinterpret_cast<device const half2 *>(ws1 + g)) : float2(0.0f);
        const float2 of1 = has_r1 ? (float2(*reinterpret_cast<device const half2 *>(wo1 + g)) * sc1) : float2(0.0f);
        const uint wi_a = (g << 5) + simd_lane;
        const uint wi_b = wi_a + 32u;
        {
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            acc0 += q4_f4_dot_u32(wp0[wi_a], sc0.x, of0.x, x0, x1);
            if (has_r1) acc1 += q4_f4_dot_u32(wp1[wi_a], sc1.x, of1.x, x0, x1);
        }
        {
            const uint col4 = ((g + 1u) << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            acc0 += q4_f4_dot_u32(wp0[wi_b], sc0.y, of0.y, x0, x1);
            if (has_r1) acc1 += q4_f4_dot_u32(wp1[wi_b], sc1.y, of1.y, x0, x1);
        }
    }
    if (g < G) {
        const uint col4 = (g << 6) + (simd_lane << 1);
        const uint wi = (g << 5) + simd_lane;
        const float sc0 = float(ws0[g]);
        const float4 x0 = float4(X4[col4 + 0u]);
        const float4 x1 = float4(X4[col4 + 1u]);
        acc0 += q4_f4_dot_u32(wp0[wi], sc0, sc0 * float(wo0[g]), x0, x1);
        if (has_r1) {
            const float sc1 = float(ws1[g]);
            acc1 += q4_f4_dot_u32(wp1[wi], sc1, sc1 * float(wo1[g]), x0, x1);
        }
    }

    float o0 = simd_sum(acc0);
    float o1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (simd_lane == 0u) {
        Y_ptr[r0] = o0;
        if (has_r1) Y_ptr[r1] = o1;
    }
}

// ============================================================================
// 6. Fused MLP gate + up + SwiGLU -> BF16 (M=1): 32 lanes/row, 1 row/SG (2 W rows), tx=128 = 4 rows/TG
// ============================================================================
kernel void mg_q4_gate_up_swiglu_m1(
    device const bfloat       *X_bf16   [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint gid                            [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];

    const uint row = gid * 4u + simd_id;
    if (row >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    const uint64_t wp_off = uint64_t(row) * uint64_t(k_u32);
    const uint64_t wg_off = uint64_t(row) * uint64_t(G);
    device const uint *wpg = reinterpret_cast<device const uint *>(dg.wp) + wp_off;
    device const uint *wpu = reinterpret_cast<device const uint *>(du.wp) + wp_off;
    device const half *wsg = dg.ws + wg_off;
    device const half *wog = dg.wo + wg_off;
    device const half *wsu = du.ws + wg_off;
    device const half *wou = du.wo + wg_off;
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float ag = 0.0f;
    float au = 0.0f;

    uint g = 0u;
    for (; g + 1u < G; g += 2u) {
        const float2 scg = float2(*reinterpret_cast<device const half2 *>(wsg + g));
        const float2 ofg = float2(*reinterpret_cast<device const half2 *>(wog + g)) * scg;
        const float2 scu = float2(*reinterpret_cast<device const half2 *>(wsu + g));
        const float2 ofu = float2(*reinterpret_cast<device const half2 *>(wou + g)) * scu;
        const uint wi_a = (g << 5) + simd_lane;
        const uint wi_b = wi_a + 32u;
        {
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            ag += q4_f4_dot_u32(wpg[wi_a], scg.x, ofg.x, x0, x1);
            au += q4_f4_dot_u32(wpu[wi_a], scu.x, ofu.x, x0, x1);
        }
        {
            const uint col4 = ((g + 1u) << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4 + 0u]);
            const float4 x1 = float4(X4[col4 + 1u]);
            ag += q4_f4_dot_u32(wpg[wi_b], scg.y, ofg.y, x0, x1);
            au += q4_f4_dot_u32(wpu[wi_b], scu.y, ofu.y, x0, x1);
        }
    }
    if (g < G) {
        const uint col4 = (g << 6) + (simd_lane << 1);
        const uint wi = (g << 5) + simd_lane;
        const float scg = float(wsg[g]);
        const float scu = float(wsu[g]);
        const float4 x0 = float4(X4[col4 + 0u]);
        const float4 x1 = float4(X4[col4 + 1u]);
        ag += q4_f4_dot_u32(wpg[wi], scg, scg * float(wog[g]), x0, x1);
        au += q4_f4_dot_u32(wpu[wi], scu, scu * float(wou[g]), x0, x1);
    }

    const float gv = simd_sum(ag);
    const float uv = simd_sum(au);
    if (simd_lane == 0u) {
        out_bf16[row] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
}

// ============================================================================
// 7. Zero-Barrier Register-Tiled Q4 GEMM (32 lanes/row, 2 rows/SG = 8 rows/TG for m8,
//    single mi=0..7 pass per group g, hardware simd_sum, 100% bit-exact with M=1!)
// ============================================================================
kernel void mg_q4_gemm_reg_m8(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y      [[buffer(2)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint r0 = gid.x * 8u + (simd_id << 1);
    const uint r1 = r0 + 1u;
    const uint m0 = gid.y * 8u;
    if (r0 >= N || m0 >= M) return;
    const bool has_r1 = (r1 < N);

    const uint m_max = M - 1u;
    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    device const uint *wp0 = reinterpret_cast<device const uint *>(d.wp) + uint64_t(r0) * uint64_t(k_u32);
    device const uint *wp1 = has_r1 ? (wp0 + uint64_t(k_u32)) : wp0;
    device const half *ws0 = d.ws + uint64_t(r0) * uint64_t(G);
    device const half *ws1 = has_r1 ? (ws0 + uint64_t(G)) : ws0;
    device const half *wo0 = d.wo + uint64_t(r0) * uint64_t(G);
    device const half *wo1 = has_r1 ? (wo0 + uint64_t(G)) : wo0;
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) { acc0[mi] = 0.0f; acc1[mi] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        const uint wi = (g << 5) + simd_lane;
        const uint a = wp0[wi];
        const uint b = has_r1 ? wp1[wi] : 0u;
        const float sc0 = float(ws0[g]);
        const float of0 = sc0 * float(wo0[g]);
        const float sc1 = has_r1 ? float(ws1[g]) : 0.0f;
        const float of1 = has_r1 ? (sc1 * float(wo1[g])) : 0.0f;
        const float4 wa0 = fma(float4(float(a & 0x0Fu), float((a >> 4) & 0x0Fu), float((a >> 8) & 0x0Fu), float((a >> 12) & 0x0Fu)), sc0, of0);
        const float4 wa1 = fma(float4(float((a >> 16) & 0x0Fu), float((a >> 20) & 0x0Fu), float((a >> 24) & 0x0Fu), float((a >> 28) & 0x0Fu)), sc0, of0);
        const float4 wb0 = fma(float4(float(b & 0x0Fu), float((b >> 4) & 0x0Fu), float((b >> 8) & 0x0Fu), float((b >> 12) & 0x0Fu)), sc1, of1);
        const float4 wb1 = fma(float4(float((b >> 16) & 0x0Fu), float((b >> 20) & 0x0Fu), float((b >> 24) & 0x0Fu), float((b >> 28) & 0x0Fu)), sc1, of1);
        const uint col4 = (g << 6) + (simd_lane << 1);
        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
            const float4 x0 = float4(X4[0]);
            const float4 x1 = float4(X4[1]);
            acc0[mi] += dot(x0, wa0) + dot(x1, wa1);
            if (has_r1) acc1[mi] += dot(x0, wb0) + dot(x1, wb1);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        float t0 = simd_sum(acc0[mi]);
        float t1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
        if (simd_lane == 0u && (m0 + mi) < M) {
            if (apply_softcap != 0u) {
                t0 = softcap * tanh(clamp((t0 * mult) / softcap, -20.0f, 20.0f));
                if (has_r1) t1 = softcap * tanh(clamp((t1 * mult) / softcap, -20.0f, 20.0f));
            }
            const uint64_t row_out = uint64_t(m0 + mi) * uint64_t(N);
            Y[row_out + uint64_t(r0)] = t0;
            if (has_r1) Y[row_out + uint64_t(r1)] = t1;
        }
    }
}

kernel void mg_q4_gemm_reg_m16(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y      [[buffer(2)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);

    const uint lane16 = simd_lane & 15u;
    const uint half_id = simd_lane >> 4;
    const uint row = gid.x * 8u + (simd_id << 1) + half_id;
    const uint m0 = gid.y * 16u;
    if (row >= N || m0 >= M) return;

    const uint m_max = M - 1u;
    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint k_u2 = K >> 4;
    const uint64_t k4 = uint64_t(K >> 2);
    device const uint2 *wp_row = d.wp + uint64_t(row) * uint64_t(k_u2);
    device const half  *ws_row = d.ws + uint64_t(row) * uint64_t(G);
    device const half  *wo_row = d.wo + uint64_t(row) * uint64_t(G);
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float acc[16];
    #pragma unroll
    for (uint mi = 0u; mi < 16u; ++mi) acc[mi] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        const uint2 w2 = wp_row[(g << 4) + lane16];
        const float sc = float(ws_row[g]);
        const float of = sc * float(wo_row[g]);
        const uint a = w2.x;
        const uint b = w2.y;
        const float4 w0 = fma(float4(float(a & 0x0Fu), float((a >> 4) & 0x0Fu), float((a >> 8) & 0x0Fu), float((a >> 12) & 0x0Fu)), sc, of);
        const float4 w1 = fma(float4(float((a >> 16) & 0x0Fu), float((a >> 20) & 0x0Fu), float((a >> 24) & 0x0Fu), float((a >> 28) & 0x0Fu)), sc, of);
        const float4 w2v = fma(float4(float(b & 0x0Fu), float((b >> 4) & 0x0Fu), float((b >> 8) & 0x0Fu), float((b >> 12) & 0x0Fu)), sc, of);
        const float4 w3 = fma(float4(float((b >> 16) & 0x0Fu), float((b >> 20) & 0x0Fu), float((b >> 24) & 0x0Fu), float((b >> 28) & 0x0Fu)), sc, of);
        const uint col4 = (g << 6) + (lane16 << 2);
        #pragma unroll
        for (uint mi = 0u; mi < 16u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
            acc[mi] += dot(float4(X4[0]), w0) + dot(float4(X4[1]), w1)
                     + dot(float4(X4[2]), w2v) + dot(float4(X4[3]), w3);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 16u; ++mi) {
        float tot = simd16_sum(acc[mi]);
        if (lane16 == 0u && (m0 + mi) < M) {
            if (apply_softcap != 0u) tot = softcap * tanh(clamp((tot * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] = tot;
        }
    }
}

// ============================================================================
// 8. Fused Multi-Projection Register-Tiled Q4 GEMM (32 lanes/row, 2 rows/SG = 8 rows/TG for m8)
// ============================================================================
kernel void mg_q4_multi_reg_m8(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint m0 = gid.y * 8u;
    if (m0 >= M) return;

    const uint t0 = (descs[desc_base + 0u].N + 7u) >> 3;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 7u) >> 3) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 7u) >> 3) : 0u;

    uint proj_i;
    uint tile_x;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; tile_x = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; tile_x = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; tile_x = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint r0 = tile_x * 8u + (simd_id << 1);
    const uint r1 = r0 + 1u;
    if (r0 >= N) return;
    const bool has_r1 = (r1 < N);

    const uint m_max = M - 1u;
    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    device const uint *wp0 = reinterpret_cast<device const uint *>(d.wp) + uint64_t(r0) * uint64_t(k_u32);
    device const uint *wp1 = has_r1 ? (wp0 + uint64_t(k_u32)) : wp0;
    device const half *ws0 = d.ws + uint64_t(r0) * uint64_t(G);
    device const half *ws1 = has_r1 ? (ws0 + uint64_t(G)) : ws0;
    device const half *wo0 = d.wo + uint64_t(r0) * uint64_t(G);
    device const half *wo1 = has_r1 ? (wo0 + uint64_t(G)) : wo0;
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) { acc0[mi] = 0.0f; acc1[mi] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        const uint wi = (g << 5) + simd_lane;
        const uint a = wp0[wi];
        const uint b = has_r1 ? wp1[wi] : 0u;
        const float sc0 = float(ws0[g]);
        const float of0 = sc0 * float(wo0[g]);
        const float sc1 = has_r1 ? float(ws1[g]) : 0.0f;
        const float of1 = has_r1 ? (sc1 * float(wo1[g])) : 0.0f;
        const float4 wa0 = fma(float4(float(a & 0x0Fu), float((a >> 4) & 0x0Fu), float((a >> 8) & 0x0Fu), float((a >> 12) & 0x0Fu)), sc0, of0);
        const float4 wa1 = fma(float4(float((a >> 16) & 0x0Fu), float((a >> 20) & 0x0Fu), float((a >> 24) & 0x0Fu), float((a >> 28) & 0x0Fu)), sc0, of0);
        const float4 wb0 = fma(float4(float(b & 0x0Fu), float((b >> 4) & 0x0Fu), float((b >> 8) & 0x0Fu), float((b >> 12) & 0x0Fu)), sc1, of1);
        const float4 wb1 = fma(float4(float((b >> 16) & 0x0Fu), float((b >> 20) & 0x0Fu), float((b >> 24) & 0x0Fu), float((b >> 28) & 0x0Fu)), sc1, of1);
        const uint col4 = (g << 6) + (simd_lane << 1);
        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
            const float4 x0 = float4(X4[0]);
            const float4 x1 = float4(X4[1]);
            acc0[mi] += dot(x0, wa0) + dot(x1, wa1);
            if (has_r1) acc1[mi] += dot(x0, wb0) + dot(x1, wb1);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        const float o0 = simd_sum(acc0[mi]);
        const float o1 = has_r1 ? simd_sum(acc1[mi]) : 0.0f;
        if (simd_lane == 0u && (m0 + mi) < M) {
            const uint64_t row_out = uint64_t(m0 + mi) * uint64_t(N);
            Y_ptr[row_out + uint64_t(r0)] = o0;
            if (has_r1) Y_ptr[row_out + uint64_t(r1)] = o1;
        }
    }
}

kernel void mg_q4_multi_reg_m16(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint m0 = gid.y * 16u;
    if (m0 >= M) return;

    const uint t0 = (descs[desc_base + 0u].N + 7u) >> 3;
    const uint t1 = (n_projs > 1u) ? ((descs[desc_base + 1u].N + 7u) >> 3) : 0u;
    const uint t2 = (n_projs > 2u) ? ((descs[desc_base + 2u].N + 7u) >> 3) : 0u;

    uint proj_i;
    uint tile_x;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; tile_x = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; tile_x = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; tile_x = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; tile_x = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint N = d.N;
    const uint lane16 = simd_lane & 15u;
    const uint half_id = simd_lane >> 4;
    const uint row = tile_x * 8u + (simd_id << 1) + half_id;
    if (row >= N) return;

    const uint m_max = M - 1u;
    const uint G = K >> 8;
    const uint k_u2 = K >> 4;
    const uint64_t k4 = uint64_t(K >> 2);
    device const uint2 *wp_row = d.wp + uint64_t(row) * uint64_t(k_u2);
    device const half  *ws_row = d.ws + uint64_t(row) * uint64_t(G);
    device const half  *wo_row = d.wo + uint64_t(row) * uint64_t(G);
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float acc[16];
    #pragma unroll
    for (uint mi = 0u; mi < 16u; ++mi) acc[mi] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        const uint2 w2 = wp_row[(g << 4) + lane16];
        const float sc = float(ws_row[g]);
        const float of = sc * float(wo_row[g]);
        const uint a = w2.x;
        const uint b = w2.y;
        const float4 w0 = fma(float4(float(a & 0x0Fu), float((a >> 4) & 0x0Fu), float((a >> 8) & 0x0Fu), float((a >> 12) & 0x0Fu)), sc, of);
        const float4 w1 = fma(float4(float((a >> 16) & 0x0Fu), float((a >> 20) & 0x0Fu), float((a >> 24) & 0x0Fu), float((a >> 28) & 0x0Fu)), sc, of);
        const float4 w2v = fma(float4(float(b & 0x0Fu), float((b >> 4) & 0x0Fu), float((b >> 8) & 0x0Fu), float((b >> 12) & 0x0Fu)), sc, of);
        const float4 w3 = fma(float4(float((b >> 16) & 0x0Fu), float((b >> 20) & 0x0Fu), float((b >> 24) & 0x0Fu), float((b >> 28) & 0x0Fu)), sc, of);
        const uint col4 = (g << 6) + (lane16 << 2);
        #pragma unroll
        for (uint mi = 0u; mi < 16u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
            acc[mi] += dot(float4(X4[0]), w0) + dot(float4(X4[1]), w1)
                     + dot(float4(X4[2]), w2v) + dot(float4(X4[3]), w3);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 16u; ++mi) {
        const float tot = simd16_sum(acc[mi]);
        if (lane16 == 0u && (m0 + mi) < M) {
            Y_ptr[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] = tot;
        }
    }
}

// ============================================================================
// 9. Fused MLP gate + up + SwiGLU Register-Tiled Q4 GEMM -> BF16 (32 lanes/row, 4 rows/TG)
// ============================================================================
template <uint M_TILE>
kernel void mg_q4_gate_up_swiglu_reg_impl(
    device const bfloat       *X_bf16   [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];

    const uint row = gid.x * 4u + simd_id;
    const uint m0 = gid.y * M_TILE;
    if (row >= N || m0 >= M) return;

    const uint m_max = M - 1u;
    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint k_u32 = K >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    const uint64_t wp_off = uint64_t(row) * uint64_t(k_u32);
    const uint64_t wg_off = uint64_t(row) * uint64_t(G);
    device const uint *wpg = reinterpret_cast<device const uint *>(dg.wp) + wp_off;
    device const uint *wpu = reinterpret_cast<device const uint *>(du.wp) + wp_off;
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float ag[M_TILE];
    float au[M_TILE];
    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) { ag[mi] = 0.0f; au[mi] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        const uint wi = (g << 5) + simd_lane;
        const uint agw = wpg[wi];
        const uint auw = wpu[wi];
        const float sc_g = float(dg.ws[wg_off + g]);
        const float of_g = sc_g * float(dg.wo[wg_off + g]);
        const float sc_u = float(du.ws[wg_off + g]);
        const float of_u = sc_u * float(du.wo[wg_off + g]);
        const float4 gw0 = fma(float4(float(agw & 0x0Fu), float((agw >> 4) & 0x0Fu), float((agw >> 8) & 0x0Fu), float((agw >> 12) & 0x0Fu)), sc_g, of_g);
        const float4 gw1 = fma(float4(float((agw >> 16) & 0x0Fu), float((agw >> 20) & 0x0Fu), float((agw >> 24) & 0x0Fu), float((agw >> 28) & 0x0Fu)), sc_g, of_g);
        const float4 uw0 = fma(float4(float(auw & 0x0Fu), float((auw >> 4) & 0x0Fu), float((auw >> 8) & 0x0Fu), float((auw >> 12) & 0x0Fu)), sc_u, of_u);
        const float4 uw1 = fma(float4(float((auw >> 16) & 0x0Fu), float((auw >> 20) & 0x0Fu), float((auw >> 24) & 0x0Fu), float((auw >> 28) & 0x0Fu)), sc_u, of_u);
        const uint col4 = (g << 6) + (simd_lane << 1);
        #pragma unroll
        for (uint mi = 0u; mi < M_TILE; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
            const float4 x0 = float4(X4[0]);
            const float4 x1 = float4(X4[1]);
            ag[mi] += dot(x0, gw0) + dot(x1, gw1);
            au[mi] += dot(x0, uw0) + dot(x1, uw1);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) {
        const float gv = simd_sum(ag[mi]);
        const float uv = simd_sum(au[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            out_bf16[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] =
                bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

template [[host_name("mg_q4_gate_up_swiglu_reg_m8")]]
kernel void mg_q4_gate_up_swiglu_reg_impl<8u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_q4_gate_up_swiglu_reg_m16")]]
kernel void mg_q4_gate_up_swiglu_reg_impl<16u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, constant MGParams &, uint2, uint, uint);

// ============================================================================
// 10. BF16 MatVec / Multi-Row MatMul (M3 fallback)
// ============================================================================
kernel void mg_bf16_gemv(
    device const bfloat *X_bf16 [[buffer(0)]],
    device const bfloat *W      [[buffer(1)]],
    device float        *Y      [[buffer(2)]],
    constant MGParams   &p      [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint apply_softcap = p.u[3];
    const float mult = as_type<float>(p.u[4]);
    const float softcap = as_type<float>(p.u[5]);

    const uint row = gid.x * 4u + simd_id;
    const uint m0 = gid.y * 8u;
    if (row >= N || m0 >= M) return;

    const uint m_max = M - 1u;
    const uint64_t k4 = uint64_t(K >> 2);
    device const bfloat4 *W4 = (device const bfloat4 *)W + uint64_t(row) * k4;
    device const bfloat4 *Xb = (device const bfloat4 *)X_bf16;

    float acc[8];
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (uint j = simd_lane; j < uint(k4); j += 32u) {
        const float4 wv = float4(W4[j]);
        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            acc[mi] += dot(float4(Xb[uint64_t(gm) * k4 + j]), wv);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        float tot = simd_sum(acc[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            if (apply_softcap != 0u) tot = softcap * tanh(clamp((tot * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] = tot;
        }
    }
}

// ============================================================================
// 11. Target Q/K Weightless Head RMSNorm + Q*3.87 + Conditional Half-Split RoPE + KV Write
//     Zero-barrier 32-lane simd_sum, 2 heads/TG (gx=17, gy=M, tx=32), shared sincos, 4096 ring!
// ============================================================================
kernel void mg_qk_norm_rope_kv(
    device float        *Q       [[buffer(0)]],
    device const float  *K_in    [[buffer(1)]],
    device const float  *V_in    [[buffer(2)]],
    device bfloat       *K_cache [[buffer(3)]],
    device bfloat       *V_cache [[buffer(4)]],
    device const uint   *pos_buf [[buffer(5)]],
    constant MGParams   &p       [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const float eps = as_type<float>(p.u[4]);
    const float q_scale = as_type<float>(p.u[5]);
    const float theta = as_type<float>(p.u[6]);
    const uint use_pos_buf = p.u[7];

    const uint pair_id = gid.x;
    const uint m = gid.y;
    if (m >= M || pair_id >= 17u) return;

    const uint pos = (use_pos_buf != 0u) ? pos_buf[m] : (base_pos + m);
    const uint d0 = simd_lane;
    const uint d1 = simd_lane + 32u;

    float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
    if (is_sliding != 0u) {
        const float neg_log2_t = -log2(theta) * (1.0f / 64.0f);
        const float fpos = float(pos);
        sn0 = sincos(fpos * exp2(neg_log2_t * float(d0)), cs0);
        sn1 = sincos(fpos * exp2(neg_log2_t * float(d1)), cs1);
    }

    if (pair_id < 16u) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint hid = (pair_id << 1) + sub;
            const uint64_t qoff = uint64_t(m) * 4096u + uint64_t(hid) * 128u;
            float a0 = Q[qoff + d0];
            float b0 = Q[qoff + d0 + 64u];
            float a1 = Q[qoff + d1];
            float b1 = Q[qoff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps) * q_scale;
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            Q[qoff + d0] = a0;
            Q[qoff + d0 + 64u] = b0;
            Q[qoff + d1] = a1;
            Q[qoff + d1 + 64u] = b1;
        }
    } else {
        const uint slot = (is_sliding != 0u) ? ((base_pos + m) & 4095u) : (base_pos + m);
        for (uint kvh = 0u; kvh < 2u; ++kvh) {
            const uint64_t koff = uint64_t(m) * 256u + uint64_t(kvh) * 128u;
            float a0 = K_in[koff + d0];
            float b0 = K_in[koff + d0 + 64u];
            float a1 = K_in[koff + d1];
            float b1 = K_in[koff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps);
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            const uint64_t dst_off = uint64_t(slot) * 256u + uint64_t(kvh) * 128u;
            K_cache[dst_off + d0] = bfloat(a0);
            K_cache[dst_off + d0 + 64u] = bfloat(b0);
            K_cache[dst_off + d1] = bfloat(a1);
            K_cache[dst_off + d1 + 64u] = bfloat(b1);
            V_cache[dst_off + d0] = bfloat(V_in[koff + d0]);
            V_cache[dst_off + d0 + 64u] = bfloat(V_in[koff + d0 + 64u]);
            V_cache[dst_off + d1] = bfloat(V_in[koff + d1]);
            V_cache[dst_off + d1 + 64u] = bfloat(V_in[koff + d1 + 64u]);
        }
    }
}

// ============================================================================
// 12. Target GQA 16:1 Attention (4 Q heads/TG sharing L1 KV, ZERO TG barriers,
//     & 4095u sliding ring, exp2(), inline * sigmoid(gate), direct bfloat4 output!)
// ============================================================================
kernel void mg_attn_gqa16_direct(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    device float        *x_sum    [[buffer(7)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint use_tree_mask = p.u[4];
    const uint use_pos_buf = p.u[5];
    threadgroup float sg_s[4];

    const uint qh = gid.x * 4u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint kvh = qh >> 4;
    const uint cur_pos = (use_pos_buf != 0u) ? pos_buf[m] : (base_pos + m);
    const uint start_p = (is_sliding != 0u && cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (use_tree_mask == 0u) {
        const uint total_keys = cur_pos - start_p + 1u;
        for (uint step = 0u; step < total_keys; ++step) {
            const uint kp = start_p + step;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    } else {
        if (start_p < base_pos) {
            const uint pref_keys = base_pos - start_p;
            for (uint step = 0u; step < pref_keys; ++step) {
                const uint kp = start_p + step;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
                const float score = simd_sum(dot(q4, k4)) * scale_log2;
                const float m_new = max(m_i, score);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                const float beta = exp2(score - m_new);
                const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
                acc = fma(v4, beta, acc * alpha);
                l_i = fma(l_i, alpha, beta);
                m_i = m_new;
            }
        }
        const uint msk = tree_msk[m];
        for (uint j = 0u; j < M; ++j) {
            if (((msk >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    }

    const float4 o_norm = (l_i > 0.0f) ? (acc / l_i) : float4(0.0f);
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    if (simd_lane == 0u) sg_s[simd_id] = hs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        x_sum[uint64_t(m) * 16u + uint64_t(gid.x * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
    }
}

// Zero-Spill TG-Tiled GQA 16:1 Prefill Attention: 1 TG = 1 KV head (all 16 Q heads) x 2 Q tokens!
// Cooperative BK=16 TG KV tiling (8 KB SRAM) + low register count (52 regs, 0 spill!) + inline x_sum!
// grid = (2, ceilDiv(M, 2), 1), tpg = (256, 1, 1)
kernel void mg_attn_gqa16_prefill(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    threadgroup float sg_s[2][16];

    const uint kvh = gid.x;
    const uint m0 = gid.y * 2u;
    if (kvh >= 2u || m0 >= M) return;
    const uint m1 = m0 + 1u;
    const bool has_m1 = (m1 < M);

    const uint qh0 = kvh * 16u + simd_id;
    const uint qh1 = qh0 + 8u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t qo00 = (uint64_t(m0) * 4096u + uint64_t(qh0) * 128u) >> 2;
    const uint64_t qo01 = (uint64_t(m0) * 4096u + uint64_t(qh1) * 128u) >> 2;
    const uint64_t qo10 = has_m1 ? ((uint64_t(m1) * 4096u + uint64_t(qh0) * 128u) >> 2) : qo00;
    const uint64_t qo11 = has_m1 ? ((uint64_t(m1) * 4096u + uint64_t(qh1) * 128u) >> 2) : qo01;

    const float4 q00 = ((device const float4 *)Q)[qo00 + simd_lane];
    const float4 q01 = ((device const float4 *)Q)[qo01 + simd_lane];
    const float4 q10 = has_m1 ? ((device const float4 *)Q)[qo10 + simd_lane] : float4(0.0f);
    const float4 q11 = has_m1 ? ((device const float4 *)Q)[qo11 + simd_lane] : float4(0.0f);

    float mi00 = -INFINITY, li00 = 0.0f; float4 ac00 = float4(0.0f);
    float mi01 = -INFINITY, li01 = 0.0f; float4 ac01 = float4(0.0f);
    float mi10 = -INFINITY, li10 = 0.0f; float4 ac10 = float4(0.0f);
    float mi11 = -INFINITY, li11 = 0.0f; float4 ac11 = float4(0.0f);

    const uint pos0 = base_pos + m0;
    const uint pos1 = has_m1 ? (base_pos + m1) : pos0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start1 = (is_sliding != 0u && pos1 >= 2047u) ? (pos1 - 2047u) : 0u;

    const uint ld_s0 = tid >> 5;   // 0..7
    const uint ld_l  = tid & 31u;  // 0..31
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;

    for (uint kp_blk = start0; kp_blk <= pos1; kp_blk += 16u) {
        const uint blk_len = min(16u, pos1 - kp_blk + 1u);
        if (ld_s0 < blk_len) {
            const uint kp = kp_blk + ld_s0;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            sK[ld_s0][ld_l] = K4[off4 + ld_l];
            sV[ld_s0][ld_l] = V4[off4 + ld_l];
        }
        const uint ld_s1 = ld_s0 + 8u;
        if (ld_s1 < blk_len) {
            const uint kp = kp_blk + ld_s1;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            sK[ld_s1][ld_l] = K4[off4 + ld_l];
            sV[ld_s1][ld_l] = V4[off4 + ld_l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (blk_len == 16u) && has_m1 && (kp_blk >= start1) && (kp_blk + 15u <= pos0);
        if (full_blk) {
            // 2x8 sub-block online softmax: half the registers (32 vs 64), 0 spill, -44% exp2!
            for (uint sub = 0u; sub < 16u; sub += 8u) {
                float sc00[8], sc01[8], sc10[8], sc11[8];
                float mx00 = mi00, mx01 = mi01, mx10 = mi10, mx11 = mi11;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float4 k4 = float4(sK[sub + b][simd_lane]);
                    const float s00 = simd_sum(dot(q00, k4)) * scale_log2; sc00[b] = s00; mx00 = max(mx00, s00);
                    const float s01 = simd_sum(dot(q01, k4)) * scale_log2; sc01[b] = s01; mx01 = max(mx01, s01);
                    const float s10 = simd_sum(dot(q10, k4)) * scale_log2; sc10[b] = s10; mx10 = max(mx10, s10);
                    const float s11 = simd_sum(dot(q11, k4)) * scale_log2; sc11[b] = s11; mx11 = max(mx11, s11);
                }
                const float a00 = (mi00 == -INFINITY) ? 0.0f : exp2(mi00 - mx00); ac00 *= a00; li00 *= a00; mi00 = mx00;
                const float a01 = (mi01 == -INFINITY) ? 0.0f : exp2(mi01 - mx01); ac01 *= a01; li01 *= a01; mi01 = mx01;
                const float a10 = (mi10 == -INFINITY) ? 0.0f : exp2(mi10 - mx10); ac10 *= a10; li10 *= a10; mi10 = mx10;
                const float a11 = (mi11 == -INFINITY) ? 0.0f : exp2(mi11 - mx11); ac11 *= a11; li11 *= a11; mi11 = mx11;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float4 v4 = float4(sV[sub + b][simd_lane]);
                    const float b00 = exp2(sc00[b] - mx00); ac00 = fma(v4, b00, ac00); li00 += b00;
                    const float b01 = exp2(sc01[b] - mx01); ac01 = fma(v4, b01, ac01); li01 += b01;
                    const float b10 = exp2(sc10[b] - mx10); ac10 = fma(v4, b10, ac10); li10 += b10;
                    const float b11 = exp2(sc11[b] - mx11); ac11 = fma(v4, b11, ac11); li11 += b11;
                }
            }
        } else {
            for (uint b = 0u; b < blk_len; ++b) {
                const uint kp = kp_blk + b;
                const float4 k4 = float4(sK[b][simd_lane]);
                const float4 v4 = float4(sV[b][simd_lane]);
                if (kp <= pos0) {
                    {
                        const float sc = simd_sum(dot(q00, k4)) * scale_log2;
                        const float mn = max(mi00, sc);
                        const float a = (mi00 == -INFINITY) ? 0.0f : exp2(mi00 - mn);
                        const float bt = exp2(sc - mn);
                        ac00 = fma(v4, bt, ac00 * a); li00 = fma(li00, a, bt); mi00 = mn;
                    }
                    {
                        const float sc = simd_sum(dot(q01, k4)) * scale_log2;
                        const float mn = max(mi01, sc);
                        const float a = (mi01 == -INFINITY) ? 0.0f : exp2(mi01 - mn);
                        const float bt = exp2(sc - mn);
                        ac01 = fma(v4, bt, ac01 * a); li01 = fma(li01, a, bt); mi01 = mn;
                    }
                }
                if (has_m1 && kp >= start1) {
                    {
                        const float sc = simd_sum(dot(q10, k4)) * scale_log2;
                        const float mn = max(mi10, sc);
                        const float a = (mi10 == -INFINITY) ? 0.0f : exp2(mi10 - mn);
                        const float bt = exp2(sc - mn);
                        ac10 = fma(v4, bt, ac10 * a); li10 = fma(li10, a, bt); mi10 = mn;
                    }
                    {
                        const float sc = simd_sum(dot(q11, k4)) * scale_log2;
                        const float mn = max(mi11, sc);
                        const float a = (mi11 == -INFINITY) ? 0.0f : exp2(mi11 - mn);
                        const float bt = exp2(sc - mn);
                        ac11 = fma(v4, bt, ac11 * a); li11 = fma(li11, a, bt); mi11 = mn;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float l2e = 1.4426950408889634f;
    {
        const float4 o = (li00 > 0.0f) ? (ac00 / li00) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo00 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo00 + simd_lane] = ob;
        const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
        if (simd_lane == 0u) sg_s[0][simd_id] = hs;
    }
    {
        const float4 o = (li01 > 0.0f) ? (ac01 / li01) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo01 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo01 + simd_lane] = ob;
        const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
        if (simd_lane == 0u) sg_s[0][simd_id + 8u] = hs;
    }
    if (has_m1) {
        {
            const float4 o = (li10 > 0.0f) ? (ac10 / li10) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo10 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo10 + simd_lane] = ob;
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[1][simd_id] = hs;
        }
        {
            const float4 o = (li11 > 0.0f) ? (ac11 / li11) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo11 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo11 + simd_lane] = ob;
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[1][simd_id + 8u] = hs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        x_sum[uint64_t(m0) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[0][tid * 2u] + sg_s[0][tid * 2u + 1u];
        if (has_m1) {
            x_sum[uint64_t(m1) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[1][tid * 2u] + sg_s[1][tid * 2u + 1u];
        }
    }
}

kernel void mg_attn_gqa16_split(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *part_o   [[buffer(3)]],
    device float        *part_ml  [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];

    const uint qh = gid.x * 4u + simd_id;
    const uint m = gid.y;
    const uint sp = gid.z;
    if (qh >= 32u || m >= M || sp >= num_splits) return;

    const uint kvh = qh >> 4;
    const uint cur_pos = (use_pos_buf != 0u) ? pos_buf[m] : (base_pos + m);
    const uint start_p = (is_sliding != 0u && cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (use_tree_mask == 0u) {
        const uint total_keys = cur_pos - start_p + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        for (uint step = k_beg; step < k_end; ++step) {
            const uint kp = start_p + step;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    } else {
        const uint pref_keys = (start_p < base_pos) ? (base_pos - start_p) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        const uint msk = tree_msk[m];
        for (uint step = k_beg; step < k_end; ++step) {
            uint slot;
            if (step < pref_keys) {
                const uint kp = start_p + step;
                slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            } else {
                const uint j = step - pref_keys;
                if (((msk >> j) & 1u) == 0u) continue;
                slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            }
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    }

    const uint64_t idx = (uint64_t(m) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
    ((device float4 *)part_o)[idx * 32u + simd_lane] = acc;
    if (simd_lane == 0u) {
        part_ml[idx * 2u] = m_i;
        part_ml[idx * 2u + 1u] = l_i;
    }
}

// 2 Q heads/TG (gx=16, gy=M, tx=64) = 1 exact 256-elem group per TG -> inline x_sum!
kernel void mg_attn_gqa16_merge_gate(
    device const float *part_o   [[buffer(0)]],
    device const float *part_ml  [[buffer(1)]],
    device const float *Gate     [[buffer(2)]],
    device bfloat      *Out_bf16 [[buffer(3)]],
    device float       *x_sum    [[buffer(4)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint num_splits = p.u[1];
    threadgroup float sg_s[2];
    const uint grp = gid.x;
    const uint qh = grp * 2u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint64_t base_idx = (uint64_t(m) * 32u + uint64_t(qh)) * uint64_t(num_splits);
    float m_arr[32];
    float l_arr[32];
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float mv = part_ml[(base_idx + sp) * 2u];
        const float lv = part_ml[(base_idx + sp) * 2u + 1u];
        m_arr[sp] = mv;
        l_arr[sp] = lv;
        if (lv > 0.0f) m_max = max(m_max, mv);
    }
    float4 o_sum = float4(0.0f);
    float l_sum = 0.0f;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float lv = l_arr[sp];
        if (lv > 0.0f) {
            const float w = exp2(m_arr[sp] - m_max);
            o_sum = fma(((device const float4 *)part_o)[(base_idx + sp) * 32u + simd_lane], w, o_sum);
            l_sum = fma(lv, w, l_sum);
        }
    }
    const float4 o_norm = (l_sum > 0.0f) ? (o_sum / l_sum) : float4(0.0f);
    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    if (simd_lane == 0u) sg_s[simd_id] = hs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_sum[uint64_t(m) * 16u + uint64_t(grp)] = sg_s[0] + sg_s[1];
    }
}

// ============================================================================
// 13. Two-Stage Parallel Argmax
// ============================================================================
kernel void mg_argmax_p1(
    device const float *Logits   [[buffer(0)]],
    device float       *part_val [[buffer(1)]],
    device uint        *part_idx [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint V = p.u[1];
    const uint bid = gid.x;
    const uint m = gid.y;
    if (m >= M) return;

    const uint chunk = (V + 255u) / 256u;
    const uint beg = bid * chunk;
    const uint end = min(beg + chunk, V);
    device const float *row = Logits + uint64_t(m) * uint64_t(V);

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint idx = beg + tid; idx < end; idx += 256u) {
        const float v = row[idx];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(bv, offset);
        const uint oi = simd_shuffle_down(bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        part_val[uint64_t(m) * 256u + uint64_t(bid)] = fv;
        part_idx[uint64_t(m) * 256u + uint64_t(bid)] = fi;
    }
}

kernel void mg_argmax_p2(
    device const float *part_val [[buffer(0)]],
    device const uint  *part_idx [[buffer(1)]],
    device uint        *out_tok  [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    if (gid >= M) return;

    float bv = part_val[uint64_t(gid) * 256u + uint64_t(tid)];
    uint bi = part_idx[uint64_t(gid) * 256u + uint64_t(tid)];

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(bv, offset);
        const uint oi = simd_shuffle_down(bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        out_tok[gid] = fi;
    }
}

// ============================================================================
// 14. Two-Stage Exact Parallel Top-16
// ============================================================================
inline void cmp_swap_desc(thread float &va, thread uint &ia, thread float &vb, thread uint &ib) {
    if (vb > va || (vb == va && ib < ia)) {
        float tv = va; va = vb; vb = tv;
        uint ti = ia; ia = ib; ib = ti;
    }
}

kernel void mg_top16_p1(
    device const float *Logits   [[buffer(0)]],
    device float       *part_val [[buffer(1)]],
    device uint        *part_idx [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint V = p.u[1];
    const uint bid = gid.x;
    const uint row_i = gid.y;
    if (row_i >= P) return;

    const uint chunk = (V + 255u) / 256u;
    const uint beg = bid * chunk;
    const uint end = min(beg + chunk, V);
    device const float *row = Logits + uint64_t(row_i) * uint64_t(V);

    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  li[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint s = 0u; s < 4u; ++s) {
        const uint idx = beg + tid + s * 256u;
        if (idx < end) { lv[s] = row[idx]; li[s] = idx; }
    }
    cmp_swap_desc(lv[0], li[0], lv[1], li[1]);
    cmp_swap_desc(lv[2], li[2], lv[3], li[3]);
    cmp_swap_desc(lv[0], li[0], lv[2], li[2]);
    cmp_swap_desc(lv[1], li[1], lv[3], li[3]);
    cmp_swap_desc(lv[1], li[1], lv[2], li[2]);

    uint ptr = 0u;
    float cur_v = lv[0];
    uint  cur_i = li[0];

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  sg_t[8];
    threadgroup uint  win_tid;
    const uint64_t out_base = (uint64_t(row_i) * 256u + uint64_t(bid)) * 16u;

    for (uint r = 0u; r < 16u; ++r) {
        float bv = cur_v;
        uint  bi = cur_i;
        uint  bt = tid;
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ot = simd_shuffle_down(bt, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; sg_t[simd_id] = bt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float fv = sg_v[0];
            uint  fi = sg_i[0];
            uint  ft = sg_t[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; ft = sg_t[s]; }
            }
            part_val[out_base + r] = fv;
            part_idx[out_base + r] = fi;
            win_tid = ft;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == win_tid) {
            ptr += 1u;
            if (ptr < 4u) { cur_v = lv[ptr]; cur_i = li[ptr]; }
            else { cur_v = -INFINITY; cur_i = 0xFFFFFFFFu; }
        }
    }
}

kernel void mg_top16_p2(
    device const float *part_val [[buffer(0)]],
    device const uint  *part_idx [[buffer(1)]],
    device float       *top_val  [[buffer(2)]],
    device uint        *top_idx  [[buffer(3)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    if (gid >= P) return;

    const uint64_t in_base = (uint64_t(gid) * 256u + uint64_t(tid)) * 16u;
    uint ptr = 0u;
    float cur_v = part_val[in_base];
    uint  cur_i = part_idx[in_base];

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  sg_t[8];
    threadgroup uint  win_tid;
    const uint64_t out_base = uint64_t(gid) * 16u;

    for (uint r = 0u; r < 16u; ++r) {
        float bv = cur_v;
        uint  bi = cur_i;
        uint  bt = tid;
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ot = simd_shuffle_down(bt, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; sg_t[simd_id] = bt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float fv = sg_v[0];
            uint  fi = sg_i[0];
            uint  ft = sg_t[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; ft = sg_t[s]; }
            }
            top_val[out_base + r] = fv;
            top_idx[out_base + r] = fi;
            win_tid = ft;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == win_tid) {
            ptr += 1u;
            if (ptr < 16u) { cur_v = part_val[in_base + ptr]; cur_i = part_idx[in_base + ptr]; }
            else { cur_v = -INFINITY; cur_i = 0xFFFFFFFFu; }
        }
    }
}

// ============================================================================
// 15. DFlash2 Draft Kernels
// ============================================================================
// Dynamic conv stage 0 emits inline x_sum[R, H/256] (1 TG = 1 exact 256-elem group!)
kernel void mg_draft_conv_dyn(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device bfloat       *out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint H = p.u[1];
    const uint stage = p.u[2];
    const uint groups = H >> 8;
    const uint g = gid.x;
    const uint r = gid.y;
    threadgroup float sg_s[8];
    if (r >= R || g >= groups) return;

    const uint c = (g << 8) + tid;
    const uint cg = c >> 4;
    const uint dyn_groups = H >> 4;

    const uint64_t bk0 = uint64_t(stage * 2u) * uint64_t(H) + uint64_t(c);
    const uint64_t bk1 = uint64_t(stage * 2u + 1u) * uint64_t(H) + uint64_t(c);
    const uint64_t dn0 = uint64_t((r * 2u + stage) * 2u) * uint64_t(dyn_groups) + uint64_t(cg);
    const uint64_t dn1 = uint64_t((r * 2u + stage) * 2u + 1u) * uint64_t(dyn_groups) + uint64_t(cg);

    const float w0 = float(base_k[bk0]) + dyn[dn0];
    float acc = w0 * inp[uint64_t(r) * uint64_t(H) + uint64_t(c)];
    if (r >= 1u) {
        const float w1 = float(base_k[bk1]) + dyn[dn1];
        acc = fma(w1, inp[uint64_t(r - 1u) * uint64_t(H) + uint64_t(c)], acc);
    }

    const uint64_t idx = uint64_t(r) * uint64_t(H) + uint64_t(c);
    if (stage == 0u) {
        const bfloat ob = bfloat(acc);
        out_bf16[idx] = ob;
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
        }
    } else {
        stream[idx] += acc;
    }
}

kernel void mg_draft_qnorm_rope(
    device float        *Q      [[buffer(0)]],
    device const bfloat *q_norm [[buffer(1)]],
    constant MGParams   &p      [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint base_pos = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const float theta = as_type<float>(p.u[3]);
    const uint qh = gid.x;
    const uint r = gid.y;
    if (qh >= 32u || r >= R) return;

    const uint64_t off = uint64_t(r) * 4096u + uint64_t(qh) * 128u;
    float a = Q[off + tid];
    float b = Q[off + tid + 64u];

    threadgroup float sg_buf[2];
    float sq = simd_sum(a * a + b * b);
    if (simd_lane == 0u) sg_buf[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
    a = a * inv * float(q_norm[tid]);
    b = b * inv * float(q_norm[tid + 64u]);

    const float inv_freq = exp(-log(theta) * (float(tid * 2u) / 128.0f));
    const float ang = float(base_pos + r) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    Q[off + tid] = a * cs - b * sn;
    Q[off + tid + 64u] = b * cs + a * sn;
}

kernel void mg_draft_knorm_rope_kv(
    device const float  *K_in    [[buffer(0)]],
    device const float  *V_in    [[buffer(1)]],
    device const bfloat *k_norm  [[buffer(2)]],
    device bfloat       *K_dst   [[buffer(3)]],
    device bfloat       *V_dst   [[buffer(4)]],
    constant MGParams   &p       [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint T = p.u[0];
    const uint base_pos = p.u[1];
    const uint use_ring = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    const float theta = as_type<float>(p.u[4]);
    const uint kvh = gid.x;
    const uint r = gid.y;
    if (kvh >= 8u || r >= T) return;

    const uint64_t src_off = uint64_t(r) * 1024u + uint64_t(kvh) * 128u;
    float a = K_in[src_off + tid];
    float b = K_in[src_off + tid + 64u];

    threadgroup float sg_buf[2];
    float sq = simd_sum(a * a + b * b);
    if (simd_lane == 0u) sg_buf[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
    a = a * inv * float(k_norm[tid]);
    b = b * inv * float(k_norm[tid + 64u]);

    const float inv_freq = exp(-log(theta) * (float(tid * 2u) / 128.0f));
    const float ang = float(base_pos + r) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float ra = a * cs - b * sn;
    const float rb = b * cs + a * sn;

    const uint slot = (use_ring != 0u) ? ((base_pos + r) & 2047u) : r;
    const uint64_t dst_off = uint64_t(slot) * 1024u + uint64_t(kvh) * 128u;
    K_dst[dst_off + tid] = bfloat(ra);
    K_dst[dst_off + tid + 64u] = bfloat(rb);
    V_dst[dst_off + tid] = bfloat(V_in[src_off + tid]);
    V_dst[dst_off + tid + 64u] = bfloat(V_in[src_off + tid + 64u]);
}

// Draft GQA 4:1 attention: TG-tiled BK=16 + 2x8 online softmax + inline x_sum[R, 16]!
kernel void mg_draft_attn_gqa4(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_ring   [[buffer(1)]],
    device const bfloat *V_ring   [[buffer(2)]],
    device const bfloat *K_blk    [[buffer(3)]],
    device const bfloat *V_blk    [[buffer(4)]],
    device bfloat       *Out_bf16 [[buffer(5)]],
    device float        *x_sum    [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint anchor_pos = p.u[1];
    const uint ctx_len = p.u[2];
    const uint kvh = gid.x;
    const uint qh = kvh * 4u + simd_id;
    const uint r = gid.y;
    threadgroup bfloat4 sK[8][32];
    threadgroup bfloat4 sV[8][32];
    threadgroup float sg_s[4];
    if (kvh >= 8u || r >= R) return;

    const uint q_pos = anchor_pos + r;
    const uint start_p = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(r) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (ctx_len > start_p) {
        const uint ring_keys = ctx_len - start_p;
        const uint ld_s0 = tid >> 5;   // 0..3
        const uint ld_l  = tid & 31u;  // 0..31
        device const bfloat4 *Kr4 = (device const bfloat4 *)K_ring;
        device const bfloat4 *Vr4 = (device const bfloat4 *)V_ring;
        for (uint step_blk = 0u; step_blk < ring_keys; step_blk += 8u) {
            const uint blk_len = min(8u, ring_keys - step_blk);
            if (ld_s0 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s0) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = Kr4[off4 + ld_l];
                sV[ld_s0][ld_l] = Vr4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 4u;
            if (ld_s1 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s1) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = Kr4[off4 + ld_l];
                sV[ld_s1][ld_l] = Vr4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[8];
            float mx = m_i;
            for (uint b = 0u; b < blk_len; ++b) {
                const float s = simd_sum(dot(q4, float4(sK[b][simd_lane]))) * scale_log2;
                sc[b] = s;
                mx = max(mx, s);
            }
            const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
            acc *= a; l_i *= a; m_i = mx;
            for (uint b = 0u; b < blk_len; ++b) {
                const float bt = exp2(sc[b] - mx);
                acc = fma(float4(sV[b][simd_lane]), bt, acc);
                l_i += bt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint b = 0u; b < R; ++b) {
        const uint64_t kv_off4 = (uint64_t(b) * 1024u + uint64_t(kvh) * 128u) >> 2;
        const float4 k4 = float4(((device const bfloat4 *)K_blk)[kv_off4 + simd_lane]);
        const float score = simd_sum(dot(q4, k4)) * scale_log2;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
        const float beta = exp2(score - m_new);
        const float4 v4 = float4(((device const bfloat4 *)V_blk)[kv_off4 + simd_lane]);
        acc = fma(v4, beta, acc * alpha);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
    }

    const float4 o_norm = (l_i > 0.0f) ? (acc / l_i) : float4(0.0f);
    const bfloat4 ob = bfloat4(o_norm);
    ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    if (simd_lane == 0u) sg_s[simd_id] = hs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        x_sum[uint64_t(r) * 16u + uint64_t(kvh * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
    }
}

kernel void mg_draft_select_chain(
    device const float  *top_vals  [[buffer(0)]],
    device const uint   *top_ids   [[buffer(1)]],
    device const float  *P_h       [[buffer(2)]],
    device const bfloat *A_pred    [[buffer(3)]],
    device const bfloat *B_succ    [[buffer(4)]],
    device uint         *out_chain [[buffer(5)]],
    constant MGParams   &p         [[buffer(11)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint anchor_tok = p.u[1];
    const uint K_top = p.u[2];
    const uint rank = p.u[3];
    const uint rank4 = rank >> 2;

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_prev;

    if (tid == 0u) {
        out_chain[0] = anchor_tok;
        shared_prev = anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos_i = 0u; pos_i < P; ++pos_i) {
        const uint prev_tok = shared_prev;
        const uint j = simd_id;
        if (j < K_top) {
            const uint cand = top_ids[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)];
            device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
            device const float4  *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);

            float acc = 0.0f;
            for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                const float4 ap = float4(A4[c4]) * P4[c4];
                acc += dot(ap, float4(B4[c4]));
            }
            const float pair_sc = simd_sum(acc);
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_sc = -INFINITY;
            uint best_tok = 0u;
            for (uint k = 0u; k < K_top; ++k) {
                if (cand_sc[k] > best_sc) {
                    best_sc = cand_sc[k];
                    best_tok = cand_id[k];
                }
            }
            out_chain[pos_i + 1u] = best_tok;
            shared_prev = best_tok;
        }
        if (pos_i + 1u < P) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// ============================================================================
// 16. Climb 3: M=1 Split-K Q4 GEMV (1 row/SG, 4 rows/TG, tx=128) -> 627 GB/s on down_proj!
// ============================================================================
kernel void mg_q4_gemv_m1_sk(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Part   [[buffer(2)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint SK = p.u[8];
    const uint sk = gid.y;
    const uint row = gid.x * 4u + simd_id;
    if (row >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);

    const uint k_u32 = K >> 3;
    device const uint *wpr = reinterpret_cast<device const uint *>(d.wp) + uint64_t(row) * uint64_t(k_u32);
    device const half *wsr = d.ws + uint64_t(row) * uint64_t(G);
    device const half *wor = d.wo + uint64_t(row) * uint64_t(G);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float acc = 0.0f;
    uint g = g_beg;
    for (; g + 1u < g_end; g += 2u) {
        const float2 sc = float2(*reinterpret_cast<device const half2 *>(wsr + g));
        const float2 of = float2(*reinterpret_cast<device const half2 *>(wor + g)) * sc;
        const uint wi_a = (g << 5) + simd_lane;
        {
            const uint col4 = (g << 6) + (simd_lane << 1);
            acc += q4_f4_dot_u32(wpr[wi_a], sc.x, of.x, float4(X4[col4]), float4(X4[col4 + 1u]));
        }
        {
            const uint col4 = ((g + 1u) << 6) + (simd_lane << 1);
            acc += q4_f4_dot_u32(wpr[wi_a + 32u], sc.y, of.y, float4(X4[col4]), float4(X4[col4 + 1u]));
        }
    }
    if (g < g_end) {
        const float sc = float(wsr[g]);
        const uint col4 = (g << 6) + (simd_lane << 1);
        acc += q4_f4_dot_u32(wpr[(g << 5) + simd_lane], sc, sc * float(wor[g]), float4(X4[col4]), float4(X4[col4 + 1u]));
    }
    const float t = simd_sum(acc);
    if (simd_lane == 0u) {
        Part[uint64_t(sk) * uint64_t(N) + uint64_t(row)] = t;
    }
}

// ============================================================================
// 17. Climb 3: Fast Per-Group (gs=256) BF16 Sum for C2c native uint4b_format
//     grid = (K / 256, M, 1), tpg = (128, 1, 1)
// ============================================================================
kernel void mg_bf16_group_sum(
    device const bfloat *X     [[buffer(0)]],
    device float        *x_sum [[buffer(1)]],
    constant MGParams   &p     [[buffer(11)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint m = gid.y;
    if (m >= M || g >= G) return;

    device const bfloat2 *X2 = (device const bfloat2 *)X + (uint64_t(m) * uint64_t(K >> 1)) + uint64_t(g << 7);
    const bfloat2 v = X2[tid];
    const float s = simd_sum(float(v.x) + float(v.y));
    threadgroup float sg[4];
    if (simd_lane == 0u) sg[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_sum[uint64_t(m) * uint64_t(G) + uint64_t(g)] = (sg[0] + sg[1]) + (sg[2] + sg[3]);
    }
}

// ============================================================================
// 18. Climb 3: Split-K Reduction Kernels (single, multi, fused gate+up+SwiGLU)
// ============================================================================
kernel void mg_splitk_reduce_f32(
    device const float *Part [[buffer(0)]],
    device float       *Y    [[buffer(1)]],
    constant MGParams  &p    [[buffer(11)]],
    uint gid                 [[thread_position_in_grid]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint SK = p.u[2];
    const uint apply_softcap = p.u[3];
    const float mult = as_type<float>(p.u[4]);
    const float softcap = as_type<float>(p.u[5]);
    const uint total4 = (M * N) >> 2;
    if (gid >= total4) return;

    device const float4 *P4 = (device const float4 *)Part;
    float4 s;
    if (SK == 8u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t g0 = uint64_t(gid);
        s = ((P4[g0] + P4[t + g0]) + (P4[2u * t + g0] + P4[3u * t + g0])) +
            ((P4[4u * t + g0] + P4[5u * t + g0]) + (P4[6u * t + g0] + P4[7u * t + g0]));
    } else if (SK == 4u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t g0 = uint64_t(gid);
        s = (P4[g0] + P4[t + g0]) + (P4[2u * t + g0] + P4[3u * t + g0]);
    } else if (SK == 2u) {
        s = P4[uint64_t(gid)] + P4[uint64_t(total4) + uint64_t(gid)];
    } else {
        s = float4(0.0f);
        for (uint sk = 0u; sk < SK; ++sk) {
            s += P4[uint64_t(sk) * uint64_t(total4) + uint64_t(gid)];
        }
    }
    if (apply_softcap != 0u) {
        s = softcap * tanh(clamp((s * mult) / softcap, -20.0f, 20.0f));
    }
    ((device float4 *)Y)[gid] = s;
}

// 2D grid (ceilDiv(N_tot/4, 256), M) -> ZERO integer division!
kernel void mg_splitk_reduce_multi(
    device const float        *Part  [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint M = p.u[0];
    const uint n_projs = p.u[1];
    const uint desc_base = p.u[2];
    const uint SK = p.u[3];

    const uint n0 = descs[desc_base + 0u].N;
    const uint n1 = (n_projs > 1u) ? descs[desc_base + 1u].N : 0u;
    const uint n2 = (n_projs > 2u) ? descs[desc_base + 2u].N : 0u;
    const uint n3 = (n_projs > 3u) ? descs[desc_base + 3u].N : 0u;
    const uint N_tot = n0 + n1 + n2 + n3;
    const uint row_tot4 = N_tot >> 2;
    const uint c4 = gid.x;
    const uint gm = gid.y;
    if (gm >= M || c4 >= row_tot4) return;

    const uint total4 = M * row_tot4;
    const uint elem4 = gm * row_tot4 + c4;
    const uint col = c4 << 2;

    device const float4 *P4 = (device const float4 *)Part;
    float4 s = float4(0.0f);
    for (uint sk = 0u; sk < SK; ++sk) {
        s += P4[uint64_t(sk) * uint64_t(total4) + uint64_t(elem4)];
    }

    if (col < n0) {
        ((device float4 *)Y0)[uint64_t(gm) * uint64_t(n0 >> 2) + uint64_t(c4)] = s;
    } else if (col < n0 + n1) {
        ((device float4 *)Y1)[uint64_t(gm) * uint64_t(n1 >> 2) + uint64_t((col - n0) >> 2)] = s;
    } else if (col < n0 + n1 + n2) {
        ((device float4 *)Y2)[uint64_t(gm) * uint64_t(n2 >> 2) + uint64_t((col - n0 - n1) >> 2)] = s;
    } else {
        ((device float4 *)Y3)[uint64_t(gm) * uint64_t(n3 >> 2) + uint64_t((col - n0 - n1 - n2) >> 2)] = s;
    }
}

// Fused Split-K Reduce + SwiGLU + inline per-group (gs=256) x_sum!
// grid = (N / 256, M, 1), tpg = (64, 1, 1) -> 64 threads x bfloat4 = 256 elems = 1 group!
kernel void mg_splitk_reduce_swiglu(
    device const float *Part     [[buffer(0)]],
    device bfloat      *out_bf16 [[buffer(1)]],
    device float       *x_sum    [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint SK = p.u[2];
    const uint G = N >> 8;
    const uint grp = gid.x;
    const uint m = gid.y;
    if (m >= M || grp >= G) return;

    const uint total4 = (M * N) >> 2;
    const uint elem4 = m * (N >> 2) + (grp << 6) + tid;

    device const float4 *Pg4 = (device const float4 *)Part;
    device const float4 *Pu4 = Pg4 + uint64_t(SK) * uint64_t(total4);
    float4 g;
    float4 u;
    if (SK == 8u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t e0 = uint64_t(elem4);
        g = ((Pg4[e0] + Pg4[t + e0]) + (Pg4[2u * t + e0] + Pg4[3u * t + e0])) +
            ((Pg4[4u * t + e0] + Pg4[5u * t + e0]) + (Pg4[6u * t + e0] + Pg4[7u * t + e0]));
        u = ((Pu4[e0] + Pu4[t + e0]) + (Pu4[2u * t + e0] + Pu4[3u * t + e0])) +
            ((Pu4[4u * t + e0] + Pu4[5u * t + e0]) + (Pu4[6u * t + e0] + Pu4[7u * t + e0]));
    } else if (SK == 4u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t e0 = uint64_t(elem4);
        g = (Pg4[e0] + Pg4[t + e0]) + (Pg4[2u * t + e0] + Pg4[3u * t + e0]);
        u = (Pu4[e0] + Pu4[t + e0]) + (Pu4[2u * t + e0] + Pu4[3u * t + e0]);
    } else {
        g = float4(0.0f);
        u = float4(0.0f);
        for (uint sk = 0u; sk < SK; ++sk) {
            const uint64_t off = uint64_t(sk) * uint64_t(total4) + uint64_t(elem4);
            g += Pg4[off];
            u += Pu4[off];
        }
    }
    const bfloat4 ob = bfloat4((g / (1.0f + exp2(-g * 1.4426950408889634f))) * u);
    ((device bfloat4 *)out_bf16)[elem4] = ob;
    const float s = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    threadgroup float sg[2];
    if (simd_lane == 0u) sg[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_sum[uint64_t(m) * uint64_t(G) + uint64_t(grp)] = sg[0] + sg[1];
    }
}

// ============================================================================
// 19. Climb 3: 16-Node Best-First Speculative Lattice Verify Tree Selector
//     1 TG, tx=512 (16 SIMD groups scoring 16 candidates in parallel per expansion!)
//     Supports optional 3/4-gram history match branch grafting (hist_len in 0..4).
// ============================================================================
kernel void mg_draft_select_tree(
    device const float  *top_vals    [[buffer(0)]],
    device const uint   *top_ids     [[buffer(1)]],
    device const float  *P_h         [[buffer(2)]],
    device const bfloat *A_pred      [[buffer(3)]],
    device const bfloat *B_succ      [[buffer(4)]],
    device const uint   *hist_toks   [[buffer(5)]],
    device uint         *tok_in_buf  [[buffer(6)]],
    device uint         *pos_buf     [[buffer(7)]],
    device uint         *tree_msk    [[buffer(8)]],
    device uint         *parents_buf [[buffer(9)]],
    constant MGParams   &p           [[buffer(11)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint anchor_tok = p.u[1];
    const uint base_pos = p.u[2];
    const uint M_tree = min(p.u[3], 16u);
    const uint hist_len = min(p.u[4], 4u);
    const uint rank = p.u[5];
    const uint rank4 = rank >> 2;

    threadgroup uint  node_tok[16];
    threadgroup uint  node_depth[16];
    threadgroup uint  node_parent[16];
    threadgroup uint  node_mask[16];
    threadgroup float node_logp[16];

    threadgroup uint  pool_tok[64];
    threadgroup uint  pool_par[64];
    threadgroup uint  pool_dep[64];
    threadgroup float pool_lp[64];
    threadgroup uint  pool_used[64];
    threadgroup uint  pool_sz;

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_n;
    threadgroup uint  shared_u;

    if (tid == 0u) {
        node_tok[0] = anchor_tok;
        node_depth[0] = 0u;
        node_parent[0] = 0u;
        node_mask[0] = 1u;
        node_logp[0] = 0.0f;
        pool_sz = 0u;
        shared_n = 1u;
        shared_u = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint M_bf = (hist_len > 0u && M_tree > hist_len + 1u) ? (M_tree - hist_len) : M_tree;

    for (uint iter = 0u; iter + 1u < M_tree; ++iter) {
        const uint cur_n = shared_n;
        if (cur_n >= M_tree) break;
        const uint u = shared_u;
        const bool do_score = (u < cur_n) && (node_depth[u] < P);

        if (do_score) {
            const uint pos_i = node_depth[u];
            const uint prev_tok = node_tok[u];
            const uint j = simd_id;
            const uint cand = top_ids[uint64_t(pos_i) * 16u + uint64_t(j)];
            device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
            device const float4  *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);

            float acc = 0.0f;
            for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
            }
            const float pair_sc = simd_sum(acc);
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * 16u + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            if (do_score) {
                const uint pos_i = node_depth[u];
                const float base_lp = node_logp[u];
                // p.u[6] = inv_temp * 100 (default 100 -> 1.0f; optimal balance of deep chains + branching!)
                const float inv_temp = (p.u[6] != 0u) ? (float(p.u[6]) * 0.01f) : 1.0f;
                float mx = -INFINITY;
                for (uint j = 0u; j < 16u; ++j) mx = max(mx, cand_sc[j] * inv_temp);
                float sum_e = 0.0f;
                for (uint j = 0u; j < 16u; ++j) sum_e += exp(cand_sc[j] * inv_temp - mx);
                const float lse = mx + log(max(sum_e, 1e-20f));

                const uint max_fan = (pos_i == 0u) ? 4u : ((pos_i == 1u) ? 3u : 2u);
                uint picked[4];
                uint n_pick = 0u;
                for (uint f = 0u; f < max_fan; ++f) {
                    float bs = -INFINITY;
                    uint bj = 16u;
                    for (uint j = 0u; j < 16u; ++j) {
                        const uint tok = cand_id[j];
                        bool dup = false;
                        for (uint p0 = 0u; p0 < n_pick; ++p0) {
                            if (picked[p0] == tok) { dup = true; break; }
                        }
                        if (!dup) {
                            for (uint c = 1u; c < shared_n; ++c) {
                                if (node_parent[c] == u && node_tok[c] == tok) { dup = true; break; }
                            }
                        }
                        if (!dup && cand_sc[j] > bs) { bs = cand_sc[j]; bj = j; }
                    }
                    if (bj >= 16u) break;
                    picked[n_pick++] = cand_id[bj];
                    const float lp = base_lp + (cand_sc[bj] * inv_temp - lse);
                    if (pool_sz < 64u) {
                        pool_tok[pool_sz] = cand_id[bj];
                        pool_par[pool_sz] = u;
                        pool_dep[pool_sz] = pos_i + 1u;
                        pool_lp[pool_sz] = lp;
                        pool_used[pool_sz] = 0u;
                        pool_sz++;
                    }
                }
            }

            // Pick highest cumulative log-prob candidate from pool
            float best_lp = -INFINITY;
            uint best_pi = 64u;
            for (uint pi = 0u; pi < pool_sz; ++pi) {
                if (pool_used[pi] == 0u && pool_lp[pi] > best_lp) {
                    best_lp = pool_lp[pi];
                    best_pi = pi;
                }
            }
            if (best_pi < 64u) {
                pool_used[best_pi] = 1u;
                const uint idx = shared_n;
                const uint par = pool_par[best_pi];
                node_tok[idx] = pool_tok[best_pi];
                node_depth[idx] = pool_dep[best_pi];
                node_parent[idx] = par;
                node_mask[idx] = node_mask[par] | (1u << idx);
                node_logp[idx] = pool_lp[best_pi];
                shared_n = idx + 1u;
                shared_u = idx;
            } else {
                shared_u = 16u;
            }

            // Once best-first reaches M_bf, graft optional 3/4-gram history branch cleanly!
            if (hist_len > 0u && shared_n == M_bf) {
                uint cur = 0u;
                for (uint h = 0u; h < hist_len && shared_n < M_tree; ++h) {
                    const uint htok = hist_toks[h];
                    uint found = 16u;
                    for (uint c = cur + 1u; c < shared_n; ++c) {
                        if (node_parent[c] == cur && node_tok[c] == htok) { found = c; break; }
                    }
                    if (found < 16u) {
                        cur = found;
                    } else {
                        const uint idx = shared_n;
                        node_tok[idx] = htok;
                        node_depth[idx] = node_depth[cur] + 1u;
                        node_parent[idx] = cur;
                        node_mask[idx] = node_mask[cur] | (1u << idx);
                        node_logp[idx] = -20.0f;
                        shared_n = idx + 1u;
                        cur = idx;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < M_tree) {
        const uint n_valid = shared_n;
        if (tid < n_valid) {
            tok_in_buf[tid] = node_tok[tid];
            pos_buf[tid] = base_pos + node_depth[tid];
            tree_msk[tid] = node_mask[tid];
            parents_buf[tid] = node_parent[tid];
        } else {
            tok_in_buf[tid] = anchor_tok;
            pos_buf[tid] = base_pos;
            tree_msk[tid] = 1u | (1u << tid);
            parents_buf[tid] = 0u;
        }
    }
}

// ============================================================================
// 20. Climb 3: 1-Dispatch KV Cache & Trace Compaction for Speculative Tree Accept
//     Strictly increasing acceptedPath (path[d] >= d) => ZERO overlap corruption!
// ============================================================================
kernel void mg_compact_kv_all(
    device const MGKvDesc *kv_descs [[buffer(0)]],
    device const uint     *path_buf [[buffer(1)]],
    constant MGParams     &p        [[buffer(11)]],
    uint gid                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    const uint n_layers = p.u[0];
    const uint base_pos = p.u[1];
    const uint depth = p.u[2];
    if (gid >= n_layers) return;

    const MGKvDesc kd = kv_descs[gid];
    const uint is_sl = kd.is_sliding;
    for (uint d = 1u; d <= depth; ++d) {
        const uint src_node = path_buf[d];
        if (src_node == d) continue;
        const uint dst_slot = (is_sl != 0u) ? ((base_pos + d) & 4095u) : (base_pos + d);
        const uint src_slot = (is_sl != 0u) ? ((base_pos + src_node) & 4095u) : (base_pos + src_node);
        kd.kc[uint64_t(dst_slot) * 256u + uint64_t(tid)] = kd.kc[uint64_t(src_slot) * 256u + uint64_t(tid)];
        kd.vc[uint64_t(dst_slot) * 256u + uint64_t(tid)] = kd.vc[uint64_t(src_slot) * 256u + uint64_t(tid)];
    }
}

kernel void mg_compact_trace(
    device bfloat     *trace_buf [[buffer(0)]],
    device const uint *path_buf  [[buffer(1)]],
    constant MGParams &p         [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint row_elems = p.u[0]; // 5 * H = 33280
    const uint depth = p.u[1];
    const uint col = gid * 256u + tid;
    if (col >= row_elems) return;

    for (uint d = 1u; d <= depth; ++d) {
        const uint src_node = path_buf[d];
        if (src_node == d) continue;
        trace_buf[uint64_t(d) * uint64_t(row_elems) + uint64_t(col)] =
            trace_buf[uint64_t(src_node) * uint64_t(row_elems) + uint64_t(col)];
    }
}


// ============================================================================
// 21. Climb 3: 4-Token Register-Shared Split-K GQA 16:1 Attention (4x less KV DRAM!)
//     1 TG = 4 Q heads x 4 Q tokens (m0..m3), grid = (8, ceilDiv(M, 4), nSplits), tpg = 128
// ============================================================================
kernel void mg_attn_gqa16_split_m4(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *part_o   [[buffer(3)]],
    device float        *part_ml  [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];

    const uint qh = gid.x * 4u + simd_id;
    const uint m_base = gid.y * 4u;
    const uint sp = gid.z;
    if (qh >= 32u || m_base >= M || sp >= num_splits) return;

    const uint m_cnt = min(4u, M - m_base);
    const uint kvh = qh >> 4;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q4[4];
    float4 ac[4];
    float mi_v[4];
    float li_v[4];
    uint cur_pos[4];
    uint start_p[4];
    uint msk[4];
    uint min_start = 0xFFFFFFFFu;
    uint max_pos = 0u;
    uint any_mask = 0u;

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint gm = min(m_base + mi, M - 1u);
        const uint64_t q_off4 = (uint64_t(gm) * 4096u + uint64_t(qh) * 128u) >> 2;
        q4[mi] = ((device const float4 *)Q)[q_off4 + simd_lane];
        ac[mi] = float4(0.0f);
        mi_v[mi] = -INFINITY;
        li_v[mi] = 0.0f;
        const uint cp = (use_pos_buf != 0u) ? pos_buf[gm] : (base_pos + gm);
        const uint st = (is_sliding != 0u && cp >= 2047u) ? (cp - 2047u) : 0u;
        cur_pos[mi] = cp;
        start_p[mi] = st;
        msk[mi] = (use_tree_mask != 0u && mi < m_cnt) ? tree_msk[gm] : 0u;
        if (mi < m_cnt) {
            min_start = min(min_start, st);
            max_pos = max(max_pos, cp);
            any_mask |= msk[mi];
        }
    }

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        for (uint step = k_beg; step < k_end; ++step) {
            const uint kp = min_start + step;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt && kp >= start_p[mi] && kp <= cur_pos[mi]) {
                    const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                    const float m_new = max(mi_v[mi], score);
                    const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                    const float beta = exp2(score - m_new);
                    ac[mi] = fma(v4, beta, ac[mi] * alpha);
                    li_v[mi] = fma(li_v[mi], alpha, beta);
                    mi_v[mi] = m_new;
                }
            }
        }
    } else {
        const uint pref_keys = (min_start < base_pos) ? (base_pos - min_start) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        for (uint step = k_beg; step < k_end; ++step) {
            if (step < pref_keys) {
                const uint kp = min_start + step;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
                const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
                #pragma unroll
                for (uint mi = 0u; mi < 4u; ++mi) {
                    if (mi < m_cnt && kp >= start_p[mi]) {
                        const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                        const float m_new = max(mi_v[mi], score);
                        const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                        const float beta = exp2(score - m_new);
                        ac[mi] = fma(v4, beta, ac[mi] * alpha);
                        li_v[mi] = fma(li_v[mi], alpha, beta);
                        mi_v[mi] = m_new;
                    }
                }
            } else {
                const uint j = step - pref_keys;
                if (((any_mask >> j) & 1u) == 0u) continue;
                const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
                const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 k4 = float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
                const float4 v4 = float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
                #pragma unroll
                for (uint mi = 0u; mi < 4u; ++mi) {
                    if (mi < m_cnt && ((msk[mi] >> j) & 1u) != 0u) {
                        const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                        const float m_new = max(mi_v[mi], score);
                        const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                        const float beta = exp2(score - m_new);
                        ac[mi] = fma(v4, beta, ac[mi] * alpha);
                        li_v[mi] = fma(li_v[mi], alpha, beta);
                        mi_v[mi] = m_new;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        if (mi >= m_cnt) break;
        const uint64_t idx = (uint64_t(m_base + mi) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        ((device float4 *)part_o)[idx * 32u + simd_lane] = ac[mi];
        if (simd_lane == 0u) {
            part_ml[idx * 2u] = mi_v[mi];
            part_ml[idx * 2u + 1u] = li_v[mi];
        }
    }
}

// ============================================================================
// 22. Climb 4: Zero-Spill 4-Token x 8-Q-Head TG-Tiled Split-K GQA 16:1 Attention
//     52 regs/thread (ZERO spill!), 8 KB TG sK/sV shared across 8 SGs (8x less KV reads!)
//     grid = (4, ceilDiv(M, 4), nSplits), tpg = (256, 1, 1) -> up to 256 TGs at M=8, nSplits=32!
// ============================================================================
kernel void mg_attn_gqa16_split_m8(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *part_o   [[buffer(3)]],
    device float        *part_ml  [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];

    const uint qh = gid.x * 8u + simd_id;
    const uint m_base = gid.y * 4u;
    const uint sp = gid.z;
    if (qh >= 32u || m_base >= M || sp >= num_splits) return;

    const uint m_cnt = min(4u, M - m_base);
    const uint kvh = qh >> 4;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q4[4];
    float4 ac[4];
    float mi_v[4];
    float li_v[4];
    uint cur_pos[4];
    uint start_p[4];
    uint msk[4];
    uint min_start = 0xFFFFFFFFu;
    uint max_start = 0u;
    uint min_pos = 0xFFFFFFFFu;
    uint max_pos = 0u;
    uint any_mask = 0u;

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint gm = min(m_base + mi, M - 1u);
        const uint64_t q_off4 = (uint64_t(gm) * 4096u + uint64_t(qh) * 128u) >> 2;
        q4[mi] = ((device const float4 *)Q)[q_off4 + simd_lane];
        ac[mi] = float4(0.0f);
        mi_v[mi] = -INFINITY;
        li_v[mi] = 0.0f;
        const uint cp = (use_pos_buf != 0u) ? pos_buf[gm] : (base_pos + gm);
        const uint st = (is_sliding != 0u && cp >= 2047u) ? (cp - 2047u) : 0u;
        cur_pos[mi] = cp;
        start_p[mi] = st;
        msk[mi] = (use_tree_mask != 0u && mi < m_cnt) ? tree_msk[gm] : 0u;
        if (mi < m_cnt) {
            min_start = min(min_start, st);
            max_start = max(max_start, st);
            min_pos = min(min_pos, cp);
            max_pos = max(max_pos, cp);
            any_mask |= msk[mi];
        }
    }

    const uint ld_s0 = tid >> 5;
    const uint ld_l  = tid & 31u;
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            if (ld_s0 < blk_len) {
                const uint kp = min_start + step_blk + ld_s0;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = K4[off4 + ld_l];
                sV[ld_s0][ld_l] = V4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 8u;
            if (ld_s1 < blk_len) {
                const uint kp = min_start + step_blk + ld_s1;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = K4[off4 + ld_l];
                sV[ld_s1][ld_l] = V4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 4u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc[4][8];
                    float mx[4] = {mi_v[0], mi_v[1], mi_v[2], mi_v[3]};
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 k4 = float4(sK[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float s = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            sc[mi][b] = s;
                            mx[mi] = max(mx[mi], s);
                        }
                    }
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        const float a = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - mx[mi]);
                        ac[mi] *= a; li_v[mi] *= a; mi_v[mi] = mx[mi];
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 v4 = float4(sV[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float bt = exp2(sc[mi][b] - mx[mi]);
                            ac[mi] = fma(v4, bt, ac[mi]);
                            li_v[mi] += bt;
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    const float4 k4 = float4(sK[b][simd_lane]);
                    const float4 v4 = float4(sV[b][simd_lane]);
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        if (mi < m_cnt && kp >= start_p[mi] && kp <= cur_pos[mi]) {
                            const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            const float m_new = max(mi_v[mi], score);
                            const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                            const float beta = exp2(score - m_new);
                            ac[mi] = fma(v4, beta, ac[mi] * alpha);
                            li_v[mi] = fma(li_v[mi], alpha, beta);
                            mi_v[mi] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint pref_keys = (min_start < base_pos) ? (base_pos - min_start) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        const uint p_end = min(k_end, pref_keys);
        for (uint step_blk = k_beg; step_blk < p_end; step_blk += 16u) {
            const uint blk_len = min(16u, p_end - step_blk);
            if (ld_s0 < blk_len) {
                const uint kp = min_start + step_blk + ld_s0;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = K4[off4 + ld_l];
                sV[ld_s0][ld_l] = V4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 8u;
            if (ld_s1 < blk_len) {
                const uint kp = min_start + step_blk + ld_s1;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = K4[off4 + ld_l];
                sV[ld_s1][ld_l] = V4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 4u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc[4][8];
                    float mx[4] = {mi_v[0], mi_v[1], mi_v[2], mi_v[3]};
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 k4 = float4(sK[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float s = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            sc[mi][b] = s;
                            mx[mi] = max(mx[mi], s);
                        }
                    }
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        const float a = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - mx[mi]);
                        ac[mi] *= a; li_v[mi] *= a; mi_v[mi] = mx[mi];
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 v4 = float4(sV[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float bt = exp2(sc[mi][b] - mx[mi]);
                            ac[mi] = fma(v4, bt, ac[mi]);
                            li_v[mi] += bt;
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    const float4 k4 = float4(sK[b][simd_lane]);
                    const float4 v4 = float4(sV[b][simd_lane]);
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        if (mi < m_cnt && kp >= start_p[mi]) {
                            const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            const float m_new = max(mi_v[mi], score);
                            const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                            const float beta = exp2(score - m_new);
                            ac[mi] = fma(v4, beta, ac[mi] * alpha);
                            li_v[mi] = fma(li_v[mi], alpha, beta);
                            mi_v[mi] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = float4(K4[kv_off4 + simd_lane]);
            const float4 v4 = float4(V4[kv_off4 + simd_lane]);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt && ((msk[mi] >> j) & 1u) != 0u) {
                    const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                    const float m_new = max(mi_v[mi], score);
                    const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                    const float beta = exp2(score - m_new);
                    ac[mi] = fma(v4, beta, ac[mi] * alpha);
                    li_v[mi] = fma(li_v[mi], alpha, beta);
                    mi_v[mi] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        if (mi >= m_cnt) break;
        const uint64_t idx = (uint64_t(m_base + mi) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        ((device float4 *)part_o)[idx * 32u + simd_lane] = ac[mi];
        if (simd_lane == 0u) {
            part_ml[idx * 2u] = mi_v[mi];
            part_ml[idx * 2u + 1u] = li_v[mi];
        }
    }
}
