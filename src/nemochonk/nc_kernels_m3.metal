#include <metal_stdlib>
using namespace metal;

struct NCParams {
    uint u[16];
};

struct NCExpertEntry {
    uint w1_shard;
    uint w2_shard;
    ulong w1_off;
    ulong w1_scale_off;
    ulong w2_off;
    ulong w2_scale_off;
};

constant float E2M1_TABLE[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float clamped_relu2_bf16(float x, float clamp_scale) {
    float v = x / clamp_scale;
    float av = abs(v);
    float t = (av > 18.0f) ? copysign(1.0f, v) : tanh(v);
    float c = float(bfloat(clamp_scale * t));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

inline float e8m0_to_f32(uchar s) {
    return (s == 0u) ? ldexp(1.0f, -127) : as_type<float>(uint(s) << 23);
}

inline float blockgroup_sum(float val, uint tid, threadgroup float *smem) {
    float s = simd_sum(val);
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? smem[tid] : 0.0f;
    if (sg == 0u) tot = simd_sum(tot);
    if (tid == 0u) smem[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

// ---- 1. Embedding + Wide Residual Init ----
// buf0: tokens (int[T]), buf1: tok_embeddings (bfloat[vocab, dim]), buf2: streams (float[T, S, dim])
// u0=T, u1=dim, u2=num_streams
kernel void nc_embed_wide_init(
    const device int *tokens [[buffer(0)]],
    const device bfloat *emb [[buffer(1)]],
    device float *streams [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    if (t >= T || d >= dim) return;
    int tok = tokens[t];
    float v = (tok >= 0) ? float(emb[ulong(tok) * dim + d]) : 0.0f;
    for (uint s = 0u; s < nS; ++s) {
        streams[(ulong(t) * nS + s) * dim + d] = v;
    }
}

// ---- 2. Wide Residual Read + RMSNorm ----
// buf0: streams (float[T, S, dim]), buf1: read_logit (bfloat[S]),
// buf2: norm_w (bfloat[dim]), buf3: out (bfloat[T, dim])
// u0=T, u1=dim, u2=num_streams, u3=eps_bits
kernel void nc_wide_read_rmsnorm(
    const device float *streams [[buffer(0)]],
    const device bfloat *read_logit [[buffer(1)]],
    const device bfloat *norm_w [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    float eps = as_type<float>(p.u[3]);
    if (t >= T) return;

    threadgroup float smem[8];
    threadgroup float f_arr[8];
    if (tid < nS && tid < 8u) {
        float lr = float(read_logit[tid]);
        f_arr[tid] = 1.0f / (1.0f + exp(-lr));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float *st_base = streams + ulong(t) * nS * dim;
    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float mix = 0.0f;
        for (uint s = 0u; s < nS; ++s) {
            mix = fma(f_arr[s], st_base[ulong(s) * dim + d], mix);
        }
        ss = fma(mix, mix, ss);
    }
    float total_ss = blockgroup_sum(ss, tid, smem);
    float rstd = rsqrt(total_ss / float(dim) + eps);

    device bfloat *dst = out + ulong(t) * dim;
    for (uint d = tid; d < dim; d += 256u) {
        float mix = 0.0f;
        for (uint s = 0u; s < nS; ++s) {
            mix = fma(f_arr[s], st_base[ulong(s) * dim + d], mix);
        }
        dst[d] = bfloat(mix * rstd * float(norm_w[d]));
    }
}

// ---- 3. Wide Residual Write (+ optional extra_update) ----
// buf0: streams (float[T, S, dim]), buf1: update (bfloat[T, dim]),
// buf2: write_logit (bfloat[S]), buf3: ret_logit (bfloat[S]), buf4: extra_update (bfloat[T, dim])
// u0=T, u1=dim, u2=num_streams, u3=max_forget_bits, u4=has_extra
kernel void nc_wide_write(
    device float *streams [[buffer(0)]],
    const device bfloat *update [[buffer(1)]],
    const device bfloat *write_logit [[buffer(2)]],
    const device bfloat *ret_logit [[buffer(3)]],
    const device bfloat *extra [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    uint nS = p.u[2];
    float max_forget = as_type<float>(p.u[3]);
    bool has_extra = (p.u[4] != 0u);
    if (t >= T || d >= dim) return;

    ulong idx = ulong(t) * dim + d;
    float uval = float(update[idx]) + (has_extra ? float(extra[idx]) : 0.0f);
    device float *st_base = streams + ulong(t) * nS * dim + d;
    for (uint s = 0u; s < nS; ++s) {
        float wl = float(write_logit[s]);
        float rl = float(ret_logit[s]);
        float w = 2.0f / (1.0f + exp(-wl));
        float sig_neg_r = 1.0f / (1.0f + exp(rl));
        float gamma = 1.0f - max_forget * sig_neg_r;
        st_base[ulong(s) * dim] = fma(w, uval, gamma * st_base[ulong(s) * dim]);
    }
}

// ---- 4. Plain RMSNorm / Add / Concat EH RMSNorm ----
kernel void nc_plain_rmsnorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *norm_w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src = x + ulong(t) * dim;
    device bfloat *dst = out + ulong(t) * dim;
    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = float(src[d]);
        ss = fma(v, v, ss);
    }
    float total_ss = blockgroup_sum(ss, tid, smem);
    float rstd = rsqrt(total_ss / float(dim) + eps);
    for (uint d = tid; d < dim; d += 256u) {
        dst[d] = bfloat(float(src[d]) * rstd * float(norm_w[d]));
    }
}

kernel void nc_plain_add(
    const device bfloat *a [[buffer(0)]],
    const device bfloat *b [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    const device bfloat *c [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = p.u[0];
    if (gid >= n) return;
    float s = float(a[gid]) + float(b[gid]);
    if (p.u[1] != 0u) s += float(c[gid]);
    out[gid] = bfloat(s);
}

// MTP input builder: embeds tokens[t] -> norm_e -> out[t, 0..dim), and h_in -> norm_h -> out[t, dim..2*dim)
kernel void nc_concat_eh_rmsnorm(
    const device int *tokens [[buffer(0)]],
    const device bfloat *emb [[buffer(1)]],
    const device bfloat *h_in [[buffer(2)]],
    const device bfloat *norm_e [[buffer(3)]],
    const device bfloat *norm_h [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint t = tgp.x;
    uint part = tgp.y;
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src;
    const device bfloat *nw;
    if (part == 0u) {
        int tok = tokens[t];
        src = emb + ulong(tok) * dim;
        nw = norm_e;
    } else {
        src = h_in + ulong(t) * dim;
        nw = norm_h;
    }
    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = float(src[d]);
        ss = fma(v, v, ss);
    }
    float total_ss = blockgroup_sum(ss, tid, smem);
    float rstd = rsqrt(total_ss / float(dim) + eps);
    device bfloat *dst = out + ulong(t) * (2u * dim) + ulong(part) * dim;
    for (uint d = tid; d < dim; d += 256u) {
        dst[d] = bfloat(float(src[d]) * rstd * float(nw[d]));
    }
}

// ---- 5. Fast Coalesced BF16 GEMV / Small-T Matmul (Metal 3) ----
// 8 simdgroups per TG, each computes 1 output row across up to 4 tokens simultaneously.
// buf0: X (bfloat[T, K]), buf1: W (bfloat[N, K]), buf2: Y (bfloat or float [T, N])
// u0=T, u1=N, u2=K, u3=act_mode(0=none,1=clamped_relu2), u4=clamp_bits, u5=out_f32
// grid = ((N + 7)/8, (T + 3)/4, 1), tg = (256, 1, 1)
template <int SG_PER_TG>
kernel void nc_gemv_bf16_impl(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device uchar *Y [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint N = p.u[1];
    uint K = p.u[2];
    uint act_mode = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);
    bool out_f32 = (p.u[5] != 0u);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tgp.x * uint(SG_PER_TG) + sg;
    uint t0 = tgp.y * 4u;
    if (row >= N || t0 >= T) return;

    uint n_tok = min(4u, T - t0);
    const device bfloat *w_row = W + ulong(row) * K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if ((((ulong)w_row & 7ul) == 0ul) && (((ulong)X & 7ul) == 0ul) && ((K & 7u) == 0u)) {
        uint K4 = K >> 2u;
        const device bfloat4 *w4 = reinterpret_cast<const device bfloat4 *>(w_row);
        const device bfloat4 *x0 = reinterpret_cast<const device bfloat4 *>(X + ulong(t0) * K);
        const device bfloat4 *x1 = (n_tok > 1u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 1u) * K) : x0;
        const device bfloat4 *x2 = (n_tok > 2u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 2u) * K) : x0;
        const device bfloat4 *x3 = (n_tok > 3u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 3u) * K) : x0;

        for (uint k4 = lane; k4 < K4; k4 += 64u) {
            float4 wv0 = float4(w4[k4]);
            acc0 += dot(wv0, float4(x0[k4]));
            if (n_tok > 1u) acc1 += dot(wv0, float4(x1[k4]));
            if (n_tok > 2u) acc2 += dot(wv0, float4(x2[k4]));
            if (n_tok > 3u) acc3 += dot(wv0, float4(x3[k4]));
            uint k4b = k4 + 32u;
            if (k4b < K4) {
                float4 wv1 = float4(w4[k4b]);
                acc0 += dot(wv1, float4(x0[k4b]));
                if (n_tok > 1u) acc1 += dot(wv1, float4(x1[k4b]));
                if (n_tok > 2u) acc2 += dot(wv1, float4(x2[k4b]));
                if (n_tok > 3u) acc3 += dot(wv1, float4(x3[k4b]));
            }
        }
    } else if ((((ulong)w_row & 7ul) == 0ul) && (((ulong)X & 7ul) == 0ul) && ((K & 3u) == 0u)) {
        uint K4 = K >> 2u;
        const device bfloat4 *w4 = reinterpret_cast<const device bfloat4 *>(w_row);
        const device bfloat4 *x0 = reinterpret_cast<const device bfloat4 *>(X + ulong(t0) * K);
        const device bfloat4 *x1 = (n_tok > 1u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 1u) * K) : x0;
        const device bfloat4 *x2 = (n_tok > 2u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 2u) * K) : x0;
        const device bfloat4 *x3 = (n_tok > 3u) ? reinterpret_cast<const device bfloat4 *>(X + ulong(t0 + 3u) * K) : x0;
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            float4 wv = float4(w4[k4]);
            acc0 += dot(wv, float4(x0[k4]));
            if (n_tok > 1u) acc1 += dot(wv, float4(x1[k4]));
            if (n_tok > 2u) acc2 += dot(wv, float4(x2[k4]));
            if (n_tok > 3u) acc3 += dot(wv, float4(x3[k4]));
        }
    } else if ((((ulong)w_row & 3ul) == 0ul) && (((ulong)X & 3ul) == 0ul) && ((K & 3u) == 0u)) {
        uint K2 = K >> 1u;
        const device bfloat2 *w2 = reinterpret_cast<const device bfloat2 *>(w_row);
        const device bfloat2 *x0 = reinterpret_cast<const device bfloat2 *>(X + ulong(t0) * K);
        const device bfloat2 *x1 = (n_tok > 1u) ? reinterpret_cast<const device bfloat2 *>(X + ulong(t0 + 1u) * K) : x0;
        const device bfloat2 *x2 = (n_tok > 2u) ? reinterpret_cast<const device bfloat2 *>(X + ulong(t0 + 2u) * K) : x0;
        const device bfloat2 *x3 = (n_tok > 3u) ? reinterpret_cast<const device bfloat2 *>(X + ulong(t0 + 3u) * K) : x0;
        for (uint k2 = lane * 2u; k2 < K2; k2 += 64u) {
            float4 wv = float4(float2(w2[k2]), float2(w2[k2 + 1u]));
            acc0 += dot(wv, float4(float2(x0[k2]), float2(x0[k2 + 1u])));
            if (n_tok > 1u) acc1 += dot(wv, float4(float2(x1[k2]), float2(x1[k2 + 1u])));
            if (n_tok > 2u) acc2 += dot(wv, float4(float2(x2[k2]), float2(x2[k2 + 1u])));
            if (n_tok > 3u) acc3 += dot(wv, float4(float2(x3[k2]), float2(x3[k2 + 1u])));
        }
    } else if ((((ulong)w_row & 3ul) == 2ul) && (((ulong)X & 3ul) == 0ul) && ((K & 3u) == 0u) && (K >= 4u)) {
        const device bfloat2 *w2 = reinterpret_cast<const device bfloat2 *>(w_row + 1u);
        const device bfloat *x0 = X + ulong(t0) * K;
        const device bfloat *x1 = (n_tok > 1u) ? X + ulong(t0 + 1u) * K : x0;
        const device bfloat *x2 = (n_tok > 2u) ? X + ulong(t0 + 2u) * K : x0;
        const device bfloat *x3 = (n_tok > 3u) ? X + ulong(t0 + 3u) * K : x0;
        uint n_pairs = (K >> 1u) - 1u;
        for (uint p = lane; p < n_pairs; p += 32u) {
            float2 wv = float2(w2[p]);
            uint k = 1u + 2u * p;
            acc0 += dot(wv, float2(float(x0[k]), float(x0[k + 1u])));
            if (n_tok > 1u) acc1 += dot(wv, float2(float(x1[k]), float(x1[k + 1u])));
            if (n_tok > 2u) acc2 += dot(wv, float2(float(x2[k]), float(x2[k + 1u])));
            if (n_tok > 3u) acc3 += dot(wv, float2(float(x3[k]), float(x3[k + 1u])));
        }
        if (lane == 0u) {
            float wf = float(w_row[0]);
            float wl = float(w_row[K - 1u]);
            acc0 = fma(wf, float(x0[0]), fma(wl, float(x0[K - 1u]), acc0));
            if (n_tok > 1u) acc1 = fma(wf, float(x1[0]), fma(wl, float(x1[K - 1u]), acc1));
            if (n_tok > 2u) acc2 = fma(wf, float(x2[0]), fma(wl, float(x2[K - 1u]), acc2));
            if (n_tok > 3u) acc3 = fma(wf, float(x3[0]), fma(wl, float(x3[K - 1u]), acc3));
        }
    } else {
        const device bfloat *x0 = X + ulong(t0) * K;
        const device bfloat *x1 = (n_tok > 1u) ? X + ulong(t0 + 1u) * K : x0;
        const device bfloat *x2 = (n_tok > 2u) ? X + ulong(t0 + 2u) * K : x0;
        const device bfloat *x3 = (n_tok > 3u) ? X + ulong(t0 + 3u) * K : x0;
        for (uint k = lane; k < K; k += 32u) {
            float wv = float(w_row[k]);
            acc0 = fma(wv, float(x0[k]), acc0);
            if (n_tok > 1u) acc1 = fma(wv, float(x1[k]), acc1);
            if (n_tok > 2u) acc2 = fma(wv, float(x2[k]), acc2);
            if (n_tok > 3u) acc3 = fma(wv, float(x3[k]), acc3);
        }
    }

    float vals[4];
    vals[0] = simd_sum(acc0);
    vals[1] = (n_tok > 1u) ? simd_sum(acc1) : 0.0f;
    vals[2] = (n_tok > 2u) ? simd_sum(acc2) : 0.0f;
    vals[3] = (n_tok > 3u) ? simd_sum(acc3) : 0.0f;

    if (lane == 0u) {
        for (uint i = 0u; i < n_tok; ++i) {
            float v = vals[i];
            if (act_mode == 1u) v = clamped_relu2_bf16(v, clamp_scale);
            ulong out_idx = ulong(t0 + i) * N + row;
            if (out_f32) {
                reinterpret_cast<device float *>(Y)[out_idx] = v;
            } else {
                reinterpret_cast<device bfloat *>(Y)[out_idx] = bfloat(v);
            }
        }
    }
}

template [[host_name("nc_gemv_bf16")]]
kernel void nc_gemv_bf16_impl<8>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint2, uint);

template [[host_name("nc_gemv_bf16_r1")]]
kernel void nc_gemv_bf16_impl<1>(
    const device bfloat *, const device bfloat *, device uchar *, constant NCParams &, uint2, uint);

// ---- 6. GDP Causal Depthwise Conv1D (k=4) + SiLU + Snapshot Rollback ----
// buf0: q_conv (bfloat[q_dim, 4]), buf1: k_conv (bfloat[k_dim, 4]), buf2: v_conv (bfloat[v_dim, 4]),
// buf3: in_q (bfloat[T, q_dim]), buf4: in_k (bfloat[T, k_dim]), buf5: in_v (bfloat[T, v_dim]),
// buf6: conv_state (bfloat[5, 3, C]), buf7: out_qkv (bfloat[T, C])
// u0=T, u1=q_dim, u2=k_dim, u3=v_dim, u4=read_slot, u5=is_verify
kernel void nc_gdp_conv1d_silu(
    const device bfloat *w_q [[buffer(0)]],
    const device bfloat *w_k [[buffer(1)]],
    const device bfloat *w_v [[buffer(2)]],
    const device bfloat *in_q [[buffer(3)]],
    const device bfloat *in_k [[buffer(4)]],
    const device bfloat *in_v [[buffer(5)]],
    device bfloat *conv_state [[buffer(6)]],
    device bfloat *out_qkv [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint c [[thread_position_in_grid]])
{
    uint T = p.u[0];
    uint q_dim = p.u[1];
    uint k_dim = p.u[2];
    uint v_dim = p.u[3];
    uint C = q_dim + k_dim + v_dim;
    uint read_slot = p.u[4];
    bool is_verify = (p.u[5] != 0u);
    if (c >= C) return;

    const device bfloat *wrow;
    const device bfloat *in_src;
    uint in_stride;
    uint in_col;
    if (c < q_dim) {
        wrow = w_q + ulong(c) * 4u;
        in_src = in_q;
        in_stride = q_dim;
        in_col = c;
    } else if (c < q_dim + k_dim) {
        in_col = c - q_dim;
        wrow = w_k + ulong(in_col) * 4u;
        in_src = in_k;
        in_stride = k_dim;
    } else {
        in_col = c - q_dim - k_dim;
        wrow = w_v + ulong(in_col) * 4u;
        in_src = in_v;
        in_stride = v_dim;
    }

    float w0 = float(wrow[0]), w1 = float(wrow[1]), w2 = float(wrow[2]), w3 = float(wrow[3]);
    ulong rs_base = ulong(read_slot) * 3u * C + c;
    float h0 = float(conv_state[rs_base + 0u * C]);
    float h1 = float(conv_state[rs_base + 1u * C]);
    float h2 = float(conv_state[rs_base + 2u * C]);

    for (uint t = 0u; t < T; ++t) {
        float x = float(in_src[ulong(t) * in_stride + in_col]);
        float y = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
        float act = y / (1.0f + exp(-y));
        out_qkv[ulong(t) * C + c] = bfloat(act);
        h0 = h1; h1 = h2; h2 = x;
        if (is_verify) {
            uint ws = (read_slot + 1u + t) % 5u;
            ulong ws_base = ulong(ws) * 3u * C + c;
            conv_state[ws_base + 0u * C] = bfloat(h0);
            conv_state[ws_base + 1u * C] = bfloat(h1);
            conv_state[ws_base + 2u * C] = bfloat(h2);
        }
    }
    if (!is_verify) {
        conv_state[rs_base + 0u * C] = bfloat(h0);
        conv_state[rs_base + 1u * C] = bfloat(h1);
        conv_state[rs_base + 2u * C] = bfloat(h2);
    }
}

// ---- 7. GDP 3-Householder Recurrence in FP32 with Verify Snapshots ----
// buf0: mixed_qkv (bfloat[T, C]), buf1: a (bfloat[T, H]), buf2: b (bfloat[T, H*hh]),
// buf3: A_log (bfloat[H]), buf4: dt_bias (bfloat[H]), buf5: state (float[5, H, dv, dk]),
// buf6: out (bfloat[T, H*dv])
// u0=T, u1=H, u2=dk, u3=dv, u4=hh, u5=read_slot, u6=is_verify, u7=q_scale_bits, u8=eps_bits
// grid = (H, (dv + 7)/8, 1), tg = (256, 1, 1)
kernel void nc_gdp_recur(
    const device bfloat *mixed_qkv [[buffer(0)]],
    const device bfloat *a [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    const device bfloat *A_log [[buffer(3)]],
    const device bfloat *dt_bias [[buffer(4)]],
    device float *state [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dk = p.u[2];
    uint dv = p.u[3];
    uint hh = p.u[4];
    uint read_slot = p.u[5];
    bool is_verify = (p.u[6] != 0u);
    float q_scale = as_type<float>(p.u[7]);
    float eps = as_type<float>(p.u[8]);

    uint h = tgp.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint r = tgp.y * 8u + sg;
    if (h >= H) return;

    uint q_dim = H * dk;
    uint k_dim = H * hh * dk;
    uint v_dim = H * hh * dv;
    uint C = q_dim + k_dim + v_dim;

    float S_row[8];
    uint chunks = (dk + 31u) >> 5u;
    bool valid_row = (r < dv);
    ulong st_stride = ulong(H) * dv * dk;
    if (valid_row) {
        const device float *sr = state + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            S_row[c] = (col < dk) ? sr[col] : 0.0f;
        }
    }

    float neg_exp_a = -exp(float(A_log[h]));
    float dtb = float(dt_bias[h]);

    threadgroup float s_q[256];
    threadgroup float s_k[4][256];
    threadgroup float s_beta[4];
    threadgroup float s_alpha;

    for (uint t = 0u; t < T; ++t) {
        const device bfloat *tok_qkv = mixed_qkv + ulong(t) * C;
        // sg 0 computes L2Norm(q) * q_scale, sg 1..hh compute L2Norm(k[j])
        if (sg == 0u) {
            const device bfloat *q_src = tok_qkv + ulong(h) * dk;
            float q_local[8];
            float ss = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? float(q_src[col]) : 0.0f;
                q_local[c] = val;
                ss = fma(val, val, ss);
            }
            float sum_ss = simd_sum(ss);
            float inv = rsqrt(sum_ss + eps) * q_scale;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) s_q[col] = q_local[c] * inv;
            }
            if (lane == 0u) {
                float x = float(a[ulong(t) * H + h]) + dtb;
                float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
                s_alpha = exp(neg_exp_a * sp);
            }
        } else if (sg <= hh) {
            uint j = sg - 1u;
            const device bfloat *k_src = tok_qkv + q_dim + (ulong(h) * hh + j) * dk;
            float k_local[8];
            float ss = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float val = (col < dk) ? float(k_src[col]) : 0.0f;
                k_local[c] = val;
                ss = fma(val, val, ss);
            }
            float sum_ss = simd_sum(ss);
            float inv = rsqrt(sum_ss + eps);
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                if (col < dk) s_k[j][col] = k_local[c] * inv;
            }
            if (lane == 0u) {
                float bv = float(b[ulong(t) * (H * hh) + ulong(h) * hh + j]);
                s_beta[j] = 1.0f / (1.0f + exp(-bv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            float al = s_alpha;
            for (uint c = 0u; c < chunks; ++c) S_row[c] *= al;

            for (uint j = 0u; j < hh; ++j) {
                float dot_k = 0.0f;
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    float kv = (col < dk) ? s_k[j][col] : 0.0f;
                    dot_k = fma(S_row[c], kv, dot_k);
                }
                dot_k = simd_sum(dot_k);
                float v_val = float(tok_qkv[q_dim + k_dim + (ulong(h) * hh + j) * dv + r]);
                float cf = (v_val - dot_k) * s_beta[j];
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    if (col < dk) S_row[c] = fma(s_k[j][col], cf, S_row[c]);
                }
            }

            float o_dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint col = lane + c * 32u;
                float qv = (col < dk) ? s_q[col] : 0.0f;
                o_dot = fma(S_row[c], qv, o_dot);
            }
            o_dot = simd_sum(o_dot);
            if (lane == 0u) {
                out[(ulong(t) * H + h) * dv + r] = bfloat(o_dot);
            }
            if (is_verify) {
                uint ws = (read_slot + 1u + t) % 5u;
                device float *dw = state + ulong(ws) * st_stride + (ulong(h) * dv + r) * dk;
                for (uint c = 0u; c < chunks; ++c) {
                    uint col = lane + c * 32u;
                    if (col < dk) dw[col] = S_row[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!is_verify && valid_row) {
        device float *dw = state + ulong(read_slot) * st_stride + (ulong(h) * dv + r) * dk;
        for (uint c = 0u; c < chunks; ++c) {
            uint col = lane + c * 32u;
            if (col < dk) dw[col] = S_row[c];
        }
    }
}

// ---- 8. GDP Gated RMSNorm (norm_before_gate = false, group_size = dv) ----
// buf0: o (bfloat[T, H*dv]), buf1: gate (bfloat[T, H*dv]), buf2: o_norm (bfloat[H*dv]), buf3: out
// u0=T, u1=H, u2=dv, u3=eps_bits
// grid = ((H + 3)/4, T, 1), tg = (128, 1, 1)
kernel void nc_gdp_gated_rmsnorm(
    const device bfloat *o [[buffer(0)]],
    const device bfloat *gate [[buffer(1)]],
    const device bfloat *o_norm [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint H = p.u[1];
    uint dv = p.u[2];
    float eps = as_type<float>(p.u[3]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint h = tgp.x * 4u + sg;
    uint t = tgp.y;
    if (h >= H || t >= T) return;

    ulong base = (ulong(t) * H + h) * dv;
    ulong w_base = ulong(h) * dv;
    float ss = 0.0f;
    float vals[4];
    uint chunks = (dv + 31u) >> 5u;
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        float v = 0.0f;
        if (d < dv) {
            float g = float(gate[base + d]);
            float sg_act = g / (1.0f + exp(-g));
            v = float(o[base + d]) * sg_act;
            ss = fma(v, v, ss);
        }
        vals[c] = v;
    }
    float total_ss = simd_sum(ss);
    float rstd = rsqrt(total_ss / float(dv) + eps);
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < dv) {
            out[base + d] = bfloat(vals[c] * rstd * float(o_norm[w_base + d]));
        }
    }
}

// ---- 9. DSA LayerNorm (with weight & bias) ----
// buf0: x (bfloat[T, dim]), buf1: w (bfloat[dim]), buf2: b (bfloat[dim]), buf3: out (bfloat[T, dim])
// u0=T, u1=dim, u2=eps_bits
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_dsa_layernorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint dim = p.u[1];
    float eps = as_type<float>(p.u[2]);
    if (t >= T) return;

    threadgroup float smem[8];
    const device bfloat *src = x + ulong(t) * dim;
    device bfloat *dst = out + ulong(t) * dim;
    float s = 0.0f;
    for (uint d = tid; d < dim; d += 256u) s += float(src[d]);
    float mean = blockgroup_sum(s, tid, smem) / float(dim);

    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float diff = float(src[d]) - mean;
        ss = fma(diff, diff, ss);
    }
    float var = blockgroup_sum(ss, tid, smem) / float(dim);
    float rstd = rsqrt(var + eps);
    for (uint d = tid; d < dim; d += 256u) {
        dst[d] = bfloat((float(src[d]) - mean) * rstd * float(w[d]) + float(b[d]));
    }
}

// ---- 10. DSA Indexer Helpers + Scores (Metal 3 path) ----
// Deinterleave idx_q [T, H_idx, dim] -> [H_idx, T, dim] for Metal 4 batched scorer.
// buf0: in_q, buf1: out_q, u0=T, u1=H_idx, u2=dim
kernel void nc_dsa_deinterleave_q(
    const device bfloat *in_q [[buffer(0)]],
    device bfloat *out_q [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint h = gid.z;
    uint T = p.u[0];
    uint H = p.u[1];
    uint dim = p.u[2];
    if (d >= dim || t >= T || h >= H) return;
    out_q[(ulong(h) * T + t) * dim + d] = in_q[(ulong(t) * H + h) * dim + d];
}

// buf0: idx_q (bfloat[T, H_idx, dim]), buf1: idx_w (bfloat[T, H_idx]),
// buf2: idx_k_cache (bfloat[kv_max, dim]), buf3: scores (float[T, stride_kv])
// u0=T, u1=start_pos, u2=H_idx, u3=dim, u4=stride_kv, u5=w_scale_bits
// grid = ((start_pos + T + 7)/8, T, 1), tg = (256, 1, 1)
kernel void nc_dsa_indexer_scores(
    const device bfloat *idx_q [[buffer(0)]],
    const device bfloat *idx_w [[buffer(1)]],
    const device bfloat *idx_k_cache [[buffer(2)]],
    device float *scores [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint H_idx = p.u[2];
    uint dim = p.u[3];
    uint stride_kv = p.u[4];
    float w_scale = as_type<float>(p.u[5]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint s = tgp.x * 8u + sg;
    uint t = tgp.y;
    uint causal_len = start_pos + t + 1u;
    if (t >= T || s >= stride_kv) return;
    if (s >= causal_len) {
        if (lane == 0u) scores[ulong(t) * stride_kv + s] = -INFINITY;
        return;
    }

    const device bfloat *kr = idx_k_cache + ulong(s) * dim;
    const device bfloat *qb = idx_q + ulong(t) * H_idx * dim;
    const device bfloat *wb = idx_w + ulong(t) * H_idx;
    uint chunks = (dim + 31u) >> 5u;

    float k_reg[8];
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        k_reg[c] = (d < dim) ? float(kr[d]) : 0.0f;
    }

    float total = 0.0f;
    for (uint h = 0u; h < H_idx; ++h) {
        const device bfloat *qh = qb + ulong(h) * dim;
        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float qv = (d < dim) ? float(qh[d]) : 0.0f;
            dot = fma(qv, k_reg[c], dot);
        }
        dot = simd_sum(dot);
        float w = float(wb[h]) * w_scale;
        if (dot > 0.0f) total = fma(w, dot, total);
    }
    if (lane == 0u) scores[ulong(t) * stride_kv + s] = total;
}

// ---- 11. Exact 4-Pass 8-Bit Radix Top-K Selector ----
// buf0: scores (float[T, stride_kv]), buf1: topk_idxs (int[T, topk])
// u0=T, u1=start_pos, u2=topk, u3=stride_kv
// grid = (T, 1, 1), tg = (256, 1, 1)
inline uint f32_to_sortable(float v) {
    if (isnan(v)) v = -INFINITY;
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void nc_dsa_topk(
    const device float *scores [[buffer(0)]],
    device int *topk_idxs [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint topk = p.u[2];
    uint stride_kv = p.u[3];
    if (t >= T) return;

    uint kv_len = start_pos + t + 1u;
    device int *dst = topk_idxs + ulong(t) * topk;
    if (kv_len <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            dst[i] = (i < kv_len) ? int(i) : -1;
        }
        return;
    }

    const device float *row = scores + ulong(t) * stride_kv;
    threadgroup atomic_uint hist[256];
    threadgroup uint pivot_shared;
    threadgroup uint rem_shared;
    threadgroup atomic_uint emit_cnt;

    if (tid == 0u) {
        pivot_shared = 0u;
        rem_shared = topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint shift = 24u - pass * 8u;
        uint cur_prefix = pivot_shared;
        uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));

        for (uint s = tid; s < kv_len; s += 256u) {
            uint sv = f32_to_sortable(row[s]);
            if ((sv & mask) == cur_prefix) {
                uint bucket = (sv >> shift) & 255u;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = rem_shared;
            uint win = 0u;
            for (int b = 255; b >= 0; --b) {
                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (rem <= cnt) {
                    win = uint(b);
                    break;
                }
                rem -= cnt;
            }
            pivot_shared = cur_prefix | (win << shift);
            rem_shared = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint pivot = pivot_shared;
    if (tid == 0u) atomic_store_explicit(&emit_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < kv_len; s += 256u) {
        uint sv = f32_to_sortable(row[s]);
        if (sv > pivot) {
            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
            if (pos < topk) dst[pos] = int(s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < kv_len; s += 256u) {
        if (atomic_load_explicit(&emit_cnt, memory_order_relaxed) >= topk) break;
        uint sv = f32_to_sortable(row[s]);
        if (sv == pivot) {
            uint pos = atomic_fetch_add_explicit(&emit_cnt, 1u, memory_order_relaxed);
            if (pos < topk) dst[pos] = int(s);
        }
    }
}

// ---- 12. DSA NoPE MQA Attention (Causal & Sparse Top-K, 4-Split Online Softmax) ----
// buf0: q (bfloat[T, H_q, head_dim]), buf1: k_cache (bfloat[kv_max, head_dim]),
// buf2: v_cache (bfloat[kv_max, head_dim]), buf3: topk_idxs (int[T, topk]), buf4: out (bfloat[T, H_q, head_dim])
// u0=T, u1=start_pos, u2=H_q, u3=head_dim, u4=topk, u5=scale_bits
// grid = (H_q, T, 1), tg = (128, 1, 1)
kernel void nc_dsa_mqa_attn(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_cache [[buffer(1)]],
    const device bfloat *v_cache [[buffer(2)]],
    const device int *topk_idxs [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint start_pos = p.u[1];
    uint H_q = p.u[2];
    uint head_dim = p.u[3];
    uint topk = p.u[4];
    float scale = as_type<float>(p.u[5]);

    uint h = tgp.x;
    uint t = tgp.y;
    if (h >= H_q || t >= T) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint kv_len = start_pos + t + 1u;
    bool sparse = (kv_len > topk);
    uint n_keys = sparse ? topk : kv_len;

    const device bfloat *qr = q + (ulong(t) * H_q + h) * head_dim;
    const device int *trow = sparse ? (topk_idxs + ulong(t) * topk) : nullptr;
    uint chunks = (head_dim + 31u) >> 5u;

    float q_reg[8];
    float o_reg[8];
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        q_reg[c] = (d < head_dim) ? float(qr[d]) : 0.0f;
        o_reg[c] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint i = sg; i < n_keys; i += 4u) {
        int pos = sparse ? trow[i] : int(i);
        if (pos < 0 || uint(pos) >= kv_len) continue;
        const device bfloat *kr = k_cache + ulong(pos) * head_dim;
        const device bfloat *vr = v_cache + ulong(pos) * head_dim;

        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float kv = (d < head_dim) ? float(kr[d]) : 0.0f;
            dot = fma(q_reg[c], kv, dot);
        }
        dot = simd_sum(dot) * scale;

        float new_m = max(m_val, dot);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float p_val = exp(dot - new_m);
        l_val = fma(alpha, l_val, p_val);
        m_val = new_m;

        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            float vv = (d < head_dim) ? float(vr[d]) : 0.0f;
            o_reg[c] = fma(alpha, o_reg[c], p_val * vv);
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4][256];
    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < head_dim) tg_o[sg][d] = o_reg[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - m_all) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - m_all) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - m_all) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - m_all) : 0.0f;
        float l_all = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        device bfloat *dst = out + (ulong(t) * H_q + h) * head_dim;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < head_dim) {
                float acc = tg_o[0][d] * w0 + tg_o[1][d] * w1 + tg_o[2][d] * w2 + tg_o[3][d] * w3;
                dst[d] = bfloat(acc * inv_l);
            }
        }
    }
}

// ---- 13. MoE Router Top-K (Normalized Sigmoid + Score/Logit Bias) ----
// buf0: logits (float[T, E]), buf1: bias (float[E]), buf2: topk_ids (int[T, topk]), buf3: topk_weights (float[T, topk])
// u0=T, u1=E, u2=topk, u3=routed_scale_bits, u4=bias_on_logits
// grid = (T, 1, 1), tg = (32, 1, 1)
kernel void nc_moe_router_topk(
    const device float *logits [[buffer(0)]],
    const device ushort *bias_u16 [[buffer(1)]],
    device int *topk_ids [[buffer(2)]],
    device float *topk_weights [[buffer(3)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint E = p.u[1];
    uint topk = p.u[2];
    float routed_scale = as_type<float>(p.u[3]);
    bool bias_on_logits = (p.u[4] != 0u);
    if (t >= T) return;

    const device float *lrow = logits + ulong(t) * E;
    threadgroup float s_prob[1024];
    threadgroup float s_key[1024];
    for (uint e = lane; e < E; e += 32u) {
        float lg = lrow[e];
        float pr = 1.0f / (1.0f + exp(-lg));
        float bv = as_type<float>(uint(bias_u16[2u * e]) | (uint(bias_u16[2u * e + 1u]) << 16u));
        s_prob[e] = pr;
        s_key[e] = (bias_on_logits ? lg : pr) + bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    float picked_w[16];
    int picked_id[16];
    for (uint k = 0u; k < topk; ++k) {
        float best_k = -INFINITY;
        uint best_e = E;
        for (uint e = lane; e < E; e += 32u) {
            float kv = s_key[e];
            if (kv > best_k || (kv == best_k && e < best_e)) {
                best_k = kv;
                best_e = e;
            }
        }
        float g_max = simd_max(best_k);
        uint cand_e = (best_k == g_max) ? best_e : E;
        uint win_e = simd_min(cand_e);
        if (lane == 0u) {
            picked_id[k] = int(win_e);
            float pw = s_prob[win_e];
            picked_w[k] = pw;
            w_sum += pw;
            s_key[win_e] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float norm = routed_scale / (w_sum + 1e-20f);
        device int *id_out = topk_ids + ulong(t) * topk;
        device float *w_out = topk_weights + ulong(t) * topk;
        for (uint k = 0u; k < topk; ++k) {
            id_out[k] = picked_id[k];
            w_out[k] = picked_w[k] * norm;
        }
    }
}

// ---- 14a. Routed MXFP4 Expert W1 + Clamped ReLU2 (4 rows/simdgroup, 32 rows/TG sharing sx) ----
// buf0..buf3: shard0..shard3, buf4: latent_x (bfloat[T, K]),
// buf5: topk_ids (int[T, topk]), buf6: expert_table (NCExpertEntry[E]), buf7: out (bfloat[T*topk, N])
// u0=T, u1=topk, u2=N(inter), u3=K(latent_dim), u4=clamp_bits
// grid = ((N + 31)/32, topk, T), tg = (256, 1, 1)
kernel void nc_mxfp4_moe_w1_relu2(
    const device uchar *s0 [[buffer(0)]],
    const device uchar *s1 [[buffer(1)]],
    const device uchar *s2 [[buffer(2)]],
    const device uchar *s3 [[buffer(3)]],
    const device bfloat *latent_x [[buffer(4)]],
    const device int *topk_ids [[buffer(5)]],
    const device NCExpertEntry *table [[buffer(6)]],
    device bfloat *out [[buffer(7)]],
    constant NCParams &p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];
    float clamp_scale = as_type<float>(p.u[4]);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row0 = tgp.x * 32u + sg * 4u;
    uint k_slot = tgp.y;
    uint t = tgp.z;
    if (t >= T || k_slot >= topk) return;

    threadgroup float sx[2048];
    const device bfloat *x_src = latent_x + ulong(t) * K;
    for (uint i = tid; i < K; i += 256u) {
        sx[i] = float(x_src[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0 >= N) return;
    int eid = topk_ids[ulong(t) * topk + k_slot];
    if (eid < 0) return;

    NCExpertEntry ent = table[eid];
    const device uchar *base = (ent.w1_shard == 0u) ? s0 :
                               (ent.w1_shard == 1u) ? s1 :
                               (ent.w1_shard == 2u) ? s2 : s3;
    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    uint r_lim = min(4u, N - row0);

    if ((((ulong)(base + ent.w1_off)) & 1ul) == 0ul && ((K2 & 1u) == 0u)) {
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = base + ent.w1_off + ulong(row) * K2;
            const device uchar *sc_row = base + ent.w1_scale_off + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device ushort *p8 = reinterpret_cast<const device ushort *>(w_row + ulong(blk) * 16u);
                threadgroup float4 *xb4 = reinterpret_cast<threadgroup float4 *>(sx + blk * 32u);
                float bsum = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    ushort u = p8[j];
                    float4 wv = float4(E2M1_TABLE[u & 0xFu], E2M1_TABLE[(u >> 4u) & 0xFu],
                                       E2M1_TABLE[(u >> 8u) & 0xFu], E2M1_TABLE[u >> 12u]);
                    bsum += dot(wv, xb4[j]);
                }
                acc = fma(sc, bsum, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    } else {
        for (uint dr = 0u; dr < r_lim; ++dr) {
            uint row = row0 + dr;
            const device uchar *w_row = base + ent.w1_off + ulong(row) * K2;
            const device uchar *sc_row = base + ent.w1_scale_off + ulong(row) * n_blocks;
            float acc = 0.0f;
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                threadgroup float *xb = sx + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], xb[2u * j], bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], xb[2u * j + 1u], bsum);
                }
                acc = fma(sc, bsum, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[(ulong(t) * topk + k_slot) * N + row] = bfloat(clamped_relu2_bf16(acc, clamp_scale));
            }
        }
    }
}

// ---- 14b. Routed MXFP4 Expert W2 + Weighted Accumulate Across All Top-K ----
// buf0..buf3: shard0..shard3, buf4: mid_x (bfloat[T*topk, K]),
// buf5: topk_ids (int[T, topk]), buf6: topk_weights (float[T, topk]),
// buf7: expert_table (NCExpertEntry[E]), buf8: out (bfloat[T, N])
// u0=T, u1=topk, u2=N(latent_dim), u3=K(inter)
// grid = ((N + 3)/4, T, 1), tg = (128, 1, 1)
kernel void nc_mxfp4_moe_w2_accum(
    const device uchar *s0 [[buffer(0)]],
    const device uchar *s1 [[buffer(1)]],
    const device uchar *s2 [[buffer(2)]],
    const device uchar *s3 [[buffer(3)]],
    const device bfloat *mid_x [[buffer(4)]],
    const device int *topk_ids [[buffer(5)]],
    const device float *topk_weights [[buffer(6)]],
    const device NCExpertEntry *table [[buffer(7)]],
    device bfloat *out [[buffer(8)]],
    constant NCParams &p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint topk = p.u[1];
    uint N = p.u[2];
    uint K = p.u[3];

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tgp.x * 4u + sg;
    uint t = tgp.y;
    if (t >= T || row >= N) return;

    uint K2 = K >> 1u;
    uint n_blocks = K >> 5u;
    float total = 0.0f;

    for (uint k_slot = 0u; k_slot < topk; ++k_slot) {
        int eid = topk_ids[ulong(t) * topk + k_slot];
        if (eid < 0) continue;
        float rw = topk_weights[ulong(t) * topk + k_slot];
        NCExpertEntry ent = table[eid];
        const device uchar *base = (ent.w2_shard == 0u) ? s0 :
                                   (ent.w2_shard == 1u) ? s1 :
                                   (ent.w2_shard == 2u) ? s2 : s3;
        const device uchar *w_row = base + ent.w2_off + ulong(row) * K2;
        const device uchar *sc_row = base + ent.w2_scale_off + ulong(row) * n_blocks;
        const device bfloat *xk = mid_x + (ulong(t) * topk + k_slot) * K;

        float e_acc = 0.0f;
        if ((((ulong)w_row) & 1ul) == 0ul && (((ulong)xk) & 7ul) == 0ul) {
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device ushort *p8 = reinterpret_cast<const device ushort *>(w_row + ulong(blk) * 16u);
                const device bfloat4 *xb4 = reinterpret_cast<const device bfloat4 *>(xk + blk * 32u);
                float bsum = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    ushort u = p8[j];
                    float4 wv = float4(E2M1_TABLE[u & 0xFu], E2M1_TABLE[(u >> 4u) & 0xFu],
                                       E2M1_TABLE[(u >> 8u) & 0xFu], E2M1_TABLE[u >> 12u]);
                    bsum += dot(wv, float4(xb4[j]));
                }
                e_acc = fma(sc, bsum, e_acc);
            }
        } else {
            for (uint blk = lane; blk < n_blocks; blk += 32u) {
                float sc = e8m0_to_f32(sc_row[blk]);
                const device uchar *p16 = w_row + ulong(blk) * 16u;
                const device bfloat *xb = xk + blk * 32u;
                float bsum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte_v = p16[j];
                    float2 xv = float2(float(xb[2u * j]), float(xb[2u * j + 1u]));
                    bsum = fma(E2M1_TABLE[byte_v & 0xFu], xv.x, bsum);
                    bsum = fma(E2M1_TABLE[byte_v >> 4u], xv.y, bsum);
                }
                e_acc = fma(sc, bsum, e_acc);
            }
        }
        e_acc = simd_sum(e_acc);
        if (lane == 0u) total = fma(rw, e_acc, total);
    }

    if (lane == 0u) {
        out[ulong(t) * N + row] = bfloat(total);
    }
}

// ---- 15. Optional GPU Argmax (for batched verify steps or CPU bypass) ----
// buf0: logits (float[T, V]), buf1: out_tokens (int[T])
// u0=T, u1=V
// grid = (T, 1, 1), tg = (256, 1, 1)
kernel void nc_argmax_f32(
    const device float *logits [[buffer(0)]],
    device int *out_tokens [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = p.u[0];
    uint V = p.u[1];
    if (t >= T) return;

    const device float *row = logits + ulong(t) * V;
    float best_v = -INFINITY;
    uint best_i = V;
    for (uint i = tid; i < V; i += 256u) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint cand = (best_v == sg_max) ? best_i : V;
    uint sg_idx = simd_min(cand);
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float lv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint li = (lane < 8u) ? s_i[lane] : V;
        float gmax = simd_max(lv);
        uint gcand = (lv == gmax) ? li : V;
        uint gidx = simd_min(gcand);
        if (lane == 0u) out_tokens[t] = int(gidx);
    }
}

// ---- 16. GPU MTP Pipeline Chaining Helpers ----
// buf0: src (bfloat), buf1: dst (bfloat); u0=src_row, u1=dst_row, u2=dim
kernel void nc_copy_bf16_row(
    const device bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant NCParams &p [[buffer(11)]],
    uint d [[thread_position_in_grid]])
{
    uint dim = p.u[2];
    if (d >= dim) return;
    dst[ulong(p.u[1]) * dim + d] = src[ulong(p.u[0]) * dim + d];
}

// buf0: argmax_buf (int), buf1: tok_buf_a (int), buf2: tok_buf_b (int); u0=dst_slot
kernel void nc_store_token_from_argmax(
    const device int *argmax_buf [[buffer(0)]],
    device int *tok_a [[buffer(1)]],
    device int *tok_b [[buffer(2)]],
    constant NCParams &p [[buffer(11)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        int tok = argmax_buf[0];
        tok_a[p.u[0]] = tok;
        tok_b[p.u[0]] = tok;
    }
}
