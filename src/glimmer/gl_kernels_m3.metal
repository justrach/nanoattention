// Pure MSL 3.2 kernels for Muse-Glimmer-1.5-30B (zero MPP / metal_tensor).
// Params bound by FireLang runtime at [[buffer(11)]]: struct GLParams { uint u[16]; }.
#include <metal_stdlib>
using namespace metal;

struct GLParams {
    uint u[16];
};

inline float gl_bf16_bits_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline ushort gl_f32_to_bf16_bits(float v) {
    uint x = as_type<uint>(v);
    if ((x & 0x7fffffffu) > 0x7f800000u) return ushort((x >> 16u) | 0x0040u);
    uint round = 0x7fffu + ((x >> 16u) & 1u);
    return ushort((x + round) >> 16u);
}

inline float gl_bf16_rne(float v) {
    return as_type<float>(uint(gl_f32_to_bf16_bits(v)) << 16u);
}

inline float gl_ld_bf16_u(const device uchar *p, ulong byte_off) {
    ushort b = ushort(p[byte_off]) | (ushort(p[byte_off + 1ul]) << 8u);
    return gl_bf16_bits_to_f32(b);
}

inline float gl_ld_bf16_al2(const device uchar *p, ulong byte_off) {
    return gl_bf16_bits_to_f32(*reinterpret_cast<const device ushort *>(p + byte_off));
}

inline uint gl_ld_u32_u(const device uchar *p, ulong byte_off) {
    return uint(p[byte_off]) | (uint(p[byte_off + 1ul]) << 8u) |
           (uint(p[byte_off + 2ul]) << 16u) | (uint(p[byte_off + 3ul]) << 24u);
}

inline uint4 gl_ld_u4_al8(const device uchar *wb, ulong off) {
    uint2 lo = *reinterpret_cast<const device uint2 *>(wb + off);
    uint2 hi = *reinterpret_cast<const device uint2 *>(wb + off + 8ul);
    return uint4(lo, hi);
}

inline uint4 gl_ld_u4_u(const device uchar *wb, ulong off) {
    return uint4(
        gl_ld_u32_u(wb, off + 0ul),
        gl_ld_u32_u(wb, off + 4ul),
        gl_ld_u32_u(wb, off + 8ul),
        gl_ld_u32_u(wb, off + 12ul));
}

inline float gl_q4_dot8(uint vw, float4 x0, float4 x1) {
    const float4 w0 = float4(
        float(vw & 0xfu), float((vw >> 4u) & 0xfu),
        float((vw >> 8u) & 0xfu), float((vw >> 12u) & 0xfu));
    const float4 w1 = float4(
        float((vw >> 16u) & 0xfu), float((vw >> 20u) & 0xfu),
        float((vw >> 24u) & 0xfu), float((vw >> 28u) & 0xfu));
    return dot(w0, x0) + dot(w1, x1);
}

inline float gl_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float gl_silu(float x) {
    return x * gl_sigmoid(x);
}

// Utility: copy raw bytes (u0=len_lo, u1=len_hi).
kernel void gl_copy_bytes(
    const device uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    ulong n = ulong(p.u[0]) | (ulong(p.u[1]) << 32u);
    ulong base = ulong(gid) * 16ul;
    if (base >= n) return;
    if (base + 16ul <= n && (((ulong)src & 15ul) == 0ul) && (((ulong)dst & 15ul) == 0ul)) {
        *reinterpret_cast<device uint4 *>(dst + base) = *reinterpret_cast<const device uint4 *>(src + base);
    } else {
        for (ulong i = 0ul; i < 16ul && base + i < n; ++i) {
            dst[base + i] = src[base + i];
        }
    }
}

// Utility: convert FP32 [T, K] -> tight BF16 [T, K] (u0=total_elems).
kernel void gl_f32_to_bf16(
    const device float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.u[0];
    uint base = gid * 4u;
    if (base >= total) return;
    if (base + 4u <= total) {
        float4 v = *reinterpret_cast<const device float4 *>(src + base);
        ushort4 b = ushort4(
            gl_f32_to_bf16_bits(v.x),
            gl_f32_to_bf16_bits(v.y),
            gl_f32_to_bf16_bits(v.z),
            gl_f32_to_bf16_bits(v.w));
        *reinterpret_cast<device ushort4 *>(dst + base) = b;
    } else {
        for (uint i = 0u; i < 4u && base + i < total; ++i) {
            dst[base + i] = gl_f32_to_bf16_bits(src[base + i]);
        }
    }
}

// Utility: copy target layer hidden rows into DFlash2 capture buffer.
// buf0: hidden [T, H], buf1: capture [capT, nCap * H]
// u0=T, u1=H, u2=nCap, u3=cap_idx, u4=row0, u5=dst_row0
kernel void gl_capture_rows(
    const device float *hidden [[buffer(0)]],
    device float *cap [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint rows = p.u[0];
    uint H = p.u[1];
    uint nCap = p.u[2];
    uint cidx = p.u[3];
    uint row0 = p.u[4];
    uint dst0 = p.u[5];
    uint total = rows * (H >> 2u);
    if (gid >= total) return;
    uint H4 = H >> 2u;
    uint r = gid / H4;
    uint c4 = gid % H4;
    const device float4 *sp = reinterpret_cast<const device float4 *>(hidden + ulong(row0 + r) * H);
    device float4 *dp = reinterpret_cast<device float4 *>(cap + ulong(dst0 + r) * ulong(nCap) * H + ulong(cidx) * H);
    dp[c4] = sp[c4];
}

// Q4 g=64 embedding lookup + optional scale-free embed_norm (RMSNormNoScale).
// buf0: tokens[T] (u32), buf1: W, buf2: S, buf3: B, buf4: out[T, H] (f32)
// u0=T, u1=H, u2=eps_bits, u3=do_norm(1 for target, 0 for draft raw embed), u4=vocab
// Dispatch: T threadgroups of 256 threads.
kernel void gl_embed_q4_norm(
    const device uint *tokens [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0];
    uint H = p.u[1];
    float eps = as_type<float>(p.u[2]);
    bool do_norm = (p.u[3] != 0u);
    uint vocab = p.u[4];
    if (tgid >= T) return;

    uint tok = tokens[tgid];
    if (tok >= vocab) tok = 0u;
    ulong rb = ulong(H >> 1u);
    ulong ng = ulong(H >> 6u);
    const device uchar *wrow = wb + ulong(tok) * rb;
    const device uchar *srow = sb + ulong(tok) * ng * 2ul;
    const device uchar *brow = bb + ulong(tok) * ng * 2ul;
    device float *dst = out + ulong(tgid) * H;
    bool al2 = (((ulong)srow & 1ul) == 0ul) && (((ulong)brow & 1ul) == 0ul);

    float ss = 0.0f;
    for (uint k = lid; k < H; k += 256u) {
        uchar byte = wrow[k >> 1u];
        uint q = ((k & 1u) == 0u) ? (byte & 0xfu) : (byte >> 4u);
        ulong g2 = ulong(k >> 6u) * 2ul;
        float sw = al2 ? gl_ld_bf16_al2(srow, g2) : gl_ld_bf16_u(srow, g2);
        float bw = al2 ? gl_ld_bf16_al2(brow, g2) : gl_ld_bf16_u(brow, g2);
        float v = fma(float(q), sw, bw);
        dst[k] = v;
        ss = fma(v, v, ss);
    }
    if (!do_norm) return;

    threadgroup float partial[9];
    ss = simd_sum(ss);
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) partial[8] = metal::precise::rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[8];
    for (uint k = lid; k < H; k += 256u) {
        dst[k] *= inv;
    }
}

// Replace <|patch|> rows in post-embed_norm hidden[T, H] with image features.
// buf0: tokens[T] (u32), buf1: feats[nVis, H] (f32), buf2: hidden[T, H] (f32)
// u0=T, u1=H, u2=image_tok_id, u3=nVis
// Dispatch: T threadgroups of 256 threads.
kernel void gl_scatter_feats(
    const device uint *tokens [[buffer(0)]],
    const device float *feats [[buffer(1)]],
    device float *hidden [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    uint T = p.u[0];
    uint H = p.u[1];
    uint img_id = p.u[2];
    uint nVis = p.u[3];
    if (tgid >= T || tokens[tgid] != img_id) return;
    // Count how many img_id appear before tgid.
    uint idx = 0u;
    for (uint i = 0u; i < tgid; ++i) {
        if (tokens[i] == img_id) ++idx;
    }
    if (idx >= nVis) return;
    const device float *src = feats + ulong(idx) * H;
    device float *dst = hidden + ulong(tgid) * H;
    for (uint c = lid; c < H; c += 256u) {
        dst[c] = src[c];
    }
}

// Wide register-cached RMSNorm (group=1024, up to n<=8192 in registers).
// buf0: x[T, N], buf1: w[N] (bf16, ignored if has_w==0), buf2: y[T, N]
// u0=T, u1=N, u2=eps_bits, u3=flags(bit0=has_w, bit1=add_one, bit2=round_out)
// Dispatch: T threadgroups of 1024 threads.
kernel void gl_rmsnorm_wide(
    const device float *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0];
    uint N = p.u[1];
    float eps = as_type<float>(p.u[2]);
    uint flags = p.u[3];
    if (tgid >= T) return;

    bool has_w = (flags & 1u) != 0u;
    bool add_one = (flags & 2u) != 0u;
    bool round_out = (flags & 4u) != 0u;
    bool w_al2 = (((ulong)w & 1ul) == 0ul);
    const device float4 *xp = reinterpret_cast<const device float4 *>(x + ulong(tgid) * N);
    device float4 *yp = reinterpret_cast<device float4 *>(y + ulong(tgid) * N);
    uint n4 = N >> 2u;
    threadgroup float partial[33];

    if (n4 <= 2048u) {
        float4 v0 = (lid < n4) ? xp[lid] : float4(0.0f);
        uint i1 = lid + 1024u;
        float4 v1 = (i1 < n4) ? xp[i1] : float4(0.0f);
        float acc = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) partial[simd] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float tot = simd_sum(partial[lane]);
            if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(N) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = partial[32];
        if (lid < n4) {
            float4 outv = v0 * inv;
            if (has_w) {
                ulong bo = ulong(lid) * 8ul;
                float4 wv = w_al2
                    ? float4(gl_ld_bf16_al2(w, bo), gl_ld_bf16_al2(w, bo + 2ul), gl_ld_bf16_al2(w, bo + 4ul), gl_ld_bf16_al2(w, bo + 6ul))
                    : float4(gl_ld_bf16_u(w, bo), gl_ld_bf16_u(w, bo + 2ul), gl_ld_bf16_u(w, bo + 4ul), gl_ld_bf16_u(w, bo + 6ul));
                if (add_one) wv += float4(1.0f);
                outv *= wv;
            }
            if (round_out) outv = float4(gl_bf16_rne(outv.x), gl_bf16_rne(outv.y), gl_bf16_rne(outv.z), gl_bf16_rne(outv.w));
            yp[lid] = outv;
        }
        if (i1 < n4) {
            float4 outv = v1 * inv;
            if (has_w) {
                ulong bo = ulong(i1) * 8ul;
                float4 wv = w_al2
                    ? float4(gl_ld_bf16_al2(w, bo), gl_ld_bf16_al2(w, bo + 2ul), gl_ld_bf16_al2(w, bo + 4ul), gl_ld_bf16_al2(w, bo + 6ul))
                    : float4(gl_ld_bf16_u(w, bo), gl_ld_bf16_u(w, bo + 2ul), gl_ld_bf16_u(w, bo + 4ul), gl_ld_bf16_u(w, bo + 6ul));
                if (add_one) wv += float4(1.0f);
                outv *= wv;
            }
            if (round_out) outv = float4(gl_bf16_rne(outv.x), gl_bf16_rne(outv.y), gl_bf16_rne(outv.z), gl_bf16_rne(outv.w));
            yp[i1] = outv;
        }
        return;
    }

    float acc = 0.0f;
    for (uint i = lid; i < n4; i += 1024u) {
        float4 xv = xp[i];
        acc += dot(xv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(N) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[32];
    for (uint i = lid; i < n4; i += 1024u) {
        float4 outv = xp[i] * inv;
        if (has_w) {
            ulong bo = ulong(i) * 8ul;
            float4 wv = w_al2
                ? float4(gl_ld_bf16_al2(w, bo), gl_ld_bf16_al2(w, bo + 2ul), gl_ld_bf16_al2(w, bo + 4ul), gl_ld_bf16_al2(w, bo + 6ul))
                : float4(gl_ld_bf16_u(w, bo), gl_ld_bf16_u(w, bo + 2ul), gl_ld_bf16_u(w, bo + 4ul), gl_ld_bf16_u(w, bo + 6ul));
            if (add_one) wv += float4(1.0f);
            outv *= wv;
        }
        if (round_out) outv = float4(gl_bf16_rne(outv.x), gl_bf16_rne(outv.y), gl_bf16_rne(outv.z), gl_bf16_rne(outv.w));
        yp[i] = outv;
    }
}

// Fused residual post_norm + residual add + next pre_norm (group=1024).
// Computes:
//   res[r] = x[r] + rmsnorm(branch[r], post_w, post_eps, add_one=true)
//   if has_next: norm_out[r] = rmsnorm(res[r], next_w, next_eps, next_add_one)
// buf0: x (in/out), buf1: branch, buf2: post_w (bf16), buf3: next_w (bf16), buf4: norm_out
// u0=T, u1=N, u2=post_eps_bits, u3=next_eps_bits, u4=next_flags(bit0=do_next, bit1=next_add_one)
// Dispatch: T threadgroups of 1024 threads.
kernel void gl_post_norm_add_pre_norm_wide(
    device float *x [[buffer(0)]],
    const device float *branch [[buffer(1)]],
    const device uchar *post_w [[buffer(2)]],
    const device uchar *next_w [[buffer(3)]],
    device float *norm_out [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0];
    uint N = p.u[1];
    float post_eps = as_type<float>(p.u[2]);
    float next_eps = as_type<float>(p.u[3]);
    uint nflags = p.u[4];
    bool do_next = (nflags & 1u) != 0u;
    bool next_add_one = (nflags & 2u) != 0u;
    if (tgid >= T) return;

    const device float4 *bp = reinterpret_cast<const device float4 *>(branch + ulong(tgid) * N);
    device float4 *xp = reinterpret_cast<device float4 *>(x + ulong(tgid) * N);
    device float4 *np = reinterpret_cast<device float4 *>(norm_out + ulong(tgid) * N);
    uint n4 = N >> 2u;
    uint i1 = lid + 1024u;
    threadgroup float partial[33];

    float4 b0 = (lid < n4) ? bp[lid] : float4(0.0f);
    float4 b1 = (i1 < n4) ? bp[i1] : float4(0.0f);
    float ss_b = simd_sum(dot(b0, b0) + dot(b1, b1));
    if (lane == 0u) partial[simd] = ss_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(N) + post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_b = partial[32];

    bool pw_al2 = (((ulong)post_w & 1ul) == 0ul);
    float4 r0 = float4(0.0f), r1 = float4(0.0f);
    if (lid < n4) {
        ulong bo = ulong(lid) * 8ul;
        float4 pw = pw_al2
            ? float4(gl_ld_bf16_al2(post_w, bo), gl_ld_bf16_al2(post_w, bo + 2ul), gl_ld_bf16_al2(post_w, bo + 4ul), gl_ld_bf16_al2(post_w, bo + 6ul))
            : float4(gl_ld_bf16_u(post_w, bo), gl_ld_bf16_u(post_w, bo + 2ul), gl_ld_bf16_u(post_w, bo + 4ul), gl_ld_bf16_u(post_w, bo + 6ul));
        r0 = xp[lid] + (b0 * inv_b) * (pw + float4(1.0f));
        xp[lid] = r0;
    }
    if (i1 < n4) {
        ulong bo = ulong(i1) * 8ul;
        float4 pw = pw_al2
            ? float4(gl_ld_bf16_al2(post_w, bo), gl_ld_bf16_al2(post_w, bo + 2ul), gl_ld_bf16_al2(post_w, bo + 4ul), gl_ld_bf16_al2(post_w, bo + 6ul))
            : float4(gl_ld_bf16_u(post_w, bo), gl_ld_bf16_u(post_w, bo + 2ul), gl_ld_bf16_u(post_w, bo + 4ul), gl_ld_bf16_u(post_w, bo + 6ul));
        r1 = xp[i1] + (b1 * inv_b) * (pw + float4(1.0f));
        xp[i1] = r1;
    }
    if (!do_next) return;

    float ss_r = simd_sum(dot(r0, r0) + dot(r1, r1));
    if (lane == 0u) partial[simd] = ss_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(N) + next_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = partial[32];
    bool nw_al2 = (((ulong)next_w & 1ul) == 0ul);
    if (lid < n4) {
        ulong bo = ulong(lid) * 8ul;
        float4 nw = nw_al2
            ? float4(gl_ld_bf16_al2(next_w, bo), gl_ld_bf16_al2(next_w, bo + 2ul), gl_ld_bf16_al2(next_w, bo + 4ul), gl_ld_bf16_al2(next_w, bo + 6ul))
            : float4(gl_ld_bf16_u(next_w, bo), gl_ld_bf16_u(next_w, bo + 2ul), gl_ld_bf16_u(next_w, bo + 4ul), gl_ld_bf16_u(next_w, bo + 6ul));
        if (next_add_one) nw += float4(1.0f);
        np[lid] = (r0 * inv_r) * nw;
    }
    if (i1 < n4) {
        ulong bo = ulong(i1) * 8ul;
        float4 nw = nw_al2
            ? float4(gl_ld_bf16_al2(next_w, bo), gl_ld_bf16_al2(next_w, bo + 2ul), gl_ld_bf16_al2(next_w, bo + 4ul), gl_ld_bf16_al2(next_w, bo + 6ul))
            : float4(gl_ld_bf16_u(next_w, bo), gl_ld_bf16_u(next_w, bo + 2ul), gl_ld_bf16_u(next_w, bo + 4ul), gl_ld_bf16_u(next_w, bo + 6ul));
        if (next_add_one) nw += float4(1.0f);
        np[i1] = (r1 * inv_r) * nw;
    }
}

// Elementwise SiLU(gate) * up -> out.
// buf0: gate, buf1: up, buf2: out; u0=total_elems.
kernel void gl_swiglu_mul(
    const device float *gate [[buffer(0)]],
    const device float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.u[0];
    if (gid >= total) return;
    out[gid] = gl_silu(gate[gid]) * up[gid];
}

// ---- Q4 g=64 affine decode GEMVs (T=1) ----
template <uint R, bool AL8>
inline void gl_q4_gemv_core(
    const device uchar *wb,
    const device uchar *sb,
    const device uchar *bb,
    const device float *x_row,
    uint N,
    uint M,
    uint col0,
    uint lane,
    thread float *out_vals) {
    ulong rb = ulong(N >> 1u);
    ulong ng = ulong(N >> 6u);
    float acc[R];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < R; ++rr) acc[rr] = 0.0f;

    const device float4 *x4 = reinterpret_cast<const device float4 *>(x_row);
    for (uint k0 = lane * 32u; k0 < N; k0 += 1024u) {
        uint q4 = k0 >> 2u;
        float4 xv0 = x4[q4 + 0u], xv1 = x4[q4 + 1u], xv2 = x4[q4 + 2u], xv3 = x4[q4 + 3u];
        float4 xv4 = x4[q4 + 4u], xv5 = x4[q4 + 5u], xv6 = x4[q4 + 6u], xv7 = x4[q4 + 7u];
        float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        ulong g2 = ulong(k0 >> 6u) * 2ul;
        ulong kb = ulong(k0 >> 1u);

        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < R; ++rr) {
            uint col = col0 + rr;
            if (col < M) {
                ulong wr = ulong(col) * rb + kb;
                ulong sr = ulong(col) * ng * 2ul + g2;
                uint4 wv = AL8 ? gl_ld_u4_al8(wb, wr) : gl_ld_u4_u(wb, wr);
                float sw = AL8 ? gl_ld_bf16_al2(sb, sr) : gl_ld_bf16_u(sb, sr);
                float bw = AL8 ? gl_ld_bf16_al2(bb, sr) : gl_ld_bf16_u(bb, sr);
                float d = (gl_q4_dot8(wv.x, xv0, xv1) + gl_q4_dot8(wv.y, xv2, xv3)) +
                          (gl_q4_dot8(wv.z, xv4, xv5) + gl_q4_dot8(wv.w, xv6, xv7));
                acc[rr] = fma(sw, d, fma(bw, xsum, acc[rr]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < R; ++rr) out_vals[rr] = simd_sum(acc[rr]);
}

// buf0: x[K], buf1: W, buf2: S, buf3: B, buf4: y[M]; u0=M, u1=K
// Dispatch: ceil(M/2) threadgroups of 32 threads (or group=128 -> 4 SGs = 8 rows/TG).
kernel void gl_q4_gemv_r2_al8(
    const device float *x [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.u[0], K = p.u[1];
    uint col0 = (gid >> 5u) * 2u;
    if (col0 >= M) return;
    float out_vals[2];
    gl_q4_gemv_core<2u, true>(wb, sb, bb, x, K, M, col0, lane, out_vals);
    if (lane == 0u) {
        y[col0] = out_vals[0];
        if (col0 + 1u < M) y[col0 + 1u] = out_vals[1];
    }
}

kernel void gl_q4_gemv_r2_unaligned(
    const device float *x [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.u[0], K = p.u[1];
    uint col0 = (gid >> 5u) * 2u;
    if (col0 >= M) return;
    float out_vals[2];
    gl_q4_gemv_core<2u, false>(wb, sb, bb, x, K, M, col0, lane, out_vals);
    if (lane == 0u) {
        y[col0] = out_vals[0];
        if (col0 + 1u < M) y[col0 + 1u] = out_vals[1];
    }
}

// Fused gate + up + SiLU(gate)*up decode GEMV (T=1, 1 gate + 1 up = 2 rows/SG -> 1,154 GB/s).
// buf0: x[K], buf1: gateW, buf2: gateS, buf3: gateB, buf4: upW, buf5: upS, buf6: upB, buf7: y[M]
// u0=M, u1=K; Dispatch: ceil(M/4) TGs of 128 threads.
kernel void gl_q4_gate_up_swiglu_r1_al8(
    const device float *x [[buffer(0)]],
    const device uchar *gw [[buffer(1)]],
    const device uchar *gs [[buffer(2)]],
    const device uchar *gb [[buffer(3)]],
    const device uchar *uw [[buffer(4)]],
    const device uchar *us [[buffer(5)]],
    const device uchar *ub [[buffer(6)]],
    device float *y [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.u[0], K = p.u[1];
    uint col = gid >> 5u;
    if (col >= M) return;
    ulong rb = ulong(K >> 1u);
    ulong ng = ulong(K >> 6u);
    const device uchar *gwr = gw + ulong(col) * rb;
    const device uchar *gsr = gs + ulong(col) * ng * 2ul;
    const device uchar *gbr = gb + ulong(col) * ng * 2ul;
    const device uchar *uwr = uw + ulong(col) * rb;
    const device uchar *usr = us + ulong(col) * ng * 2ul;
    const device uchar *ubr = ub + ulong(col) * ng * 2ul;
    float gacc = 0.0f, uacc = 0.0f;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x);
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        uint q4 = k0 >> 2u;
        float4 xv0 = x4[q4 + 0u], xv1 = x4[q4 + 1u], xv2 = x4[q4 + 2u], xv3 = x4[q4 + 3u];
        float4 xv4 = x4[q4 + 4u], xv5 = x4[q4 + 5u], xv6 = x4[q4 + 6u], xv7 = x4[q4 + 7u];
        float4 xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        ulong g2 = ulong(k0 >> 6u) * 2ul;
        ulong kb = ulong(k0 >> 1u);
        uint4 gwv = gl_ld_u4_al8(gwr, kb);
        float gd = (gl_q4_dot8(gwv.x, xv0, xv1) + gl_q4_dot8(gwv.y, xv2, xv3)) +
                   (gl_q4_dot8(gwv.z, xv4, xv5) + gl_q4_dot8(gwv.w, xv6, xv7));
        gacc = fma(gl_ld_bf16_al2(gsr, g2), gd, fma(gl_ld_bf16_al2(gbr, g2), xsum, gacc));
        uint4 uwv = gl_ld_u4_al8(uwr, kb);
        float ud = (gl_q4_dot8(uwv.x, xv0, xv1) + gl_q4_dot8(uwv.y, xv2, xv3)) +
                   (gl_q4_dot8(uwv.z, xv4, xv5) + gl_q4_dot8(uwv.w, xv6, xv7));
        uacc = fma(gl_ld_bf16_al2(usr, g2), ud, fma(gl_ld_bf16_al2(ubr, g2), xsum, uacc));
    }
    float gtot = simd_sum(gacc);
    float utot = simd_sum(uacc);
    if (lane == 0u) {
        y[col] = gl_silu(gtot) * utot;
    }
}

// Pure MSL 3.2 multi-row Q4 g=64 affine GEMM fallback (--force-m3 or unaligned T>=2).
// Handles arbitrary byte alignment; processes 1 col per SG across up to 8 rows at a time.
// buf0: x[T, K], buf1: W, buf2: S, buf3: B, buf4: y[T, M]
// u0=T, u1=M, u2=K, u3=row0
// Dispatch: (ceil(M/4), ceil(min(T-row0, ...)/8)) or (ceil(M/4), ceil(T/8)) of 128 threads.
kernel void gl_q4_gemm_m3(
    const device float *x [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device uchar *sb [[buffer(2)]],
    const device uchar *bb [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], M = p.u[1], K = p.u[2], row0_base = p.u[3];
    uint col = tgid.x * 4u + simd;
    uint r0 = row0_base + tgid.y * 8u;
    if (col >= M || r0 >= T) return;
    uint cr = min(8u, T - r0);

    bool al4 = (((ulong)wb & 3ul) == 0ul) && (((ulong)sb & 1ul) == 0ul) && (((ulong)bb & 1ul) == 0ul);
    ulong rb = ulong(K >> 1u);
    ulong ng = ulong(K >> 6u);
    const device uchar *wrow = wb + ulong(col) * rb;
    const device uchar *srow = sb + ulong(col) * ng * 2ul;
    const device uchar *brow = bb + ulong(col) * ng * 2ul;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint g = lane; g < ng; g += 32u) {
        ulong g2 = ulong(g) * 2ul;
        float sw = al4 ? gl_ld_bf16_al2(srow, g2) : gl_ld_bf16_u(srow, g2);
        float bw = al4 ? gl_ld_bf16_al2(brow, g2) : gl_ld_bf16_u(brow, g2);
        ulong kb = ulong(g) * 32ul;
        uint w[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            w[i] = al4 ? *reinterpret_cast<const device uint *>(wrow + kb + i * 4ul)
                       : gl_ld_u32_u(wrow, kb + i * 4ul);
        }
        uint kbase = g << 6u;
        for (uint r = 0u; r < cr; ++r) {
            const device float4 *x4 = reinterpret_cast<const device float4 *>(x + ulong(r0 + r) * K + kbase);
            float d = 0.0f;
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                float4 a = x4[i * 2u + 0u];
                float4 b = x4[i * 2u + 1u];
                d += gl_q4_dot8(w[i], a, b);
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
            }
            acc[r] = fma(sw, d, fma(bw, xsum, acc[r]));
        }
    }
    for (uint r = 0u; r < cr; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0u) y[ulong(r0 + r) * M + col] = tot;
    }
}

// ---- Zero-TG fused scale-free Q/K RMSNorm + optional RoPE + BF16 KV slab store ----
// Single-stream (u6=0) or batched multi-slot (u6=1, reads slot_ids[buf5], slot_pos[buf6]).
// buf0: q[T, Hq*128], buf1: k[T, Hkv*128], buf2: v[T, Hkv*128], buf3: k_slab (bf16), buf4: v_slab (bf16),
// buf5: rope_inv[64] (f32), buf6: slot_ids[T] (u32), buf7: slot_pos[T] (u32)
// u0=T, u1=Hq, u2=Hkv, u3=pos_or_extra(prefix_len if cascade, K if batched_tree), u4=cap, u5=eps_bits,
// u6=flags(bit0=do_rope, bit1=batched, bit2=tree_mode, bit3=cascade, bit4=batched_tree),
// u7=layer_off_lo, u8=layer_off_hi (in bfloat elements into k_slab/v_slab)
// Dispatch: (T * (Hq + 2*Hkv) + 3) / 4 TGs of 128 threads (1 SG per (row, head_unit)).
kernel void gl_attn_prep_noscale(
    device float *q_buf [[buffer(0)]],
    device float *k_buf [[buffer(1)]],
    const device float *v_buf [[buffer(2)]],
    device ushort *k_slab [[buffer(3)]],
    device ushort *v_slab [[buffer(4)]],
    const device float *rope_inv [[buffer(5)]],
    const device uint *slot_ids [[buffer(6)]],
    const device uint *slot_pos [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0];
    uint Hq = p.u[1];
    uint Hkv = p.u[2];
    uint pos0 = p.u[3];
    uint cap = p.u[4];
    float eps = as_type<float>(p.u[5]);
    uint flags = p.u[6];
    bool do_rope = (flags & 1u) != 0u;
    bool batched = (flags & 2u) != 0u;
    bool tree_mode = (flags & 4u) != 0u;
    bool cascade = (flags & 8u) != 0u;
    bool batched_tree = (flags & 16u) != 0u;
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);

    uint units = Hq + 2u * Hkv;
    uint sg_id = gid >> 5u;
    uint r = sg_id / units;
    uint u = sg_id % units;
    if (r >= T) return;

    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    uint slot_idx = 0u, kv_pos = 0u, rpos = 0u;
    if (batched_tree) {
        uint K_ag = max(pos0, 1u);
        uint ab = r / K_ag;
        uint lr = r - ab * K_ag;
        uint bpos = slot_ids[ab];
        slot_idx = ab;
        uint abs_kv = bpos + lr;
        kv_pos = cascade ? (abs_kv - p.u[9]) : abs_kv;
        rpos = bpos + slot_pos[r];
    } else if (batched) {
        slot_idx = slot_ids[r];
        uint sp = slot_pos[r];
        kv_pos = cascade ? (sp - pos0) : sp;
        rpos = sp;
    } else {
        slot_idx = 0u;
        kv_pos = pos0 + r;
        rpos = tree_mode ? (pos0 + slot_pos[r]) : (pos0 + r);
    }
    ulong kv_stride = ulong(Hkv) * 128ul;
    ulong slot_base = layer_off + (ulong(slot_idx) * ulong(cap) + ulong(kv_pos % cap)) * kv_stride;

    if (u < Hq) {
        device float *qp = q_buf + ulong(r) * ulong(Hq) * 128ul + ulong(u) * 128ul;
        float a0 = qp[d0], a1 = qp[d1], b0 = qp[d2], b1 = qp[d3];
        float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (do_rope) {
            float pf = float(rpos);
            float th0 = pf * rope_inv[d0];
            float th1 = pf * rope_inv[d1];
            float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
            float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
            float na0 = a0 * c0 - b0 * s0, nb0 = a0 * s0 + b0 * c0;
            float na1 = a1 * c1 - b1 * s1, nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        qp[d0] = a0; qp[d1] = a1; qp[d2] = b0; qp[d3] = b1;
    } else if (u < Hq + Hkv) {
        uint kvh = u - Hq;
        device float *kp = k_buf + ulong(r) * kv_stride + ulong(kvh) * 128ul;
        float a0 = kp[d0], a1 = kp[d1], b0 = kp[d2], b1 = kp[d3];
        float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (do_rope) {
            float pf = float(rpos);
            float th0 = pf * rope_inv[d0];
            float th1 = pf * rope_inv[d1];
            float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
            float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
            float na0 = a0 * c0 - b0 * s0, nb0 = a0 * s0 + b0 * c0;
            float na1 = a1 * c1 - b1 * s1, nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        kp[d0] = a0; kp[d1] = a1; kp[d2] = b0; kp[d3] = b1;
        device ushort *kb = k_slab + slot_base + ulong(kvh) * 128ul;
        kb[d0] = gl_f32_to_bf16_bits(a0);
        kb[d1] = gl_f32_to_bf16_bits(a1);
        kb[d2] = gl_f32_to_bf16_bits(b0);
        kb[d3] = gl_f32_to_bf16_bits(b1);
    } else {
        uint kvh = u - Hq - Hkv;
        const device float *vp = v_buf + ulong(r) * kv_stride + ulong(kvh) * 128ul;
        device ushort *vb = v_slab + slot_base + ulong(kvh) * 128ul;
        vb[d0] = gl_f32_to_bf16_bits(vp[d0]);
        vb[d1] = gl_f32_to_bf16_bits(vp[d1]);
        vb[d2] = gl_f32_to_bf16_bits(vp[d2]);
        vb[d3] = gl_f32_to_bf16_bits(vp[d3]);
    }
}

// ---- GQA-16 split-K fused-sigmoid-gate decode attention (B=1, BF16 KV slab) ----
// buf0: q[Hq*128], buf1: gate[Hq*128], buf2: k_slab (bf16), buf3: v_slab (bf16),
// buf4: partials, buf5: out[Hq*128]
// u0=Hq, u1=Hkv, u2=pos, u3=window, u4=cap, u5=scale_bits, u6=n_splits, u7=layer_off_lo, u8=layer_off_hi
// Dispatch: Hkv * n_splits TGs of 256 threads.
kernel void gl_decode_attn_gqa16_part(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device ushort *k_slab [[buffer(2)]],
    const device ushort *v_slab [[buffer(3)]],
    device float *partials [[buffer(4)]],
    device float *out_buf [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint Hkv = p.u[1], pos = p.u[2], window = p.u[3], cap = p.u[4];
    (void)p.u[0];
    float scale = as_type<float>(p.u[5]);
    uint n_splits = max(p.u[6], 1u);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);

    uint kvh = tgid / n_splits;
    uint split = tgid % n_splits;
    if (kvh >= Hkv) return;

    uint start = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint span = pos + 1u - start;
    uint chunk = (span + n_splits - 1u) / n_splits;
    uint t0 = start + split * chunk;
    uint t1 = min(t0 + chunk, pos + 1u);

    uint h0 = kvh * 16u + simd * 2u;
    uint h1 = h0 + 1u;
    uint d0 = lane * 4u;
    float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + ulong(h0) * 128ul + d0) * scale;
    float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + ulong(h1) * 128ul + d0) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    threadgroup float ks[4][128];
    threadgroup float vs[4][128];
    ulong kv_stride = ulong(Hkv) * 128ul;
    const device ushort *Kb = k_slab + layer_off;
    const device ushort *Vb = v_slab + layer_off;
    uint tk = lid >> 6u;
    uint dl = (lid & 63u) << 1u;

    for (uint tb = t0; tb < t1; tb += 4u) {
        uint valid = min(4u, t1 - tb);
        if (tk < valid) {
            ulong base = ulong((tb + tk) % cap) * kv_stride + ulong(kvh) * 128ul + dl;
            ks[tk][dl + 0u] = gl_bf16_bits_to_f32(Kb[base + 0u]);
            ks[tk][dl + 1u] = gl_bf16_bits_to_f32(Kb[base + 1u]);
            vs[tk][dl + 0u] = gl_bf16_bits_to_f32(Vb[base + 0u]);
            vs[tk][dl + 1u] = gl_bf16_bits_to_f32(Vb[base + 1u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv));
            float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
            float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

            float s1 = simd_sum(dot(qv1, kv));
            float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
            float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + ulong(h0) * 128ul + d0);
        float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + ulong(h1) * 128ul + d0);
        float4 y0 = o0 * inv0, y1 = o1 * inv1;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
        *reinterpret_cast<device float4 *>(out_buf + ulong(h0) * 128ul + d0) = y0;
        *reinterpret_cast<device float4 *>(out_buf + ulong(h1) * 128ul + d0) = y1;
    } else {
        device float *pb0 = partials + (ulong(h0) * n_splits + split) * 132ul;
        device float *pb1 = partials + (ulong(h1) * n_splits + split) * 132ul;
        if (lane == 0u) { pb0[0] = m0; pb0[1] = l0; pb1[0] = m1; pb1[1] = l1; }
        *reinterpret_cast<device float4 *>(pb0 + 4u + d0) = o0;
        *reinterpret_cast<device float4 *>(pb1 + 4u + d0) = o1;
    }
}

// buf0: partials, buf1: gate[Hq*128], buf2: out[Hq*128]
// u0=Hq, u1=n_splits; Dispatch: Hq TGs of 32 threads.
kernel void gl_decode_attn_gqa16_reduce(
    const device float *partials [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    device float *out_buf [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint Hq = p.u[0], n_splits = max(p.u[1], 1u);
    if (h >= Hq) return;
    uint d0 = lane * 4u;
    const device float *hbase = partials + ulong(h) * n_splits * 132ul;
    float gm = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        if (hbase[ulong(s) * 132ul + 1ul] > 0.0f) gm = max(gm, hbase[ulong(s) * 132ul]);
    }
    float total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        const device float *sb = hbase + ulong(s) * 132ul;
        float ls = sb[1];
        if (ls <= 0.0f) continue;
        float f = metal::precise::exp(sb[0] - gm);
        total += ls * f;
        acc += (*reinterpret_cast<const device float4 *>(sb + 4u + d0)) * f;
    }
    float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    float4 g = *reinterpret_cast<const device float4 *>(g_buf + ulong(h) * 128ul + d0);
    float4 outv = acc * inv;
    if (p.u[2] != 0u) {
        float a0 = outv.x + outv.y, a1 = outv.x - outv.y;
        float a2 = outv.z + outv.w, a3 = outv.z - outv.w;
        float4 r = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (uint m = 1u; m < 32u; m <<= 1u) {
            float4 o = simd_shuffle_xor(r, ushort(m));
            r = ((lane & m) == 0u) ? (r + o) : (o - r);
        }
        outv = r * 0.08838834764831845f;
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) outv[c] *= gl_sigmoid(g[c]);
    *reinterpret_cast<device float4 *>(out_buf + ulong(h) * 128ul + d0) = outv;
}

// Single-dispatch batched multi-slot GQA-16 fused-sigmoid-gate decode attention (BF16 KV slab).
// buf0: q[B, Hq*128], buf1: gate[B, Hq*128], buf2: k_slab, buf3: v_slab,
// buf4: slot_ids[B], buf5: slot_pos[B], buf6: out[B, Hq*128]
// u0=B, u1=Hq, u2=Hkv, u3=window, u4=cap, u5=scale_bits, u6=layer_off_lo, u7=layer_off_hi
// Dispatch: (Hkv, B) TGs of 256 threads (8 SGs x 2 Q heads/SG).
kernel void gl_decode_attn_gqa16_batched(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device ushort *k_slab [[buffer(2)]],
    const device ushort *v_slab [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]],
    const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint lid = lid2.x;
    uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], window = p.u[3], cap = p.u[4];
    float scale = as_type<float>(p.u[5]);
    ulong layer_off = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    uint kvh = tgid.x;
    uint b = tgid.y;
    if (kvh >= Hkv || b >= B) return;

    uint slot_idx = slot_ids[b];
    uint pos = slot_pos[b];
    uint t0 = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint t1 = pos + 1u;

    ulong kv_stride = ulong(Hkv) * 128ul;
    ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_stride;
    const device ushort *Kb = k_slab + sbase;
    const device ushort *Vb = v_slab + sbase;

    uint h0 = kvh * 16u + simd * 2u;
    uint h1 = h0 + 1u;
    uint d0 = lane * 4u;
    ulong qrow = ulong(b) * ulong(Hq) * 128ul;
    float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h0) * 128ul + d0) * scale;
    float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h1) * 128ul + d0) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    threadgroup float ks[4][128];
    threadgroup float vs[4][128];
    uint tk = lid >> 6u;
    uint dl = (lid & 63u) << 1u;

    for (uint tb = t0; tb < t1; tb += 4u) {
        uint valid = min(4u, t1 - tb);
        if (tk < valid) {
            ulong base = ulong((tb + tk) % cap) * kv_stride + ulong(kvh) * 128ul + dl;
            ks[tk][dl + 0u] = gl_bf16_bits_to_f32(Kb[base + 0u]);
            ks[tk][dl + 1u] = gl_bf16_bits_to_f32(Kb[base + 1u]);
            vs[tk][dl + 0u] = gl_bf16_bits_to_f32(Vb[base + 0u]);
            vs[tk][dl + 1u] = gl_bf16_bits_to_f32(Vb[base + 1u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv));
            float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
            float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

            float s1 = simd_sum(dot(qv1, kv));
            float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
            float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h0) * 128ul + d0);
    float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h1) * 128ul + d0);
    float4 y0 = o0 * inv0, y1 = o1 * inv1;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h0) * 128ul + d0) = y0;
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h1) * 128ul + d0) = y1;
}

// Pure MSL 3.2 causal prefill/verify fused-sigmoid-gate BF16 KV attention (d=128).
// buf0: q[T, Hq*128], buf1: gate[T, Hq*128], buf2: k_slab, buf3: v_slab, buf4: out[T, Hq*128]
// u0=T, u1=Hq, u2=Hkv, u3=pos, u4=window, u5=cap, u6=scale_bits, u7=layer_off_lo, u8=layer_off_hi, u9=slot_idx
// Dispatch: (T, Hq) TGs of 128 threads (4 SGs cooperating over K/V positions).
kernel void gl_attention_bf16_gated_m3(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device ushort *k_slab [[buffer(2)]],
    const device ushort *v_slab [[buffer(3)]],
    device float *out_buf [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    uint slot_idx = p.u[9];
    uint r = tgid.x;
    uint h = tgid.y;
    if (r >= T || h >= Hq) return;
    uint kvh = h / (Hq / Hkv);
    uint rpos = pos0 + r;
    uint start = (window != 0u && rpos + 1u > window) ? (rpos + 1u - window) : 0u;
    ulong kv_stride = ulong(Hkv) * 128ul;
    ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_stride;
    const device ushort *Kb = k_slab + sbase;
    const device ushort *Vb = v_slab + sbase;

    uint d0 = lane * 4u;
    ulong qoff = ulong(r) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    for (uint t = start + simd; t <= rpos; t += 4u) {
        ulong base = ulong(t % cap) * kv_stride + ulong(kvh) * 128ul + d0;
        float4 kv = float4(
            gl_bf16_bits_to_f32(Kb[base + 0u]), gl_bf16_bits_to_f32(Kb[base + 1u]),
            gl_bf16_bits_to_f32(Kb[base + 2u]), gl_bf16_bits_to_f32(Kb[base + 3u]));
        float4 vv = float4(
            gl_bf16_bits_to_f32(Vb[base + 0u]), gl_bf16_bits_to_f32(Vb[base + 1u]),
            gl_bf16_bits_to_f32(Vb[base + 2u]), gl_bf16_bits_to_f32(Vb[base + 3u]));
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }

    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        float4 y = (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * inv;
        float4 g = *reinterpret_cast<const device float4 *>(g_buf + qoff + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) y[c] *= gl_sigmoid(g[c]);
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) = y;
    }
}

// Fused output_multiplier + tanh softcap + optional FP32 dump + greedy argmax per row.
// buf0: logits_raw[T, V], buf1: out_tokens[T] (u32), buf2: logits_out[T, V] (if dump!=0)
// u0=T, u1=V, u2=out_mult_bits, u3=softcap_bits, u4=dump_logits(0/1)
// Dispatch: T TGs of 256 threads.
kernel void gl_logit_softcap_argmax(
    const device float *raw [[buffer(0)]],
    device uint *out_tok [[buffer(1)]],
    device float *dump_out [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], V = p.u[1];
    float mult = as_type<float>(p.u[2]);
    float cap = as_type<float>(p.u[3]);
    bool do_dump = (p.u[4] != 0u);
    if (r >= T) return;

    const device float *row = raw + ulong(r) * V;
    device float *drow = dump_out + ulong(r) * V;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = lid; i < V; i += 256u) {
        float v = row[i] * mult;
        if (cap > 0.0f) {
            float s = v / cap;
            float av = fabs(s);
            v = (av > 18.0f ? copysign(1.0f, s) : tanh(s)) * cap;
        }
        if (do_dump) drow[i] = v;
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[simd] = best_v; tg_i[simd] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float gv = tg_v[0];
        uint gi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) {
                gv = tg_v[s];
                gi = tg_i[s];
            }
        }
        out_tok[r] = gi;
    }
}

// Chunked-vocab argmax merge for large-B lm_head (bounds logits scratch to B * V_CHUNK * 4).
// buf0: raw[T, chunk], buf1: best_val[T], buf2: best_tok[T]
// u0=T, u1=chunk, u2=out_mult_bits, u3=softcap_bits, u4=id_base, u5=is_first
// Dispatch: T TGs of 256 threads.
kernel void gl_argmax_chunk(
    const device float *raw [[buffer(0)]],
    device float *best_val_buf [[buffer(1)]],
    device uint *best_tok_buf [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], chunk = p.u[1], id_base = p.u[4];
    float mult = as_type<float>(p.u[2]);
    float cap = as_type<float>(p.u[3]);
    bool is_first = (p.u[5] != 0u);
    if (r >= T) return;

    const device float *row = raw + ulong(r) * chunk;
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    for (uint i = lid; i < chunk; i += 256u) {
        float v = row[i] * mult;
        if (cap > 0.0f) {
            float s = v / cap;
            float av = fabs(s);
            v = (av > 18.0f ? copysign(1.0f, s) : tanh(s)) * cap;
        }
        uint gi = id_base + i;
        if (v > best_v || (v == best_v && gi < best_i)) {
            best_v = v;
            best_i = gi;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[simd] = best_v; tg_i[simd] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float gv = tg_v[0];
        uint gi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) {
                gv = tg_v[s];
                gi = tg_i[s];
            }
        }
        if (is_first) {
            best_val_buf[r] = gv;
            best_tok_buf[r] = gi;
        } else {
            float pv = best_val_buf[r];
            uint pi = best_tok_buf[r];
            if (gv > pv || (gv == pv && gi < pi)) {
                best_val_buf[r] = gv;
                best_tok_buf[r] = gi;
            }
        }
    }
}

// ---- DFlash2 MSL 3.2 kernels ----

// Grouped 2-tap intra-block causal dynamic conv.
// buf0: x[T, H], buf1: dyn[T, 2*taps*groups], buf2: base_w[2, taps, H] (bf16), buf3: res[T, H], buf4: y[T, H]
// u0=T, u1=H, u2=groups, u3=group_size, u4=taps, u5=stage(0 or 1), u6=blk(0 => single block)
// Dispatch: ceil(T*H / 256) TGs of 256 threads.
kernel void gl_df_grouped_dyn_conv(
    const device float *x [[buffer(0)]],
    const device float *dyn [[buffer(1)]],
    const device uchar *base_w [[buffer(2)]],
    const device float *res [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint T = p.u[0], H = p.u[1], groups = p.u[2], gsz = p.u[3], taps = p.u[4], stage = p.u[5];
    uint blk = p.u[6];
    if (blk == 0u) blk = T;
    if (blk == 0u) return;
    uint total = T * H;
    if (gid >= total) return;
    uint r = gid / H;
    uint c = gid % H;
    uint lr = r % blk;
    uint g = c / gsz;
    uint dyn_stride = 2u * taps * groups;
    bool al2 = (((ulong)base_w & 1ul) == 0ul);
    float acc = 0.0f;
    for (uint off = 0u; off < taps; ++off) {
        if (lr >= off) {
            float v = x[ulong(r - off) * H + c];
            ulong bi = ((ulong(stage) * taps + off) * H + c) * 2ul;
            float bw = al2 ? gl_ld_bf16_al2(base_w, bi) : gl_ld_bf16_u(base_w, bi);
            float dw = dyn[ulong(r) * dyn_stride + (stage * taps + off) * groups + g];
            acc += (bw + dw) * v;
        }
    }
    if (stage == 1u) acc += res[ulong(r) * H + c];
    y[ulong(r) * H + c] = acc;
}

// Per-head RMSNorm (with bf16 weight) + RoPE in-place (head_dim=128) for DFlash2 Q/K.
// buf0: x[T, heads*128], buf1: w[128] (bf16), buf2: rope_inv[64] (f32), buf3: slot_pos[B] (when u4>0)
// u0=T, u1=heads, u2=pos, u3=eps_bits, u4=blk(0 => single block)
// Dispatch: (T*heads + 3)/4 TGs of 128 threads.
kernel void gl_df_rmsnorm_rope(
    device float *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    const device float *rope_inv [[buffer(2)]],
    const device uint *slot_pos [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], heads = p.u[1], pos0 = p.u[2], blk = p.u[4];
    float eps = as_type<float>(p.u[3]);
    uint hidx = gid >> 5u;
    if (hidx >= T * heads) return;
    uint r = hidx / heads;
    uint h = hidx % heads;
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    bool al2 = (((ulong)w & 1ul) == 0ul);
    device float *xp = x + ulong(r) * ulong(heads) * 128ul + ulong(h) * 128ul;
    float a0 = xp[d0], a1 = xp[d1], b0 = xp[d2], b1 = xp[d3];
    float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
    float wa0 = al2 ? gl_ld_bf16_al2(w, d0 * 2ul) : gl_ld_bf16_u(w, d0 * 2ul);
    float wa1 = al2 ? gl_ld_bf16_al2(w, d1 * 2ul) : gl_ld_bf16_u(w, d1 * 2ul);
    float wb0 = al2 ? gl_ld_bf16_al2(w, d2 * 2ul) : gl_ld_bf16_u(w, d2 * 2ul);
    float wb1 = al2 ? gl_ld_bf16_al2(w, d3 * 2ul) : gl_ld_bf16_u(w, d3 * 2ul);
    a0 *= inv * wa0; a1 *= inv * wa1; b0 *= inv * wb0; b1 *= inv * wb1;
    float pf = (blk != 0u) ? float(slot_pos[r / blk] + (r % blk)) : float(pos0 + r);
    float th0 = pf * rope_inv[d0], th1 = pf * rope_inv[d1];
    float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
    float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
    xp[d0] = a0 * c0 - b0 * s0;
    xp[d1] = a1 * c1 - b1 * s1;
    xp[d2] = a0 * s0 + b0 * c0;
    xp[d3] = a1 * s1 + b1 * c1;
}

// Per-head RMSNorm + RoPE + BF16 ring store for DFlash2 K, plus BF16 ring store for V.
// buf0: k[T, Hkv*128], buf1: v[T, Hkv*128], buf2: k_norm[128] (bf16), buf3: rope_inv[64],
// buf4: k_ring (bf16), buf5: v_ring (bf16)
// u0=T, u1=Hkv, u2=pos, u3=cap, u4=eps_bits, u5=layer_off_lo, u6=layer_off_hi
// Dispatch: (T*Hkv + 3)/4 TGs of 128 threads.
kernel void gl_df_kv_prep_ring_store(
    const device float *k_in [[buffer(0)]],
    const device float *v_in [[buffer(1)]],
    const device uchar *k_norm [[buffer(2)]],
    const device float *rope_inv [[buffer(3)]],
    device ushort *k_ring [[buffer(4)]],
    device ushort *v_ring [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], Hkv = p.u[1], pos0 = p.u[2], cap = p.u[3];
    float eps = as_type<float>(p.u[4]);
    ulong layer_off = ulong(p.u[5]) | (ulong(p.u[6]) << 32u);
    uint hidx = gid >> 5u;
    if (hidx >= T * Hkv) return;
    uint r = hidx / Hkv;
    uint h = hidx % Hkv;
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    ulong kv_stride = ulong(Hkv) * 128ul;
    const device float *kp = k_in + ulong(r) * kv_stride + ulong(h) * 128ul;
    float a0 = kp[d0], a1 = kp[d1], b0 = kp[d2], b1 = kp[d3];
    float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
    bool al2 = (((ulong)k_norm & 1ul) == 0ul);
    a0 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d0 * 2ul) : gl_ld_bf16_u(k_norm, d0 * 2ul));
    a1 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d1 * 2ul) : gl_ld_bf16_u(k_norm, d1 * 2ul));
    b0 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d2 * 2ul) : gl_ld_bf16_u(k_norm, d2 * 2ul));
    b1 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d3 * 2ul) : gl_ld_bf16_u(k_norm, d3 * 2ul));
    float pf = float(pos0 + r);
    float th0 = pf * rope_inv[d0], th1 = pf * rope_inv[d1];
    float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
    float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
    ulong dst_base = layer_off + ulong((pos0 + r) % cap) * kv_stride + ulong(h) * 128ul;
    k_ring[dst_base + d0] = gl_f32_to_bf16_bits(a0 * c0 - b0 * s0);
    k_ring[dst_base + d1] = gl_f32_to_bf16_bits(a1 * c1 - b1 * s1);
    k_ring[dst_base + d2] = gl_f32_to_bf16_bits(a0 * s0 + b0 * c0);
    k_ring[dst_base + d3] = gl_f32_to_bf16_bits(a1 * s1 + b1 * c1);
    const device float *vp = v_in + ulong(r) * kv_stride + ulong(h) * 128ul;
    v_ring[dst_base + d0] = gl_f32_to_bf16_bits(vp[d0]);
    v_ring[dst_base + d1] = gl_f32_to_bf16_bits(vp[d1]);
    v_ring[dst_base + d2] = gl_f32_to_bf16_bits(vp[d2]);
    v_ring[dst_base + d3] = gl_f32_to_bf16_bits(vp[d3]);
}

// DFlash2 non-causal GQA-4 sliding-window attention (attends over context ring + current block).
// buf0: q[B, Hq*128], buf1: k_blk[B, Hkv*128], buf2: v_blk[B, Hkv*128],
// buf3: k_ring (bf16), buf4: v_ring (bf16), buf5: out[B, Hq*128]
// u0=B, u1=Hq, u2=Hkv, u3=ctx_pos, u4=window, u5=cap, u6=scale_bits, u7=layer_off_lo, u8=layer_off_hi
// Dispatch: (B, Hq) TGs of 128 threads (4 SGs cooperating over KV).
kernel void gl_df_attention_gqa4(
    const device float *q_buf [[buffer(0)]],
    const device float *k_blk [[buffer(1)]],
    const device float *v_blk [[buffer(2)]],
    const device ushort *k_ring [[buffer(3)]],
    const device ushort *v_ring [[buffer(4)]],
    device float *out_buf [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], ctx_pos = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    uint r = tgid.x;
    uint h = tgid.y;
    if (r >= B || h >= Hq) return;
    uint kvh = h / (Hq / Hkv);
    uint qpos = ctx_pos + r;
    uint start_raw = (window != 0u && qpos + 1u > window) ? (qpos + 1u - window) : 0u;
    uint start = min(ctx_pos, start_raw);
    uint end_pos = ctx_pos + B;
    ulong kv_stride = ulong(Hkv) * 128ul;
    const device ushort *Kr = k_ring + layer_off;
    const device ushort *Vr = v_ring + layer_off;

    uint d0 = lane * 4u;
    ulong qoff = ulong(r) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    for (uint pos = start + simd; pos < end_pos; pos += 4u) {
        float4 kv, vv;
        if (pos < ctx_pos) {
            ulong base = ulong(pos % cap) * kv_stride + ulong(kvh) * 128ul + d0;
            kv = float4(gl_bf16_bits_to_f32(Kr[base]), gl_bf16_bits_to_f32(Kr[base + 1u]),
                        gl_bf16_bits_to_f32(Kr[base + 2u]), gl_bf16_bits_to_f32(Kr[base + 3u]));
            vv = float4(gl_bf16_bits_to_f32(Vr[base]), gl_bf16_bits_to_f32(Vr[base + 1u]),
                        gl_bf16_bits_to_f32(Vr[base + 2u]), gl_bf16_bits_to_f32(Vr[base + 3u]));
        } else {
            uint br = pos - ctx_pos;
            ulong base = ulong(br) * kv_stride + ulong(kvh) * 128ul + d0;
            kv = *reinterpret_cast<const device float4 *>(k_blk + base);
            vv = *reinterpret_cast<const device float4 *>(v_blk + base);
        }
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }

    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        float4 y = (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * inv;
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) = y;
    }
}

// BF16 linear [T, K] * [M, K]^T -> [T, M] for DFlash2 candidate_selector.hidden_projection.
// buf0: x[T, K] (f32), buf1: W[M, K] (bf16), buf2: y[T, M] (f32)
// u0=T, u1=M, u2=K; Dispatch: (ceil(M/4), T) TGs of 128 threads.
kernel void gl_df_bf16_linear(
    const device float *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], M = p.u[1], K = p.u[2];
    uint col = tgid.x * 4u + simd;
    uint r = tgid.y;
    if (col >= M || r >= T) return;
    bool al2 = (((ulong)w & 1ul) == 0ul);
    const device float *xr = x + ulong(r) * K;
    const device uchar *wr = w + ulong(col) * K * 2ul;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) {
        float wv = al2 ? gl_ld_bf16_al2(wr, ulong(k) * 2ul) : gl_ld_bf16_u(wr, ulong(k) * 2ul);
        acc = fma(xr[k], wv, acc);
    }
    float tot = simd_sum(acc);
    if (lane == 0u) y[ulong(r) * M + col] = tot;
}

// Stage 1 of exact GPU top-k (k <= 16) over vocab [0 .. V).
// buf0: logits[P, V], buf1: part_vals[P, shards, k], buf2: part_ids[P, shards, k]
// u0=P, u1=V, u2=shards(128), u3=top_k(16)
// Dispatch: P * shards TGs of 256 threads.
kernel void gl_df_top16_part(
    const device float *logits [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device uint *part_ids [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint P = p.u[0], V = p.u[1], shards = p.u[2], top_k = p.u[3];
    uint r = tgid / shards;
    uint s = tgid % shards;
    if (r >= P) return;
    uint chunk = (V + shards - 1u) / shards;
    uint lo = s * chunk;
    uint hi = min(V, lo + chunk);
    const device float *row_p = logits + ulong(r) * V;

    float lv[8];
    uint alive = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint idx = lo + tid + j * 256u;
        bool ok = idx < hi;
        lv[j] = ok ? row_p[idx] : -INFINITY;
        if (ok) alive |= (1u << j);
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup uint chosen_i;
    ulong out_base = (ulong(r) * shards + s) * top_k;

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bj = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                uint idx = lo + tid + j * 256u;
                if (lv[j] > bv || (lv[j] == bv && idx < bi)) {
                    bv = lv[j]; bi = idx; bj = j;
                }
            }
        }
        float sbv = bv; uint sbi = bi;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(sbv, off);
            uint oi = simd_shuffle_down(sbi, off);
            if (ov > sbv || (ov == sbv && oi < sbi)) { sbv = ov; sbi = oi; }
        }
        if (lane == 0u) { tg_v[simd] = sbv; tg_i[simd] = sbi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = tg_v[0]; uint gi = tg_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (tg_v[w] > gv || (tg_v[w] == gv && tg_i[w] < gi)) { gv = tg_v[w]; gi = tg_i[w]; }
            }
            part_vals[out_base + k] = gv;
            part_ids[out_base + k] = gi;
            chosen_i = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bj != 0xffffffffu && (lo + tid + bj * 256u) == chosen_i) {
            alive &= ~(1u << bj);
        }
    }
}

// Stage 2 of exact GPU top-k (k <= 16): merges shards * top_k <= 2048 candidates.
// buf0: part_vals, buf1: part_ids, buf2: out_vals, buf3: out_ids
// u0=P, u1=shards(128), u2=top_k(16); Dispatch: P TGs of 256 threads.
kernel void gl_df_top16_merge(
    const device float *part_vals [[buffer(0)]],
    const device uint *part_ids [[buffer(1)]],
    device float *out_vals [[buffer(2)]],
    device uint *out_ids [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint P = p.u[0], shards = p.u[1], top_k = p.u[2];
    if (r >= P) return;
    uint total = shards * top_k;
    ulong row_base = ulong(r) * total;

    float lv[8];
    uint li[8];
    uint alive = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint idx = tid + j * 256u;
        if (idx < total) {
            lv[j] = part_vals[row_base + idx];
            li[j] = part_ids[row_base + idx];
            alive |= (1u << j);
        } else {
            lv[j] = -INFINITY;
            li[j] = 0xffffffffu;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup uint chosen_i;
    ulong out_base = ulong(r) * top_k;

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bj = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
        }
        float sbv = bv; uint sbi = bi;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(sbv, off);
            uint oi = simd_shuffle_down(sbi, off);
            if (ov > sbv || (ov == sbv && oi < sbi)) { sbv = ov; sbi = oi; }
        }
        if (lane == 0u) { tg_v[simd] = sbv; tg_i[simd] = sbi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = tg_v[0]; uint gi = tg_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (tg_v[w] > gv || (tg_v[w] == gv && tg_i[w] < gi)) { gv = tg_v[w]; gi = tg_i[w]; }
            }
            out_vals[out_base + k] = gv;
            out_ids[out_base + k] = gi;
            chosen_i = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bj != 0xffffffffu && li[bj] == chosen_i) {
            alive &= ~(1u << bj);
        }
    }
}

// Gather BF16 codebook rows (rank=256 -> 512 bytes/row) into scratch for fast selector.
// buf0: pred_cb, buf1: succ_cb, buf2: top_ids, buf3: scratch (uint4[rows, 32])
// u0=P, u1=top_k(16), u2=anchor
// Dispatch: (1 + (2*P - 1) * top_k) TGs of 32 threads.
kernel void gl_df_select_path_prep(
    const device uchar *pred_cb [[buffer(0)]],
    const device uchar *succ_cb [[buffer(1)]],
    const device uint *top_ids [[buffer(2)]],
    device uint4 *scratch [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint row_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint P = p.u[0], top_k = p.u[1], anchor = p.u[2];
    uint n_pred = 1u + (P - 1u) * top_k;
    uint total_rows = n_pred + P * top_k;
    if (row_id >= total_rows) return;
    const device uchar *src_row;
    if (row_id < n_pred) {
        uint tok = (row_id == 0u) ? anchor : top_ids[row_id - 1u];
        src_row = pred_cb + ulong(tok) * 512ul;
    } else {
        uint tok = top_ids[row_id - n_pred];
        src_row = succ_cb + ulong(tok) * 512ul;
    }
    const device uchar *sp = src_row + ulong(lane) * 16ul;
    if (((ulong)sp & 15ul) == 0ul) {
        scratch[ulong(row_id) * 32ul + lane] = *reinterpret_cast<const device uint4 *>(sp);
    } else {
        scratch[ulong(row_id) * 32ul + lane] = gl_ld_u4_u(sp, 0ul);
    }
}

// Greedy DFlash2 candidate selector path (rank=256, top_k<=16).
// buf0: h_sel[P, 256] (f32), buf1: scratch, buf2: top_vals, buf3: top_ids, buf4: out_tokens[P+1]
// u0=P, u1=top_k(16), u2=anchor
// Dispatch: 1 TG of 512 threads (16 SGs).
kernel void gl_df_select_path_fast(
    const device float *h_sel [[buffer(0)]],
    const device uint4 *scratch [[buffer(1)]],
    const device float *top_vals [[buffer(2)]],
    const device uint *top_ids [[buffer(3)]],
    device uint *out_tokens [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint P = p.u[0], top_k = p.u[1], anchor = p.u[2];
    uint n_pred = 1u + (P - 1u) * top_k;
    const device uint4 *pred_base = scratch;
    const device uint4 *succ_base = scratch + ulong(n_pred) * 32ul;

    threadgroup float tg_scores[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_prev_slot;
    if (tid == 0u) {
        tg_prev_slot = 0u;
        out_tokens[0] = anchor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < P; ++pos) {
        uint prev_slot = tg_prev_slot;
        if (simd < top_k) {
            uint4 pr_u = pred_base[ulong(prev_slot) * 32ul + lane];
            uint4 sc_u = succ_base[ulong(pos * top_k + simd) * 32ul + lane];
            const device float4 *hs4 = reinterpret_cast<const device float4 *>(h_sel + ulong(pos) * 256ul);
            float4 hs0 = hs4[lane * 2u];
            float4 hs1 = hs4[lane * 2u + 1u];
            float4 pr0 = as_type<float4>(uint4(as_type<ushort4>(pr_u.xy)) << 16u);
            float4 pr1 = as_type<float4>(uint4(as_type<ushort4>(pr_u.zw)) << 16u);
            float4 sc0 = as_type<float4>(uint4(as_type<ushort4>(sc_u.xy)) << 16u);
            float4 sc1 = as_type<float4>(uint4(as_type<ushort4>(sc_u.zw)) << 16u);
            float edge = simd_sum(dot(pr0 * hs0, sc0) + dot(pr1 * hs1, sc1));
            if (lane == 0u) {
                tg_scores[simd] = top_vals[ulong(pos) * top_k + simd] + edge;
                tg_cands[simd] = top_ids[ulong(pos) * top_k + simd];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best_s = -INFINITY;
            uint best_c = 0u;
            uint best_k = 0u;
            for (uint k = 0u; k < top_k; ++k) {
                float s = tg_scores[k];
                uint c = tg_cands[k];
                if (s > best_s || (s == best_s && c < best_c)) {
                    best_s = s; best_c = c; best_k = k;
                }
            }
            tg_prev_slot = 1u + pos * top_k + best_k;
            out_tokens[1u + pos] = best_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- T3: MSL 3.2 tree-mask attention, Pairwise-DDTree, Graft/SAM, verify, KV/cap compact, VocabTrim ----

// Pure MSL 3.2 tree-mask fused-sigmoid-gate BF16 KV attention (d=128).
// buf0: q[T, Hq*128], buf1: gate[T, Hq*128], buf2: k_slab, buf3: v_slab, buf4: out[T, Hq*128],
// buf5: tree_mask[T] (uint64_t), buf6: tree_depth[T] (uint)
// u0=T, u1=Hq, u2=Hkv, u3=pos0, u4=window, u5=cap, u6=scale_bits, u7=layer_off_lo, u8=layer_off_hi, u9=slot_idx
// Dispatch: (T, Hq) TGs of 128 threads.
kernel void gl_attention_bf16_tree_m3(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device ushort *k_slab [[buffer(2)]],
    const device ushort *v_slab [[buffer(3)]],
    device float *out_buf [[buffer(4)]],
    const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    uint slot_idx = p.u[9];
    uint r = tgid.x;
    uint h = tgid.y;
    if (r >= T || h >= Hq) return;
    uint kvh = h / (Hq / Hkv);
    uint rpos = pos0 + tree_depth[r];
    ulong rmask = tree_mask[r];
    uint start = (window != 0u && rpos + 1u > window) ? (rpos + 1u - window) : 0u;
    ulong kv_stride = ulong(Hkv) * 128ul;
    ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_stride;
    const device ushort *Kb = k_slab + sbase;
    const device ushort *Vb = v_slab + sbase;

    uint d0 = lane * 4u;
    ulong qoff = ulong(r) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    uint end_pos = pos0 + T;
    for (uint t = start + simd; t < end_pos; t += 4u) {
        if (t >= pos0) {
            uint c = t - pos0;
            if (((rmask >> c) & 1ul) == 0ul) continue;
        }
        ulong base = ulong(t % cap) * kv_stride + ulong(kvh) * 128ul + d0;
        float4 kv = float4(
            gl_bf16_bits_to_f32(Kb[base + 0u]), gl_bf16_bits_to_f32(Kb[base + 1u]),
            gl_bf16_bits_to_f32(Kb[base + 2u]), gl_bf16_bits_to_f32(Kb[base + 3u]));
        float4 vv = float4(
            gl_bf16_bits_to_f32(Vb[base + 0u]), gl_bf16_bits_to_f32(Vb[base + 1u]),
            gl_bf16_bits_to_f32(Vb[base + 2u]), gl_bf16_bits_to_f32(Vb[base + 3u]));
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }

    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        float4 y = (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * inv;
        float4 g = *reinterpret_cast<const device float4 *>(g_buf + qoff + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) y[c] *= gl_sigmoid(g[c]);
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) = y;
    }
}

// Compute all pairwise Markov scores s0[topK] and s_pair[(P-1)*topK*topK] using DFlash2 rank-256 codebooks.
// buf0: h_sel[P, 256], buf1: scratch (uint4[rows, 32]), buf2: top_vals[P, topK], buf3: s0[topK], buf4: s_pair
// u0=P(15), u1=topK(16); Dispatch: 1 + (P - 1) * topK (= 225) TGs of 512 threads (16 SGs).
kernel void gl_df_pairwise_scores(
    const device float *h_sel [[buffer(0)]],
    const device uint4 *scratch [[buffer(1)]],
    const device float *top_vals [[buffer(2)]],
    device float *s0 [[buffer(3)]],
    device float *s_pair [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint P = p.u[0], top_k = p.u[1];
    uint total_rows = 1u + (P - 1u) * top_k;
    if (tgid >= total_rows || simd >= top_k) return;
    uint n_pred = total_rows;
    const device uint4 *pred_base = scratch;
    const device uint4 *succ_base = scratch + ulong(n_pred) * 32ul;

    uint pos = (tgid == 0u) ? 0u : (1u + (tgid - 1u) / top_k);
    uint prev_slot = tgid;
    uint4 pr_u = pred_base[ulong(prev_slot) * 32ul + lane];
    uint4 sc_u = succ_base[ulong(pos * top_k + simd) * 32ul + lane];
    const device float4 *hs4 = reinterpret_cast<const device float4 *>(h_sel + ulong(pos) * 256ul);
    float4 hs0 = hs4[lane * 2u];
    float4 hs1 = hs4[lane * 2u + 1u];
    float4 pr0 = as_type<float4>(uint4(as_type<ushort4>(pr_u.xy)) << 16u);
    float4 pr1 = as_type<float4>(uint4(as_type<ushort4>(pr_u.zw)) << 16u);
    float4 sc0 = as_type<float4>(uint4(as_type<ushort4>(sc_u.xy)) << 16u);
    float4 sc1 = as_type<float4>(uint4(as_type<ushort4>(sc_u.zw)) << 16u);
    float edge = simd_sum(dot(pr0 * hs0, sc0) + dot(pr1 * hs1, sc1));
    if (lane == 0u) {
        float val = top_vals[ulong(pos) * top_k + simd] + edge;
        if (tgid == 0u) s0[simd] = val;
        else s_pair[ulong(tgid - 1u) * top_k + simd] = val;
    }
}

struct DDFNode {
    float jlp;
    float par_jlp;
    uchar pos;
    uchar prev_k;
    uchar ridx;
    uchar parent;
    uchar is_sam;
    uchar active;
    ushort pad;
};

// Build optimal Pairwise-DDTree (with optional Graft/SAM spine) directly on GPU.
// buf0: s0[16], buf1: s_pair[14*16*16], buf2: top_ids[15*16], buf3: sam_buf[66],
// buf4: out_toks[K], buf5: out_parent[K], buf6: out_depth[K], buf7: out_mask[K] (ulong)
// u0=P(15), u1=topK(16), u2=anchor, u3=K(<=64), u4=temp_bits, u5=graft_en
// Dispatch: 1 TG of 256 threads.
kernel void gl_df_ddtree_build(
    const device float *s0 [[buffer(0)]],
    const device float *s_pair [[buffer(1)]],
    const device uint *top_ids [[buffer(2)]],
    const device uint *sam_buf [[buffer(3)]],
    device uint *out_toks [[buffer(4)]],
    device uint *out_parent [[buffer(5)]],
    device uint *out_depth [[buffer(6)]],
    device ulong *out_mask [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint P = p.u[0], top_k = p.u[1], anchor = p.u[2], K = p.u[3];
    if (K == 0u || top_k == 0u || top_k > 16u) return;
    float temp = as_type<float>(p.u[4]);
    if (temp <= 0.0f) temp = 1.0f;
    float inv_t = 1.0f / temp;
    bool graft_en = (p.u[5] != 0u);
    if (P == 0u || P > 15u || top_k == 0u || top_k > 16u || K == 0u || K > 64u) return;
    uint total_rows = 1u + (P - 1u) * top_k;

    threadgroup float lp[225][16];
    threadgroup uchar ord[225][16];
    threadgroup DDFNode pq[128];

    if (tid < total_rows) {
        const device float *row = (tid == 0u) ? s0 : (s_pair + ulong(tid - 1u) * top_k);
        float z[16];
        float mx = -INFINITY;
        for (uint k = 0u; k < top_k; ++k) {
            float v = row[k] * inv_t;
            z[k] = v;
            mx = max(mx, v);
        }
        float sm = 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            float e = metal::precise::exp(z[k] - mx);
            z[k] = e;
            sm += e;
        }
        float lse = log(max(sm, 1e-30f));
        for (uint k = 0u; k < top_k; ++k) {
            lp[tid][k] = (row[k] * inv_t - mx) - lse;
            ord[tid][k] = uchar(k);
        }
        // Insertion sort descending on top_k <= 16
        for (uint i = 1u; i < top_k; ++i) {
            uchar key = ord[tid][i];
            float kv = lp[tid][key];
            int j = int(i) - 1;
            while (j >= 0 && (lp[tid][ord[tid][j]] < kv || (lp[tid][ord[tid][j]] == kv && ord[tid][j] > key))) {
                ord[tid][j + 1] = ord[tid][j];
                j--;
            }
            ord[tid][j + 1] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        out_toks[0] = anchor;
        out_parent[0] = 0u;
        out_depth[0] = 0u;
        out_mask[0] = 1ul;
        uint n_nodes = 1u;

        // 1-indexed binary max-heap in threadgroup SRAM (zero thread-stack spill, O(K log K)).
        uint hsz = 0u;
        auto push_pq = [&](DDFNode nd) {
            if (hsz >= 127u) return;
            uint idx = ++hsz;
            while (idx > 1u) {
                uint par = idx >> 1u;
                if (pq[par].jlp >= nd.jlp) break;
                pq[idx] = pq[par];
                idx = par;
            }
            pq[idx] = nd;
        };
        auto pop_pq = [&]() {
            DDFNode top = pq[1];
            DDFNode last = pq[hsz--];
            if (hsz > 0u) {
                uint idx = 1u;
                while ((idx << 1u) <= hsz) {
                    uint ch = idx << 1u;
                    if (ch < hsz && pq[ch + 1u].jlp > pq[ch].jlp) ch++;
                    if (last.jlp >= pq[ch].jlp) break;
                    pq[idx] = pq[ch];
                    idx = ch;
                }
                pq[idx] = last;
            }
            return top;
        };

        {
            DDFNode r0{};
            uchar ck = ord[0][0];
            r0.jlp = lp[0][ck];
            r0.par_jlp = 0.0f;
            r0.pos = 0u; r0.prev_k = 0u; r0.ridx = 0u; r0.parent = 0u; r0.is_sam = 0u;
            push_pq(r0);
        }
        uint sam_len = graft_en ? sam_buf[0] : 0u;
        uint sam_match = graft_en ? sam_buf[1] : 0u;
        const float sam_lpd = log(0.95f);
        if (graft_en && sam_len > 0u && sam_match >= 8u) {
            DDFNode rs{};
            rs.jlp = log(0.25f);
            rs.par_jlp = 0.0f;
            rs.pos = 0u; rs.prev_k = 0u; rs.ridx = 0u; rs.parent = 0u; rs.is_sam = 1u;
            push_pq(rs);
        }

        uint guard = 0u;
        while (n_nodes < K && hsz > 0u && guard < 256u) {
            guard++;
            DDFNode cur = pop_pq();

            if (cur.is_sam != 0u) {
                uint step = cur.pos;
                uint tok = sam_buf[2u + step];
                uint par = cur.parent;
                uint my = 0u;
                for (uint c = par + 1u; c < n_nodes; ++c) {
                    if (out_parent[c] == par && out_toks[c] == tok) { my = c; break; }
                }
                if (my == 0u) {
                    my = n_nodes++;
                    out_toks[my] = tok;
                    out_parent[my] = par;
                    out_depth[my] = out_depth[par] + 1u;
                    out_mask[my] = out_mask[par] | (1ul << my);
                }
                if (step + 1u < sam_len && n_nodes < K) {
                    DDFNode nx{};
                    nx.jlp = cur.jlp + sam_lpd;
                    nx.par_jlp = cur.jlp;
                    nx.pos = uchar(step + 1u); nx.parent = uchar(my); nx.is_sam = 1u;
                    push_pq(nx);
                }
            } else {
                uint pos = cur.pos;
                uint prev_k = cur.prev_k;
                uint ridx = cur.ridx;
                uint par = cur.parent;
                uint row_i = (pos == 0u) ? 0u : (1u + (pos - 1u) * top_k + prev_k);
                uchar ck = ord[row_i][ridx];
                if (ridx + 1u < top_k) {
                    uchar nk = ord[row_i][ridx + 1u];
                    DDFNode sib{};
                    sib.jlp = cur.par_jlp + lp[row_i][nk];
                    sib.par_jlp = cur.par_jlp;
                    sib.pos = uchar(pos); sib.prev_k = uchar(prev_k); sib.ridx = uchar(ridx + 1u);
                    sib.parent = uchar(par); sib.is_sam = 0u;
                    push_pq(sib);
                }
                uint tok = top_ids[pos * top_k + ck];
                uint my = 0u;
                for (uint c = par + 1u; c < n_nodes; ++c) {
                    if (out_parent[c] == par && out_toks[c] == tok) { my = c; break; }
                }
                if (my == 0u) {
                    my = n_nodes++;
                    out_toks[my] = tok;
                    out_parent[my] = par;
                    out_depth[my] = out_depth[par] + 1u;
                    out_mask[my] = out_mask[par] | (1ul << my);
                }
                if (pos + 1u < P && n_nodes < K) {
                    uint nrow = 1u + pos * top_k + ck;
                    uchar nck = ord[nrow][0];
                    DDFNode ch{};
                    ch.jlp = cur.jlp + lp[nrow][nck];
                    ch.par_jlp = cur.jlp;
                    ch.pos = uchar(pos + 1u); ch.prev_k = ck; ch.ridx = 0u;
                    ch.parent = uchar(my); ch.is_sam = 0u;
                    push_pq(ch);
                }
            }
        }
        // Pad any unfilled slots with unreachable parent so verify never accepts them.
        for (uint i = n_nodes; i < K; ++i) {
            out_toks[i] = anchor;
            out_parent[i] = 0xffffffffu;
            out_depth[i] = 0u;
            out_mask[i] = 1ul | (1ul << i);
        }
    }
}

// Verify greedy acceptance path along Pairwise-DDTree directly on GPU.
// buf0: tgt_argmax[K], buf1: tree_toks[K], buf2: tree_parent[K],
// buf3: out_acc_nodes[K], buf4: out_meta_toks[K+1] ([0]=acc, [1..1+acc]=emitted incl bonus)
// u0=K; Dispatch: 1 TG of 32 threads.
kernel void gl_df_tree_verify(
    const device uint *tgt_argmax [[buffer(0)]],
    const device uint *tree_toks [[buffer(1)]],
    const device uint *tree_parent [[buffer(2)]],
    device uint *out_acc_nodes [[buffer(3)]],
    device uint *out_meta_toks [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0u) return;
    uint K = p.u[0];
    uint cur = 0u;
    uint acc = 0u;
    out_acc_nodes[0] = 0u;
    while (acc < K) {
        uint want = tgt_argmax[cur];
        out_meta_toks[1u + acc] = want;
        uint found = 0u;
        for (uint c = cur + 1u; c < K; ++c) {
            if (tree_parent[c] == cur && tree_toks[c] == want) {
                found = c;
                break;
            }
        }
        if (found != 0u && acc + 1u < K) {
            acc++;
            cur = found;
            out_acc_nodes[acc] = cur;
        } else {
            break;
        }
    }
    out_meta_toks[0] = acc;
}

// Compact accepted tree KV rows into contiguous positions [pos0 .. pos0 + acc] in-place.
// Safe because topological tree guarantees acc_nodes[j] >= j for all j >= 1 and cap > K.
// buf0: k_slab (ushort), buf1: v_slab (ushort), buf2: acc_nodes[K], buf3: meta_toks[K+1]
// u0=nLayers, u1=kvDim, u2=pos0, u3=cap, u4=layStrLo, u5=layStrHi
// Dispatch: nLayers TGs of 256 threads.
kernel void gl_kv_compact_tree(
    device ushort *k_slab [[buffer(0)]],
    device ushort *v_slab [[buffer(1)]],
    const device uint *acc_nodes [[buffer(2)]],
    const device uint *meta_toks [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint li [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    uint nLayers = p.u[0], kvDim = p.u[1], pos0 = p.u[2], cap = p.u[3];
    if (li >= nLayers) return;
    uint acc = meta_toks[0];
    if (acc == 0u) return;
    ulong lay_str = ulong(p.u[4]) | (ulong(p.u[5]) << 32u);
    device ushort *Kb = k_slab + ulong(li) * lay_str;
    device ushort *Vb = v_slab + ulong(li) * lay_str;
    for (uint j = 1u; j <= acc; ++j) {
        uint src_r = acc_nodes[j];
        if (src_r == j) continue;
        ulong soff = ulong((pos0 + src_r) % cap) * kvDim;
        ulong doff = ulong((pos0 + j) % cap) * kvDim;
        for (uint d = lid; d < kvDim; d += 256u) {
            Kb[doff + d] = Kb[soff + d];
            Vb[doff + d] = Vb[soff + d];
        }
    }
}

// Compact accepted tree rows of DFlash2 captured hidden states df[36] in-place.
// buf0: cap_buf (float), buf1: acc_nodes[K], buf2: meta_toks[K+1]
// u0=row_floats; Dispatch: ceilDiv(row_floats, 256) TGs of 256 threads.
kernel void gl_cap_compact_tree(
    device float *cap_buf [[buffer(0)]],
    const device uint *acc_nodes [[buffer(1)]],
    const device uint *meta_toks [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint row_floats = p.u[0];
    if (gid >= row_floats) return;
    uint acc = meta_toks[0];
    for (uint j = 1u; j <= acc; ++j) {
        uint src_r = acc_nodes[j];
        if (src_r == j) continue;
        cap_buf[ulong(j) * row_floats + gid] = cap_buf[ulong(src_r) * row_floats + gid];
    }
}

// Stage 1 of exact GPU top-k (k <= 16) over trimmed vocab [0..cut) U [spec_start..spec_start+spec_len).
// buf0: logits_main[P, cut], buf1: logits_spec[P, spec_len], buf2: part_vals[P, shards, k], buf3: part_ids[P, shards, k]
// u0=P, u1=cut, u2=shards(128), u3=top_k(16), u4=spec_start(200000), u5=spec_len
// Dispatch: P * shards TGs of 256 threads.
kernel void gl_df_top16_part_trim(
    const device float *logits_main [[buffer(0)]],
    const device float *logits_spec [[buffer(1)]],
    device float *part_vals [[buffer(2)]],
    device uint *part_ids [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint P = p.u[0], cut = p.u[1], shards = p.u[2], top_k = p.u[3];
    uint spec_start = p.u[4], spec_len = p.u[5];
    uint r = tgid / shards;
    uint s = tgid % shards;
    if (r >= P) return;
    uint Vtot = cut + spec_len;
    uint chunk = (Vtot + shards - 1u) / shards;
    uint lo = s * chunk;
    uint hi = min(Vtot, lo + chunk);
    const device float *row_m = logits_main + ulong(r) * cut;
    const device float *row_s = logits_spec + ulong(r) * spec_len;

    float lv[8];
    uint li[8];
    uint alive = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint idx = lo + tid + j * 256u;
        bool ok = idx < hi;
        if (ok) {
            if (idx < cut) {
                lv[j] = row_m[idx];
                li[j] = idx;
            } else {
                uint si = idx - cut;
                lv[j] = row_s[si];
                li[j] = spec_start + si;
            }
            alive |= (1u << j);
        } else {
            lv[j] = -INFINITY;
            li[j] = 0xffffffffu;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup uint chosen_i;
    ulong out_base = (ulong(r) * shards + s) * top_k;

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bj = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
        }
        float sbv = bv; uint sbi = bi;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(sbv, off);
            uint oi = simd_shuffle_down(sbi, off);
            if (ov > sbv || (ov == sbv && oi < sbi)) { sbv = ov; sbi = oi; }
        }
        if (lane == 0u) { tg_v[simd] = sbv; tg_i[simd] = sbi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = tg_v[0]; uint gi = tg_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (tg_v[w] > gv || (tg_v[w] == gv && tg_i[w] < gi)) { gv = tg_v[w]; gi = tg_i[w]; }
            }
            part_vals[out_base + k] = gv;
            part_ids[out_base + k] = gi;
            chosen_i = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bj != 0xffffffffu && li[bj] == chosen_i) {
            alive &= ~(1u << bj);
        }
    }
}

// ---- T4: 4-bit WHT-128 KV cache (80 B/head/tok), Cascade shared-prefix, batched tree verify/compact ----

inline float4 gl_wht128_strided(float a0, float a1, float b0, float b1, uint lane) {
    float u0 = a0 + b0, u2 = a0 - b0;
    float u1 = a1 + b1, u3 = a1 - b1;
    float4 r = float4(u0 + u1, u0 - u1, u2 + u3, u2 - u3);
    #pragma clang loop unroll(full)
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float4 o = simd_shuffle_xor(r, ushort(m));
        r = ((lane & m) == 0u) ? (r + o) : (o - r);
    }
    return r * 0.08838834764831845f;
}

inline float4 gl_wht128_contig(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    float4 r = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma clang loop unroll(full)
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float4 o = simd_shuffle_xor(r, ushort(m));
        r = ((lane & m) == 0u) ? (r + o) : (o - r);
    }
    return r * 0.08838834764831845f;
}

inline void gl_q4_kv_quant_store(float4 r, device uchar *dst, uint lane) {
    device half2 *meta = reinterpret_cast<device half2 *>(dst + 64u);
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 4u; ++g) {
        float v = r[g];
        float mn = simd_min(v);
        float mx = simd_max(v);
        half h_sc = half((mx - mn) * (1.0f / 15.0f));
        half h_mn = half(mn);
        float f_sc = float(h_sc);
        float f_mn = float(h_mn);
        float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
        uint q = uint(clamp(rint((v - f_mn) * inv), 0.0f, 15.0f));
        uint q_hi = simd_shuffle_xor(q, ushort(1));
        if ((lane & 1u) == 0u) dst[g * 16u + (lane >> 1u)] = uchar(q | (q_hi << 4u));
        if (lane == 0u) meta[g] = half2(h_sc, h_mn);
    }
}

inline float4 gl_q4_kv_ld4(const device uchar *row, uint d0) {
    uint g = d0 >> 5u;
    uint p = (d0 & 31u) >> 1u;
    ushort pk = *reinterpret_cast<const device ushort *>(row + g * 16u + p);
    half2 sb = *reinterpret_cast<const device half2 *>(row + 64u + g * 4u);
    float sc = float(sb.x), bi = float(sb.y);
    return fma(float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu),
                      float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu)), sc, bi);
}

inline void gl_q4_kv_load_tg_tile(
    const device uchar *Kb,
    const device uchar *Vb,
    threadgroup float ks[4][128],
    threadgroup float vs[4][128],
    uint t0, uint valid, uint cap, ulong kv_bytes, uint kvh, uint lid) {
    uint tk = lid >> 6u;
    if (tk >= valid) return;
    uint u = lid & 63u;
    uint g = u >> 4u;
    uint p = u & 15u;
    ulong boff = ulong((t0 + tk) % cap) * kv_bytes + ulong(kvh) * 80ul;
    const device uchar *kr = Kb + boff;
    const device uchar *vr = Vb + boff;
    uchar kb = kr[g * 16u + p];
    uchar vb = vr[g * 16u + p];
    half2 ksb = *reinterpret_cast<const device half2 *>(kr + 64u + g * 4u);
    half2 vsb = *reinterpret_cast<const device half2 *>(vr + 64u + g * 4u);
    uint d = g * 32u + p * 2u;
    ks[tk][d + 0u] = fma(float(kb & 0xfu), float(ksb.x), float(ksb.y));
    ks[tk][d + 1u] = fma(float(kb >> 4u), float(ksb.x), float(ksb.y));
    vs[tk][d + 0u] = fma(float(vb & 0xfu), float(vsb.x), float(vsb.y));
    vs[tk][d + 1u] = fma(float(vb >> 4u), float(vsb.x), float(vsb.y));
}

// Q4 KV prep: RMSNorm + optional RoPE + optional WHT-128 + Q4 g=32 fp16-(scale,bias) pack.
// u0=T, u1=Hq, u2=Hkv, u3=pos_or_extra, u4=cap, u5=eps_bits,
// u6=flags(bit0=rope, bit1=batched, bit2=tree, bit3=cascade, bit4=batched_tree, bit5=wht128),
// u7=layer_off_lo, u8=layer_off_hi (IN BYTES into k_slab/v_slab)
kernel void gl_attn_prep_q4(
    device float *q_buf [[buffer(0)]],
    device float *k_buf [[buffer(1)]],
    const device float *v_buf [[buffer(2)]],
    device uchar *k_slab [[buffer(3)]],
    device uchar *v_slab [[buffer(4)]],
    const device float *rope_inv [[buffer(5)]],
    const device uint *slot_ids [[buffer(6)]],
    const device uint *slot_pos [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], cap = p.u[4];
    float eps = as_type<float>(p.u[5]);
    uint flags = p.u[6];
    bool do_rope = (flags & 1u) != 0u;
    bool batched = (flags & 2u) != 0u;
    bool tree_mode = (flags & 4u) != 0u;
    bool cascade = (flags & 8u) != 0u;
    bool batched_tree = (flags & 16u) != 0u;
    bool do_wht = (flags & 32u) != 0u;
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);

    uint units = Hq + 2u * Hkv;
    uint sg_id = gid >> 5u;
    uint r = sg_id / units;
    uint u = sg_id % units;
    if (r >= T) return;

    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    uint slot_idx = 0u, kv_pos = 0u, rpos = 0u;
    if (batched_tree) {
        uint K_ag = max(pos0, 1u);
        uint ab = r / K_ag;
        uint lr = r - ab * K_ag;
        uint bpos = slot_ids[ab];
        slot_idx = ab;
        uint abs_kv = bpos + lr;
        kv_pos = cascade ? (abs_kv - p.u[9]) : abs_kv;
        rpos = bpos + slot_pos[r];
    } else if (batched) {
        slot_idx = slot_ids[r];
        uint sp = slot_pos[r];
        kv_pos = cascade ? (sp - pos0) : sp;
        rpos = sp;
    } else {
        kv_pos = pos0 + r;
        rpos = tree_mode ? (pos0 + slot_pos[r]) : (pos0 + r);
    }
    ulong kv_bytes = ulong(Hkv) * 80ul;
    ulong kv_f_stride = ulong(Hkv) * 128ul;
    ulong slot_base = layer_off + (ulong(slot_idx) * ulong(cap) + ulong(kv_pos % cap)) * kv_bytes;

    if (u < Hq) {
        device float *qp = q_buf + ulong(r) * ulong(Hq) * 128ul + ulong(u) * 128ul;
        float a0 = qp[d0], a1 = qp[d1], b0 = qp[d2], b1 = qp[d3];
        float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (do_rope) {
            float pf = float(rpos);
            float th0 = pf * rope_inv[d0], th1 = pf * rope_inv[d1];
            float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
            float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
            float na0 = a0 * c0 - b0 * s0, nb0 = a0 * s0 + b0 * c0;
            float na1 = a1 * c1 - b1 * s1, nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        float4 qout = do_wht ? gl_wht128_strided(a0, a1, b0, b1, lane) : float4(a0, a1, b0, b1);
        qp[d0] = qout.x; qp[d1] = qout.y; qp[d2] = qout.z; qp[d3] = qout.w;
    } else if (u < Hq + Hkv) {
        uint kvh = u - Hq;
        device float *kp = k_buf + ulong(r) * kv_f_stride + ulong(kvh) * 128ul;
        float a0 = kp[d0], a1 = kp[d1], b0 = kp[d2], b1 = kp[d3];
        float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
        float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
        a0 *= inv; a1 *= inv; b0 *= inv; b1 *= inv;
        if (do_rope) {
            float pf = float(rpos);
            float th0 = pf * rope_inv[d0], th1 = pf * rope_inv[d1];
            float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
            float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
            float na0 = a0 * c0 - b0 * s0, nb0 = a0 * s0 + b0 * c0;
            float na1 = a1 * c1 - b1 * s1, nb1 = a1 * s1 + b1 * c1;
            a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
        }
        float4 kout = do_wht ? gl_wht128_strided(a0, a1, b0, b1, lane) : float4(a0, a1, b0, b1);
        gl_q4_kv_quant_store(kout, k_slab + slot_base + ulong(kvh) * 80ul, lane);
    } else {
        uint kvh = u - Hq - Hkv;
        const device float *vp = v_buf + ulong(r) * kv_f_stride + ulong(kvh) * 128ul;
        float4 vout = do_wht ? gl_wht128_strided(vp[d0], vp[d1], vp[d2], vp[d3], lane)
                             : float4(vp[d0], vp[d1], vp[d2], vp[d3]);
        gl_q4_kv_quant_store(vout, v_slab + slot_base + ulong(kvh) * 80ul, lane);
    }
}

// GQA-16 split-K fused-sigmoid-gate decode attention (B=1, Q4 KV slab).
// u0=Hq, u1=Hkv, u2=pos, u3=window, u4=cap, u5=scale_bits, u6=n_splits, u7=layer_off_lo, u8=layer_off_hi(bytes), u9=do_wht
kernel void gl_decode_attn_gqa16_part_q4(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]],
    const device uchar *v_slab [[buffer(3)]],
    device float *partials [[buffer(4)]],
    device float *out_buf [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint Hkv = p.u[1], pos = p.u[2], window = p.u[3], cap = p.u[4];
    float scale = as_type<float>(p.u[5]);
    uint n_splits = max(p.u[6], 1u);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    bool do_wht = (p.u[9] != 0u);

    uint kvh = tgid / n_splits;
    uint split = tgid % n_splits;
    if (kvh >= Hkv) return;
    uint start = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint span = pos + 1u - start;
    uint chunk = (span + n_splits - 1u) / n_splits;
    uint t0 = start + split * chunk;
    uint t1 = min(t0 + chunk, pos + 1u);

    uint h0 = kvh * 16u + simd * 2u, h1 = h0 + 1u, d0 = lane * 4u;
    float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + ulong(h0) * 128ul + d0) * scale;
    float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + ulong(h1) * 128ul + d0) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    threadgroup float ks[4][128], vs[4][128];
    ulong kv_bytes = ulong(Hkv) * 80ul;
    const device uchar *Kb = k_slab + layer_off;
    const device uchar *Vb = v_slab + layer_off;

    for (uint tb = t0; tb < t1; tb += 4u) {
        uint valid = min(4u, t1 - tb);
        gl_q4_kv_load_tg_tile(Kb, Vb, ks, vs, tb, valid, cap, kv_bytes, kvh, lid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv));
            float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
            float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

            float s1 = simd_sum(dot(qv1, kv));
            float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
            float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1u) {
        float4 y0 = o0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        float4 y1 = o1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
        if (do_wht) { y0 = gl_wht128_contig(y0, lane); y1 = gl_wht128_contig(y1, lane); }
        float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + ulong(h0) * 128ul + d0);
        float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + ulong(h1) * 128ul + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
        *reinterpret_cast<device float4 *>(out_buf + ulong(h0) * 128ul + d0) = y0;
        *reinterpret_cast<device float4 *>(out_buf + ulong(h1) * 128ul + d0) = y1;
    } else {
        device float *pb0 = partials + (ulong(h0) * n_splits + split) * 132ul;
        device float *pb1 = partials + (ulong(h1) * n_splits + split) * 132ul;
        if (lane == 0u) { pb0[0] = m0; pb0[1] = l0; pb1[0] = m1; pb1[1] = l1; }
        *reinterpret_cast<device float4 *>(pb0 + 4u + d0) = o0;
        *reinterpret_cast<device float4 *>(pb1 + 4u + d0) = o1;
    }
}

// Batched multi-slot GQA-16 fused-sigmoid-gate decode attention (Q4 KV slab).
// u0=B, u1=Hq, u2=Hkv, u3=window, u4=cap, u5=scale_bits, u6=layer_off_lo, u7=layer_off_hi(bytes), u8=do_wht
kernel void gl_decode_attn_gqa16_batched_q4(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]],
    const device uchar *v_slab [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]],
    const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint lid = lid2.x;
    uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], window = p.u[3], cap = p.u[4];
    float scale = as_type<float>(p.u[5]);
    ulong layer_off = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    bool do_wht = (p.u[8] != 0u);
    uint kvh = tgid.x, b = tgid.y;
    if (kvh >= Hkv || b >= B) return;

    uint slot_idx = slot_ids[b];
    uint pos = slot_pos[b];
    uint t0 = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint t1 = pos + 1u;
    ulong kv_bytes = ulong(Hkv) * 80ul;
    ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_bytes;
    const device uchar *Kb = k_slab + sbase;
    const device uchar *Vb = v_slab + sbase;

    uint h0 = kvh * 16u + simd * 2u, h1 = h0 + 1u, d0 = lane * 4u;
    ulong qrow = ulong(b) * ulong(Hq) * 128ul;
    float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h0) * 128ul + d0) * scale;
    float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h1) * 128ul + d0) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    threadgroup float ks[4][128], vs[4][128];

    for (uint tb = t0; tb < t1; tb += 4u) {
        uint valid = min(4u, t1 - tb);
        gl_q4_kv_load_tg_tile(Kb, Vb, ks, vs, tb, valid, cap, kv_bytes, kvh, lid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv));
            float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
            float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

            float s1 = simd_sum(dot(qv1, kv));
            float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
            float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 y0 = o0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    float4 y1 = o1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    if (do_wht) { y0 = gl_wht128_contig(y0, lane); y1 = gl_wht128_contig(y1, lane); }
    float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h0) * 128ul + d0);
    float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h1) * 128ul + d0);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h0) * 128ul + d0) = y0;
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h1) * 128ul + d0) = y1;
}

// Cascade Stage 2: reduce NAX prefix partials (log2 max!) + merge private suffix + optional WHT + gate.
// buf0: q, buf1: g, buf2: k_suf, buf3: v_suf, buf4: slot_ids, buf5: slot_pos, buf6: out, buf7: part_o, buf8: part_ml
// u0=B, u1=Hq, u2=Hkv, u3=window, u4=suf_cap, u5=scale_bits, u6=layer_off_lo, u7=layer_off_hi, u8=prefix_len, u9=S, u10=do_wht
// Dispatch: (Hkv, B) TGs of 256 threads.
template <bool IsQ4>
inline void gl_decode_attn_gqa16_cascade_merge_impl(
    const device float *q_buf,
    const device float *g_buf,
    const device uchar *k_slab,
    const device uchar *v_slab,
    const device uint *slot_ids,
    const device uint *slot_pos,
    device float *out_buf,
    const device float *part_o,
    const device float2 *part_ml,
    threadgroup float ks[4][128],
    threadgroup float vs[4][128],
    constant GLParams &p,
    uint2 tgid, uint lid, uint simd, uint lane) {
    uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], window = p.u[3], suf_cap = p.u[4];
    float scale = as_type<float>(p.u[5]);
    ulong layer_off = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    uint P = p.u[8], S = max(p.u[9], 1u);
    bool do_wht = IsQ4 && (p.u[10] != 0u);
    uint kvh = tgid.x, b = tgid.y;
    if (kvh >= Hkv || b >= B) return;

    uint h0 = kvh * 16u + simd * 2u, h1 = h0 + 1u, d0 = lane * 4u;
    float gm2_0 = -FLT_MAX, gm2_1 = -FLT_MAX;
    for (uint sp = 0u; sp < S; ++sp) {
        float2 ml0 = part_ml[(ulong(h0) * S + sp) * B + b];
        float2 ml1 = part_ml[(ulong(h1) * S + sp) * B + b];
        if (ml0.y > 0.0f) gm2_0 = max(gm2_0, ml0.x);
        if (ml1.y > 0.0f) gm2_1 = max(gm2_1, ml1.x);
    }
    float l0 = 0.0f, l1 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint sp = 0u; sp < S; ++sp) {
        ulong off0 = (ulong(h0) * S + sp) * B + b;
        ulong off1 = (ulong(h1) * S + sp) * B + b;
        float2 ml0 = part_ml[off0];
        float2 ml1 = part_ml[off1];
        if (ml0.y > 0.0f) {
            float w = fast::exp2(ml0.x - gm2_0);
            l0 += w * ml0.y;
            o0 += w * (*reinterpret_cast<const device float4 *>(part_o + off0 * 128ul + d0));
        }
        if (ml1.y > 0.0f) {
            float w = fast::exp2(ml1.x - gm2_1);
            l1 += w * ml1.y;
            o1 += w * (*reinterpret_cast<const device float4 *>(part_o + off1 * 128ul + d0));
        }
    }
    float m0 = (l0 > 0.0f) ? (gm2_0 * M_LN2_F) : -INFINITY;
    float m1 = (l1 > 0.0f) ? (gm2_1 * M_LN2_F) : -INFINITY;

    uint slot_idx = slot_ids[b];
    uint pos = slot_pos[b];
    uint t0 = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint s_start = max(t0, P);
    uint t1 = pos + 1u;
    ulong qrow = ulong(b) * ulong(Hq) * 128ul;

    if (s_start < t1) {
        float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h0) * 128ul + d0) * scale;
        float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h1) * 128ul + d0) * scale;
        if (IsQ4) {
            ulong kv_bytes = ulong(Hkv) * 80ul;
            ulong sbase = layer_off + ulong(slot_idx) * ulong(suf_cap) * kv_bytes;
            const device uchar *Kb = k_slab + sbase;
            const device uchar *Vb = v_slab + sbase;
            for (uint tb = s_start; tb < t1; tb += 4u) {
                uint valid = min(4u, t1 - tb);
                gl_q4_kv_load_tg_tile(Kb, Vb, ks, vs, tb - P, valid, suf_cap, kv_bytes, kvh, lid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < valid; ++j) {
                    float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
                    float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
                    float s0 = simd_sum(dot(qv0, kv));
                    float nm0 = max(m0, s0);
                    float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
                    float e0 = metal::precise::exp(s0 - nm0);
                    m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

                    float s1 = simd_sum(dot(qv1, kv));
                    float nm1 = max(m1, s1);
                    float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
                    float e1 = metal::precise::exp(s1 - nm1);
                    m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            ulong kv_stride = ulong(Hkv) * 128ul;
            ulong sbase = layer_off + ulong(slot_idx) * ulong(suf_cap) * kv_stride;
            const device ushort *Kb = reinterpret_cast<const device ushort *>(k_slab) + sbase;
            const device ushort *Vb = reinterpret_cast<const device ushort *>(v_slab) + sbase;
            uint tk = lid >> 6u;
            uint dl = (lid & 63u) << 1u;
            for (uint tb = s_start; tb < t1; tb += 4u) {
                uint valid = min(4u, t1 - tb);
                if (tk < valid) {
                    ulong base = ulong((tb - P + tk) % suf_cap) * kv_stride + ulong(kvh) * 128ul + dl;
                    ks[tk][dl + 0u] = gl_bf16_bits_to_f32(Kb[base + 0u]);
                    ks[tk][dl + 1u] = gl_bf16_bits_to_f32(Kb[base + 1u]);
                    vs[tk][dl + 0u] = gl_bf16_bits_to_f32(Vb[base + 0u]);
                    vs[tk][dl + 1u] = gl_bf16_bits_to_f32(Vb[base + 1u]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < valid; ++j) {
                    float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
                    float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
                    float s0 = simd_sum(dot(qv0, kv));
                    float nm0 = max(m0, s0);
                    float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0);
                    float e0 = metal::precise::exp(s0 - nm0);
                    m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;

                    float s1 = simd_sum(dot(qv1, kv));
                    float nm1 = max(m1, s1);
                    float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1);
                    float e1 = metal::precise::exp(s1 - nm1);
                    m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float4 y0 = o0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    float4 y1 = o1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    if (do_wht) { y0 = gl_wht128_contig(y0, lane); y1 = gl_wht128_contig(y1, lane); }
    float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h0) * 128ul + d0);
    float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h1) * 128ul + d0);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h0) * 128ul + d0) = y0;
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h1) * 128ul + d0) = y1;
}

kernel void gl_decode_attn_gqa16_cascade_merge_bf16(
    const device float *q_buf [[buffer(0)]], const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]], const device uchar *v_slab [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]], const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]], const device float *part_o [[buffer(7)]],
    const device float2 *part_ml [[buffer(8)]], constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ks[4][128], vs[4][128];
    gl_decode_attn_gqa16_cascade_merge_impl<false>(q_buf, g_buf, k_slab, v_slab, slot_ids, slot_pos, out_buf, part_o, part_ml, ks, vs, p, tgid, lid2.x, simd, lane);
}

kernel void gl_decode_attn_gqa16_cascade_merge_q4(
    const device float *q_buf [[buffer(0)]], const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]], const device uchar *v_slab [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]], const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]], const device float *part_o [[buffer(7)]],
    const device float2 *part_ml [[buffer(8)]], constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ks[4][128], vs[4][128];
    gl_decode_attn_gqa16_cascade_merge_impl<true>(q_buf, g_buf, k_slab, v_slab, slot_ids, slot_pos, out_buf, part_o, part_ml, ks, vs, p, tgid, lid2.x, simd, lane);
}

// MSL 3.2 Cascade fallback: scans shared prefix slab (buf7/8) then private suffix slab (buf2/3).
// u0=B, u1=Hq, u2=Hkv, u3=window, u4=suf_cap, u5=scale_bits, u6=suf_off_lo, u7=suf_off_hi,
// u8=prefix_len, u9=pfx_cap, u10=pfx_off_lo, u11=pfx_off_hi, u12=do_wht
template <bool IsQ4>
inline void gl_decode_attn_gqa16_cascade_m3_impl(
    const device float *q_buf, const device float *g_buf,
    const device uchar *k_suf, const device uchar *v_suf,
    const device uint *slot_ids, const device uint *slot_pos,
    device float *out_buf,
    const device uchar *k_pfx, const device uchar *v_pfx,
    threadgroup float ks[4][128], threadgroup float vs[4][128],
    constant GLParams &p,
    uint2 tgid, uint lid, uint simd, uint lane) {
    uint B = p.u[0], Hq = p.u[1], Hkv = p.u[2], window = p.u[3], suf_cap = p.u[4];
    float scale = as_type<float>(p.u[5]);
    ulong suf_off = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    uint P = p.u[8], pfx_cap = p.u[9];
    ulong pfx_off = ulong(p.u[10]) | (ulong(p.u[11]) << 32u);
    bool do_wht = IsQ4 && (p.u[12] != 0u);
    uint kvh = tgid.x, b = tgid.y;
    if (kvh >= Hkv || b >= B) return;

    uint slot_idx = slot_ids[b], pos = slot_pos[b];
    uint t0 = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    uint t1 = pos + 1u;
    uint h0 = kvh * 16u + simd * 2u, h1 = h0 + 1u, d0 = lane * 4u;
    ulong qrow = ulong(b) * ulong(Hq) * 128ul;
    float4 qv0 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h0) * 128ul + d0) * scale;
    float4 qv1 = *reinterpret_cast<const device float4 *>(q_buf + qrow + ulong(h1) * 128ul + d0) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    uint p_end = min(P, t1);
    ulong kv_stride_f = IsQ4 ? (ulong(Hkv) * 80ul) : (ulong(Hkv) * 128ul);
    for (uint tb = t0; tb < p_end; tb += 4u) {
        uint valid = min(4u, p_end - tb);
        if (IsQ4) {
            gl_q4_kv_load_tg_tile(k_pfx + pfx_off, v_pfx + pfx_off, ks, vs, tb, valid, pfx_cap, kv_stride_f, kvh, lid);
        } else {
            uint tk = lid >> 6u, dl = (lid & 63u) << 1u;
            if (tk < valid) {
                const device ushort *Kb = reinterpret_cast<const device ushort *>(k_pfx) + pfx_off;
                const device ushort *Vb = reinterpret_cast<const device ushort *>(v_pfx) + pfx_off;
                ulong base = ulong((tb + tk) % pfx_cap) * kv_stride_f + ulong(kvh) * 128ul + dl;
                ks[tk][dl] = gl_bf16_bits_to_f32(Kb[base]); ks[tk][dl + 1u] = gl_bf16_bits_to_f32(Kb[base + 1u]);
                vs[tk][dl] = gl_bf16_bits_to_f32(Vb[base]); vs[tk][dl + 1u] = gl_bf16_bits_to_f32(Vb[base + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv)); float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0); float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;
            float s1 = simd_sum(dot(qv1, kv)); float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1); float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint s_start = max(t0, P);
    ulong sbase = suf_off + ulong(slot_idx) * ulong(suf_cap) * kv_stride_f;
    for (uint tb = s_start; tb < t1; tb += 4u) {
        uint valid = min(4u, t1 - tb);
        if (IsQ4) {
            gl_q4_kv_load_tg_tile(k_suf + sbase, v_suf + sbase, ks, vs, tb - P, valid, suf_cap, kv_stride_f, kvh, lid);
        } else {
            uint tk = lid >> 6u, dl = (lid & 63u) << 1u;
            if (tk < valid) {
                const device ushort *Kb = reinterpret_cast<const device ushort *>(k_suf) + sbase;
                const device ushort *Vb = reinterpret_cast<const device ushort *>(v_suf) + sbase;
                ulong base = ulong((tb - P + tk) % suf_cap) * kv_stride_f + ulong(kvh) * 128ul + dl;
                ks[tk][dl] = gl_bf16_bits_to_f32(Kb[base]); ks[tk][dl + 1u] = gl_bf16_bits_to_f32(Kb[base + 1u]);
                vs[tk][dl] = gl_bf16_bits_to_f32(Vb[base]); vs[tk][dl + 1u] = gl_bf16_bits_to_f32(Vb[base + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < valid; ++j) {
            float4 kv = *reinterpret_cast<const threadgroup float4 *>(&ks[j][d0]);
            float4 vv = *reinterpret_cast<const threadgroup float4 *>(&vs[j][d0]);
            float s0 = simd_sum(dot(qv0, kv)); float nm0 = max(m0, s0);
            float f0 = (m0 == -INFINITY) ? 0.0f : metal::precise::exp(m0 - nm0); float e0 = metal::precise::exp(s0 - nm0);
            m0 = nm0; l0 = l0 * f0 + e0; o0 = o0 * f0 + e0 * vv;
            float s1 = simd_sum(dot(qv1, kv)); float nm1 = max(m1, s1);
            float f1 = (m1 == -INFINITY) ? 0.0f : metal::precise::exp(m1 - nm1); float e1 = metal::precise::exp(s1 - nm1);
            m1 = nm1; l1 = l1 * f1 + e1; o1 = o1 * f1 + e1 * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 y0 = o0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    float4 y1 = o1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    if (do_wht) { y0 = gl_wht128_contig(y0, lane); y1 = gl_wht128_contig(y1, lane); }
    float4 g0 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h0) * 128ul + d0);
    float4 g1 = *reinterpret_cast<const device float4 *>(g_buf + qrow + ulong(h1) * 128ul + d0);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) { y0[c] *= gl_sigmoid(g0[c]); y1[c] *= gl_sigmoid(g1[c]); }
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h0) * 128ul + d0) = y0;
    *reinterpret_cast<device float4 *>(out_buf + qrow + ulong(h1) * 128ul + d0) = y1;
}

kernel void gl_decode_attn_gqa16_cascade_m3_bf16(
    const device float *q_buf [[buffer(0)]], const device float *g_buf [[buffer(1)]],
    const device uchar *k_suf [[buffer(2)]], const device uchar *v_suf [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]], const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]], const device uchar *k_pfx [[buffer(7)]],
    const device uchar *v_pfx [[buffer(8)]], constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ks[4][128], vs[4][128];
    gl_decode_attn_gqa16_cascade_m3_impl<false>(q_buf, g_buf, k_suf, v_suf, slot_ids, slot_pos, out_buf, k_pfx, v_pfx, ks, vs, p, tgid, lid2.x, simd, lane);
}

kernel void gl_decode_attn_gqa16_cascade_m3_q4(
    const device float *q_buf [[buffer(0)]], const device float *g_buf [[buffer(1)]],
    const device uchar *k_suf [[buffer(2)]], const device uchar *v_suf [[buffer(3)]],
    const device uint *slot_ids [[buffer(4)]], const device uint *slot_pos [[buffer(5)]],
    device float *out_buf [[buffer(6)]], const device uchar *k_pfx [[buffer(7)]],
    const device uchar *v_pfx [[buffer(8)]], constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ks[4][128], vs[4][128];
    gl_decode_attn_gqa16_cascade_m3_impl<true>(q_buf, g_buf, k_suf, v_suf, slot_ids, slot_pos, out_buf, k_pfx, v_pfx, ks, vs, p, tgid, lid2.x, simd, lane);
}

// MSL 3.2 causal/tree attention for Q4 KV (u10=is_tree, u11=do_wht).
// Dispatch: (T, Hq) TGs of 128 threads.
kernel void gl_attention_q4_m3(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]],
    const device uchar *v_slab [[buffer(3)]],
    device float *out_buf [[buffer(4)]],
    const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], Hq = p.u[1], Hkv = p.u[2], pos0 = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    uint slot_idx = p.u[9];
    bool is_tree = (p.u[10] != 0u);
    bool do_wht = (p.u[11] != 0u);
    uint r = tgid.x, h = tgid.y;
    if (r >= T || h >= Hq) return;
    uint kvh = h / (Hq / Hkv);
    uint rpos = is_tree ? (pos0 + tree_depth[r]) : (pos0 + r);
    ulong rmask = is_tree ? tree_mask[r] : 0ul;
    uint start = (window != 0u && rpos + 1u > window) ? (rpos + 1u - window) : 0u;
    uint end_pos = is_tree ? (pos0 + T) : (rpos + 1u);
    ulong kv_bytes = ulong(Hkv) * 80ul;
    ulong sbase = layer_off + ulong(slot_idx) * ulong(cap) * kv_bytes;
    const device uchar *Kb = k_slab + sbase;
    const device uchar *Vb = v_slab + sbase;

    uint d0 = lane * 4u;
    ulong qoff = ulong(r) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    for (uint t = start + simd; t < end_pos; t += 4u) {
        if (is_tree && t >= pos0) {
            if (((rmask >> (t - pos0)) & 1ul) == 0ul) continue;
        }
        ulong off = ulong(t % cap) * kv_bytes + ulong(kvh) * 80ul;
        float4 kv = gl_q4_kv_ld4(Kb + off, d0);
        float4 vv = gl_q4_kv_ld4(Vb + off, d0);
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }
    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float4 y = (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * ((gs > 0.0f) ? (1.0f / gs) : 0.0f);
        if (do_wht) y = gl_wht128_contig(y, lane);
        float4 g = *reinterpret_cast<const device float4 *>(g_buf + qoff + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) y[c] *= gl_sigmoid(g[c]);
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) = y;
    }
}

// MSL 3.2 batched tree-mask attention (BF16 or Q4 KV, optional Cascade shared-prefix).
// u9=is_q4, u10=do_wht, u11=P(0 => no cascade), u12=pfx_cap, u13=pfxOffLo, u14=pfxOffHi
// Dispatch: (B * K, Hq) TGs of 128 threads.
kernel void gl_attention_tree_batched_m3(
    const device float *q_buf [[buffer(0)]],
    const device float *g_buf [[buffer(1)]],
    const device uchar *k_slab [[buffer(2)]],
    const device uchar *v_slab [[buffer(3)]],
    device float *out_buf [[buffer(4)]],
    const device ulong *tree_mask [[buffer(5)]],
    const device uint *tree_depth [[buffer(6)]],
    const device uint *slot_pos [[buffer(7)]],
    const device uchar *pfx_k [[buffer(8)]],
    const device uchar *pfx_v [[buffer(9)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint K = p.u[0], Hq = p.u[1], Hkv = p.u[2], B = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong layer_off = ulong(p.u[7]) | (ulong(p.u[8]) << 32u);
    bool is_q4 = (p.u[9] != 0u);
    bool do_wht = is_q4 && (p.u[10] != 0u);
    uint P = p.u[11], pfx_cap = p.u[12];
    ulong pfx_off = ulong(p.u[13]) | (ulong(p.u[14]) << 32u);
    uint gr = tgid.x, h = tgid.y;
    if (gr >= B * K || h >= Hq) return;
    uint ab = gr / K;
    uint pos0 = slot_pos[ab];
    uint kvh = h / (Hq / Hkv);
    uint rpos = pos0 + tree_depth[gr];
    ulong rmask = tree_mask[gr];
    uint start = (window != 0u && rpos + 1u > window) ? (rpos + 1u - window) : 0u;
    uint end_pos = pos0 + K;
    ulong row_units = is_q4 ? (ulong(Hkv) * 80ul) : (ulong(Hkv) * 128ul);
    ulong sbase = layer_off + ulong(ab) * ulong(cap) * row_units;

    uint d0 = lane * 4u;
    ulong qoff = ulong(gr) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    for (uint t = start + simd; t < end_pos; t += 4u) {
        if (t >= pos0 && (((rmask >> (t - pos0)) & 1ul) == 0ul)) continue;
        bool in_pfx = (P > 0u) && (t < P);
        uint t_idx = in_pfx ? (t % pfx_cap) : ((P > 0u ? (t - P) : t) % cap);
        float4 kv, vv;
        if (is_q4) {
            const device uchar *ksrc = in_pfx ? (pfx_k + pfx_off) : (k_slab + sbase);
            const device uchar *vsrc = in_pfx ? (pfx_v + pfx_off) : (v_slab + sbase);
            ulong off = ulong(t_idx) * row_units + ulong(kvh) * 80ul;
            kv = gl_q4_kv_ld4(ksrc + off, d0);
            vv = gl_q4_kv_ld4(vsrc + off, d0);
        } else {
            const device ushort *Kb = in_pfx ? (reinterpret_cast<const device ushort *>(pfx_k) + pfx_off)
                                             : (reinterpret_cast<const device ushort *>(k_slab) + sbase);
            const device ushort *Vb = in_pfx ? (reinterpret_cast<const device ushort *>(pfx_v) + pfx_off)
                                             : (reinterpret_cast<const device ushort *>(v_slab) + sbase);
            ulong off = ulong(t_idx) * row_units + ulong(kvh) * 128ul + d0;
            kv = float4(gl_bf16_bits_to_f32(Kb[off]), gl_bf16_bits_to_f32(Kb[off+1]), gl_bf16_bits_to_f32(Kb[off+2]), gl_bf16_bits_to_f32(Kb[off+3]));
            vv = float4(gl_bf16_bits_to_f32(Vb[off]), gl_bf16_bits_to_f32(Vb[off+1]), gl_bf16_bits_to_f32(Vb[off+2]), gl_bf16_bits_to_f32(Vb[off+3]));
        }
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }
    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float4 y = (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * ((gs > 0.0f) ? (1.0f / gs) : 0.0f);
        if (do_wht) y = gl_wht128_contig(y, lane);
        float4 g = *reinterpret_cast<const device float4 *>(g_buf + qoff + d0);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) y[c] *= gl_sigmoid(g[c]);
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) = y;
    }
}

// Batched tree verify (u0=K, u1=B; Dispatch: B TGs of 32 threads).
kernel void gl_df_tree_verify_batched(
    const device uint *tgt_argmax [[buffer(0)]],
    const device uint *tree_toks [[buffer(1)]],
    const device uint *tree_parent [[buffer(2)]],
    device uint *out_acc_nodes [[buffer(3)]],
    device uint *out_meta_toks [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0u || b >= p.u[1]) return;
    uint K = p.u[0];
    const device uint *ta = tgt_argmax + ulong(b) * K;
    const device uint *tt = tree_toks + ulong(b) * K;
    const device uint *tp = tree_parent + ulong(b) * K;
    device uint *an = out_acc_nodes + ulong(b) * K;
    device uint *mt = out_meta_toks + ulong(b) * (K + 1u);
    uint cur = 0u, acc = 0u;
    an[0] = 0u;
    while (acc < K) {
        uint want = ta[cur];
        mt[1u + acc] = want;
        uint found = 0u;
        for (uint c = cur + 1u; c < K; ++c) {
            if (tp[c] == cur && tt[c] == want) { found = c; break; }
        }
        if (found != 0u && acc + 1u < K) { acc++; cur = found; an[acc] = cur; }
        else break;
    }
    mt[0] = acc;
}

// Unified byte-addressed KV compact (works for BF16 512 B & Q4 160 B, B=1 or B>1).
// u0=nLayers, u1=row_bytes, u2=K, u3=cap, u4=layStrBytesLo, u5=layStrBytesHi, u6=B, u7=pos0_if_b1, u8=batched
// Dispatch: (nLayers, B) TGs of 256 threads.
kernel void gl_kv_compact_tree_batched(
    device uchar *k_slab [[buffer(0)]],
    device uchar *v_slab [[buffer(1)]],
    const device uint *acc_nodes [[buffer(2)]],
    const device uint *meta_toks [[buffer(3)]],
    const device uint *slot_pos [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]]) {
    uint lid = lid2.x;
    uint li = tgid.x, b = tgid.y;
    uint nLayers = p.u[0], row_bytes = p.u[1], K = p.u[2], cap = p.u[3], B = p.u[6];
    if (li >= nLayers || b >= B) return;
    const device uint *mt = meta_toks + ulong(b) * (K + 1u);
    uint acc = mt[0];
    if (acc == 0u) return;
    const device uint *an = acc_nodes + ulong(b) * K;
    uint pos0 = (p.u[8] != 0u) ? slot_pos[b] : p.u[7];
    uint pfx = p.u[9];
    uint pos0_eff = (pos0 >= pfx) ? (pos0 - pfx) : pos0;
    ulong lay_bytes = ulong(p.u[4]) | (ulong(p.u[5]) << 32u);
    ulong sbase = ulong(li) * lay_bytes + ulong(b) * ulong(cap) * row_bytes;
    device uchar *Kb = k_slab + sbase;
    device uchar *Vb = v_slab + sbase;
    uint chunks = row_bytes >> 4u;
    for (uint j = 1u; j <= acc; ++j) {
        uint src_r = an[j];
        if (src_r == j) continue;
        ulong soff = ulong((pos0_eff + src_r) % cap) * row_bytes;
        ulong doff = ulong((pos0_eff + j) % cap) * row_bytes;
        for (uint c = lid; c < chunks; c += 256u) {
            *reinterpret_cast<device uint4 *>(Kb + doff + ulong(c) * 16ul) = *reinterpret_cast<const device uint4 *>(Kb + soff + ulong(c) * 16ul);
            *reinterpret_cast<device uint4 *>(Vb + doff + ulong(c) * 16ul) = *reinterpret_cast<const device uint4 *>(Vb + soff + ulong(c) * 16ul);
        }
    }
}

// Batched captured hidden-state compact (u0=row_floats, u1=K, u2=B; Dispatch: (ceilDiv(row_floats,256), B) x 256).
kernel void gl_cap_compact_tree_batched(
    device float *cap_buf [[buffer(0)]],
    const device uint *acc_nodes [[buffer(1)]],
    const device uint *meta_toks [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]]) {
    uint lid = lid2.x;
    uint row_floats = p.u[0], K = p.u[1], B = p.u[2];
    uint gid = tgid.x * 256u + lid;
    uint b = tgid.y;
    if (gid >= row_floats || b >= B) return;
    const device uint *mt = meta_toks + ulong(b) * (K + 1u);
    uint acc = mt[0];
    const device uint *an = acc_nodes + ulong(b) * K;
    device float *cb = cap_buf + ulong(b) * ulong(K) * row_floats;
    for (uint j = 1u; j <= acc; ++j) {
        uint src_r = an[j];
        if (src_r == j) continue;
        cb[ulong(j) * row_floats + gid] = cb[ulong(src_r) * row_floats + gid];
    }
}

// Clone slot 0's KV rows [0..len) into slots 1..B-1 across nLayers (byte-addressed, 16 B chunks).
// u0=nLayers, u1=B, u2=len, u3=cap, u4=row_bytes, u5=layStrBytesLo, u6=layStrBytesHi
// Dispatch: (nLayers, B - 1) TGs of 256 threads.
kernel void gl_kv_clone_slot0(
    device uchar *k_slab [[buffer(0)]],
    device uchar *v_slab [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]]) {
    uint lid = lid2.x;
    uint li = tgid.x, dst_b = tgid.y + 1u;
    uint nLayers = p.u[0], B = p.u[1], len = p.u[2], cap = p.u[3], row_bytes = p.u[4];
    if (li >= nLayers || dst_b >= B || (row_bytes & 15u) != 0u) return;
    len = min(len, cap);
    ulong lay_bytes = ulong(p.u[5]) | (ulong(p.u[6]) << 32u);
    ulong slot_bytes = ulong(cap) * row_bytes;
    ulong total_chunks = (ulong(len) * row_bytes) >> 4u;
    const device uint4 *ks = reinterpret_cast<const device uint4 *>(k_slab + ulong(li) * lay_bytes);
    const device uint4 *vs = reinterpret_cast<const device uint4 *>(v_slab + ulong(li) * lay_bytes);
    device uint4 *kd = reinterpret_cast<device uint4 *>(k_slab + ulong(li) * lay_bytes + ulong(dst_b) * slot_bytes);
    device uint4 *vd = reinterpret_cast<device uint4 *>(v_slab + ulong(li) * lay_bytes + ulong(dst_b) * slot_bytes);
    for (ulong c = lid; c < total_chunks; c += 256ul) {
        kd[c] = ks[c];
        vd[c] = vs[c];
    }
}

// ---- T5: Sparse down_proj via 128B-aligned split-slab W_down_T coalesced AXPY ----
// Layout for layer l:
//   w_nib: [nL][nTiles=H/256][I][32 uints = 128 B]   (g=64 along H, 100% DRAM cache-line aligned)
//   w_sb:  [nL][nTiles=H/256][I][4 uints  =  16 B]   (4x bf16 (scale, bias) packed)
// Repack down_proj [H, I] Q4 g=64 (along I) -> tile-major W_down_T [nTiles, I] Q4 g=64 (along H).
// u0=H, u1=I, u2=nTiles, u3=layer_idx; Dispatch: (nTiles * 4, I / 64) TGs of 128 threads.
kernel void gl_q4_repack_down_t(
    const device uchar *dw [[buffer(0)]],
    const device uchar *ds [[buffer(1)]],
    const device uchar *db [[buffer(2)]],
    device uchar *w_nib [[buffer(3)]],
    device uint *w_sb [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint H = p.u[0], I = p.u[1], nTiles = p.u[2], li = p.u[3];
    uint tile = tgid.x >> 2u;
    uint g = tgid.x & 3u;
    uint i_base = tgid.y * 64u;
    uint o_base = tile * 256u + g * 64u;
    if (tile >= nTiles || i_base >= I || o_base + 63u >= H) return;

    uint lid = lid2.x;
    bool al8 = (((ulong)dw & 7ul) == 0ul) && (((ulong)ds & 1ul) == 0ul) && (((ulong)db & 1ul) == 0ul);
    ulong rb = ulong(I >> 1u);
    ulong ng = ulong(I >> 6u);
    ulong grp = ulong(i_base >> 6u);
    threadgroup float mat[64][64];

    // Step 1: 128 threads load 64 rows x 64 cols (each thread loads 16 B = 32 nibbles).
    uint r = lid >> 1u;
    uint half_c = lid & 1u;
    uint row_idx = o_base + r;
    ulong s_off = ulong(row_idx) * ng * 2ul + grp * 2ul;
    float sw = al8 ? gl_ld_bf16_al2(ds, s_off) : gl_ld_bf16_u(ds, s_off);
    float bw = al8 ? gl_ld_bf16_al2(db, s_off) : gl_ld_bf16_u(db, s_off);
    ulong w_off = ulong(row_idx) * rb + ulong(i_base >> 1u) + ulong(half_c) * 16ul;
    uint4 pk = al8 ? uint4(*reinterpret_cast<const device uint2 *>(dw + w_off),
                           *reinterpret_cast<const device uint2 *>(dw + w_off + 8ul))
                   : gl_ld_u4_u(dw, w_off);
    uint c0 = half_c * 32u;
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        uint vw = pk[w];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 8u; ++b) {
            mat[r][c0 + w * 8u + b] = fma(float((vw >> (b * 4u)) & 0xfu), sw, bw);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 4 SGs quantize 64 transposed columns (g=64 along H), 32 lanes pack 64 rows -> 32 B coalesced.
    ulong l_tile_off = (ulong(li) * ulong(nTiles) + ulong(tile)) * ulong(I);
    for (uint col = simd; col < 64u; col += 4u) {
        float v0 = mat[lane * 2u][col];
        float v1 = mat[lane * 2u + 1u][col];
        float mn = simd_min(min(v0, v1));
        float mx = simd_max(max(v0, v1));
        ushort h_sc = gl_f32_to_bf16_bits((mx - mn) * (1.0f / 15.0f));
        ushort h_mn = gl_f32_to_bf16_bits(mn);
        float f_sc = gl_bf16_bits_to_f32(h_sc);
        float f_mn = gl_bf16_bits_to_f32(h_mn);
        float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
        uint q0 = uint(clamp(rint((v0 - f_mn) * inv), 0.0f, 15.0f));
        uint q1 = uint(clamp(rint((v1 - f_mn) * inv), 0.0f, 15.0f));
        ulong ni = ulong(i_base + col);
        w_nib[(l_tile_off + ni) * 128ul + ulong(g) * 32ul + ulong(lane)] = uchar(q0 | (q1 << 4u));
        if (lane == 0u) w_sb[(l_tile_off + ni) * 4ul + ulong(g)] = uint(h_sc) | (uint(h_mn) << 16u);
    }
}

// Compute RMS(z) and compact active neurons |z[i]| >= tau * rms(z) into (idx, z_act, n_act) with zero host sync.
// buf0: z[I], buf1: idx[I], buf2: z_act[I], buf3: n_act[4]
// u0=I, u1=tau_bits; Dispatch: 1 TG of 1024 threads.
kernel void gl_z_compact_active(
    const device float *z [[buffer(0)]],
    device uint *idx [[buffer(1)]],
    device float *z_act [[buffer(2)]],
    device uint *n_act_buf [[buffer(3)]],
    constant GLParams &p [[buffer(11)]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint I = p.u[0];
    float tau = as_type<float>(p.u[1]);
    threadgroup float pss[32];
    threadgroup float thr_tg;
    threadgroup atomic_uint cnt_tg;

    float ss = 0.0f;
    for (uint i = lid; i < I; i += 1024u) {
        float v = z[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) pss[simd] = ss;
    if (lid == 0u) atomic_store_explicit(&cnt_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(pss[lane]);
        if (lane == 0u) thr_tg = tau * metal::precise::sqrt(tot / float(max(I, 1u)) + 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float thr = thr_tg;

    for (uint base = 0u; base < I; base += 1024u) {
        uint i = base + lid;
        float v = (i < I) ? z[i] : 0.0f;
        bool keep = (i < I) && (fabs(v) >= thr);
        uint local_off = simd_prefix_exclusive_sum(keep ? 1u : 0u);
        uint simd_tot = simd_sum(keep ? 1u : 0u);
        uint sg_base = 0u;
        if (lane == 0u && simd_tot > 0u) {
            sg_base = atomic_fetch_add_explicit(&cnt_tg, simd_tot, memory_order_relaxed);
        }
        sg_base = simd_broadcast_first(sg_base);
        if (keep) {
            uint pos = sg_base + local_off;
            idx[pos] = i;
            z_act[pos] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) n_act_buf[0] = atomic_load_explicit(&cnt_tg, memory_order_relaxed);
}

// 128B-aligned split-slab coalesced W_down_T AXPY (zero atomics, split-K=32, 740 GB/s @ 100%).
// buf0: w_nib, buf1: w_sb, buf2: z_act, buf3: idx, buf4: n_act_buf, buf5: partials[S_k, H]
// u0=I, u1=H, u2=S_k, u3=layer_idx, u4=nTiles; Dispatch: (nTiles, S_k) TGs of 128 threads.
kernel void gl_q4_down_t128_sk(
    const device uint *w_nib [[buffer(0)]],
    const device uint *w_sb [[buffer(1)]],
    const device float *z_act [[buffer(2)]],
    const device uint *idx [[buffer(3)]],
    const device uint *n_act_buf [[buffer(4)]],
    device float *partials [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint tile = tgid.x, sp = tgid.y;
    uint I = p.u[0], H = p.u[1], S_k = p.u[2], li = p.u[3], nTiles = p.u[4];
    uint n_act = n_act_buf[0];
    uint chunk = (n_act + S_k - 1u) / S_k;
    uint k0 = sp * chunk, k1 = min(n_act, k0 + chunk);
    ulong l_tile_off = (ulong(li) * ulong(nTiles) + ulong(tile)) * ulong(I);
    const device uint *nb = w_nib + l_tile_off * 32ul;
    const device uint *sb = w_sb + l_tile_off * 4ul;
    uint g = lane >> 3u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint k = k0 + simd; k < k1; k += 4u) {
        uint ni = idx[k];
        float z = z_act[k];
        uint vw = nb[ulong(ni) * 32ul + lane];
        uint sbp = sb[ulong(ni) * 4ul + g];
        float sw = gl_bf16_bits_to_f32(ushort(sbp & 0xffffu)) * z;
        float bw = gl_bf16_bits_to_f32(ushort(sbp >> 16u)) * z;
        float4 q0 = float4(float(vw & 0xfu), float((vw >> 4u) & 0xfu), float((vw >> 8u) & 0xfu), float((vw >> 12u) & 0xfu));
        float4 q1 = float4(float((vw >> 16u) & 0xfu), float((vw >> 20u) & 0xfu), float((vw >> 24u) & 0xfu), float((vw >> 28u) & 0xfu));
        a0 = fma(q0, sw, a0 + bw);
        a1 = fma(q1, sw, a1 + bw);
    }
    threadgroup float4 t0[4][32], t1[4][32];
    t0[simd][lane] = a0; t1[simd][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float4 s0 = t0[0][lane] + t0[1][lane] + t0[2][lane] + t0[3][lane];
        float4 s1 = t1[0][lane] + t1[1][lane] + t1[2][lane] + t1[3][lane];
        uint o = tile * 256u + lane * 8u;
        if (o + 7u < H) {
            *reinterpret_cast<device float4 *>(partials + ulong(sp) * H + o + 0u) = s0;
            *reinterpret_cast<device float4 *>(partials + ulong(sp) * H + o + 4u) = s1;
        }
    }
}

kernel void gl_q4_down_t_reduce(
    const device float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint H = p.u[0], S_k = p.u[1];
    if (gid >= H) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < S_k; ++sp) s += partials[ulong(sp) * H + gid];
    out[gid] = s;
}

// ---- T6: Uniform Q3 g=64 affine FFN (3.50 b/w active, packed 24-bit per 8 weights, 6 uints / 64w) ----

inline float gl_q3_dot8(uint v24, float4 x0, float4 x1) {
    float4 w0 = float4(float(v24 & 7u), float((v24 >> 3u) & 7u), float((v24 >> 6u) & 7u), float((v24 >> 9u) & 7u));
    float4 w1 = float4(float((v24 >> 12u) & 7u), float((v24 >> 15u) & 7u), float((v24 >> 18u) & 7u), float((v24 >> 21u) & 7u));
    return dot(w0, x0) + dot(w1, x1);
}

inline uint gl_q3_pack8(const thread uint *q) {
    return q[0] | (q[1] << 3u) | (q[2] << 6u) | (q[3] << 9u) |
           (q[4] << 12u) | (q[5] << 15u) | (q[6] << 18u) | (q[7] << 21u);
}

// Repack one Q4 g=64 matrix [N, K] into packed Q3 g=64 affine (6 uints + half scale + half bias per group).
// buf0: wq4, buf1: sq4, buf2: bq4, buf3: wq3(uint*), buf4: sq3(half*), buf5: bq3(half*)
// u0=N, u1=K; Dispatch: ceilDiv(N * (K/64), 256) TGs of 256 threads.
kernel void gl_q3_repack_from_q4(
    const device uchar *wq4 [[buffer(0)]],
    const device uchar *sq4 [[buffer(1)]],
    const device uchar *bq4 [[buffer(2)]],
    device uint *wq3 [[buffer(3)]],
    device half *sq3 [[buffer(4)]],
    device half *bq3 [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint N = p.u[0], K = p.u[1];
    uint ng = K >> 6u;
    ulong total = ulong(N) * ulong(ng);
    if (ulong(gid) >= total) return;
    uint row = uint(ulong(gid) / ulong(ng));
    uint g = uint(ulong(gid) - ulong(row) * ulong(ng));
    bool al4 = (((ulong)wq4 & 3ul) == 0ul) && (((ulong)sq4 & 1ul) == 0ul) && (((ulong)bq4 & 1ul) == 0ul);
    ulong rb = ulong(K >> 1u);
    ulong sb_off = (ulong(row) * ulong(ng) + ulong(g)) * 2ul;
    float sw = al4 ? gl_ld_bf16_al2(sq4, sb_off) : gl_ld_bf16_u(sq4, sb_off);
    float bw = al4 ? gl_ld_bf16_al2(bq4, sb_off) : gl_ld_bf16_u(bq4, sb_off);
    const device uchar *wp = wq4 + ulong(row) * rb + ulong(g) * 32ul;

    float w[64];
    float mn = FLT_MAX, mx = -FLT_MAX;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        uint vw = al4 ? *reinterpret_cast<const device uint *>(wp + ulong(i) * 4ul)
                      : gl_ld_u32_u(wp, ulong(i) * 4ul);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float v = fma(float((vw >> (j * 4u)) & 0xfu), sw, bw);
            w[i * 8u + j] = v;
            mn = min(mn, v);
            mx = max(mx, v);
        }
    }
    half h_sc = (mx > mn) ? half((mx - mn) * (1.0f / 7.0f)) : half(1.0f);
    half h_mn = half(mn);
    float f_sc = float(h_sc);
    float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
    float f_mn = float(h_mn);

    uint v[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        uint q[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            q[j] = uint(clamp(rint((w[i * 8u + j] - f_mn) * inv_sc), 0.0f, 7.0f));
        }
        v[i] = gl_q3_pack8(q);
    }
    ulong gi = ulong(row) * ulong(ng) + ulong(g);
    device uint *dst = wq3 + gi * 6ul;
    dst[0] = v[0] | (v[1] << 24u);
    dst[1] = (v[1] >> 8u) | (v[2] << 16u);
    dst[2] = (v[2] >> 16u) | (v[3] << 8u);
    dst[3] = v[4] | (v[5] << 24u);
    dst[4] = (v[5] >> 8u) | (v[6] << 16u);
    dst[5] = (v[6] >> 16u) | (v[7] << 8u);
    sq3[gi] = h_sc;
    bq3[gi] = h_mn;
}

// Fused gate + up + SiLU(gate)*up Q3 g=64 decode GEMV (T=1, 1 gate + 1 up / SG).
// buf0: x[K], buf1: gw, buf2: gs(half), buf3: gb(half), buf4: uw, buf5: us(half), buf6: ub(half), buf7: y[M]
// u0=M, u1=K; Dispatch: ceilDiv(M, 4) TGs of 128 threads.
kernel void gl_q3_gate_up_swiglu_r1(
    const device float *x [[buffer(0)]],
    const device uchar *gw [[buffer(1)]],
    const device half *gs [[buffer(2)]],
    const device half *gb [[buffer(3)]],
    const device uchar *uw [[buffer(4)]],
    const device half *us [[buffer(5)]],
    const device half *ub [[buffer(6)]],
    device float *y [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint M = p.u[0], K = p.u[1];
    uint col = gid >> 5u;
    if (col >= M) return;
    uint ng = K >> 6u;
    ulong rb = ulong(ng) * 24ul;
    const device uchar *gwr = gw + ulong(col) * rb;
    const device half *gsr = gs + ulong(col) * ulong(ng);
    const device half *gbr = gb + ulong(col) * ulong(ng);
    const device uchar *uwr = uw + ulong(col) * rb;
    const device half *usr = us + ulong(col) * ulong(ng);
    const device half *ubr = ub + ulong(col) * ulong(ng);
    float gacc = 0.0f, uacc = 0.0f;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x);
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        uint q4 = k0 >> 2u;
        float4 v0 = x4[q4 + 0u], v1 = x4[q4 + 1u], v2 = x4[q4 + 2u], v3 = x4[q4 + 3u];
        float4 v4 = x4[q4 + 4u], v5 = x4[q4 + 5u], v6 = x4[q4 + 6u], v7 = x4[q4 + 7u];
        float4 xs = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        uint g = k0 >> 6u, sub = (k0 >> 5u) & 1u;
        ulong bo = ulong(g) * 24ul + ulong(sub) * 12ul;
        const device uint *gp = reinterpret_cast<const device uint *>(gwr + bo);
        uint w0 = gp[0], w1 = gp[1], w2 = gp[2];
        float gd = (gl_q3_dot8(w0 & 0xffffffu, v0, v1)
                 +  gl_q3_dot8((w0 >> 24u) | ((w1 & 0xffffu) << 8u), v2, v3))
                 + (gl_q3_dot8((w1 >> 16u) | ((w2 & 0xffu) << 16u), v4, v5)
                 +  gl_q3_dot8(w2 >> 8u, v6, v7));
        gacc = fma(float(gsr[g]), gd, fma(float(gbr[g]), xsum, gacc));
        const device uint *up = reinterpret_cast<const device uint *>(uwr + bo);
        w0 = up[0]; w1 = up[1]; w2 = up[2];
        float ud = (gl_q3_dot8(w0 & 0xffffffu, v0, v1)
                 +  gl_q3_dot8((w0 >> 24u) | ((w1 & 0xffffu) << 8u), v2, v3))
                 + (gl_q3_dot8((w1 >> 16u) | ((w2 & 0xffu) << 16u), v4, v5)
                 +  gl_q3_dot8(w2 >> 8u, v6, v7));
        uacc = fma(float(usr[g]), ud, fma(float(ubr[g]), xsum, uacc));
    }
    float gtot = simd_sum(gacc);
    float utot = simd_sum(uacc);
    if (lane == 0u) y[col] = gl_silu(gtot) * utot;
}

// Q3 g=64 affine decode GEMV (T=1, 2 output rows / SG).
// buf0: x[K], buf1: wb, buf2: sb(half), buf3: bb(half), buf4: y[N]
// u0=N, u1=K; Dispatch: ceilDiv(N, 8) TGs of 128 threads.
kernel void gl_q3_gemv_r2(
    const device float *x [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device half *sb [[buffer(2)]],
    const device half *bb [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint N = p.u[0], K = p.u[1], col0 = (gid >> 5u) * 2u;
    if (col0 >= N) return;
    uint ng = K >> 6u;
    ulong rb = ulong(ng) * 24ul;
    float a0 = 0.0f, a1 = 0.0f;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x);
    for (uint k0 = lane * 32u; k0 < K; k0 += 1024u) {
        uint q4 = k0 >> 2u;
        float4 v0 = x4[q4 + 0u], v1 = x4[q4 + 1u], v2 = x4[q4 + 2u], v3 = x4[q4 + 3u];
        float4 v4 = x4[q4 + 4u], v5 = x4[q4 + 5u], v6 = x4[q4 + 6u], v7 = x4[q4 + 7u];
        float4 xs = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        uint g = k0 >> 6u, sub = (k0 >> 5u) & 1u;
        ulong bo = ulong(g) * 24ul + ulong(sub) * 12ul;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            uint c = col0 + r;
            if (c < N) {
                const device uint *wp = reinterpret_cast<const device uint *>(wb + ulong(c) * rb + bo);
                uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
                float d = (gl_q3_dot8(w0 & 0xffffffu, v0, v1)
                        +  gl_q3_dot8((w0 >> 24u) | ((w1 & 0xffffu) << 8u), v2, v3))
                        + (gl_q3_dot8((w1 >> 16u) | ((w2 & 0xffu) << 16u), v4, v5)
                        +  gl_q3_dot8(w2 >> 8u, v6, v7));
                float sw = float(sb[ulong(c) * ulong(ng) + g]);
                float bw = float(bb[ulong(c) * ulong(ng) + g]);
                if (r == 0u) a0 = fma(sw, d, fma(bw, xsum, a0));
                else         a1 = fma(sw, d, fma(bw, xsum, a1));
            }
        }
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1);
    if (lane == 0u) {
        y[col0] = t0;
        if (col0 + 1u < N) y[col0 + 1u] = t1;
    }
}

// Pure MSL 3.2 multi-row Q3 g=64 affine GEMM fallback (--force-m3).
// buf0: x[T, K], buf1: wb, buf2: sb(half), buf3: bb(half), buf4: y[T, M]
// u0=T, u1=M, u2=K, u3=row0; Dispatch: (ceilDiv(M, 4), ceilDiv(T, 8)) of 128 threads.
kernel void gl_q3_gemm_m3(
    const device float *x [[buffer(0)]],
    const device uchar *wb [[buffer(1)]],
    const device half *sb [[buffer(2)]],
    const device half *bb [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.u[0], M = p.u[1], K = p.u[2], row0_base = p.u[3];
    uint col = tgid.x * 4u + simd;
    uint r0 = row0_base + tgid.y * 8u;
    if (col >= M || r0 >= T) return;
    uint cr = min(8u, T - r0);

    uint ng = K >> 6u;
    ulong rb = ulong(ng) * 24ul;
    const device uchar *wrow = wb + ulong(col) * rb;
    const device half *srow = sb + ulong(col) * ulong(ng);
    const device half *brow = bb + ulong(col) * ulong(ng);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint g = lane; g < ng; g += 32u) {
        float sw = float(srow[g]);
        float bw = float(brow[g]);
        const device uint *wp = reinterpret_cast<const device uint *>(wrow + ulong(g) * 24ul);
        uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3], u4 = wp[4], u5 = wp[5];
        uint v[8] = {
            u0 & 0xffffffu,
            (u0 >> 24u) | ((u1 & 0xffffu) << 8u),
            (u1 >> 16u) | ((u2 & 0xffu) << 16u),
            u2 >> 8u,
            u3 & 0xffffffu,
            (u3 >> 24u) | ((u4 & 0xffffu) << 8u),
            (u4 >> 16u) | ((u5 & 0xffu) << 16u),
            u5 >> 8u
        };
        uint kbase = g << 6u;
        for (uint r = 0u; r < cr; ++r) {
            const device float4 *x4 = reinterpret_cast<const device float4 *>(x + ulong(r0 + r) * K + kbase);
            float d = 0.0f;
            float xsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                float4 a = x4[i * 2u + 0u];
                float4 b = x4[i * 2u + 1u];
                d += gl_q3_dot8(v[i], a, b);
                xsum += (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
            }
            acc[r] = fma(sw, d, fma(bw, xsum, acc[r]));
        }
    }
    for (uint r = 0u; r < cr; ++r) {
        float tot = simd_sum(acc[r]);
        if (lane == 0u) y[ulong(r0 + r) * M + col] = tot;
    }
}

// ---- T9: 4-way fused Q+K+V+G T=1 GEMV & 64-way parallel argmax ----

kernel void gl_q4_multi4_gemv_r2(
    const device float *x [[buffer(0)]],
    const device uchar *shard [[buffer(1)]],
    device float *yQ [[buffer(2)]], device float *yK [[buffer(3)]],
    device float *yV [[buffer(4)]], device float *yG [[buffer(5)]],
    const device ulong *off_tab [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p.u[0], qDim = p.u[1], kvDim = p.u[2], li = p.u[3];
    const bool al8 = (p.u[4] != 0u) && (((ulong)shard & 7ul) == 0ul);
    const uint g0 = (qDim + 1u) >> 1u;
    const uint g1 = g0 + ((kvDim + 1u) >> 1u);
    const uint g2 = g1 + ((kvDim + 1u) >> 1u);
    const uint g3 = g2 + ((qDim + 1u) >> 1u);
    const uint sg_idx = gid >> 5u;
    if (sg_idx >= g3) return;
    uint which, col0, M;
    device float *y;
    if (sg_idx < g0)      { which = 0u; col0 = sg_idx * 2u;       M = qDim;  y = yQ; }
    else if (sg_idx < g1) { which = 1u; col0 = (sg_idx - g0) * 2u; M = kvDim; y = yK; }
    else if (sg_idx < g2) { which = 2u; col0 = (sg_idx - g1) * 2u; M = kvDim; y = yV; }
    else                  { which = 3u; col0 = (sg_idx - g2) * 2u; M = qDim;  y = yG; }
    const ulong base = ulong(li) * 12ul + ulong(which) * 3ul;
    const device uchar *wb = shard + off_tab[base + 0ul];
    const device uchar *sb = shard + off_tab[base + 1ul];
    const device uchar *bb = shard + off_tab[base + 2ul];
    const bool ptr_al8 = (((ulong)wb & 7ul) == 0ul) && (((ulong)sb & 1ul) == 0ul) && (((ulong)bb & 1ul) == 0ul);
    float out_vals[2];
    if (al8 && ptr_al8) gl_q4_gemv_core<2u, true>(wb, sb, bb, x, K, M, col0, lane, out_vals);
    else                gl_q4_gemv_core<2u, false>(wb, sb, bb, x, K, M, col0, lane, out_vals);
    if (lane == 0u) {
        y[col0] = out_vals[0];
        if (col0 + 1u < M) y[col0 + 1u] = out_vals[1];
    }
}

kernel void gl_logit_argmax_part(
    const device float *raw [[buffer(0)]],
    device float *part_val [[buffer(1)]],
    device uint *part_id [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid_v [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint lid = lid_v.x;
    const uint T = p.u[0], V = p.u[1], n_part = p.u[4];
    const float mult = as_type<float>(p.u[2]);
    const float cap = as_type<float>(p.u[3]);
    const uint part = tgid.x, r = tgid.y;
    if (r >= T || part >= n_part) return;
    const uint chunk = (V + n_part - 1u) / n_part;
    const uint i0 = part * chunk;
    const uint i1 = min(V, i0 + chunk);
    const device float *row = raw + ulong(r) * V;
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    for (uint i = i0 + lid; i < i1; i += 256u) {
        float v = row[i] * mult;
        if (cap > 0.0f) {
            float s = v / cap;
            float av = fabs(s);
            v = (av > 18.0f ? copysign(1.0f, s) : tanh(s)) * cap;
        }
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[simd] = best_v; tg_i[simd] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float gv = tg_v[0]; uint gi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        part_val[ulong(r) * n_part + part] = gv;
        part_id[ulong(r) * n_part + part] = gi;
    }
}

kernel void gl_logit_argmax_merge(
    const device float *part_val [[buffer(0)]],
    const device uint *part_id [[buffer(1)]],
    device uint *out_tok [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint T = p.u[0], n_part = p.u[1];
    if (r >= T) return;
    const ulong base = ulong(r) * n_part;
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    for (uint i = lid; i < n_part; i += 256u) {
        float v = part_val[base + i];
        uint id = part_id[base + i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[simd] = best_v; tg_i[simd] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float gv = tg_v[0]; uint gi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        out_tok[r] = gi;
    }
}

// ---- T10: Fully batched DFlash2 draft/tree/commit kernels (B=2..16) ----

// Extract and RMSNorm proposal rows [1..blk-1] from [B, blk, H] -> [B*P, H].
// u0=B, u1=blk, u2=H, u3=eps_bits; Dispatch: B * (blk - 1) TGs of 1024 threads.
kernel void gl_df_norm_proposals_batched(
    const device float *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GLParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_position_in_threadgroup]]) {
    uint B = p.u[0], blk = p.u[1], H = p.u[2];
    if (blk <= 1u) return;
    uint P = blk - 1u;
    if (tgid >= B * P) return;
    uint ab = tgid / P, pr = tgid % P;
    float eps = as_type<float>(p.u[3]);
    const device float *xr = x + ulong(ab * blk + 1u + pr) * H;
    device float *yr = y + ulong(tgid) * H;
    float ss = 0.0f;
    for (uint c = lid; c < H; c += 1024u) { float v = xr[c]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float partial[32];
    if (lane == 0u) partial[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(partial[lane]);
        if (lane == 0u) partial[0] = metal::precise::rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    bool al2 = (((ulong)w & 1ul) == 0ul);
    for (uint c = lid; c < H; c += 1024u) {
        float wv = al2 ? gl_ld_bf16_al2(w, ulong(c) * 2ul) : gl_ld_bf16_u(w, ulong(c) * 2ul);
        yr[c] = xr[c] * inv * wv;
    }
}

// MSL 3.2 batched DFlash2 non-causal GQA-4 attention.
// buf0: q[B*blk, Hq*128], buf1: k_blk[B*blk, Hkv*128], buf2: v_blk[B*blk, Hkv*128],
// buf3: k_ring, buf4: v_ring, buf5: out[B*blk, Hq*128], buf6: slot_pos[B]
// u0=blk, u1=Hq, u2=Hkv, u3=B_ag, u4=window, u5=cap, u6=scale_bits, u7=layStr, u8=slotStr, u9=li
// Dispatch: (B_ag * blk, Hq) TGs of 128 threads.
kernel void gl_df_attention_gqa4_batched(
    const device float *q_buf [[buffer(0)]],
    const device float *k_blk [[buffer(1)]],
    const device float *v_blk [[buffer(2)]],
    const device ushort *k_ring [[buffer(3)]],
    const device ushort *v_ring [[buffer(4)]],
    device float *out_buf [[buffer(5)]],
    const device uint *slot_pos [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint blk = p.u[0], Hq = p.u[1], Hkv = p.u[2], B_ag = p.u[3], window = p.u[4], cap = p.u[5];
    float scale = as_type<float>(p.u[6]);
    ulong lay_str = ulong(p.u[7]), slot_str = ulong(p.u[8]), li = ulong(p.u[9]);
    uint gr = tgid.x, h = tgid.y;
    if (gr >= B_ag * blk || h >= Hq) return;
    uint ab = gr / blk, r = gr % blk;
    uint ctx_pos = slot_pos[ab];
    uint kvh = h / (Hq / Hkv);
    uint qpos = ctx_pos + r;
    uint start_raw = (window != 0u && qpos + 1u > window) ? (qpos + 1u - window) : 0u;
    uint start = min(ctx_pos, start_raw);
    uint end_pos = ctx_pos + blk;
    ulong kv_stride = ulong(Hkv) * 128ul;
    ulong ring_off = ulong(ab) * slot_str + li * lay_str;
    const device ushort *Kr = k_ring + ring_off;
    const device ushort *Vr = v_ring + ring_off;
    const device float *Kb = k_blk + ulong(ab) * ulong(blk) * kv_stride;
    const device float *Vb = v_blk + ulong(ab) * ulong(blk) * kv_stride;

    uint d0 = lane * 4u;
    ulong qoff = ulong(gr) * ulong(Hq) * 128ul + ulong(h) * 128ul;
    float4 qv = *reinterpret_cast<const device float4 *>(q_buf + qoff + d0) * scale;
    float4 o = float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    for (uint pos = start + simd; pos < end_pos; pos += 4u) {
        float4 kv, vv;
        if (pos < ctx_pos) {
            ulong base = ulong(pos % cap) * kv_stride + ulong(kvh) * 128ul + d0;
            kv = float4(gl_bf16_bits_to_f32(Kr[base]), gl_bf16_bits_to_f32(Kr[base+1u]),
                        gl_bf16_bits_to_f32(Kr[base+2u]), gl_bf16_bits_to_f32(Kr[base+3u]));
            vv = float4(gl_bf16_bits_to_f32(Vr[base]), gl_bf16_bits_to_f32(Vr[base+1u]),
                        gl_bf16_bits_to_f32(Vr[base+2u]), gl_bf16_bits_to_f32(Vr[base+3u]));
        } else {
            ulong base = ulong(pos - ctx_pos) * kv_stride + ulong(kvh) * 128ul + d0;
            kv = *reinterpret_cast<const device float4 *>(Kb + base);
            vv = *reinterpret_cast<const device float4 *>(Vb + base);
        }
        float s = simd_sum(dot(qv, kv));
        float nm = max(m, s);
        float f = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float e = metal::precise::exp(s - nm);
        m = nm; l = l * f + e; o = o * f + e * vv;
    }
    threadgroup float maxes[4], sums[4];
    threadgroup float4 outs[4][32];
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    outs[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float gm = max(max(maxes[0], maxes[1]), max(maxes[2], maxes[3]));
        float w0 = (maxes[0] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[0] - gm);
        float w1 = (maxes[1] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[1] - gm);
        float w2 = (maxes[2] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[2] - gm);
        float w3 = (maxes[3] == -INFINITY) ? 0.0f : metal::precise::exp(maxes[3] - gm);
        float gs = w0 * sums[0] + w1 * sums[1] + w2 * sums[2] + w3 * sums[3];
        float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        *reinterpret_cast<device float4 *>(out_buf + qoff + d0) =
            (w0 * outs[0][lane] + w1 * outs[1][lane] + w2 * outs[2][lane] + w3 * outs[3][lane]) * inv;
    }
}

// Batched codebook gather: u0=P, u1=topK, u2=B; Dispatch: (selRows, B) TGs of 32 threads.
kernel void gl_df_select_path_prep_batched(
    const device uchar *pred_cb [[buffer(0)]],
    const device uchar *succ_cb [[buffer(1)]],
    const device uint *top_ids [[buffer(2)]],
    device uint4 *scratch [[buffer(3)]],
    const device uint *anchors [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint P = p.u[0], top_k = p.u[1], B = p.u[2];
    uint row_id = tgid.x, ab = tgid.y;
    uint n_pred = 1u + (P - 1u) * top_k;
    uint total_rows = n_pred + P * top_k;
    if (ab >= B || row_id >= total_rows) return;
    const device uint *ti = top_ids + ulong(ab) * ulong(P) * top_k;
    device uint4 *sc = scratch + ulong(ab) * ulong(total_rows) * 32ul;
    const device uchar *src_row;
    if (row_id < n_pred) {
        uint tok = (row_id == 0u) ? anchors[ab] : ti[row_id - 1u];
        src_row = pred_cb + ulong(tok) * 512ul;
    } else {
        uint tok = ti[row_id - n_pred];
        src_row = succ_cb + ulong(tok) * 512ul;
    }
    const device uchar *sp = src_row + ulong(lane) * 16ul;
    sc[ulong(row_id) * 32ul + lane] = (((ulong)sp & 15ul) == 0ul)
        ? *reinterpret_cast<const device uint4 *>(sp) : gl_ld_u4_u(sp, 0ul);
}

// Batched pairwise Markov scores: u0=P, u1=topK, u2=B; Dispatch: (1+(P-1)*topK, B) TGs of 512 threads.
kernel void gl_df_pairwise_scores_batched(
    const device float *h_sel [[buffer(0)]],
    const device uint4 *scratch [[buffer(1)]],
    const device float *top_vals [[buffer(2)]],
    device float *s0 [[buffer(3)]],
    device float *s_pair [[buffer(4)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint P = p.u[0], top_k = p.u[1], B = p.u[2];
    uint row_id = tgid.x, ab = tgid.y;
    uint total_rows = 1u + (P - 1u) * top_k;
    if (ab >= B || row_id >= total_rows || simd >= top_k) return;
    uint sel_rows = total_rows + P * top_k;
    const device uint4 *pred_base = scratch + ulong(ab) * ulong(sel_rows) * 32ul;
    const device uint4 *succ_base = pred_base + ulong(total_rows) * 32ul;
    const device float *hs = h_sel + ulong(ab) * ulong(P) * 256ul;
    const device float *tv = top_vals + ulong(ab) * ulong(P) * top_k;
    device float *s0_a = s0 + ulong(ab) * 16ul;
    device float *sp_a = s_pair + ulong(ab) * ulong(P) * 256ul;

    uint pos = (row_id == 0u) ? 0u : (1u + (row_id - 1u) / top_k);
    uint4 pr_u = pred_base[ulong(row_id) * 32ul + lane];
    uint4 sc_u = succ_base[ulong(pos * top_k + simd) * 32ul + lane];
    const device float4 *hs4 = reinterpret_cast<const device float4 *>(hs + ulong(pos) * 256ul);
    float4 hs0 = hs4[lane * 2u], hs1 = hs4[lane * 2u + 1u];
    float4 pr0 = as_type<float4>(uint4(as_type<ushort4>(pr_u.xy)) << 16u);
    float4 pr1 = as_type<float4>(uint4(as_type<ushort4>(pr_u.zw)) << 16u);
    float4 sc0 = as_type<float4>(uint4(as_type<ushort4>(sc_u.xy)) << 16u);
    float4 sc1 = as_type<float4>(uint4(as_type<ushort4>(sc_u.zw)) << 16u);
    float edge = simd_sum(dot(pr0 * hs0, sc0) + dot(pr1 * hs1, sc1));
    if (lane == 0u) {
        float val = tv[ulong(pos) * top_k + simd] + edge;
        if (row_id == 0u) s0_a[simd] = val;
        else sp_a[ulong(row_id - 1u) * top_k + simd] = val;
    }
}

// Batched Pairwise-DDTree builder: u0=P, u1=topK, u2=K, u3=temp_bits, u4=B; Dispatch: B TGs of 256 threads.
kernel void gl_df_ddtree_build_batched(
    const device float *s0_all [[buffer(0)]],
    const device float *s_pair_all [[buffer(1)]],
    const device uint *top_ids_all [[buffer(2)]],
    const device uint *sam_unused [[buffer(3)]],
    device uint *out_toks_all [[buffer(4)]],
    device uint *out_parent_all [[buffer(5)]],
    device uint *out_depth_all [[buffer(6)]],
    device ulong *out_mask_all [[buffer(7)]],
    const device uint *anchors [[buffer(8)]],
    constant GLParams &p [[buffer(11)]],
    uint ab [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    uint P = p.u[0], top_k = p.u[1], K = p.u[2], B = p.u[4];
    if (ab >= B || P == 0u || P > 15u || top_k == 0u || top_k > 16u || K == 0u || K > 64u) return;
    (void)sam_unused;
    uint anchor = anchors[ab];
    float temp = as_type<float>(p.u[3]);
    if (temp <= 0.0f) temp = 1.0f;
    float inv_t = 1.0f / temp;
    uint total_rows = 1u + (P - 1u) * top_k;
    const device float *s0 = s0_all + ulong(ab) * 16ul;
    const device float *s_pair = s_pair_all + ulong(ab) * ulong(P) * 256ul;
    const device uint *top_ids = top_ids_all + ulong(ab) * ulong(P) * top_k;
    device uint *out_toks = out_toks_all + ulong(ab) * K;
    device uint *out_parent = out_parent_all + ulong(ab) * K;
    device uint *out_depth = out_depth_all + ulong(ab) * K;
    device ulong *out_mask = out_mask_all + ulong(ab) * K;

    threadgroup float lp[225][16];
    threadgroup uchar ord[225][16];
    threadgroup DDFNode pq[128];

    if (tid < total_rows) {
        const device float *row = (tid == 0u) ? s0 : (s_pair + ulong(tid - 1u) * top_k);
        float z[16]; float mx = -INFINITY;
        for (uint k = 0u; k < top_k; ++k) { float v = row[k] * inv_t; z[k] = v; mx = max(mx, v); }
        float sm = 0.0f;
        for (uint k = 0u; k < top_k; ++k) { float e = metal::precise::exp(z[k] - mx); z[k] = e; sm += e; }
        float lse = log(max(sm, 1e-30f));
        for (uint k = 0u; k < top_k; ++k) { lp[tid][k] = (row[k] * inv_t - mx) - lse; ord[tid][k] = uchar(k); }
        for (uint i = 1u; i < top_k; ++i) {
            uchar key = ord[tid][i]; float kv = lp[tid][key]; int j = int(i) - 1;
            while (j >= 0 && (lp[tid][ord[tid][j]] < kv || (lp[tid][ord[tid][j]] == kv && ord[tid][j] > key))) {
                ord[tid][j + 1] = ord[tid][j]; j--;
            }
            ord[tid][j + 1] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;

    out_toks[0] = anchor; out_parent[0] = 0u; out_depth[0] = 0u; out_mask[0] = 1ul;
    uint n_nodes = 1u, hsz = 0u;
    auto push_pq = [&](DDFNode nd) {
        if (hsz >= 127u) return;
        uint idx = ++hsz;
        while (idx > 1u) {
            uint par = idx >> 1u;
            if (pq[par].jlp >= nd.jlp) break;
            pq[idx] = pq[par]; idx = par;
        }
        pq[idx] = nd;
    };
    auto pop_pq = [&]() {
        DDFNode top = pq[1], last = pq[hsz--];
        if (hsz > 0u) {
            uint idx = 1u;
            while ((idx << 1u) <= hsz) {
                uint ch = idx << 1u;
                if (ch < hsz && pq[ch + 1u].jlp > pq[ch].jlp) ch++;
                if (last.jlp >= pq[ch].jlp) break;
                pq[idx] = pq[ch]; idx = ch;
            }
            pq[idx] = last;
        }
        return top;
    };
    DDFNode r0{}; uchar ck0 = ord[0][0];
    r0.jlp = lp[0][ck0]; r0.par_jlp = 0.0f;
    push_pq(r0);
    uint guard = 0u;
    while (n_nodes < K && hsz > 0u && guard < 256u) {
        guard++;
        DDFNode cur = pop_pq();
        uint pos = cur.pos, prev_k = cur.prev_k, ridx = cur.ridx, par = cur.parent;
        uint row_i = (pos == 0u) ? 0u : (1u + (pos - 1u) * top_k + prev_k);
        uchar ck = ord[row_i][ridx];
        if (ridx + 1u < top_k) {
            uchar nk = ord[row_i][ridx + 1u];
            DDFNode sib{}; sib.jlp = cur.par_jlp + lp[row_i][nk]; sib.par_jlp = cur.par_jlp;
            sib.pos = uchar(pos); sib.prev_k = uchar(prev_k); sib.ridx = uchar(ridx + 1u); sib.parent = uchar(par);
            push_pq(sib);
        }
        uint tok = top_ids[pos * top_k + ck];
        uint my = 0u;
        for (uint c = par + 1u; c < n_nodes; ++c) {
            if (out_parent[c] == par && out_toks[c] == tok) { my = c; break; }
        }
        if (my == 0u) {
            my = n_nodes++;
            out_toks[my] = tok; out_parent[my] = par;
            out_depth[my] = out_depth[par] + 1u;
            out_mask[my] = out_mask[par] | (1ul << my);
        }
        if (pos + 1u < P && n_nodes < K) {
            uint nrow = 1u + pos * top_k + ck;
            uchar nck = ord[nrow][0];
            DDFNode ch{}; ch.jlp = cur.jlp + lp[nrow][nck]; ch.par_jlp = cur.jlp;
            ch.pos = uchar(pos + 1u); ch.prev_k = ck; ch.parent = uchar(my);
            push_pq(ch);
        }
    }
    for (uint i = n_nodes; i < K; ++i) {
        out_toks[i] = anchor; out_parent[i] = 0xffffffffu; out_depth[i] = 0u; out_mask[i] = 1ul | (1ul << i);
    }
}

// Gather accepted captured hidden-state rows into disjoint tail [dstRowBase..dstRowBase+totalRows).
// buf0: cap_buf, buf1: commit_meta[totalRows * 3] ({srcRow, dstSlot, dstPos})
// u0=inW, u1=totalRows, u2=dstRowBase; Dispatch: (ceilDiv(inW, 256), totalRows) TGs of 256 threads.
kernel void gl_df_gather_cap_rows(
    device float *cap_buf [[buffer(0)]],
    const device uint *commit_meta [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]]) {
    uint inW = p.u[0], total_rows = p.u[1], dst_base = p.u[2];
    uint c = tgid.x * 256u + lid2.x;
    uint r = tgid.y;
    if (r >= total_rows || c >= inW) return;
    uint src_r = commit_meta[ulong(r) * 3ul];
    cap_buf[ulong(dst_base + r) * inW + c] = cap_buf[ulong(src_r) * inW + c];
}

// Batched DFlash2 K/V RMSNorm + RoPE + ring store into per-slot (dstSlot, dstPos).
// buf0: k_in, buf1: v_in, buf2: k_norm, buf3: rope_inv, buf4: k_ring, buf5: v_ring, buf6: commit_meta
// u0=totalRows, u1=Hkv, u2=cap, u3=eps_bits, u4=layStr, u5=slotStr, u6=li
// Dispatch: (totalRows * Hkv + 3) / 4 TGs of 128 threads.
kernel void gl_df_kv_prep_ring_store_batched(
    const device float *k_in [[buffer(0)]],
    const device float *v_in [[buffer(1)]],
    const device uchar *k_norm [[buffer(2)]],
    const device float *rope_inv [[buffer(3)]],
    device ushort *k_ring [[buffer(4)]],
    device ushort *v_ring [[buffer(5)]],
    const device uint *commit_meta [[buffer(6)]],
    constant GLParams &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint total_rows = p.u[0], Hkv = p.u[1], cap = p.u[2];
    float eps = as_type<float>(p.u[3]);
    ulong lay_str = ulong(p.u[4]), slot_str = ulong(p.u[5]), li = ulong(p.u[6]);
    uint hidx = gid >> 5u;
    if (hidx >= total_rows * Hkv) return;
    uint r = hidx / Hkv, h = hidx % Hkv;
    uint dst_slot = commit_meta[ulong(r) * 3ul + 1ul];
    uint dst_pos = commit_meta[ulong(r) * 3ul + 2ul];
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    ulong kv_stride = ulong(Hkv) * 128ul;
    const device float *kp = k_in + ulong(r) * kv_stride + ulong(h) * 128ul;
    float a0 = kp[d0], a1 = kp[d1], b0 = kp[d2], b1 = kp[d3];
    float ss = simd_sum(fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1))));
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
    bool al2 = (((ulong)k_norm & 1ul) == 0ul);
    a0 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d0 * 2ul) : gl_ld_bf16_u(k_norm, d0 * 2ul));
    a1 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d1 * 2ul) : gl_ld_bf16_u(k_norm, d1 * 2ul));
    b0 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d2 * 2ul) : gl_ld_bf16_u(k_norm, d2 * 2ul));
    b1 *= inv * (al2 ? gl_ld_bf16_al2(k_norm, d3 * 2ul) : gl_ld_bf16_u(k_norm, d3 * 2ul));
    float pf = float(dst_pos);
    float th0 = pf * rope_inv[d0], th1 = pf * rope_inv[d1];
    float c0 = metal::precise::cos(th0), s0 = metal::precise::sin(th0);
    float c1 = metal::precise::cos(th1), s1 = metal::precise::sin(th1);
    ulong dst_base = ulong(dst_slot) * slot_str + li * lay_str + ulong(dst_pos % cap) * kv_stride + ulong(h) * 128ul;
    k_ring[dst_base + d0] = gl_f32_to_bf16_bits(a0 * c0 - b0 * s0);
    k_ring[dst_base + d1] = gl_f32_to_bf16_bits(a1 * c1 - b1 * s1);
    k_ring[dst_base + d2] = gl_f32_to_bf16_bits(a0 * s0 + b0 * c0);
    k_ring[dst_base + d3] = gl_f32_to_bf16_bits(a1 * s1 + b1 * c1);
    const device float *vp = v_in + ulong(r) * kv_stride + ulong(h) * 128ul;
    v_ring[dst_base + d0] = gl_f32_to_bf16_bits(vp[d0]);
    v_ring[dst_base + d1] = gl_f32_to_bf16_bits(vp[d1]);
    v_ring[dst_base + d2] = gl_f32_to_bf16_bits(vp[d2]);
    v_ring[dst_base + d3] = gl_f32_to_bf16_bits(vp[d3]);
}

// ---- T11: Lossless T>0 speculative sampling (exact softcap + temp + top-p + Leviathan/Chen) ----

inline float gl_u01_splitmix(ulong seed, ulong stream) {
    ulong z = seed + stream * 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebul;
    z = z ^ (z >> 31u);
    return float((z >> 40u) & 0xfffffful) * (1.0f / 16777216.0f);
}

inline float gl_apply_softcap_temp(float v, float mult, float cap, float inv_temp) {
    float x = v * mult;
    if (cap > 0.0f) {
        float s = x / cap;
        x = (fabs(s) > 18.0f ? copysign(1.0f, s) : tanh(s)) * cap;
    }
    return x * inv_temp;
}

inline float gl_tg_reduce_max(float v, uint lid, uint simd, uint lane, threadgroup float *sm) {
    v = max(v, simd_shuffle_down(v, 16u));
    v = max(v, simd_shuffle_down(v, 8u));
    v = max(v, simd_shuffle_down(v, 4u));
    v = max(v, simd_shuffle_down(v, 2u));
    v = max(v, simd_shuffle_down(v, 1u));
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float w = (lane < 8u) ? sm[lane] : -INFINITY;
        w = max(w, simd_shuffle_down(w, 4u));
        w = max(w, simd_shuffle_down(w, 2u));
        w = max(w, simd_shuffle_down(w, 1u));
        if (lane == 0u) sm[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

inline float gl_tg_reduce_sum(float v, uint lid, uint simd, uint lane, threadgroup float *sm) {
    v += simd_shuffle_down(v, 16u);
    v += simd_shuffle_down(v, 8u);
    v += simd_shuffle_down(v, 4u);
    v += simd_shuffle_down(v, 2u);
    v += simd_shuffle_down(v, 1u);
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w += simd_shuffle_down(w, 4u);
        w += simd_shuffle_down(w, 2u);
        w += simd_shuffle_down(w, 1u);
        if (lane == 0u) sm[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

// Compute softmax stats (mx, inv_se, top_p tau, keep_norm) for one logit row.
inline void gl_row_dist_stats(
    const device float *row, uint V, float mult, float cap, float inv_temp, float top_p,
    uint lid, uint simd, uint lane, threadgroup float *sm,
    thread float &out_mx, thread float &out_inv_se, thread float &out_tau, thread float &out_knorm) {
    float lm = -INFINITY;
    for (uint i = lid; i < V; i += 256u) lm = max(lm, gl_apply_softcap_temp(row[i], mult, cap, inv_temp));
    float mx = gl_tg_reduce_max(lm, lid, simd, lane, sm);
    float ls = 0.0f;
    for (uint i = lid; i < V; i += 256u) ls += metal::precise::exp(gl_apply_softcap_temp(row[i], mult, cap, inv_temp) - mx);
    float se = gl_tg_reduce_sum(ls, lid, simd, lane, sm);
    float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
    float tau = 0.0f, knorm = 1.0f;
    if (top_p > 0.0f && top_p < 1.0f) {
        float lo = 0.0f, hi = inv_se;
        for (uint it = 0u; it < 20u; ++it) {
            float mid = 0.5f * (lo + hi);
            float ms = 0.0f;
            for (uint i = lid; i < V; i += 256u) {
                float p = metal::precise::exp(gl_apply_softcap_temp(row[i], mult, cap, inv_temp) - mx) * inv_se;
                if (p >= mid) ms += p;
            }
            float tot = gl_tg_reduce_sum(ms, lid, simd, lane, sm);
            if (tot >= top_p) lo = mid; else hi = mid;
        }
        tau = lo;
        float ks = 0.0f;
        for (uint i = lid; i < V; i += 256u) {
            float p = metal::precise::exp(gl_apply_softcap_temp(row[i], mult, cap, inv_temp) - mx) * inv_se;
            if (p >= tau) ks += p;
        }
        float kt = gl_tg_reduce_sum(ks, lid, simd, lane, sm);
        if (kt > 0.0f) knorm = 1.0f / kt; else tau = 0.0f;
    }
    out_mx = mx; out_inv_se = inv_se; out_tau = tau; out_knorm = knorm;
}

// Sample one token from row using exact residual (when q_ids != nullptr && q_sub == true).
inline uint gl_row_sample_cdf(
    const device float *row, uint V, float mult, float cap, float inv_temp,
    float mx, float inv_se, float tau, float knorm,
    const device uint *q_ids, const device float *q_probs, uint top_k, bool q_sub, float u01,
    uint lid, uint simd, uint lane, threadgroup float *sm, threadgroup uint *tg_tok) {
    bool use_sub = q_sub;
    auto prob_fn = [&](uint i) -> float {
        float p = metal::precise::exp(gl_apply_softcap_temp(row[i], mult, cap, inv_temp) - mx) * inv_se;
        float pv = (p >= tau) ? (p * knorm) : 0.0f;
        if (!use_sub) return pv;
        float qv = 0.0f;
        for (uint k = 0u; k < top_k; ++k) if (q_ids[k] == i) { qv = q_probs[k]; break; }
        return max(0.0f, pv - qv);
    };
    float z = 1.0f;
    if (use_sub) {
        float lz = 0.0f;
        for (uint i = lid; i < V; i += 256u) lz += prob_fn(i);
        z = gl_tg_reduce_sum(lz, lid, simd, lane, sm);
        if (z <= 1e-12f) {
            use_sub = false;
            z = 1.0f;
        }
    }
    float target = u01 * z;
    float run = 0.0f;
    uint n_chunks = (V + 255u) >> 8u;
    uint last_pos = 0u;
    bool has_pos = false;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint idx = ch * 256u + lid;
        float w = (idx < V) ? prob_fn(idx) : 0.0f;
        if (idx < V && w > 0.0f) { last_pos = idx; has_pos = true; }
        float c_inc = simd_prefix_inclusive_sum(w);
        float s_tot = simd_shuffle(c_inc, 31u);
        if (lane == 0u) sm[simd] = s_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_off = 0.0f;
        for (uint s = 0u; s < simd; ++s) sg_off += sm[s];
        const float ch_tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        if (run + ch_tot > target) {
            uint cand = (idx < V && w > 0.0f && (run + sg_off + c_inc) > target) ? idx : 0xffffffffu;
            cand = simd_min(cand);
            if (lane == 0u) tg_tok[simd] = cand;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint best = (lane < 8u) ? tg_tok[lane] : 0xffffffffu;
                best = simd_min(best);
                if (lane == 0u) tg_tok[0] = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_tok[0] != 0xffffffffu) return tg_tok[0];
        }
        run += ch_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lp = simd_max(has_pos ? last_pos : 0u);
    if (lane == 0u) tg_tok[simd] = lp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        uint best = (lane < 8u) ? tg_tok[lane] : 0u;
        best = simd_max(best);
        if (lane == 0u) tg_tok[0] = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_tok[0];
}

// Exact GPU T>0 AR sampler (u0=B, u1=V, u2=mult, u3=cap, u4=temp, u5=top_p, u6=rng_lo, u7=rng_hi).
kernel void gl_ar_sample_logits(
    const device float *logits [[buffer(0)]],
    device uint *out_tok [[buffer(1)]],
    constant GLParams &p [[buffer(11)]],
    uint row_i [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint B = p.u[0], V = p.u[1];
    if (row_i >= B) return;
    float mult = as_type<float>(p.u[2]), cap = as_type<float>(p.u[3]);
    float temp = as_type<float>(p.u[4]), top_p = as_type<float>(p.u[5]);
    float inv_temp = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
    ulong seed = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    threadgroup float sm[8];
    threadgroup uint tg_tok[8];
    float mx, inv_se, tau, knorm;
    const device float *row = logits + ulong(row_i) * V;
    gl_row_dist_stats(row, V, mult, cap, inv_temp, top_p, lid, simd, lane, sm, mx, inv_se, tau, knorm);
    float u = gl_u01_splitmix(seed, ulong(row_i) + 1ul);
    uint tok = gl_row_sample_cdf(row, V, mult, cap, inv_temp, mx, inv_se, tau, knorm, nullptr, nullptr, 0u, false, u, lid, simd, lane, sm, tg_tok);
    if (lid == 0u) out_tok[row_i] = tok;
}

// Conditional sampled chain builder for lossless T>0 DFlash2 (stores causal chain + q_probs[P*topK]).
// buf0: s0, buf1: s_pair, buf2: top_ids, buf3: out_toks[K], buf4: out_parent[K],
// buf5: out_depth[K], buf6: out_mask[K], buf7: out_qprobs[P*topK]
// u0=P, u1=topK, u2=anchor, u3=K, u4=temp_bits, u5=rng_lo, u6=rng_hi
// Dispatch: 1 TG of 256 threads.
kernel void gl_df_select_chain_sample(
    const device float *s0 [[buffer(0)]],
    const device float *s_pair [[buffer(1)]],
    const device uint *top_ids [[buffer(2)]],
    device uint *out_toks [[buffer(3)]],
    device uint *out_parent [[buffer(4)]],
    device uint *out_depth [[buffer(5)]],
    device ulong *out_mask [[buffer(6)]],
    device float *out_qprobs [[buffer(7)]],
    constant GLParams &p [[buffer(11)]],
    uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0u) return;
    uint P = p.u[0], top_k = p.u[1], anchor = p.u[2], K = p.u[3];
    if (K == 0u || top_k == 0u || top_k > 16u) return;
    float temp = as_type<float>(p.u[4]);
    float inv_temp = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
    ulong seed = ulong(p.u[5]) | (ulong(p.u[6]) << 32u);
    out_toks[0] = anchor; out_parent[0] = 0u; out_depth[0] = 0u; out_mask[0] = 1ul;
    uint n_draft = min(P, (K > 0u) ? (K - 1u) : 0u);
    uint prev_k = 0u;
    for (uint pos = 0u; pos < n_draft; ++pos) {
        const device float *row = (pos == 0u) ? s0 : (s_pair + ulong((pos - 1u) * top_k + prev_k) * top_k);
        float mx = -INFINITY;
        for (uint k = 0u; k < top_k; ++k) mx = max(mx, row[k] * inv_temp);
        float q[16]; float sm = 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            float e = metal::precise::exp(row[k] * inv_temp - mx);
            q[k] = e; sm += e;
        }
        float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        for (uint k = 0u; k < top_k; ++k) { q[k] *= inv_s; out_qprobs[ulong(pos) * top_k + k] = q[k]; }
        float u = gl_u01_splitmix(seed, ulong(pos) + 101ul);
        float run = 0.0f; uint pick = top_k - 1u;
        for (uint k = 0u; k < top_k; ++k) {
            run += q[k];
            if (u < run) { pick = k; break; }
        }
        uint idx = pos + 1u;
        out_toks[idx] = top_ids[ulong(pos) * top_k + pick];
        out_parent[idx] = pos;
        out_depth[idx] = idx;
        out_mask[idx] = out_mask[pos] | (1ul << idx);
        prev_k = pick;
    }
    for (uint i = n_draft + 1u; i < K; ++i) {
        out_toks[i] = anchor; out_parent[i] = 0xffffffffu; out_depth[i] = 0u; out_mask[i] = 1ul | (1ul << i);
    }
}

// Lossless Leviathan/Chen speculative rejection sampling verifier for B=1 DFlash2 chain.
// buf0: tgt_logits[K, V], buf1: tree_toks[K], buf2: top_ids[P*topK], buf3: q_probs[P*topK],
// buf4: out_acc_nodes[K], buf5: out_meta_toks[K+1]
// u0=K, u1=V, u2=mult, u3=cap, u4=temp, u5=top_p, u6=rng_lo, u7=rng_hi, u8=topK
// Dispatch: 1 TG of 256 threads.
kernel void gl_df_spec_verify_sample(
    const device float *tgt_logits [[buffer(0)]],
    const device uint *tree_toks [[buffer(1)]],
    const device uint *top_ids [[buffer(2)]],
    const device float *q_probs [[buffer(3)]],
    device uint *out_acc_nodes [[buffer(4)]],
    device uint *out_meta_toks [[buffer(5)]],
    constant GLParams &p [[buffer(11)]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint K = p.u[0], V = p.u[1], top_k = p.u[8];
    uint P = p.u[9];
    if (K == 0u || V == 0u || top_k == 0u || top_k > 16u) return;
    uint n_valid = (P > 0u) ? min(K, P + 1u) : K;
    float mult = as_type<float>(p.u[2]), cap = as_type<float>(p.u[3]);
    float temp = as_type<float>(p.u[4]), top_p = as_type<float>(p.u[5]);
    float inv_temp = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
    ulong seed = ulong(p.u[6]) | (ulong(p.u[7]) << 32u);
    threadgroup float sm[8];
    threadgroup uint tg_tok[8];
    threadgroup uint tg_acc;
    if (lid == 0u) { out_acc_nodes[0] = 0u; tg_acc = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < n_valid; ++i) {
        const device float *row = tgt_logits + ulong(i) * V;
        float mx, inv_se, tau, knorm;
        gl_row_dist_stats(row, V, mult, cap, inv_temp, top_p, lid, simd, lane, sm, mx, inv_se, tau, knorm);
        bool is_last = (i + 1u >= n_valid);
        if (!is_last) {
            uint d = tree_toks[i + 1u];
            float p_raw = metal::precise::exp(gl_apply_softcap_temp(row[d], mult, cap, inv_temp) - mx) * inv_se;
            float p_d = (p_raw >= tau) ? (p_raw * knorm) : 0.0f;
            float q_d = 0.0f;
            const device uint *ti = top_ids + ulong(i) * top_k;
            const device float *qp = q_probs + ulong(i) * top_k;
            for (uint k = 0u; k < top_k; ++k) if (ti[k] == d) { q_d = qp[k]; break; }
            float u_acc = gl_u01_splitmix(seed, ulong(i) * 2ul + 1001ul);
            if (q_d > 0.0f && u_acc * q_d < p_d) {
                if (lid == 0u) {
                    out_meta_toks[1u + i] = d;
                    out_acc_nodes[i + 1u] = i + 1u;
                    tg_acc = i + 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float u_res = gl_u01_splitmix(seed, ulong(i) * 2ul + 1002ul);
            uint tok = gl_row_sample_cdf(row, V, mult, cap, inv_temp, mx, inv_se, tau, knorm, ti, qp, top_k, true, u_res, lid, simd, lane, sm, tg_tok);
            if (lid == 0u) { out_meta_toks[0] = i; out_meta_toks[1u + i] = tok; }
            return;
        } else {
            float u_bon = gl_u01_splitmix(seed, ulong(i) * 2ul + 1002ul);
            uint tok = gl_row_sample_cdf(row, V, mult, cap, inv_temp, mx, inv_se, tau, knorm, nullptr, nullptr, 0u, false, u_bon, lid, simd, lane, sm, tg_tok);
            if (lid == 0u) { out_meta_toks[0] = i; out_meta_toks[1u + i] = tok; }
            return;
        }
    }
}
