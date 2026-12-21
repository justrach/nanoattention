// Megakernel reference library: one generic kernel per IR operation.
// Every kernel processes `rows` token rows; each row's arithmetic depends only
// on that row's data and absolute position, never on the batch size or on how
// rows are grouped into threads, so a batched forward is bit-identical to the
// same tokens fed one at a time. Variants (row/token tiles, fusions) must keep
// each row's expression tree; see docs/MEGAKERNEL.md.
#include <metal_stdlib>
using namespace metal;

// Host mirror: Params in src/mega/gpu.zig (160 bytes).
struct MK {
    ulong w, s, b;              // byte offsets of weight, scales, biases
    uint rows, row0, pos, pad_r;
    uint x, xs, y, ys, z, zs;   // word offsets and row strides of operands
    uint n, m, dtype, bits, group, sdtype, bdtype, flags;
    uint heads, kv_heads, dim, window, capacity, taps, rot, every;
    uint kind, act_a, act_b, pad_k;
    float eps, scale, pad_f0, pad_f1;
};

constant uint MK_ROUND_BF16 = 1u;
constant uint MK_HAS_WEIGHT = 2u;
constant uint MK_FAST_TRIG = 4u;
constant uint MK_ROUND_OUT = 16u;
constant uint MK_BIAS16 = 32u;
constant uint MK_FIXED_TAPS = 128u;
constant uint MK_ROWS8_PAD = 256u;
constant uint MK_ADD_ONE = 256u;

inline float mk_load(device const uchar *base, ulong offset, uint dtype, ulong i) {
    if (dtype == 0) {
        if ((offset & 3u) == 0) return ((device const float *)(base + offset))[i];
        device const uchar *q = base + offset + i * 4ul;
        uint u = uint(q[0]) | (uint(q[1]) << 8) | (uint(q[2]) << 16) | (uint(q[3]) << 24);
        return as_type<float>(u);
    }
    ushort h;
    if ((offset & 1u) == 0) {
        h = ((device const ushort *)(base + offset))[i];
    } else {
        device const uchar *q = base + offset + i * 2ul;
        h = ushort(uint(q[0]) | (uint(q[1]) << 8));
    }
    return dtype == 1 ? float(as_type<half>(h)) : as_type<float>(uint(h) << 16);
}
inline float mk_bf16(float v) {
    // Round to nearest even, as a float -> bfloat16 conversion does.
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) return v;
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(bits);
}
// MLX's numerically stable sigmoid.
inline float mk_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return x < 0 ? y : 1.0f - y;
}
inline float mk_act(float x, uint act) {
    if (act == 1) return x * mk_sigmoid(x);
    if (act == 2) return mk_sigmoid(x);
    if (act == 3) return tanh(x);
    return x;
}
// Packed code word i of a weight at byte `offset`. Safetensors data in
// unpadded multi-shard files can start at any byte offset (`(offset & 3) != 0`),
// including odd offsets; handle 4-byte, 2-byte, and unaligned byte loads.
inline uint mk_word(device const uchar *w, ulong offset, ulong i) {
    if ((offset & 3u) == 0) return ((device const uint *)(w + offset))[i];
    if ((offset & 1u) == 0) {
        device const ushort *h = (device const ushort *)(w + offset);
        return uint(h[2 * i]) | (uint(h[2 * i + 1]) << 16);
    }
    device const uchar *q = w + offset + i * 4ul;
    return uint(q[0]) | (uint(q[1]) << 8) | (uint(q[2]) << 16) | (uint(q[3]) << 24);
}
inline float mk_code(device const uchar *w, ulong offset, uint bits, ulong i) {
    ulong bit = i * bits;
    uint lo = w[offset + bit / 8];
    uint value = lo >> (bit % 8);
    if (bit % 8 + bits > 8) value |= uint(w[offset + bit / 8 + 1]) << (8 - bit % 8);
    return float(value & ((1u << bits) - 1u));
}

// ---- embedding ------------------------------------------------------------
// Grid: rows * n threads. Dense (bits 0) or affine table: code * scale + bias.
kernel void mk_embed(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                     device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                     constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint token = as_type<uint>(arena[p.x + row * p.xs]);
    ulong index = ulong(token) * p.n + c;
    float v;
    if (p.bits == 0) v = mk_load(w, p.w, p.dtype, index);
    else {
        ulong group = index / p.group;
        float scale = mk_load(s, p.s, p.sdtype, group), bias = mk_load(b, p.b, p.bdtype, group);
        float code = mk_code(w, p.w, p.bits, index);
        if (p.flags & MK_ROUND_BF16) v = mk_bf16(mk_bf16(scale * code) + bias);
        else v = scale * code + bias;
    }
    arena[p.y + row * p.ys + c] = v;
}

// ---- RMSNorm ----------------------------------------------------------------
// One threadgroup per (row, group) of n words, MLX rms_single_row structure:
// each thread squares 4 contiguous words, SIMD sums, then SIMD 0 sums partials.
// Threadgroup size is a function of n alone (host: mk_norm_threads).
inline float mk_inv_rms(device const float *x, uint n, float eps, uint lid, uint tg, uint simd, uint lane,
                        threadgroup float *partial) {
    float acc = 0;
    for (uint base = lid * 4; base < n; base += tg * 4)
        for (uint j = 0; j < 4; ++j) if (base + j < n) { float v = x[base + j]; acc += v * v; }
    acc = simd_sum(acc);
    if (simd == 0) partial[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        acc = simd_sum(partial[lane]);
        if (lane == 0) partial[32] = metal::precise::rsqrt(acc / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[32];
}
kernel void mk_rmsnorm(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                       uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    uint r = tgid / p.heads, g = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    device const float *x = arena + p.x + row * p.xs + g * p.n;
    device float *y = arena + p.y + row * p.ys + g * p.n;
    float inv = mk_inv_rms(x, p.n, p.eps, lid, tg, simd, lane, partial);
    // Each thread rewrites only words it read itself: in-place is safe.
    for (uint base = lid * 4; base < p.n; base += tg * 4)
        for (uint j = 0; j < 4; ++j) if (base + j < p.n) {
            float v = x[base + j] * inv;
            if (p.flags & MK_ROUND_BF16) v = mk_bf16(v);
            float wv = (p.flags & MK_HAS_WEIGHT) ? mk_load(w, p.w, p.dtype, base + j) : 0.0f;
            if (p.flags & MK_ADD_ONE) wv += 1.0f;
            float result = (p.flags & MK_HAS_WEIGHT) ? wv * v : v;
            y[base + j] = (p.flags & MK_ROUND_OUT) ? mk_bf16(result) : result;
        }
}

// ---- linear -----------------------------------------------------------------
// Reference arithmetic for affine 4-bit (group % 16 == 0, n % 16 == 0, weight
// offset even): MLX
// qmv_fast. Lane L owns 16-input segments L, L+32, ...; per segment the inputs
// are summed and prescaled, codes are masked in place, and the row accumulates
// scale * dot + sum * bias; a final simd_sum reduces lanes. A SIMD group owns
// R rows x TT tokens; neither tile changes any row's expression tree.

// ---- M1 (Apple7) Wave 3 Fast Q4 Decode Helpers ----
// Hardware-unaligned packed_uchar4 / packed_uchar2 (works at 262-289 GB/s for ALL rem=0..15!)
// + IEEE-754 FP16 0x6400/0x5400 nibble decode with FP32 bias-folded accumulation (rel ~ 9.7e-6, zero overflow!).

inline float m1_ld_pbf16(device const uchar *p) {
    return as_type<float>(uint(as_type<ushort>(uchar2(*reinterpret_cast<const device packed_uchar2 *>(p)))) << 16u);
}

inline float m1_ld_bf16_al2(device const uchar *p) {
    return as_type<float>(uint(*reinterpret_cast<const device ushort *>(p)) << 16u);
}

inline float2 m1_dot8_f32_raw(uint w, float2 x04, float2 x15, float2 x26, float2 x37, float2 acc) {
    const uint wh = w >> 8u;
    acc = fma(float2(as_type<half2>((w  & 0x000f000fu) | 0x64006400u) - 1024.0h), x04, acc);
    acc = fma(float2(as_type<half2>((w  & 0x00f000f0u) | 0x54005400u) - 64.0h),   x15, acc);
    acc = fma(float2(as_type<half2>((wh & 0x000f000fu) | 0x64006400u) - 1024.0h), x26, acc);
    acc = fma(float2(as_type<half2>((wh & 0x00f000f0u) | 0x54005400u) - 64.0h),   x37, acc);
    return acc;
}

inline float m1_dot32_u4_f32(uint4 cw,
                             thread const float2 (&x04)[4], thread const float2 (&x15)[4],
                             thread const float2 (&x26)[4], thread const float2 (&x37)[4],
                             float bias_corr) {
    float2 acc = float2(0.0f);
    acc = m1_dot8_f32_raw(cw.x, x04[0], x15[0], x26[0], x37[0], acc);
    acc = m1_dot8_f32_raw(cw.y, x04[1], x15[1], x26[1], x37[1], acc);
    acc = m1_dot8_f32_raw(cw.z, x04[2], x15[2], x26[2], x37[2], acc);
    acc = m1_dot8_f32_raw(cw.w, x04[3], x15[3], x26[3], x37[3], acc);
    return (acc.x + acc.y) + bias_corr;
}

inline float2 m1_dot8_h2_raw(uint w, half2 x04, half2 x15, half2 x26, half2 x37, float2 acc) {
    const uint wh = w >> 8u;
    acc = fma(float2(as_type<half2>((w  & 0x000f000fu) | 0x64006400u)), float2(x04), acc);
    acc = fma(float2(as_type<half2>((w  & 0x00f000f0u) | 0x54005400u)), float2(x15), acc);
    acc = fma(float2(as_type<half2>((wh & 0x000f000fu) | 0x64006400u)), float2(x26), acc);
    acc = fma(float2(as_type<half2>((wh & 0x00f000f0u) | 0x54005400u)), float2(x37), acc);
    return acc;
}

inline void m1_load_x32_h2(const device float4 *xp,
                           thread half2 (&x04)[4], thread half2 (&x15)[4],
                           thread half2 (&x26)[4], thread half2 (&x37)[4],
                           thread float &xsum, thread float &bias_corr) {
    float xe = 0.0f, xo = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a = xp[2u * i + 0u], b = xp[2u * i + 1u];
        const half2 h04 = half2(a.x, b.x), h15 = half2(a.y, b.y);
        const half2 h26 = half2(a.z, b.z), h37 = half2(a.w, b.w);
        x04[i] = h04; x15[i] = h15; x26[i] = h26; x37[i] = h37;
        const float2 f04 = float2(h04), f15 = float2(h15), f26 = float2(h26), f37 = float2(h37);
        xe += (f04.x + f26.x) + (f04.y + f26.y);
        xo += (f15.x + f37.x) + (f15.y + f37.y);
    }
    xsum = xe + xo;
    bias_corr = -(1024.0f * xe + 64.0f * xo);
}

inline float m1_dot32_pu4_h2(const device packed_uchar4 *wp,
                             thread const half2 (&x04)[4], thread const half2 (&x15)[4],
                             thread const half2 (&x26)[4], thread const half2 (&x37)[4],
                             float bias_corr) {
    float2 acc = float2(0.0f);
    acc = m1_dot8_h2_raw(as_type<uint>(uchar4(wp[0])), x04[0], x15[0], x26[0], x37[0], acc);
    acc = m1_dot8_h2_raw(as_type<uint>(uchar4(wp[1])), x04[1], x15[1], x26[1], x37[1], acc);
    acc = m1_dot8_h2_raw(as_type<uint>(uchar4(wp[2])), x04[2], x15[2], x26[2], x37[2], acc);
    acc = m1_dot8_h2_raw(as_type<uint>(uchar4(wp[3])), x04[3], x15[3], x26[3], x37[3], acc);
    return (acc.x + acc.y) + bias_corr;
}

inline void m1_load_x32_f2(const device float4 *xp,
                           thread float2 (&x04)[4], thread float2 (&x15)[4],
                           thread float2 (&x26)[4], thread float2 (&x37)[4],
                           thread float &xsum, thread float &bias_corr) {
    float xe = 0.0f, xo = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a = xp[2u * i + 0u], b = xp[2u * i + 1u];
        xe += (a.x + a.z) + (b.x + b.z);
        xo += (a.y + a.w) + (b.y + b.w);
        x04[i] = float2(a.x, b.x); x15[i] = float2(a.y, b.y);
        x26[i] = float2(a.z, b.z); x37[i] = float2(a.w, b.w);
    }
    xsum = xe + xo;
    bias_corr = 0.0f;
}

inline float m1_dot32_pu4_f32(const device packed_uchar4 *wp,
                              thread const float2 (&x04)[4], thread const float2 (&x15)[4],
                              thread const float2 (&x26)[4], thread const float2 (&x37)[4],
                              float bias_corr) {
    float2 acc = float2(0.0f);
    acc = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), x04[0], x15[0], x26[0], x37[0], acc);
    acc = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), x04[1], x15[1], x26[1], x37[1], acc);
    acc = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[2])), x04[2], x15[2], x26[2], x37[2], acc);
    acc = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[3])), x04[3], x15[3], x26[3], x37[3], acc);
    return (acc.x + acc.y) + bias_corr;
}

inline float m1_dot32_u4_stream(uint4 cw, const device float4 *xp, thread float &xsum) {
    float xe = 0.0f, xo = 0.0f;
    float2 acc = float2(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a = xp[2u * i + 0u], b = xp[2u * i + 1u];
        xe += (a.x + a.z) + (b.x + b.z);
        xo += (a.y + a.w) + (b.y + b.w);
        acc = m1_dot8_f32_raw(cw[i], float2(a.x, b.x), float2(a.y, b.y), float2(a.z, b.z), float2(a.w, b.w), acc);
    }
    xsum = xe + xo;
    return (acc.x + acc.y);
}

inline float m1_dot32_pu4_stream(const device packed_uchar4 *wp, const device float4 *xp, thread float &xsum) {
    float xe = 0.0f, xo = 0.0f;
    float2 acc = float2(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a = xp[2u * i + 0u], b = xp[2u * i + 1u];
        xe += (a.x + a.z) + (b.x + b.z);
        xo += (a.y + a.w) + (b.y + b.w);
        acc = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[i])),
                              float2(a.x, b.x), float2(a.y, b.y), float2(a.z, b.z), float2(a.w, b.w), acc);
    }
    xsum = xe + xo;
    return (acc.x + acc.y);
}

inline uint4 m1_ld_u4_pu4(device const uchar *ptr) {
    const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(ptr);
    return uint4(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])),
                 as_type<uint>(uchar4(p4[2])), as_type<uint>(uchar4(p4[3])));
}

inline uint2 m1_ld_u2_pu4(device const uchar *ptr) {
    const device packed_uchar4 *p4 = reinterpret_cast<const device packed_uchar4 *>(ptr);
    return uint2(as_type<uint>(uchar4(p4[0])), as_type<uint>(uchar4(p4[1])));
}

inline uint m1_ld_u1_pu4(device const uchar *ptr) {
    return as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4 *>(ptr)));
}

// Exact FP16 bit-cast dequantization of 8 Q4 nibbles ONCE into half4 w0, w1 (zero int-to-float!).
inline void m1_dequant8_u32_h4(uint w, half sc_h, half bi_h, thread half4 &w0, thread half4 &w1) {
    const uint lo = w & 0xffffu;
    const uint hi = w >> 16u;
    const half2 ev0 = fma(as_type<half2>((lo & 0x000fu) | ((lo & 0x0f00u) << 8u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    const half2 od0 = fma(as_type<half2>((lo & 0x00f0u) | ((lo & 0xf000u) << 8u) | 0x54005400u) - half2(64.0h), sc_h, bi_h);
    w0 = half4(ev0.x, od0.x, ev0.y, od0.y);
    const half2 ev1 = fma(as_type<half2>((hi & 0x000fu) | ((hi & 0x0f00u) << 8u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    const half2 od1 = fma(as_type<half2>((hi & 0x00f0u) | ((hi & 0xf000u) << 8u) | 0x54005400u) - half2(64.0h), sc_h, bi_h);
    w1 = half4(ev1.x, od1.x, ev1.y, od1.y);
}


template <uint R, uint TT, uint K = 0>
inline void mk_q4_tile(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                       device float *arena, constant MK &p, uint simd, uint lane) {
    const uint tiles_t = K ? 1u : (p.rows + TT - 1) / TT;
    uint first = (simd / tiles_t) * R, t0 = (simd % tiles_t) * TT;
    if (first >= p.m) return;
    const uint n = K ? K : p.n, group_size = K ? 64u : p.group;
    uint row_words = n / 8, row_groups = n / group_size, seg_group = group_size / 16;
    float acc[TT][R];
    for (uint t = 0; t < TT; ++t) for (uint r = 0; r < R; ++r) acc[t][r] = 0;
    for (uint seg = lane; seg < n / 16; seg += 32) {
        float xv[TT][16], xsum[TT];
        for (uint t = 0; t < TT; ++t) {
            xsum[t] = 0;
            if (!K && t0 + t >= p.rows) continue;
            device const float *x = arena + p.x + (p.row0 + t0 + t) * p.xs + seg * 16;
            for (uint j = 0; j < 16; j += 4) {
                float v0 = x[j], v1 = x[j + 1], v2 = x[j + 2], v3 = x[j + 3];
                xsum[t] += v0 + v1 + v2 + v3;
                xv[t][j] = v0;
                xv[t][j + 1] = v1 / 16.0f;
                xv[t][j + 2] = v2 / 256.0f;
                xv[t][j + 3] = v3 / 4096.0f;
            }
        }
        for (uint r = 0; r < R; ++r) {
            uint row = first + r;
            if (row >= p.m) continue;
            ulong base = ulong(row) * row_words + seg * 2;
            uint c0 = mk_word(wb, p.w, base), c1 = mk_word(wb, p.w, base + 1);
            uint group = row * row_groups + seg / seg_group;
            float scale = mk_load(sb, p.s, K ? 2u : p.sdtype, group), bias = mk_load(bb, p.b, K ? 2u : p.bdtype, group);
            for (uint t = 0; t < TT; ++t) {
                if (!K && t0 + t >= p.rows) continue;
                float dot = 0;
                for (uint j = 0; j < 16; j += 4) {
                    uint codes = j < 8 ? c0 : c1;
                    uint hw = (j & 7u) < 4 ? codes : codes >> 16;
                    dot += (xv[t][j] * float(hw & 0x000fu) +
                            xv[t][j + 1] * float(hw & 0x00f0u) +
                            xv[t][j + 2] * float(hw & 0x0f00u) +
                            xv[t][j + 3] * float(hw & 0xf000u));
                }
                acc[t][r] += scale * dot + xsum[t] * bias;
            }
        }
    }
    for (uint t = 0; t < TT; ++t) {
        if (!K && t0 + t >= p.rows) continue;
        device float *out = arena + p.y + (p.row0 + t0 + t) * p.ys;
        for (uint r = 0; r < R; ++r) {
            float sum = simd_sum(acc[t][r]);
            if (lane == 0 && first + r < p.m) out[first + r] = sum;
        }
    }
}
#define MK_Q4(R, TT) \
kernel void mk_linear_q4_r##R##_t##TT(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], \
        device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]], constant MK &p [[buffer(8)]], \
        uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    mk_q4_tile<R, TT>(w, s, b, arena, p, i / 32, lane); \
}
MK_Q4(1, 1) MK_Q4(2, 1)

template <uint R>
[[clang::noinline]] static void m1_linear_tile_r_general(
    device const uchar *w, device const uchar *s, device const uchar *b,
    device float *arena, constant MK &p, uint simd, uint lane) {
    mk_q4_tile<R, 1>(w, s, b, arena, p, simd, lane);
}

template <uint R>
[[clang::noinline]] static void m1_linear_q4_small_r(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *arena, constant MK &p, uint simd, uint lane) {
    const uint col0 = simd * R;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const bool full = (col0 + R <= p.m);
    if (p.n == 512u) {
        const device float4 *xp = reinterpret_cast<const device float4 *>(x_base + lane * 16u);
        const float4 a0 = xp[0], b0 = xp[1], a1 = xp[2], b1 = xp[3];
        const float xe = (a0.x + a0.z + b0.x + b0.z) + (a1.x + a1.z + b1.x + b1.z);
        const float xo = (a0.y + a0.w + b0.y + b0.w) + (a1.y + a1.w + b1.y + b1.w);
        const float xsum = xe + xo, bias_corr = 0.0f;
        const float2 xa04 = float2(a0.x, b0.x), xa15 = float2(a0.y, b0.y), xa26 = float2(a0.z, b0.z), xa37 = float2(a0.w, b0.w);
        const float2 xb04 = float2(a1.x, b1.x), xb15 = float2(a1.y, b1.y), xb26 = float2(a1.z, b1.z), xb37 = float2(a1.w, b1.w);
        const uint gr_l = lane >> 2u;
        float acc[R];
        if (full) {
            const device uchar *wp0 = wb + p.w + ulong(col0) * 256ul + ulong(lane) * 8ul;
            const device uchar *sp0 = sb + p.s + (ulong(col0) * 8ul + gr_l) * 2ul;
            const device uchar *bp0 = bb + p.b + (ulong(col0) * 8ul + gr_l) * 2ul;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * 256ul);
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                acc[r] = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sp0 + ulong(r) * 16ul), xsum * m1_ld_pbf16(bp0 + ulong(r) * 16ul));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint col = min(col0 + r, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * 256ul + ulong(lane) * 8ul);
                const ulong gr = ulong(col) * 8ul + gr_l;
                float2 d = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[0])), xa04, xa15, xa26, xa37, float2(0.0f));
                d        = m1_dot8_f32_raw(as_type<uint>(uchar4(wp[1])), xb04, xb15, xb26, xb37, d);
                acc[r] = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sb + p.s + gr * 2ul), xsum * m1_ld_pbf16(bb + p.b + gr * 2ul));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
        }
        return;
    }
    if (p.n == 256u) {
        const device float4 *xp = reinterpret_cast<const device float4 *>(x_base + lane * 8u);
        const float4 a = xp[0], b = xp[1];
        const float xe = (a.x + a.z) + (b.x + b.z), xo = (a.y + a.w) + (b.y + b.w);
        const float xsum = xe + xo, bias_corr = 0.0f;
        const float2 x04 = float2(a.x, b.x), x15 = float2(a.y, b.y), x26 = float2(a.z, b.z), x37 = float2(a.w, b.w);
        const uint gr_l = lane >> 3u;
        float acc[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const uint col = min(col0 + r, p.m - 1u);
            const uint cw = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * 128ul + ulong(lane) * 4ul)));
            const ulong gr = ulong(col) * 4ul + gr_l;
            const float2 d = m1_dot8_f32_raw(cw, x04, x15, x26, x37, float2(0.0f));
            acc[r] = fma((d.x + d.y) + bias_corr, m1_ld_pbf16(sb + p.s + gr * 2ul), xsum * m1_ld_pbf16(bb + p.b + gr * 2ul));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
        }
        return;
    }
    m1_linear_tile_r_general<R>(wb, sb, bb, arena, p, simd, lane);
}

template <uint R>
inline void m1_linear_q4_fast_r(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, constant MK &p, uint simd, uint lane) {
    const bool fast = (p.rows == 1u) && (p.group == 64u) && (p.sdtype == 2u) && (p.bdtype == 2u) &&
                      ((p.flags & (MK_ROUND_BF16 | MK_ROUND_OUT)) == 0u) && ((p.x & 3u) == 0u);
    if (!fast) { m1_linear_tile_r_general<R>(wb, sb, bb, arena, p, simd, lane); return; }
    const uint col0 = simd * R;
    if (col0 >= p.m) return;
    if (p.n < 1024u || (p.n % 1024u) != 0u) {
        m1_linear_q4_small_r<R>(wb, sb, bb, arena, p, simd, lane);
        return;
    }
    // Single clean unified K >= 1024 loop (handles K=2048 lm_head AND K=4096 out_proj/o_proj with minimal registers!)
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    const bool full = (col0 + R <= p.m);
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong row_sb = ulong(p.n >> 5u); // (n/64)*2 bytes
    const uint g_in = lane >> 1u;
    float tot[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) tot[r] = 0.0f;
    for (uint k = 0u; k < p.n; k += 1024u) {
        float2 x04[4], x15[4], x26[4], x37[4];
        float xsum, bias_corr;
        m1_load_x32_f2(reinterpret_cast<const device float4 *>(x_base + k + lane * 32u),
                       x04, x15, x26, x37, xsum, bias_corr);
        const ulong wk = ulong(k >> 1u) + ulong(lane) * 16ul;
        const ulong sbk = ulong((k >> 6u) + g_in) * 2ul;
        if (full) {
            const device uchar *wp0 = wb + p.w + ulong(col0) * row_wb + wk;
            const device uchar *sp0 = sb + p.s + ulong(col0) * row_sb + sbk;
            const device uchar *bp0 = bb + p.b + ulong(col0) * row_sb + sbk;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wp0 + ulong(r) * row_wb);
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sp0 + ulong(r) * row_sb), fma(xsum, m1_ld_pbf16(bp0 + ulong(r) * row_sb), tot[r]));
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint col = min(col0 + r, p.m - 1u);
                const device packed_uchar4 *wp = reinterpret_cast<const device packed_uchar4 *>(wb + p.w + ulong(col) * row_wb + wk);
                const ulong sb_o = ulong(col) * row_sb + sbk;
                tot[r] = fma(m1_dot32_pu4_f32(wp, x04, x15, x26, x37, bias_corr), m1_ld_pbf16(sb + p.s + sb_o), fma(xsum, m1_ld_pbf16(bb + p.b + sb_o), tot[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && col0 + r < p.m) yp[col0 + r] = s;
    }
}


kernel void mk_linear_q4_r4_t1(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
        device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]], constant MK &p [[buffer(8)]],
        uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_linear_q4_fast_r<4>(w, s, b, arena, p, i / 32, lane);
}
kernel void mk_linear_q4_r8_t1(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
        device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]], constant MK &p [[buffer(8)]],
        uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    m1_linear_q4_fast_r<8>(w, s, b, arena, p, i / 32, lane);
}
MK_Q4(1, 2) MK_Q4(2, 2) MK_Q4(4, 2) MK_Q4(8, 2)
MK_Q4(1, 4) MK_Q4(2, 4) MK_Q4(4, 4) MK_Q4(8, 4)

// Fixed input width, group-64 and BF16 metadata for the common single-row shapes.
#define MK_Q4_STATIC(K) \
kernel void mk_linear_q4_static_##K(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], \
        device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]], constant MK &p [[buffer(8)]], \
        uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    mk_q4_tile<2, 1, K>(w, s, b, arena, p, i / 32, lane); \
}
MK_Q4_STATIC(256) MK_Q4_STATIC(512) MK_Q4_STATIC(2048) MK_Q4_STATIC(4096) MK_Q4_STATIC(7680) MK_Q4_STATIC(8192)

// Any affine width/group and dense F32/F16/BF16: lane-strided columns, one
// SIMD per (row, token). Reference for shapes outside the 4-bit fast form.
kernel void mk_linear_generic(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                              device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                              constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint simd = i / 32;
    uint row = simd / p.rows, t = simd % p.rows;
    if (row >= p.m) return;
    device const float *x = arena + p.x + (p.row0 + t) * p.xs;
    float acc = 0;
    if (p.bits == 0u && p.dtype == 2u && ((p.n & 3u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
        const ulong row_off = p.w + ulong(row) * p.n * 2ul;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x);
        const uint n4 = p.n / 4u;
        if ((row_off & 7ul) == 0ul) {
            const device ushort4 *wp = reinterpret_cast<const device ushort4 *>(w + row_off);
            for (uint j4 = lane; j4 < n4; j4 += 32u) {
                const ushort4 h = wp[j4];
                const float4 wv = float4(as_type<float>(uint(h.x) << 16), as_type<float>(uint(h.y) << 16),
                                         as_type<float>(uint(h.z) << 16), as_type<float>(uint(h.w) << 16));
                acc += dot(wv, xp4[j4]);
            }
        } else {
            for (uint j4 = lane; j4 < n4; j4 += 32u) {
                const uint c0 = mk_word(w, row_off, ulong(j4) * 2ul);
                const uint c1 = mk_word(w, row_off, ulong(j4) * 2ul + 1ul);
                const float4 wv = float4(as_type<float>((c0 & 0xffffu) << 16), as_type<float>(c0 & 0xffff0000u),
                                         as_type<float>((c1 & 0xffffu) << 16), as_type<float>(c1 & 0xffff0000u));
                acc += dot(wv, xp4[j4]);
            }
        }
    } else {
        for (uint col = lane; col < p.n; col += 32) {
            ulong index = ulong(row) * p.n + col;
            float wv;
            if (p.bits == 0) wv = mk_load(w, p.w, p.dtype, index);
            else {
                ulong group = index / p.group;
                wv = mk_code(w, p.w, p.bits, index) * mk_load(s, p.s, p.sdtype, group) + mk_load(b, p.b, p.bdtype, group);
            }
            acc += wv * x[col];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) arena[p.y + (p.row0 + t) * p.ys + row] = (p.flags & MK_ROUND_OUT) ? mk_bf16(acc) : acc;
}

// ---- elementwise ------------------------------------------------------------
// out = act_a(a) op act_b(b[c / every]); kind 0 add, 1 mul. Grid rows * n.
kernel void mk_binary(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    float a = mk_act(arena[p.x + row * p.xs + c], p.act_a);
    float b = mk_act(arena[p.y + row * p.ys + c / p.every], p.act_b);
    float result = p.kind == 0 ? a + b : (p.kind == 1 ? a * b : a - b);
    arena[p.z + row * p.zs + c] = (p.flags & MK_ROUND_OUT) ? mk_bf16(result) : result;
}

kernel void mk_concat(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    uint width = p.n + p.m;
    uint r = i / width, c = i % width;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    float value = c < p.n
        ? arena[p.x + row * p.xs + c]
        : arena[p.y + row * p.ys + c - p.n];
    arena[p.z + row * p.zs + c] = value;
}

kernel void mk_activate(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                        uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    float sc = (p.scale != 0.0f) ? p.scale : 1.0f;
    arena[p.z + row * p.zs + c] = mk_act(arena[p.x + row * p.xs + c] * sc, p.act_a);
}

// ---- state writes -----------------------------------------------------------
// Row r goes to slot (pos + row) % capacity of a sequence/ring state.
kernel void mk_store(device const float *arena [[buffer(0)]], device float *dst [[buffer(1)]],
                     constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint slot = (p.pos + row) % p.capacity;
    dst[ulong(slot) * p.n + c] = arena[p.x + row * p.xs + c];
}

// ---- causal depthwise conv ----------------------------------------------------
// out[c] = sum_k w[c][k] * u(p - taps + 1 + k)[c], k ascending, zeros before 0.
kernel void mk_conv(device const float *ring [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                    uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    long position = long(p.pos) + row;
    float acc = 0;
    for (uint k = 0; k < p.taps; ++k) {
        long q = position - long(p.taps) + 1 + k;
        float u = q < 0 ? 0.0f : ring[ulong(q % p.capacity) * p.n + c];
        acc += mk_load(w, p.w, p.dtype, ulong(c) * p.taps + k) * u;
    }
    arena[p.y + row * p.ys + c] = acc;
}

// ---- rotary embedding -----------------------------------------------------------
// Pairs (j, j + rot/2) of each head; angle = float(position) * freq[j].
kernel void mk_rope(device float *arena [[buffer(0)]], device const float *tables [[buffer(1)]],
                    constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint half_rot = p.rot / 2, per_row = p.heads * half_rot;
    uint r = i / per_row, rem = i % per_row, h = rem / half_rot, j = rem % half_rot;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    float theta = float(p.pos + row) * tables[p.z + j];
    float c, s;
    if (p.flags & MK_FAST_TRIG) { c = metal::fast::cos(theta); s = metal::fast::sin(theta); }
    else { c = metal::precise::cos(theta); s = metal::precise::sin(theta); }
    device float *x = arena + p.x + row * p.xs + h * p.dim;
    float a = x[j], b = x[j + half_rot];
    x[j] = a * c - b * s;
    x[j + half_rot] = a * s + b * c;
}

// ---- attention ------------------------------------------------------------------
// One threadgroup of MK_ATT_SIMDS SIMD groups per (row, query head). Lane L owns
// dims L, L+32, ... (any head dim up to 256). SIMD s visits positions start+s,
// start+s+S, ... with an online softmax; partial states merge in SIMD order.
// The visit order is fixed by the row's own position range, so batching
// cannot change it.
constant uint MK_ATT_SIMDS = 8;
kernel void mk_attention(device float *arena [[buffer(0)]], device const float *K [[buffer(1)]],
                         device const float *V [[buffer(2)]], constant MK &p [[buffer(8)]],
                         uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_ATT_SIMDS], sums[MK_ATT_SIMDS], outs[MK_ATT_SIMDS][256];
    uint r = tgid / p.heads, h = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint position = p.pos + row;
    uint kvh = h / (p.heads / p.kv_heads);
    uint start = p.window && position + 1 > p.window ? position + 1 - p.window : 0;
    uint E = (p.dim + 31) / 32;
    float q[8], o[8];
    device const float *qp = arena + p.x + row * p.xs + h * p.dim;
    for (uint e = 0; e < 8; ++e) {
        uint d = lane + 32 * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0;
        o[e] = 0;
    }
    float m = -INFINITY, l = 0;
    for (uint t = start + simd; t <= position; t += MK_ATT_SIMDS) {
        ulong base = ulong(t % p.capacity) * (p.kv_heads * p.dim) + kvh * p.dim;
        float dot = 0;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) dot += q[e] * K[base + d]; }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = metal::precise::exp(m - nm), es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) o[e] = o[e] * f + es * V[base + d]; }
    }
    if (lane == 0) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) outs[simd][d] = o[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    float M = maxes[0];
    for (uint s = 1; s < MK_ATT_SIMDS; ++s) M = max(M, maxes[s]);
    float total = 0;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0; s < MK_ATT_SIMDS; ++s) {
        float f = sums[s] == 0 ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) acc[e] += outs[s][d] * f; }
    }
    device float *out = arena + p.y + row * p.ys + h * p.dim;
    for (uint e = 0; e < E; ++e) { uint d = lane + 32 * e; if (d < p.dim) out[d] = acc[e] / total; }
}

// ---- argmax ----------------------------------------------------------------------
// One 1024-thread group per row. Lowest index wins ties; any non-finite value
// in the row yields the 0xffffffff sentinel.
kernel void mk_argmax(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                      uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                      uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float best_v[32];
    threadgroup uint best_i[32], bad[32];
    uint r = tgid;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    device const float *x = arena + p.x + row * p.xs;
    float best = -INFINITY;
    uint index = 0xffffffffu, invalid = 0;
    uint idx = lid;
    while (idx + 3u * tg < p.n) {
        const float v0 = x[idx];
        const float v1 = x[idx + tg];
        const float v2 = x[idx + 2u * tg];
        const float v3 = x[idx + 3u * tg];
        invalid |= (isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3)) ? 0u : 1u;
        if (v0 > best) { best = v0; index = idx; }
        if (v1 > best) { best = v1; index = idx + tg; }
        if (v2 > best) { best = v2; index = idx + 2u * tg; }
        if (v3 > best) { best = v3; index = idx + 3u * tg; }
        idx += 4u * tg;
    }
    for (; idx < p.n; idx += tg) {
        float v = x[idx];
        invalid |= isfinite(v) ? 0u : 1u;
        if (v > best) { best = v; index = idx; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? index : 0xffffffffu);
    uint any_bad = simd_max(invalid);
    uint nsimd = (tg + 31) / 32;
    if (lane == 0) { best_v[simd] = top; best_i[simd] = winner; bad[simd] = any_bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    float v = lane < nsimd ? best_v[lane] : -INFINITY;
    uint i = lane < nsimd ? best_i[lane] : 0xffffffffu;
    uint b = lane < nsimd ? bad[lane] : 0u;
    float t = simd_max(v);
    uint w = simd_min(v == t ? i : 0xffffffffu);
    b = simd_max(b);
    if (lane == 0) arena[p.y + row * p.ys] = as_type<float>(b ? 0xffffffffu : w);
}

// ---- select_halves ------------------------------------------------------------
// Grid: rows * n threads (n = 2 * heads * dim). Splits interleaved
// [heads, 2, dim] rows into contiguous [first_halves, second_halves].
kernel void mk_select_halves(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                             uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint half_n = p.m;
    bool second = c >= half_n;
    uint k = second ? c - half_n : c;
    uint g = k / p.dim;
    uint d = k % p.dim;
    uint src_c = g * (2u * p.dim) + (second ? p.dim : 0u) + d;
    arena[p.y + row * p.ys + c] = arena[p.x + row * p.xs + src_c];
}

// ---- gated_delta_net ----------------------------------------------------------
// One SIMD group (32 threads) per (v_head, v_dim), walking rows sequentially so
// batched prefill is bit-identical to tokens fed one at a time.
kernel void mk_gated_delta_net(device const uchar *a_log [[buffer(0)]],
                               device const uchar *dt_bias [[buffer(1)]],
                               device float *arena [[buffer(2)]],
                               device float *state [[buffer(3)]],
                               constant MK &p [[buffer(8)]],
                               uint gid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint simd_id = gid / 32u;
    if (simd_id >= p.heads * p.m) return;
    uint hv = simd_id / p.m;
    uint dv = simd_id % p.m;
    uint hk = hv / (p.heads / p.kv_heads);
    uint key_dim = p.kv_heads * p.dim;
    uint E = (p.dim + 31u) / 32u;

    device float *st_ptr = state + (ulong(hv) * p.m + dv) * p.dim;
    float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    float scale_q = metal::rsqrt(float(p.dim));

    if (p.dim == 128u && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u)) {
        device float4 *st4_ptr = reinterpret_cast<device float4 *>(st_ptr);
        float4 st4 = st4_ptr[lane];
        for (uint r = 0; r < p.rows; ++r) {
            uint row = p.row0 + r;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
            float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
            float v_val = row_qkv[2u * key_dim + ulong(hv) * p.m + dv];
            float a_val = arena[p.y + ulong(row) * p.ys + hv];
            float b_val = arena[p.z + ulong(row) * p.zs + hv];

            float sp_in = a_val + dt_b;
            float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
            float g_val = metal::precise::exp(-a_exp * sp);
            float beta_val = mk_sigmoid(b_val);

            float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
            float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
            float4 kn4 = kk4 * k_inv;
            st4 *= g_val;
            float kv_mem = simd_sum(dot(st4, kn4));
            float delta = (v_val - kv_mem) * beta_val;
            st4 += kn4 * delta;
            float out = simd_sum(dot(st4, qq4 * q_inv));
            if (lane == 0u) arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv] = out;
        }
        st4_ptr[lane] = st4;
        return;
    }

    float st[8];
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        st[e] = (c < p.dim) ? st_ptr[c] : 0.0f;
    }

    for (uint r = 0; r < p.rows; ++r) {
        uint row = p.row0 + r;
        device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
        device const float *q_ptr = row_qkv + ulong(hk) * p.dim;
        device const float *k_ptr = row_qkv + key_dim + ulong(hk) * p.dim;
        float v_val = row_qkv[2u * key_dim + ulong(hv) * p.m + dv];
        float a_val = arena[p.y + ulong(row) * p.ys + hv];
        float b_val = arena[p.z + ulong(row) * p.zs + hv];

        float sp_in = a_val + dt_b;
        float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
        float g_val = metal::precise::exp(-a_exp * sp);
        float beta_val = mk_sigmoid(b_val);

        float qv[8], kv[8], q2 = 0.0f, k2 = 0.0f;
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            float qq = (c < p.dim) ? q_ptr[c] : 0.0f;
            float kk = (c < p.dim) ? k_ptr[c] : 0.0f;
            qv[e] = qq;
            kv[e] = kk;
            q2 += qq * qq;
            k2 += kk * kk;
        }
        float q_inv = metal::rsqrt(simd_sum(q2) + p.eps) * scale_q;
        float k_inv = metal::rsqrt(simd_sum(k2) + p.eps);

        float kv_mem = 0.0f;
        for (uint e = 0; e < E; ++e) {
            st[e] *= g_val;
            kv_mem += st[e] * (kv[e] * k_inv);
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;

        float out = 0.0f;
        for (uint e = 0; e < E; ++e) {
            st[e] += (kv[e] * k_inv) * delta;
            out += st[e] * (qv[e] * q_inv);
        }
        out = simd_sum(out);
        if (lane == 0) arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv] = out;
    }

    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        if (c < p.dim) st_ptr[c] = st[e];
    }
}

kernel void mk_copy_slot(
    device const float *arena [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    ulong total = ulong(p.rows) * p.n;
    if (gid >= total) return;
    uint r = uint(gid / p.n);
    uint c = uint(gid % p.n);
    dst[ulong(p.row0 + r) * p.ys + p.y + c] = arena[ulong(p.x) + ulong(p.pos + r) * p.xs + c];
}
