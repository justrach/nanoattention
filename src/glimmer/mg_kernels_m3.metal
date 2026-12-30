#include <metal_stdlib>
using namespace metal;

struct MGParams {
    uint u[16];
};

struct MGLinearDesc {
    device const uchar *wp;
    device const half2 *wso;
    uint64_t flags;
    uint N;
    uint K;
};

struct MGKvDesc {
    device bfloat *kc;
    device bfloat *vc;
    uint is_sliding;
    uint pad;
};

inline uint mg_tag_pos(uint lane, uint pos) { return (lane << 24) | (pos & 0x00FFFFFFu); }
inline uint mg_untag_lane(uint tagged) { return tagged >> 24; }
inline uint mg_untag_pos(uint tagged) { return tagged & 0x00FFFFFFu; }

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd8_sum(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// Inline Table16 (K64 uint2 layout) flat bfloat index for (row r in 0..7, col k)
inline uint64_t t16_k64_flat_idx(uint r, uint k) {
    const uint vec_idx = (k & ~63u) | (((k >> 3) & 1u) << 5) | (((k >> 4) & 3u) << 3) | (((k >> 2) & 1u) << 2) | (r >> 1);
    return (uint64_t(vec_idx) << 3) | uint64_t(((k & 3u) << 1) | (r & 1u));
}

// Store 4 contiguous bfloat elements (col 4-aligned) into Table16 K64 layout for row r in 0..7
inline void t16_k64_store_bf4(device bfloat *x_t16, uint r, uint col, bfloat4 ob) {
    const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | (r >> 1);
    const uint64_t base = (uint64_t(vec_idx) << 3) | uint64_t(r & 1u);
    x_t16[base + 0u] = ob.x;
    x_t16[base + 2u] = ob.y;
    x_t16[base + 4u] = ob.z;
    x_t16[base + 6u] = ob.w;
}

inline uint64_t t16_k64_flat_idx_m16(uint r, uint k, uint K) {
    return ((r >= 8u) ? (uint64_t(K) << 3) : 0ull) + t16_k64_flat_idx(r & 7u, k);
}

inline void t16_k64_store_bf4_m16(device bfloat *x_t16, uint r, uint col, uint K, bfloat4 ob) {
    device bfloat *dst = (r >= 8u) ? (x_t16 + (uint64_t(K) << 3)) : x_t16;
    t16_k64_store_bf4(dst, r & 7u, col, ob);
}

// Exact integer half4 0x6400 unpack + FP32 dot (0 int->float converts, 0.000000 err!)
inline float q4_h4f_raw_dot_u32(uint a, float4 x0, float4 x1) {
    const ushort4 u0 = ushort4(a & 15u, (a >> 4) & 15u, (a >> 8) & 15u, (a >> 12) & 15u) | ushort4(0x6400u);
    const ushort4 u1 = ushort4((a >> 16) & 15u, (a >> 20) & 15u, (a >> 24) & 15u, (a >> 28) & 15u) | ushort4(0x6400u);
    const half4 q0 = as_type<half4>(u0) - half4(1024.0h);
    const half4 q1 = as_type<half4>(u1) - half4(1024.0h);
    return dot(x0, float4(q0)) + dot(x1, float4(q1));
}

// Exact INT8 (XOR-centered signed char) dot + exact BF16 scale/bias unpack (lo16=sc, hi16=bi -> {sc, 128*sc+bi})
inline float2 mg_unpack_bf16_sc_mid(uint u) {
    const float sc = as_type<float>((u & 0xFFFFu) << 16);
    const float bi = as_type<float>(u & 0xFFFF0000u);
    return float2(sc, fma(128.0f, sc, bi));
}

inline float q8_raw_dot_u32x2(uint2 a, float4 x0, float4 x1) {
    const float4 q0 = float4(as_type<char4>(a.x));
    const float4 q1 = float4(as_type<char4>(a.y));
    return dot(x0, q0) + dot(x1, q1);
}

// ============================================================================
// 0. Load-Time GPU Tile Repack & BF16->gs64 Affine Q4 Quantize Kernels
// ============================================================================
// Repack row-major fractional_q4 (wp[N, K/8], ws[N, G], wo[N, G]) ->
//   wp_tiled [N/32, G, 32, 32] uint32 (4096B/tile) + wso_tiled [N/32, G, 32] half2{sc, sc*off}
// grid = (G, N/32, 1), tpg = (256, 1, 1)
kernel void mg_repack_q4_tiles(
    device const uint  *wp_rm     [[buffer(0)]],
    device const half  *ws_rm     [[buffer(1)]],
    device const half  *wo_rm     [[buffer(2)]],
    device uint        *wp_tiled  [[buffer(3)]],
    device half2       *wso_tiled [[buffer(4)]],
    constant MGParams  &p         [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    const uint k_u32 = K >> 3;
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint  *dst_wp  = wp_tiled  + tile_idx * 1024ull;
    device half2 *dst_wso = wso_tiled + tile_idx * 32ull;

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        dst_wp[r * 32u + simd_lane] =
            wp_rm[uint64_t(row) * uint64_t(k_u32) + (uint64_t(g) << 5) + uint64_t(simd_lane)];
        if (simd_lane == 0u) {
            const uint64_t ng = uint64_t(row) * uint64_t(G) + uint64_t(g);
            const float sc = float(ws_rm[ng]);
            const float off = float(wo_rm[ng]);
            dst_wso[r] = half2(half(sc), half(sc * off));
        }
    }
}

// Quantize BF16 [N, K] -> gs=64 affine Q4 directly in wp_tiled [N/32, K/256, 32, 32] uint32
//   + wso_gs64 [N/32, K/256, 4, 32] half2{h_sc, h_mn} (exact match for gs64_sub!)
// grid = (K/256, N/32, 1), tpg = (256, 1, 1)
kernel void mg_quant_bf16_q4_gs64_tiles(
    device const bfloat *w_bf16   [[buffer(0)]],
    device uint         *wp_tiled [[buffer(1)]],
    device half2        *wso_gs64 [[buffer(2)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    const uint sub_s = simd_lane >> 3; // 0..3 (which 64-elem sub-group)
    const uint lane8 = simd_lane & 7u; // 0..7 (8 elements = 1 packed uint32)
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint  *dst_wp  = wp_tiled + tile_idx * 1024ull;
    device half2 *dst_wso = wso_gs64 + tile_idx * 128ull;
    device const bfloat4 *W4 = (device const bfloat4 *)w_bf16;
    const uint64_t k4 = uint64_t(K >> 2);

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        const uint col4 = (g << 6) + (sub_s << 4) + (lane8 << 1);
        const float4 v0 = float4(W4[uint64_t(row) * k4 + uint64_t(col4)]);
        const float4 v1 = float4(W4[uint64_t(row) * k4 + uint64_t(col4 + 1u)]);

        float mn = min(min(min(v0.x, v0.y), min(v0.z, v0.w)), min(min(v1.x, v1.y), min(v1.z, v1.w)));
        float mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)), max(max(v1.x, v1.y), max(v1.z, v1.w)));
        mn = min(mn, simd_shuffle_xor(mn, 4u));
        mn = min(mn, simd_shuffle_xor(mn, 2u));
        mn = min(mn, simd_shuffle_xor(mn, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 4u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        mx = max(mx, simd_shuffle_xor(mx, 1u));

        const half h_mn = half(mn);
        const float span = mx - float(h_mn);
        const half h_sc = half((span > 0.0f) ? (span / 15.0f) : 0.0f);
        const float f_mn = float(h_mn);
        const float f_sc = float(h_sc);
        const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;

        const uint q0 = uint(clamp(rint((v0.x - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q1 = uint(clamp(rint((v0.y - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q2 = uint(clamp(rint((v0.z - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q3 = uint(clamp(rint((v0.w - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q4 = uint(clamp(rint((v1.x - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q5 = uint(clamp(rint((v1.y - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q6 = uint(clamp(rint((v1.z - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q7 = uint(clamp(rint((v1.w - f_mn) * inv_sc), 0.0f, 15.0f));

        const uint packed = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
                            (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
        dst_wp[r * 32u + sub_s * 8u + lane8] = packed;
        if (lane8 == 0u) {
            dst_wso[sub_s * 32u + r] = half2(h_sc, h_mn);
        }
    }
}

// Repack row-major MLX-4bit affine Q4 (gs=64: wp[N, K/8] uint32, ws[N, K/64] bfloat, wb[N, K/64] bfloat)
// -> wp_tiled [N/32, K/256, 32, 32] uint32 + wso_gs64 [N/32, K/256, 4, 32] half2{half(sc), half(bias)}
// Handles arbitrary safetensors header alignment via 16B-aligned buffer bindings + byte deltas p.u[2..4].
// grid = (K/256, N/32, 1), tpg = (256, 1, 1)
inline uint mg_ld_u32_u(device const uchar *p, uint64_t off) {
    return uint(p[off]) | (uint(p[off + 1ull]) << 8) | (uint(p[off + 2ull]) << 16) | (uint(p[off + 3ull]) << 24);
}
inline ushort mg_ld_u16_u(device const uchar *p, uint64_t off) {
    return ushort(uint(p[off]) | (uint(p[off + 1ull]) << 8));
}
inline float mg_ld_bf16_u(device const uchar *p, uint64_t off) {
    const uint u = uint(p[off]) | (uint(p[off + 1ull]) << 8);
    return as_type<float>(u << 16);
}

kernel void mg_repack_mlx_q4_gs64_tiles(
    device const uchar *wp_bytes   [[buffer(0)]],
    device const uchar *ws_bytes   [[buffer(1)]],
    device const uchar *wb_bytes   [[buffer(2)]],
    device uint        *wp_tiled   [[buffer(3)]],
    device half2       *wso_gs64   [[buffer(4)]],
    constant MGParams  &p          [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint wp_d = p.u[2];
    const uint ws_d = p.u[3];
    const uint wb_d = p.u[4];
    const uint G = K >> 8;
    const uint G64 = K >> 6;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    device const uchar *wp_p = wp_bytes + wp_d;
    device const uchar *ws_p = ws_bytes + ws_d;
    device const uchar *wb_p = wb_bytes + wb_d;
    const bool wp_al4 = (((uint64_t)wp_p & 3ull) == 0ull);
    const bool ws_al2 = (((uint64_t)ws_p & 1ull) == 0ull);
    const bool wb_al2 = (((uint64_t)wb_p & 1ull) == 0ull);

    const uint k_u32 = K >> 3;
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint  *dst_wp  = wp_tiled + tile_idx * 1024ull;
    device half2 *dst_wso = wso_gs64 + tile_idx * 128ull;

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        const uint64_t w_idx = uint64_t(row) * uint64_t(k_u32) + (uint64_t(g) << 5) + uint64_t(simd_lane);
        dst_wp[r * 32u + simd_lane] = wp_al4 ? ((device const uint *)wp_p)[w_idx] : mg_ld_u32_u(wp_p, w_idx * 4ull);
        if ((simd_lane & 7u) == 0u) {
            const uint sub_s = simd_lane >> 3;
            const uint64_t ng = uint64_t(row) * uint64_t(G64) + (uint64_t(g) << 2) + uint64_t(sub_s);
            const float sc = ws_al2 ? float(((device const bfloat *)ws_p)[ng]) : mg_ld_bf16_u(ws_p, ng * 2ull);
            const float bi = wb_al2 ? float(((device const bfloat *)wb_p)[ng]) : mg_ld_bf16_u(wb_p, ng * 2ull);
            dst_wso[sub_s * 32u + r] = half2(half(sc), half(bi));
        }
    }
}

// Repack row-major MLX-8bit affine Q8 (gs=64: wp[N, K/4] uint32, ws[N, K/64] bfloat, wb[N, K/64] bfloat)
// -> wp_tiled [N/32, K/256, 32, 64] uint32 (XOR-centered signed char: code ^ 0x80u)
//  + wso_gs64 [N/32, K/256, 4, 32] uint (exact BF16 sc in lo16, exact BF16 bi in hi16)
// Handles arbitrary safetensors header alignment (including odd byte offsets!) via 16B-aligned bindings + deltas p.u[2..4].
// grid = (K/256, N/32, 1), tpg = (256, 1, 1)
kernel void mg_repack_mlx_q8_gs64_tiles(
    device const uchar *wp_bytes   [[buffer(0)]],
    device const uchar *ws_bytes   [[buffer(1)]],
    device const uchar *wb_bytes   [[buffer(2)]],
    device uint        *wp_tiled   [[buffer(3)]],
    device uint        *wso_gs64   [[buffer(4)]],
    constant MGParams  &p          [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint wp_d = p.u[2];
    const uint ws_d = p.u[3];
    const uint wb_d = p.u[4];
    const uint G = K >> 8;
    const uint G64 = K >> 6;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    device const uchar *wp_p = wp_bytes + wp_d;
    device const uchar *ws_p = ws_bytes + ws_d;
    device const uchar *wb_p = wb_bytes + wb_d;
    const bool wp_al4 = (((uint64_t)wp_p & 3ull) == 0ull);
    const bool ws_al2 = (((uint64_t)ws_p & 1ull) == 0ull);
    const bool wb_al2 = (((uint64_t)wb_p & 1ull) == 0ull);

    const uint k_u32 = K >> 2;
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint *dst_wp  = wp_tiled + tile_idx * 2048ull;
    device uint *dst_wso = wso_gs64 + tile_idx * 128ull;

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        const uint64_t w_idx0 = uint64_t(row) * uint64_t(k_u32) + (uint64_t(g) << 6) + (uint64_t(simd_lane) << 1);
        const uint w0 = wp_al4 ? ((device const uint *)wp_p)[w_idx0]      : mg_ld_u32_u(wp_p, w_idx0 * 4ull);
        const uint w1 = wp_al4 ? ((device const uint *)wp_p)[w_idx0 + 1u] : mg_ld_u32_u(wp_p, (w_idx0 + 1ull) * 4ull);
        dst_wp[r * 64u + simd_lane * 2u + 0u] = w0 ^ 0x80808080u;
        dst_wp[r * 64u + simd_lane * 2u + 1u] = w1 ^ 0x80808080u;
        if ((simd_lane & 7u) == 0u) {
            const uint sub_s = simd_lane >> 3;
            const uint64_t ng = uint64_t(row) * uint64_t(G64) + (uint64_t(g) << 2) + uint64_t(sub_s);
            const ushort sc16 = ws_al2 ? ((device const ushort *)ws_p)[ng] : mg_ld_u16_u(ws_p, ng * 2ull);
            const ushort bi16 = wb_al2 ? ((device const ushort *)wb_p)[ng] : mg_ld_u16_u(wb_p, ng * 2ull);
            dst_wso[sub_s * 32u + r] = uint(sc16) | (uint(bi16) << 16);
        }
    }
}

// ============================================================================
// 1. Embeddings: fractional_q4 (gs=256), MLX affine q4 (gs=64), and BF16 fallback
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

kernel void mg_embed_mlx_q4(
    device const uint   *tok_ids  [[buffer(0)]],
    device const uchar  *w_packed [[buffer(1)]],
    device const bfloat *w_scale  [[buffer(2)]],
    device const bfloat *w_bias   [[buffer(3)]],
    device float        *out_h    [[buffer(4)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint half_h = H >> 1;
    const uint groups = H >> 6;
    const uint64_t p_base = uint64_t(tok) * uint64_t(half_h);
    const uint64_t g_base = uint64_t(tok) * uint64_t(groups);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint j = tid; j < half_h; j += 256u) {
        const uchar b = w_packed[p_base + j];
        const uint col = j << 1;
        const uint g = col >> 6;
        const float sc = float(w_scale[g_base + g]);
        const float bi = float(w_bias[g_base + g]);
        const float v0 = fma(float(b & 0x0Fu), sc, bi);
        const float v1 = fma(float(b >> 4), sc, bi);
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
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

kernel void mg_embed_mlx_q8(
    device const uint   *tok_ids  [[buffer(0)]],
    device const uchar  *w_packed [[buffer(1)]],
    device const bfloat *w_scale  [[buffer(2)]],
    device const bfloat *w_bias   [[buffer(3)]],
    device float        *out_h    [[buffer(4)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint groups = H >> 6;
    const uint64_t p_base = uint64_t(tok) * uint64_t(H);
    const uint64_t g_base = uint64_t(tok) * uint64_t(groups);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const uint g = c >> 6;
        const float sc = float(w_scale[g_base + g]);
        const float bi = float(w_bias[g_base + g]);
        const float v = fma(float(w_packed[p_base + c]), sc, bi);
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
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

// Replace image placeholder token rows in post-embed hidden[M, H] with GLVF0001 vision features.
// grid = (M, 1, 1), tpg = (256, 1, 1)
kernel void mg_scatter_image_feats(
    device const uint  *tok_ids [[buffer(0)]],
    device const float *feats   [[buffer(1)]],
    device float       *out_h   [[buffer(2)]],
    constant MGParams  &p       [[buffer(11)]],
    uint gid                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint img_id = p.u[2];
    const uint n_vis = p.u[3];
    const uint img_off = p.u[4];
    if (gid >= M || tok_ids[gid] != img_id) return;

    uint local_idx = 0u;
    for (uint i = 0u; i < gid; ++i) {
        if (tok_ids[i] == img_id) ++local_idx;
    }
    const uint feat_idx = img_off + local_idx;
    if (feat_idx >= n_vis) return;

    device const float *src = feats + uint64_t(feat_idx) * uint64_t(H);
    device float *dst = out_h + uint64_t(gid) * uint64_t(H);
    for (uint c = tid; c < H; c += 256u) {
        dst[c] = src[c];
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
    device bfloat       *x_t16    [[buffer(5)]],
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
    const uint gs64_mode = p.u[6];
    const uint skip_t16 = p.u[7];
    threadgroup float sg_buf[32];
    threadgroup float sg_gsum[7][32];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        device const float  *sr = src + r0;
        device bfloat       *ob = out_bf16 + r0;
        device float        *of = out_f32 + r0;

        // Climb 8B: tpg=1024 (32 SGs, 6.5 elems/thread vs 13, 1-shot simd_sum across 32 SGs!)
        float xv[7];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const float v = sr[i * 1024u + tid];
            xv[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        if (tid < 512u) {
            const float v = sr[6144u + tid];
            xv[6] = v;
            sum_sq = fma(v, v, sum_sq);
        }

        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum(sg_buf[simd_lane]);
        const float inv = rsqrt(tot * (1.0f / 6656.0f) + eps);

        if (M > 1u && skip_t16 != 2u) {
            const bool emit_t16 = (skip_t16 == 0u) && (M <= 16u);
            const uint padM = (M <= 8u) ? 8u : 16u;
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[i] * inv * wt;
                const bfloat ov = bfloat(y);
                ob[idx] = ov;
                if (write_f32 != 0u) of[idx] = y;
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx_m16(gid, idx, 6656u)] = ov;
                    if (gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) {
                            x_t16[t16_k64_flat_idx_m16(zr, idx, 6656u)] = bfloat(0.0f);
                        }
                    }
                }
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[6] * inv * wt;
                const bfloat ov = bfloat(y);
                ob[idx] = ov;
                if (write_f32 != 0u) of[idx] = y;
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx_m16(gid, idx, 6656u)] = ov;
                    if (gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) {
                            x_t16[t16_k64_flat_idx_m16(zr, idx, 6656u)] = bfloat(0.0f);
                        }
                    }
                }
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gs64_mode != 0u) {
                if (tid < 104u) {
                    const uint ii = tid >> 4;
                    const uint sg0 = (tid & 15u) << 1;
                    x_sum[uint64_t(gid) * 104u + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                    if (emit_t16 && gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 104u + uint64_t(tid)] = 0.0f;
                    }
                }
            } else if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 3;
                x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                    ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                     (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                    ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                     (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
                if (emit_t16 && gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[i] * inv * wt;
                ob[idx] = bfloat(y);
                if (write_f32 != 0u) of[idx] = y;
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[6] * inv * wt;
                ob[idx] = bfloat(y);
                if (write_f32 != 0u) of[idx] = y;
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float v = src[row_off + d];
            sum_sq = fma(v, v, sum_sq);
        }
        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum(sg_buf[simd_lane]);
        const float inv = rsqrt(tot / float(H) + eps);
        for (uint d = tid; d < H; d += 1024u) {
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
    device bfloat       *x_t16     [[buffer(7)]],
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
    const uint skip_ob = p.u[10];
    const uint res_scale_bits = p.u[11];
    const uint gs64_mode = p.u[12];
    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];
    threadgroup float sg_gsum[7][32];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        const uint64_t plane = uint64_t(M) * 6656u;
        device float        *hr = h + r0;
        device const float  *xr = x_in + r0;
        device bfloat       *ob = out_bf16 + r0;
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        device bfloat       *tr = trace_buf +
            (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 6656u;

        // Climb 8B: tpg=1024 (32 SGs, 6.5 elems/thread vs 13 -> half regs, half loop iters, 1-shot simd_sum!)
        float reg[7];
        float sum_sq1 = 0.0f;
        if (SK == 1u) {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const float v = xr[i * 1024u + tid];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const float v = xr[6144u + tid];
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float v = xr[idx];
                for (uint sk = 1u; sk < SK; ++sk) v += xr[uint64_t(sk) * plane + idx];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float v = xr[idx];
                for (uint sk = 1u; sk < SK; ++sk) v += xr[uint64_t(sk) * plane + idx];
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        }

        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot1 = simd_sum(sg_buf1[simd_lane]);
        const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
        const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

        float sum_sq2 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx = i * 1024u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[i] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[i] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (tid < 512u) {
            const uint idx = 6144u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[6] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[6] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }

        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot2 = simd_sum(sg_buf2[simd_lane]);
            const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);

            if (M > 1u) {
                const bool emit_t16 = (M <= 8u);
                #pragma unroll
                for (uint i = 0u; i < 6u; ++i) {
                    const uint idx = i * 1024u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    const bfloat ov = bfloat(reg[i] * inv2 * w2);
                    if (skip_ob == 0u) ob[idx] = ov;
                    if (emit_t16) {
                        x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                        if (gid == 0u && M < 8u) {
                            for (uint zr = M; zr < 8u; ++zr) {
                                x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                            }
                        }
                    }
                    const float gs = simd_sum(float(ov));
                    if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
                }
                if (tid < 512u) {
                    const uint idx = 6144u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    const bfloat ov = bfloat(reg[6] * inv2 * w2);
                    if (skip_ob == 0u) ob[idx] = ov;
                    if (emit_t16) {
                        x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                        if (gid == 0u && M < 8u) {
                            for (uint zr = M; zr < 8u; ++zr) {
                                x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                            }
                        }
                    }
                    const float gs = simd_sum(float(ov));
                    if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (gs64_mode != 0u) {
                    if (tid < 104u) {
                        const uint ii = tid >> 4;
                        const uint sg0 = (tid & 15u) << 1;
                        x_sum[uint64_t(gid) * 104u + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                        if (emit_t16 && gid == 0u && M < 8u) {
                            for (uint zr = M; zr < 8u; ++zr) x_sum[uint64_t(zr) * 104u + uint64_t(tid)] = 0.0f;
                        }
                    }
                } else if (tid < 26u) {
                    const uint ii = tid >> 2;
                    const uint sg0 = (tid & 3u) << 3;
                    x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                        ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                         (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                        ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                         (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
                    if (emit_t16 && gid == 0u && M < 8u) {
                        for (uint zr = M; zr < 8u; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 6u; ++i) {
                    const uint idx = i * 1024u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    ob[idx] = bfloat(reg[i] * inv2 * w2);
                }
                if (tid < 512u) {
                    const uint idx = 6144u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    ob[idx] = bfloat(reg[6] * inv2 * w2);
                }
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        const uint64_t t_base = uint64_t(trace_row_off + gid) * uint64_t(5u * H) + tr_slot_safe * uint64_t(H);
        float sum_sq1 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float v = x_in[row_off + d];
            sum_sq1 = fma(v, v, sum_sq1);
        }
        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot1 = simd_sum(sg_buf1[simd_lane]);
        const float inv1_0 = rsqrt(tot1 / float(H) + eps1);
        const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

        float sum_sq2 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float wt1 = (centered1 != 0u) ? (1.0f + float(w_post[d])) : float(w_post[d]);
            const float hn = h[row_off + d] + x_in[row_off + d] * inv1 * wt1;
            h[row_off + d] = hn;
            if (trace_slot < 5u) trace_buf[t_base + d] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[uint64_t(trace_row_off + gid) * uint64_t(5u * H) + uint64_t(ts) * uint64_t(H) + d] = bfloat(hn);
                    }
                }
            }
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot2 = simd_sum(sg_buf2[simd_lane]);
            const float inv2 = rsqrt(tot2 / float(H) + eps2);
            for (uint d = tid; d < H; d += 1024u) {
                const float wt2 = (centered2 != 0u) ? (1.0f + float(w_next[d])) : float(w_next[d]);
                out_bf16[row_off + d] = bfloat(h[row_off + d] * inv2 * wt2);
            }
        }
    }
}

// Climb 12: Vectorized float4/bfloat4 Post-Norm + Residual + Trace + Pre-Norm + X_t16_A + x_sum
// Specialized for H=6656 (1664 float4s), M in 2..8, SK=1: tpg=256 (8 SGs), 4x fewer memory ops,
// coalesced t16_k64_store_bf4, 8-SG fast barriers!
kernel void mg_post_res_prenorm_dec_v4(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device bfloat       *x_t16     [[buffer(7)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint skip_ob = p.u[10];
    const uint res_scale_bits = p.u[11];
    const uint gs64_mode = p.u[12];
    const uint skip_t16 = p.u[13];
    threadgroup float sg_buf1[8];
    threadgroup float sg_buf2[8];
    threadgroup float sg_gsum[7][8];
    if (gid >= M) return;

    const uint64_t r0 = uint64_t(gid) * 1664u;
    device float4        *hr4 = reinterpret_cast<device float4 *>(h) + r0;
    device const float4  *xr4 = reinterpret_cast<device const float4 *>(x_in) + r0;
    device const bfloat4 *wp4 = reinterpret_cast<device const bfloat4 *>(w_post);
    device const bfloat4 *wn4 = reinterpret_cast<device const bfloat4 *>(w_next);
    device bfloat4       *ob4 = reinterpret_cast<device bfloat4 *>(out_bf16) + r0;
    const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
    device bfloat4       *tr4 = reinterpret_cast<device bfloat4 *>(trace_buf) +
        (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 1664u;

    float4 reg[7];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const float4 v = xr4[i * 256u + tid];
        reg[i] = v;
        sum_sq1 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq1))));
    }
    if (tid < 128u) {
        const float4 v = xr4[1536u + tid];
        reg[6] = v;
        sum_sq1 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq1))));
    }

    const float s1 = simd_sum(sum_sq1);
    if (simd_lane == 0u) sg_buf1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = simd_sum((simd_lane < 8u) ? sg_buf1[simd_lane] : 0.0f);
    const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
    const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

    const float c1 = (centered1 != 0u) ? 1.0f : 0.0f;
    float sum_sq2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint idx4 = i * 256u + tid;
        const float4 w1 = float4(wp4[idx4]) + c1;
        const float4 hn = hr4[idx4] + reg[i] * inv1 * w1;
        hr4[idx4] = hn;
        if (trace_slot < 5u) tr4[idx4] = bfloat4(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            device bfloat4 *tr_all4 = reinterpret_cast<device bfloat4 *>(trace_buf);
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    tr_all4[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 1664u + idx4] = bfloat4(hn);
                }
            }
        }
        reg[i] = hn;
        sum_sq2 = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq2))));
    }
    if (tid < 128u) {
        const uint idx4 = 1536u + tid;
        const float4 w1 = float4(wp4[idx4]) + c1;
        const float4 hn = hr4[idx4] + reg[6] * inv1 * w1;
        hr4[idx4] = hn;
        if (trace_slot < 5u) tr4[idx4] = bfloat4(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            device bfloat4 *tr_all4 = reinterpret_cast<device bfloat4 *>(trace_buf);
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    tr_all4[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 1664u + idx4] = bfloat4(hn);
                }
            }
        }
        reg[6] = hn;
        sum_sq2 = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq2))));
    }

    if (do_next != 0u) {
        const float s2 = simd_sum(sum_sq2);
        if (simd_lane == 0u) sg_buf2[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot2 = simd_sum((simd_lane < 8u) ? sg_buf2[simd_lane] : 0.0f);
        const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);
        const float c2 = (centered2 != 0u) ? 1.0f : 0.0f;
        const bool emit_t16 = (skip_t16 == 0u) && (M >= 2u) && (M <= 16u);
        const bool emit_xsum = (skip_t16 != 2u);
        const uint padM = (M <= 8u) ? 8u : 16u;

        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const uint col = idx4 << 2;
            const float4 w2 = float4(wn4[idx4]) + c2;
            const bfloat4 ov = bfloat4(reg[i] * inv2 * w2);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, gid, col, 6656u, ov);
                if (gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                }
            }
            if (emit_xsum) {
                const float es = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                if (gs64_mode != 0u) {
                    const float gs64 = simd16_sum(es);
                    if ((simd_lane & 15u) == 0u) {
                        const uint g64 = (i << 4) + (simd_id << 1) + (simd_lane >> 4);
                        x_sum[uint64_t(gid) * 104u + uint64_t(g64)] = gs64;
                        if (emit_t16 && gid == 0u && M < padM) {
                            for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 104u + uint64_t(g64)] = 0.0f;
                        }
                    }
                } else {
                    const float gs = simd_sum(es);
                    if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
                }
            }
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const uint col = idx4 << 2;
            const float4 w2 = float4(wn4[idx4]) + c2;
            const bfloat4 ov = bfloat4(reg[6] * inv2 * w2);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, gid, col, 6656u, ov);
                if (gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                }
            }
            if (emit_xsum) {
                const float es = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                if (gs64_mode != 0u) {
                    const float gs64 = simd16_sum(es);
                    if ((simd_lane & 15u) == 0u) {
                        const uint g64 = 96u + (simd_id << 1) + (simd_lane >> 4);
                        x_sum[uint64_t(gid) * 104u + uint64_t(g64)] = gs64;
                        if (emit_t16 && gid == 0u && M < padM) {
                            for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 104u + uint64_t(g64)] = 0.0f;
                        }
                    }
                } else {
                    const float gs = simd_sum(es);
                    if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
                }
            }
        }
        if (emit_xsum && gs64_mode == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 1;
                x_sum[uint64_t(gid) * 26u + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                if (emit_t16 && gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                }
            }
        }
    }
}

// ============================================================================
// 4. Climb 5A M=1 Ultra-Fast GEMV (h4f_sg4_r8 on wp_tiled + Deterministic SAL!)
//    4 SGs x 8 rows/SG = 32 rows/TG (1 full 4KB tile), tx=128 -> 763-847 GB/s!
//    Supports both gs=256 (flags=0) and gs=64 (flags&1), SK=1 direct or SK>1 SAL.
//    grid = (N / 32, SK, 1), tpg = (128, 1, 1)
// ============================================================================
kernel void mg_q4_gemv_m1(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint row_tg = nt * 32u;
    if (row_tg >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nr_base = simd_id * 8u;
    const uint sub_s = simd_lane >> 3;
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X4     = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (is_int8) {
        device const uint2 *wp_u2  = reinterpret_cast<device const uint2 *>(d.wp);
        device const uint  *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint2 *tile_wp  = wp_u2   + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const uint  *tile_wso = wso_u32 + tidx * 128ull  + uint64_t(sub_s) * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = mg_unpack_bf16_sc_mid(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q8_raw_dot_u32x2(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    float tot[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) tot[r] = simd_sum(acc[r]);

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = tot[r];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(row_tg + nr_base + uint(r))] = v;
            }
        }
        return;
    }

    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 32ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 32ull;
    if (simd_lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) PartSal[my_off + uint64_t(nr_base + uint(r))] = tot[r];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                sum = sum + PartSal[tile_base + uint64_t(s) * 32ull + uint64_t(tid)];
            }
        }
        if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(row_tg + tid)] = sum;
    }
}

// ============================================================================
// 5. Climb 5A M=1 Fused Multi-Projection GEMV (h4f_sg4_r8 + Deterministic SAL!)
//    grid = (N_tot / 32, SK, 1), tpg = (128, 1, 1)
// ============================================================================
kernel void mg_q4_multi_m1(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device coherent(device) float *PartSal [[buffer(6)]],
    device atomic_uint            *locks   [[buffer(7)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    if (sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; nt = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint row_tg = nt * 32u;
    if (row_tg >= d.N) return;

    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nr_base = simd_id * 8u;
    const uint sub_s = simd_lane >> 3;
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X4     = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (is_int8) {
        device const uint2 *wp_u2  = reinterpret_cast<device const uint2 *>(d.wp);
        device const uint  *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint2 *tile_wp  = wp_u2   + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const uint  *tile_wso = wso_u32 + tidx * 128ull  + uint64_t(sub_s) * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = mg_unpack_bf16_sc_mid(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q8_raw_dot_u32x2(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    float tot[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) tot[r] = simd_sum(acc[r]);

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) Y_ptr[uint64_t(row_tg + nr_base + uint(r))] = tot[r];
        }
        return;
    }

    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 32ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 32ull;
    if (simd_lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) PartSal[my_off + uint64_t(nr_base + uint(r))] = tot[r];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                sum = sum + PartSal[tile_base + uint64_t(s) * 32ull + uint64_t(tid)];
            }
        }
        Y_ptr[uint64_t(row_tg + tid)] = sum;
    }
}

// ============================================================================
// 6. Climb 5A M=1 Fused MLP gate + up + SwiGLU (h4f_sg4_r8 + Deterministic SAL!)
//    1 TG = 32 rows of gate AND 32 rows of up reusing X loads -> ~840 GB/s!
//    grid = (N / 32, SK, 1), tpg = (128, 1, 1)
// ============================================================================
kernel void mg_q4_gate_up_swiglu_m1(
    device const bfloat           *X_bf16   [[buffer(0)]],
    device const MGLinearDesc     *descs    [[buffer(1)]],
    device bfloat                 *out_bf16 [[buffer(2)]],
    device coherent(device) float *PartSal  [[buffer(3)]],
    device atomic_uint            *locks    [[buffer(4)]],
    constant MGParams             &p        [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint simd_lane                          [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint row_tg = nt * 32u;
    if (row_tg >= N || sk >= SK) return;

    const uint nr_base = simd_id * 8u; // 4 SGs x 8 rows/SG = 32 rows/TG (full 4KB gate + 4KB up tile!)
    const uint sub_s = simd_lane >> 3;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const bool is_int8 = (dg.flags & 2ull) != 0ull;
    const bool is_gs64 = (dg.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    device const uint    *wpg = reinterpret_cast<device const uint *>(dg.wp);
    device const uint    *wpu = reinterpret_cast<device const uint *>(du.wp);
    device const bfloat4 *X4  = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    // Stage 1: gate_proj (exact 8-reg h4f_sg4_r8 inner loop -> ~847 GB/s!)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (is_int8) {
        device const uint2 *wpg_u2  = reinterpret_cast<device const uint2 *>(dg.wp);
        device const uint  *wsog_u32 = reinterpret_cast<device const uint *>(dg.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint2 *tile_wp  = wpg_u2   + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const uint  *tile_wso = wsog_u32 + tidx * 128ull  + uint64_t(sub_s) * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = mg_unpack_bf16_sc_mid(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q8_raw_dot_u32x2(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpg    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = dg.wso + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpg    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = dg.wso + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    threadgroup float tg_gate[32];
    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 64ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 64ull;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float gs = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            if (SK == 1u) tg_gate[nr_base + uint(r)] = gs;
            else PartSal[my_off + uint64_t(nr_base + uint(r))] = gs;
        }
        acc[r] = 0.0f;
    }

    // Stage 2: up_proj (X is 13 KB -> 100% L1-resident; exact 8-reg h4f_sg4_r8 inner loop!)
    if (is_int8) {
        device const uint2 *wpu_u2  = reinterpret_cast<device const uint2 *>(du.wp);
        device const uint  *wsou_u32 = reinterpret_cast<device const uint *>(du.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint2 *tile_wp  = wpu_u2   + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const uint  *tile_wso = wsou_u32 + tidx * 128ull  + uint64_t(sub_s) * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = mg_unpack_bf16_sc_mid(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q8_raw_dot_u32x2(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpu    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = du.wso + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpu    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = du.wso + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    if (SK == 1u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float uv = simd_sum(acc[r]);
            if (simd_lane == 0u) {
                const float gv = tg_gate[nr_base + uint(r)];
                out_bf16[uint64_t(row_tg + nr_base + uint(r))] =
                    bfloat((gv / (1.0f + exp2(-gv * l2e))) * uv);
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float uv = simd_sum(acc[r]);
        if (simd_lane == 0u) PartSal[my_off + 32ull + uint64_t(nr_base + uint(r))] = uv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float gs = 0.0f, us = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                const uint64_t b = tile_base + uint64_t(s) * 64ull + uint64_t(tid);
                gs = gs + PartSal[b];
                us = us + PartSal[b + 32ull];
            }
        }
        out_bf16[uint64_t(row_tg + tid)] = bfloat((gs / (1.0f + exp2(-gs * l2e))) * us);
    }
}

// ============================================================================
// 7-9. M3 Fallback Register-Tiled Q4 GEMMs on wp_tiled (supports --force-m3, gs=256 & gs=64)
// ============================================================================
template <uint M_TILE>
kernel void mg_q4_gemm_reg_impl(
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
    const uint m0 = gid.y * M_TILE;
    if (r0 >= N || m0 >= M) return;

    const uint m_max = M - 1u;
    const MGLinearDesc d = descs[desc_idx];
    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = r0 >> 5;
    const uint nr0 = r0 & 31u;
    const uint nr1 = r1 & 31u;
    const uint sub_s = simd_lane >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X_all  = (device const bfloat4 *)X_bf16;

    float acc0[M_TILE];
    float acc1[M_TILE];
    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) { acc0[mi] = 0.0f; acc1[mi] = 0.0f; }

    if (is_int8) {
        device const uint2 *wp_u2  = reinterpret_cast<device const uint2 *>(d.wp);
        device const uint  *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint2 a = wp_u2[tidx * 1024ull + uint64_t(nr0) * 32ull + uint64_t(simd_lane)];
            const uint2 b = wp_u2[tidx * 1024ull + uint64_t(nr1) * 32ull + uint64_t(simd_lane)];
            device const uint *wso = wso_u32 + tidx * 128ull + uint64_t(sub_s) * 32ull;
            const float2 so0 = mg_unpack_bf16_sc_mid(wso[nr0]);
            const float2 so1 = mg_unpack_bf16_sc_mid(wso[nr1]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc0[mi] = fma(so0.y, xsum, fma(so0.x, q8_raw_dot_u32x2(a, x0, x1), acc0[mi]));
                acc1[mi] = fma(so1.y, xsum, fma(so1.x, q8_raw_dot_u32x2(b, x0, x1), acc1[mi]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint a = wp_u32[tidx * 1024ull + uint64_t(nr0) * 32ull + uint64_t(simd_lane)];
            const uint b = wp_u32[tidx * 1024ull + uint64_t(nr1) * 32ull + uint64_t(simd_lane)];
            device const half2 *wso = is_gs64 ? (d.wso + tidx * 128ull + uint64_t(sub_s) * 32ull)
                                              : (d.wso + tidx * 32ull);
            const float2 so0 = float2(wso[nr0]);
            const float2 so1 = float2(wso[nr1]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc0[mi] = fma(so0.y, xsum, fma(so0.x, q4_h4f_raw_dot_u32(a, x0, x1), acc0[mi]));
                acc1[mi] = fma(so1.y, xsum, fma(so1.x, q4_h4f_raw_dot_u32(b, x0, x1), acc1[mi]));
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) {
        float t0 = simd_sum(acc0[mi]);
        float t1 = simd_sum(acc1[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            if (apply_softcap != 0u) {
                t0 = softcap * tanh(clamp((t0 * mult) / softcap, -20.0f, 20.0f));
                t1 = softcap * tanh(clamp((t1 * mult) / softcap, -20.0f, 20.0f));
            }
            const uint64_t row_out = uint64_t(m0 + mi) * uint64_t(N);
            Y[row_out + uint64_t(r0)] = t0;
            Y[row_out + uint64_t(r1)] = t1;
        }
    }
}

template [[host_name("mg_q4_gemm_reg_m8")]]
kernel void mg_q4_gemm_reg_impl<8u>(
    device const bfloat *, device const MGLinearDesc *, device float *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_q4_gemm_reg_m16")]]
kernel void mg_q4_gemm_reg_impl<16u>(
    device const bfloat *, device const MGLinearDesc *, device float *, constant MGParams &, uint2, uint, uint);

template <uint M_TILE>
kernel void mg_q4_multi_reg_impl(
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

    const uint m0 = gid.y * M_TILE;
    if (m0 >= M) return;

    const uint t0 = descs[desc_base + 0u].N >> 3;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 3) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 3) : 0u;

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

    const uint m_max = M - 1u;
    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = r0 >> 5;
    const uint nr0 = r0 & 31u;
    const uint nr1 = r1 & 31u;
    const uint sub_s = simd_lane >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X_all  = (device const bfloat4 *)X_bf16;

    float acc0[M_TILE];
    float acc1[M_TILE];
    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) { acc0[mi] = 0.0f; acc1[mi] = 0.0f; }

    if (is_int8) {
        device const uint2 *wp_u2  = reinterpret_cast<device const uint2 *>(d.wp);
        device const uint  *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint2 a = wp_u2[tidx * 1024ull + uint64_t(nr0) * 32ull + uint64_t(simd_lane)];
            const uint2 b = wp_u2[tidx * 1024ull + uint64_t(nr1) * 32ull + uint64_t(simd_lane)];
            device const uint *wso = wso_u32 + tidx * 128ull + uint64_t(sub_s) * 32ull;
            const float2 so0 = mg_unpack_bf16_sc_mid(wso[nr0]);
            const float2 so1 = mg_unpack_bf16_sc_mid(wso[nr1]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc0[mi] = fma(so0.y, xsum, fma(so0.x, q8_raw_dot_u32x2(a, x0, x1), acc0[mi]));
                acc1[mi] = fma(so1.y, xsum, fma(so1.x, q8_raw_dot_u32x2(b, x0, x1), acc1[mi]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint a = wp_u32[tidx * 1024ull + uint64_t(nr0) * 32ull + uint64_t(simd_lane)];
            const uint b = wp_u32[tidx * 1024ull + uint64_t(nr1) * 32ull + uint64_t(simd_lane)];
            device const half2 *wso = is_gs64 ? (d.wso + tidx * 128ull + uint64_t(sub_s) * 32ull)
                                              : (d.wso + tidx * 32ull);
            const float2 so0 = float2(wso[nr0]);
            const float2 so1 = float2(wso[nr1]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc0[mi] = fma(so0.y, xsum, fma(so0.x, q4_h4f_raw_dot_u32(a, x0, x1), acc0[mi]));
                acc1[mi] = fma(so1.y, xsum, fma(so1.x, q4_h4f_raw_dot_u32(b, x0, x1), acc1[mi]));
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) {
        const float o0 = simd_sum(acc0[mi]);
        const float o1 = simd_sum(acc1[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            const uint64_t row_out = uint64_t(m0 + mi) * uint64_t(N);
            Y_ptr[row_out + uint64_t(r0)] = o0;
            Y_ptr[row_out + uint64_t(r1)] = o1;
        }
    }
}

template [[host_name("mg_q4_multi_reg_m8")]]
kernel void mg_q4_multi_reg_impl<8u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, constant MGParams &, uint2, uint, uint);

template [[host_name("mg_q4_multi_reg_m16")]]
kernel void mg_q4_multi_reg_impl<16u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device float *,
    device float *, device float *, constant MGParams &, uint2, uint, uint);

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
    const bool is_int8 = (dg.flags & 2ull) != 0ull;
    const bool is_gs64 = (dg.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = row >> 5;
    const uint nr = row & 31u;
    const uint sub_s = simd_lane >> 3;
    const uint64_t k4 = uint64_t(K >> 2);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);
    device const uint    *wpg   = reinterpret_cast<device const uint *>(dg.wp);
    device const uint    *wpu   = reinterpret_cast<device const uint *>(du.wp);
    device const bfloat4 *X_all = (device const bfloat4 *)X_bf16;

    float ag[M_TILE];
    float au[M_TILE];
    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) { ag[mi] = 0.0f; au[mi] = 0.0f; }

    if (is_int8) {
        device const uint2 *wpg_u2   = reinterpret_cast<device const uint2 *>(dg.wp);
        device const uint2 *wpu_u2   = reinterpret_cast<device const uint2 *>(du.wp);
        device const uint  *wsog_u32 = reinterpret_cast<device const uint *>(dg.wso);
        device const uint  *wsou_u32 = reinterpret_cast<device const uint *>(du.wso);
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint2 agw = wpg_u2[tidx * 1024ull + uint64_t(nr) * 32ull + uint64_t(simd_lane)];
            const uint2 auw = wpu_u2[tidx * 1024ull + uint64_t(nr) * 32ull + uint64_t(simd_lane)];
            const float2 sog = mg_unpack_bf16_sc_mid(wsog_u32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr)]);
            const float2 sou = mg_unpack_bf16_sc_mid(wsou_u32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr)]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                ag[mi] = fma(sog.y, xsum, fma(sog.x, q8_raw_dot_u32x2(agw, x0, x1), ag[mi]));
                au[mi] = fma(sou.y, xsum, fma(sou.x, q8_raw_dot_u32x2(auw, x0, x1), au[mi]));
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint agw = wpg[tidx * 1024ull + uint64_t(nr) * 32ull + uint64_t(simd_lane)];
            const uint auw = wpu[tidx * 1024ull + uint64_t(nr) * 32ull + uint64_t(simd_lane)];
            device const half2 *wsog = is_gs64 ? (dg.wso + tidx * 128ull + uint64_t(sub_s) * 32ull)
                                               : (dg.wso + tidx * 32ull);
            device const half2 *wsou = is_gs64 ? (du.wso + tidx * 128ull + uint64_t(sub_s) * 32ull)
                                               : (du.wso + tidx * 32ull);
            const float2 sog = float2(wsog[nr]);
            const float2 sou = float2(wsou[nr]);
            const uint col4 = (g << 6) + (simd_lane << 1);
            #pragma unroll
            for (uint mi = 0u; mi < M_TILE; ++mi) {
                const uint gm = min(m0 + mi, m_max);
                device const bfloat4 *X4 = X_all + uint64_t(gm) * k4 + col4;
                const float4 x0 = float4(X4[0]);
                const float4 x1 = float4(X4[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                ag[mi] = fma(sog.y, xsum, fma(sog.x, q4_h4f_raw_dot_u32(agw, x0, x1), ag[mi]));
                au[mi] = fma(sou.y, xsum, fma(sou.x, q4_h4f_raw_dot_u32(auw, x0, x1), au[mi]));
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    #pragma unroll
    for (uint mi = 0u; mi < M_TILE; ++mi) {
        const float gv = simd_sum(ag[mi]);
        const float uv = simd_sum(au[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            out_bf16[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] =
                bfloat((gv / (1.0f + exp2(-gv * l2e))) * uv);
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
    device bfloat       *Q_pk    [[buffer(6)]],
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
    const uint pack_q_bf16 = p.u[8];

    const uint pair_id = gid.x;
    const uint m = gid.y;
    if (pair_id >= 17u || m >= M) return;
    const uint d0 = simd_lane;
    const uint d1 = simd_lane + 32u;

    const uint pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);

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
            if (pack_q_bf16 != 0u) {
                const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
                const uint m_pad = (M + 3u) & ~3u;
                const uint kvh = hid >> 4;
                const uint ql = hid & 15u;
                const uint64_t pk_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(m)) * 16ull + uint64_t(ql)) * 128ull;
                Q_pk[pk_off + d0] = bfloat(a0 * scale_log2);
                Q_pk[pk_off + d0 + 64u] = bfloat(b0 * scale_log2);
                Q_pk[pk_off + d1] = bfloat(a1 * scale_log2);
                Q_pk[pk_off + d1 + 64u] = bfloat(b1 * scale_log2);
                if (m == M - 1u) {
                    for (uint zm = M; zm < m_pad; ++zm) {
                        const uint64_t z_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(zm)) * 16ull + uint64_t(ql)) * 128ull;
                        Q_pk[z_off + d0] = 0.0bf;
                        Q_pk[z_off + d0 + 64u] = 0.0bf;
                        Q_pk[z_off + d1] = 0.0bf;
                        Q_pk[z_off + d1 + 64u] = 0.0bf;
                    }
                }
            } else {
                Q[qoff + d0] = a0;
                Q[qoff + d0 + 64u] = b0;
                Q[qoff + d1] = a1;
                Q[qoff + d1 + 64u] = b1;
            }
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
    device bfloat       *x_t16    [[buffer(8)]],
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
    const uint no_t16 = p.u[7];
    threadgroup float sg_s[4];

    const uint qh = gid.x * 4u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint kvh = qh >> 4;
    const uint cur_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);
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
    if (p.u[6] == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    if (no_t16 == 255u) return;
    const uint t16_tot = (no_t16 == 0u) ? ((M >= 2u && M <= 16u) ? M : 0u) : ((no_t16 >= 2u && no_t16 <= 16u) ? no_t16 : 0u);
    const uint t16_row = (no_t16 >= 2u) ? (p.u[8] + m) : m;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    if (t16_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
        if (t16_row == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
        }
    }
    const float ob_es = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (p.u[9] != 0u) {
        const float hs64 = simd16_sum(ob_es);
        if ((simd_lane & 15u) == 0u) {
            const uint g64 = qh * 2u + (simd_lane >> 4);
            x_sum[uint64_t(m) * 64u + uint64_t(g64)] = hs64;
            if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64u + uint64_t(g64)] = 0.0f;
            }
        }
    } else {
        const float hs = simd_sum(ob_es);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u) {
            x_sum[uint64_t(m) * 16u + uint64_t(gid.x * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
            if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(gid.x * 2u + tid)] = 0.0f;
            }
        }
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
    const uint xsum_mode = p.u[3]; // 0 = gs256, 1 = gs64, 2 = skip x_sum (M5 NAX)
    {
        const float4 o = (li00 > 0.0f) ? (ac00 / li00) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo00 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo00 + simd_lane] = ob;
        if (xsum_mode == 1u) {
            const float hs64 = simd16_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if ((simd_lane & 15u) == 0u) x_sum[uint64_t(m0) * 64u + uint64_t(qh0 * 2u + (simd_lane >> 4))] = hs64;
        } else if (xsum_mode == 0u) {
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[0][simd_id] = hs;
        }
    }
    {
        const float4 o = (li01 > 0.0f) ? (ac01 / li01) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo01 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo01 + simd_lane] = ob;
        if (xsum_mode == 1u) {
            const float hs64 = simd16_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if ((simd_lane & 15u) == 0u) x_sum[uint64_t(m0) * 64u + uint64_t(qh1 * 2u + (simd_lane >> 4))] = hs64;
        } else if (xsum_mode == 0u) {
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[0][simd_id + 8u] = hs;
        }
    }
    if (has_m1) {
        {
            const float4 o = (li10 > 0.0f) ? (ac10 / li10) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo10 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo10 + simd_lane] = ob;
            if (xsum_mode == 1u) {
                const float hs64 = simd16_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
                if ((simd_lane & 15u) == 0u) x_sum[uint64_t(m1) * 64u + uint64_t(qh0 * 2u + (simd_lane >> 4))] = hs64;
            } else if (xsum_mode == 0u) {
                const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
                if (simd_lane == 0u) sg_s[1][simd_id] = hs;
            }
        }
        {
            const float4 o = (li11 > 0.0f) ? (ac11 / li11) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo11 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo11 + simd_lane] = ob;
            if (xsum_mode == 1u) {
                const float hs64 = simd16_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
                if ((simd_lane & 15u) == 0u) x_sum[uint64_t(m1) * 64u + uint64_t(qh1 * 2u + (simd_lane >> 4))] = hs64;
            } else if (xsum_mode == 0u) {
                const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
                if (simd_lane == 0u) sg_s[1][simd_id + 8u] = hs;
            }
        }
    }
    if (xsum_mode == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8u) {
            x_sum[uint64_t(m0) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[0][tid * 2u] + sg_s[0][tid * 2u + 1u];
            if (has_m1) {
                x_sum[uint64_t(m1) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[1][tid * 2u] + sg_s[1][tid * 2u + 1u];
            }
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
    const uint cur_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);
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
    device bfloat      *x_t16    [[buffer(5)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint num_splits = p.u[1];
    const uint skip_ob = p.u[2];
    const uint no_t16 = p.u[3];
    threadgroup float sg_s[2];
    const uint grp = gid.x;
    const uint qh = grp * 2u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint64_t base_idx = (uint64_t(m) * 32u + uint64_t(qh)) * uint64_t(num_splits);
    device const float2 *ml2 = reinterpret_cast<device const float2 *>(part_ml) + base_idx;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float4 o_sum = float4(0.0f);
    float l_sum = 0.0f;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            o_sum = fma(((device const float4 *)part_o)[(base_idx + sp) * 32u + simd_lane], w, o_sum);
            l_sum = fma(ml.y, w, l_sum);
        }
    }
    const float4 o_norm = (l_sum > 0.0f) ? (o_sum / l_sum) : float4(0.0f);
    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    if (skip_ob == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    if (no_t16 == 255u) return;
    const uint t16_tot = (no_t16 == 0u) ? ((M >= 2u && M <= 16u) ? M : 0u) : ((no_t16 >= 2u && no_t16 <= 16u) ? no_t16 : 0u);
    const uint t16_row = (no_t16 >= 2u) ? (p.u[4] + m) : m;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    if (t16_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
        if (t16_row == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
        }
    }
    const float ob_es = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (p.u[5] != 0u) {
        const float hs64 = simd16_sum(ob_es);
        if ((simd_lane & 15u) == 0u) {
            const uint g64 = qh * 2u + (simd_lane >> 4);
            x_sum[uint64_t(m) * 64u + uint64_t(g64)] = hs64;
            if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64u + uint64_t(g64)] = 0.0f;
            }
        }
    } else {
        const float hs = simd_sum(ob_es);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_sum[uint64_t(m) * 16u + uint64_t(grp)] = sg_s[0] + sg_s[1];
            if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(grp)] = 0.0f;
            }
        }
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

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    uint  i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;
    const uint idx0 = beg + tid;
    if (idx0 < end) { v0 = row[idx0]; i0 = idx0; }
    const uint idx1 = idx0 + 256u;
    if (idx1 < end) { v1 = row[idx1]; i1 = idx1; }
    const uint idx2 = idx0 + 512u;
    if (idx2 < end) { v2 = row[idx2]; i2 = idx2; }
    const uint idx3 = idx0 + 768u;
    if (idx3 < end) { v3 = row[idx3]; i3 = idx3; }
    cmp_swap_desc(v0, i0, v1, i1);
    cmp_swap_desc(v2, i2, v3, i3);
    cmp_swap_desc(v0, i0, v2, i2);
    cmp_swap_desc(v1, i1, v3, i3);
    cmp_swap_desc(v1, i1, v2, i2);

    threadgroup float s_v[8][16];
    threadgroup uint  s_i[8][16];

    // Phase 1: Each SG independently extracts its exact top-16 using ONLY warp shuffles (0 TG barriers, 0 array spill!)
    for (uint r = 0u; r < 16u; ++r) {
        float bv = v0;
        uint  bi = i0;
        uint  bl = simd_lane;
        #pragma unroll
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ol = simd_shuffle_down(bl, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        const uint win_lane = simd_broadcast_first(bl);
        if (simd_lane == 0u) {
            s_v[simd_id][r] = bv;
            s_i[simd_id][r] = bi;
        }
        if (simd_lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = -INFINITY; i3 = 0xFFFFFFFFu;
        }
    }

    // Single TG barrier in the entire kernel!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: SG 0 merges the 8 sorted top-16 lists using 8 lanes (3 shuffles/iter, 0 TG barriers!)
    if (simd_id == 0u) {
        const uint64_t out_base = (uint64_t(row_i) * 256u + uint64_t(bid)) * 16u;
        uint p8 = 0u;
        float v8 = (simd_lane < 8u) ? s_v[simd_lane][0] : -INFINITY;
        uint  i8 = (simd_lane < 8u) ? s_i[simd_lane][0] : 0xFFFFFFFFu;
        for (uint r = 0u; r < 16u; ++r) {
            float bv = v8;
            uint  bi = i8;
            uint  bl = simd_lane;
            #pragma unroll
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(bv, offset);
                const uint  oi = simd_shuffle_down(bi, offset);
                const uint  ol = simd_shuffle_down(bl, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            const uint win_l = simd_broadcast_first(bl);
            if (simd_lane == 0u) {
                part_val[out_base + r] = bv;
                part_idx[out_base + r] = bi;
            }
            if (simd_lane == win_l && simd_lane < 8u) {
                p8 += 1u;
                if (p8 < 16u) { v8 = s_v[simd_lane][p8]; i8 = s_i[simd_lane][p8]; }
                else { v8 = -INFINITY; i8 = 0xFFFFFFFFu; }
            }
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

    threadgroup float s_v[8][16];
    threadgroup uint  s_i[8][16];

    // Phase 1: Each SG independently extracts its exact top-16 using ONLY warp shuffles (0 TG barriers!)
    for (uint r = 0u; r < 16u; ++r) {
        float bv = cur_v;
        uint  bi = cur_i;
        uint  bl = simd_lane;
        #pragma unroll
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ol = simd_shuffle_down(bl, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        const uint win_lane = simd_broadcast_first(bl);
        if (simd_lane == 0u) {
            s_v[simd_id][r] = bv;
            s_i[simd_id][r] = bi;
        }
        if (simd_lane == win_lane) {
            ptr += 1u;
            if (ptr < 16u) { cur_v = part_val[in_base + ptr]; cur_i = part_idx[in_base + ptr]; }
            else { cur_v = -INFINITY; cur_i = 0xFFFFFFFFu; }
        }
    }

    // Single TG barrier in the entire kernel (32 -> 1 barrier, 100% bit-exact!)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: SG 0 merges the 8 sorted top-16 lists using 8 lanes (3 shuffles/iter, 0 TG barriers!)
    if (simd_id == 0u) {
        const uint64_t out_base = uint64_t(gid) * 16u;
        uint p8 = 0u;
        float v8 = (simd_lane < 8u) ? s_v[simd_lane][0] : -INFINITY;
        uint  i8 = (simd_lane < 8u) ? s_i[simd_lane][0] : 0xFFFFFFFFu;
        for (uint r = 0u; r < 16u; ++r) {
            float bv = v8;
            uint  bi = i8;
            uint  bl = simd_lane;
            #pragma unroll
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(bv, offset);
                const uint  oi = simd_shuffle_down(bi, offset);
                const uint  ol = simd_shuffle_down(bl, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            const uint win_l = simd_broadcast_first(bl);
            if (simd_lane == 0u) {
                top_val[out_base + r] = bv;
                top_idx[out_base + r] = bi;
            }
            if (simd_lane == win_l && simd_lane < 8u) {
                p8 += 1u;
                if (p8 < 16u) { v8 = s_v[simd_lane][p8]; i8 = s_i[simd_lane][p8]; }
                else { v8 = -INFINITY; i8 = 0xFFFFFFFFu; }
            }
        }
    }
}

// ============================================================================
// 15. DFlash2 Draft Kernels
// ============================================================================
// Dynamic conv stage 0 emits inline x_sum[R, H/256] (1 TG = 1 exact 256-elem group!)
// Stage 2 packs trace_buf -> X_t16 + x_sum for CandC draftCommitContext fc!
kernel void mg_draft_conv_dyn(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device bfloat       *out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    device bfloat       *x_t16    [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint H = p.u[1];
    const uint stage = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint skip_ob = p.u[4];
    const uint no_t16 = p.u[5];
    const uint groups = H >> 8;
    const uint g = gid.x;
    const uint r = gid.y;
    threadgroup float sg_s[8];
    if (r >= R || g >= groups) return;

    const uint c = (g << 8) + tid;
    const uint64_t idx = uint64_t(r) * uint64_t(H) + uint64_t(c);

    if (stage == 2u) {
        // Direct BF16 -> X_t16 (1 or 2 slabs for R<=16) + x_sum/x_sum64 pack
        const bfloat ob = out_bf16[idx];
        const bool emit_t16 = (R >= 2u && R <= 16u);
        const uint padR = (R <= 8u) ? 8u : 16u;
        if (emit_t16) {
            x_t16[t16_k64_flat_idx_m16(r, c, H)] = ob;
            if (r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_t16[t16_k64_flat_idx_m16(zr, c, H)] = bfloat(0.0f);
            }
        }
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gs64_mode != 0u) {
            if (tid < 4u) {
                x_sum[uint64_t(r) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] =
                    sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                if (emit_t16 && r == 0u && R < padR) {
                    for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] = 0.0f;
                }
            }
        } else if (tid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
            if (emit_t16 && r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups) + uint64_t(g)] = 0.0f;
            }
        }
        return;
    }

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

    if (stage == 0u) {
        const bfloat ob = bfloat(acc);
        if (skip_ob == 0u) out_bf16[idx] = ob;
        if (no_t16 == 2u) return;
        const bool emit_t16 = (no_t16 == 0u) && (R >= 2u && R <= 16u);
        const uint padR = (R <= 8u) ? 8u : 16u;
        if (emit_t16) {
            x_t16[t16_k64_flat_idx_m16(r, c, H)] = ob;
            if (r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_t16[t16_k64_flat_idx_m16(zr, c, H)] = bfloat(0.0f);
            }
        }
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gs64_mode != 0u) {
            if (tid < 4u) {
                x_sum[uint64_t(r) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] =
                    sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                if (emit_t16 && r == 0u && R < padR) {
                    for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] = 0.0f;
                }
            }
        } else if (tid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
            if (emit_t16 && r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups) + uint64_t(g)] = 0.0f;
            }
        }
    } else {
        stream[idx] += acc;
    }
}

// ============================================================================
// Climb 16 Step 3: Fused DFlash2 conv_stage1 + residual + next RMSNorm
//   Specialized for H=6656 (1664 float4s), tpg=256 (8 SGs), grid=(totalRows,1,1).
//   Reads inp (eng[214]) read-only (0 WAR hazard!), updates stream[r] in place,
//   and emits next RMSNorm -> out_bf16, out_f32, x_sum (gs=64 or gs=256), x_t16.
// ============================================================================
kernel void mg_draft_conv1_res_rmsnorm(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device const bfloat *w_norm   [[buffer(4)]],
    device bfloat       *out_bf16 [[buffer(5)]],
    device float        *out_f32  [[buffer(6)]],
    device float        *x_sum    [[buffer(7)]],
    device bfloat       *x_t16    [[buffer(8)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint totalRows = p.u[0];
    const uint blockR    = p.u[1];
    const float eps      = as_type<float>(p.u[2]);
    const uint gs64_mode = p.u[3];
    const uint write_f32 = p.u[4];
    const uint skip_ob   = p.u[5];
    const uint row_shift = p.u[6];
    const uint skip_t16  = p.u[7];
    if (gid >= totalRows) return;

    const uint r = gid;
    const uint local_r = (blockR > 0u) ? (r % blockR) : r;
    const bool has_prev = (local_r >= 1u);

    const uint64_t r0 = uint64_t(r) * 1664ull;
    const uint64_t r_prev = has_prev ? (uint64_t(r - 1u) * 1664ull) : 0ull;
    device const float4  *inp_r = reinterpret_cast<device const float4 *>(inp) + r0;
    device const float4  *inp_p = reinterpret_cast<device const float4 *>(inp) + r_prev;
    device float4        *hr4   = reinterpret_cast<device float4 *>(stream) + r0;
    device const bfloat4 *bk0_4 = reinterpret_cast<device const bfloat4 *>(base_k) + 2ull * 1664ull;
    device const bfloat4 *bk1_4 = reinterpret_cast<device const bfloat4 *>(base_k) + 3ull * 1664ull;
    const uint64_t dn0_base = uint64_t((r * 2u + 1u) * 2u) * 416ull;
    const uint64_t dn1_base = uint64_t((r * 2u + 1u) * 2u + 1u) * 416ull;

    float4 reg[7];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint idx4 = i * 256u + tid;
        const uint cg = idx4 >> 2;
        const float4 w0 = float4(bk0_4[idx4]) + dyn[dn0_base + uint64_t(cg)];
        float4 acc = w0 * inp_r[idx4];
        if (has_prev) {
            const float4 w1 = float4(bk1_4[idx4]) + dyn[dn1_base + uint64_t(cg)];
            acc = fma(w1, inp_p[idx4], acc);
        }
        const float4 hn = hr4[idx4] + acc;
        hr4[idx4] = hn;
        reg[i] = hn;
        sum_sq = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq))));
    }
    if (tid < 128u) {
        const uint idx4 = 1536u + tid;
        const uint cg = idx4 >> 2;
        const float4 w0 = float4(bk0_4[idx4]) + dyn[dn0_base + uint64_t(cg)];
        float4 acc = w0 * inp_r[idx4];
        if (has_prev) {
            const float4 w1 = float4(bk1_4[idx4]) + dyn[dn1_base + uint64_t(cg)];
            acc = fma(w1, inp_p[idx4], acc);
        }
        const float4 hn = hr4[idx4] + acc;
        hr4[idx4] = hn;
        reg[6] = hn;
        sum_sq = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq))));
    }

    if (row_shift != 0u && local_r == 0u) return;

    const uint lane_id = (blockR > 0u) ? (r / blockR) : 0u;
    const uint dst_r = (row_shift != 0u) ? (lane_id * (blockR - 1u) + (local_r - 1u)) : r;
    const uint normM = (row_shift != 0u)
        ? ((blockR > 0u) ? ((totalRows / blockR) * (blockR - 1u)) : (totalRows - 1u))
        : totalRows;

    threadgroup float sg_buf[8];
    const float s = simd_sum(sum_sq);
    if (simd_lane == 0u) sg_buf[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((simd_lane < 8u) ? sg_buf[simd_lane] : 0.0f);
    const float inv = rsqrt(tot * (1.0f / 6656.0f) + eps);

    const uint64_t dst0 = uint64_t(dst_r) * 1664ull;
    device const bfloat4 *wn4 = reinterpret_cast<device const bfloat4 *>(w_norm);
    device bfloat4       *ob4 = reinterpret_cast<device bfloat4 *>(out_bf16) + dst0;
    device float4        *of4 = reinterpret_cast<device float4 *>(out_f32) + dst0;

    if (normM > 1u && skip_t16 != 2u) {
        const bool emit_t16 = (skip_t16 == 0u) && (normM <= 16u);
        const uint padM = (normM <= 8u) ? 8u : 16u;
        threadgroup float sg_gsum[7][8];

        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const uint col = idx4 << 2;
            const float4 y = (reg[i] * inv) * float4(wn4[idx4]);
            const bfloat4 ov = bfloat4(y);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (write_f32 != 0u) of4[idx4] = y;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, dst_r, col, 6656u, ov);
                if (dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                    }
                }
            }
            if (gs64_mode != 0u) {
                float s16 = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                s16 += simd_shuffle_xor(s16, 1u);
                s16 += simd_shuffle_xor(s16, 2u);
                s16 += simd_shuffle_xor(s16, 4u);
                s16 += simd_shuffle_xor(s16, 8u);
                if ((simd_lane & 15u) == 0u) {
                    const uint g64 = (i << 4) + (simd_id << 1) + (simd_lane >> 4);
                    x_sum[uint64_t(dst_r) * 104ull + uint64_t(g64)] = s16;
                    if (emit_t16 && dst_r == 0u && normM < padM) {
                        for (uint zr = normM; zr < padM; ++zr) {
                            x_sum[uint64_t(zr) * 104ull + uint64_t(g64)] = 0.0f;
                        }
                    }
                }
            } else {
                const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const uint col = idx4 << 2;
            const float4 y = (reg[6] * inv) * float4(wn4[idx4]);
            const bfloat4 ov = bfloat4(y);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (write_f32 != 0u) of4[idx4] = y;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, dst_r, col, 6656u, ov);
                if (dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                    }
                }
            }
            if (gs64_mode != 0u) {
                float s16 = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                s16 += simd_shuffle_xor(s16, 1u);
                s16 += simd_shuffle_xor(s16, 2u);
                s16 += simd_shuffle_xor(s16, 4u);
                s16 += simd_shuffle_xor(s16, 8u);
                if ((simd_lane & 15u) == 0u) {
                    const uint g64 = 96u + (simd_id << 1) + (simd_lane >> 4);
                    x_sum[uint64_t(dst_r) * 104ull + uint64_t(g64)] = s16;
                    if (emit_t16 && dst_r == 0u && normM < padM) {
                        for (uint zr = normM; zr < padM; ++zr) {
                            x_sum[uint64_t(zr) * 104ull + uint64_t(g64)] = 0.0f;
                        }
                    }
                }
            } else {
                const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
                if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
            }
        }
        if (gs64_mode == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 1;
                x_sum[uint64_t(dst_r) * 26ull + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                if (emit_t16 && dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        x_sum[uint64_t(zr) * 26ull + uint64_t(tid)] = 0.0f;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const float4 y = (reg[i] * inv) * float4(wn4[idx4]);
            if (skip_ob == 0u) ob4[idx4] = bfloat4(y);
            if (write_f32 != 0u) of4[idx4] = y;
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const float4 y = (reg[6] * inv) * float4(wn4[idx4]);
            if (skip_ob == 0u) ob4[idx4] = bfloat4(y);
            if (write_f32 != 0u) of4[idx4] = y;
        }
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
    const uint gs64_mode = p.u[3];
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
    const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float s64 = simd16_sum(elem_s);
        if ((simd_lane & 15u) == 0u) {
            const uint half_id = simd_lane >> 4;
            x_sum[uint64_t(r) * 64u + uint64_t(qh * 2u + half_id)] = s64;
        }
    } else {
        const float hs = simd_sum(elem_s);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u) {
            x_sum[uint64_t(r) * 16u + uint64_t(kvh * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
        }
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
    const uint int8_mode = p.u[4];
    const uint v_cb = p.u[5];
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
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    const float4 ap = float4(A4[c4]) * P4[c4];
                    acc += dot(ap, float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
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
// 17. Fast Per-Group (gs=256 or gs=64) BF16 Sum for C2c native uint4b_format
//     grid = (K / 256, M, 1), tpg = (128, 1, 1)
// ============================================================================
kernel void mg_bf16_group_sum(
    device const bfloat *X     [[buffer(0)]],
    device float        *x_sum [[buffer(1)]],
    constant MGParams   &p     [[buffer(11)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint gs64_mode = p.u[2];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint m = gid.y;
    if (m >= M || g >= G) return;

    device const bfloat4 *X4 = (device const bfloat4 *)X + (uint64_t(m) * uint64_t(K >> 2)) + uint64_t(g << 6);
    const bfloat4 v0 = X4[tid * 2u];
    const bfloat4 v1 = X4[tid * 2u + 1u];
    const float s = (float(v0.x) + float(v0.y) + float(v0.z) + float(v0.w))
                  + (float(v1.x) + float(v1.y) + float(v1.z) + float(v1.w));
    if (gs64_mode != 0u) {
        const float s64 = simd8_sum(s);
        if ((tid & 7u) == 0u) {
            const uint g64 = (g << 2) + (tid >> 3);
            x_sum[uint64_t(m) * uint64_t(G << 2) + uint64_t(g64)] = s64;
            if (m == 0u && M >= 2u && M < 16u) {
                const uint padM = (M <= 8u) ? 8u : 16u;
                for (uint zr = M; zr < padM; ++zr) {
                    x_sum[uint64_t(zr) * uint64_t(G << 2) + uint64_t(g64)] = 0.0f;
                }
            }
        }
    } else {
        const float tot = simd_sum(s);
        if (tid == 0u) {
            x_sum[uint64_t(m) * uint64_t(G) + uint64_t(g)] = tot;
        }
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
    const uint gs64_mode = p.u[3];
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
    const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float s64 = simd16_sum(elem_s);
        if ((simd_lane & 15u) == 0u) {
            const uint half_id = simd_lane >> 4;
            x_sum[uint64_t(m) * uint64_t(G << 2) + uint64_t((grp << 2) + simd_id * 2u + half_id)] = s64;
        }
    } else {
        const float s = simd_sum(elem_s);
        threadgroup float sg[2];
        if (simd_lane == 0u) sg[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_sum[uint64_t(m) * uint64_t(G) + uint64_t(grp)] = sg[0] + sg[1];
        }
    }
}

// ============================================================================
// 19. Climb 3: 16-Node Best-First Speculative Lattice Verify Tree Selector
//     1 TG, tx=512 (16 SIMD groups scoring 16 candidates in parallel per expansion!)
//     Supports optional 3/4-gram history match branch grafting (hist_len in 0..4).
// ============================================================================
// Climb 8B: Splash-calibrated lookup acceptance prior [len_bucket 0..5][depth_bucket 0..3][agreement 0=Top,1=Cand,2=Absent]
constant float kLookupPrior[6][4][3] = {
    {{0.966f, 0.214f, 0.125f}, {0.973f, 0.307f, 0.232f}, {0.980f, 0.516f, 0.559f}, {0.979f, 0.652f, 0.732f}}, // len=3
    {{0.975f, 0.249f, 0.153f}, {0.980f, 0.349f, 0.276f}, {0.985f, 0.564f, 0.614f}, {0.984f, 0.694f, 0.775f}}, // len=4..7
    {{0.981f, 0.307f, 0.163f}, {0.985f, 0.419f, 0.292f}, {0.989f, 0.634f, 0.633f}, {0.988f, 0.753f, 0.789f}}, // len=8..15
    {{0.987f, 0.327f, 0.220f}, {0.990f, 0.441f, 0.374f}, {0.992f, 0.655f, 0.714f}, {0.992f, 0.770f, 0.844f}}, // len=16..31
    {{0.995f, 0.648f, 0.439f}, {0.996f, 0.750f, 0.624f}, {0.997f, 0.878f, 0.874f}, {0.997f, 0.927f, 0.937f}}, // len=32..63
    {{0.999f, 0.955f, 0.859f}, {1.000f, 0.972f, 0.928f}, {1.000f, 0.988f, 0.982f}, {1.000f, 0.993f, 0.992f}}, // len>=64
};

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
    const uint hist_len = min(p.u[4] & 15u, 7u);
    const uint hist_mlen_raw = (p.u[4] >> 4) & 127u;
    const uint hist_mlen = (hist_len > 0u && hist_mlen_raw < 3u) ? 3u : hist_mlen_raw;
    const uint hist_lb = (hist_mlen >= 64u) ? 5u : (hist_mlen >= 32u) ? 4u : (hist_mlen >= 16u) ? 3u :
                         (hist_mlen >= 8u) ? 2u : (hist_mlen >= 4u) ? 1u : 0u;
    const uint rank = p.u[5];
    const uint rank4 = rank >> 2;
    const uint eos1 = p.u[7];
    const uint eos2 = p.u[8];
    const uint cal_raw = p.u[9];
    const uint int8_mode = p.u[11];
    const uint v_cb = p.u[12];
    const float gamma = (cal_raw == 0u) ? 0.92f : (float(cal_raw & 0xFFu) * 0.01f);
    const float tail_k = (cal_raw == 0u) ? 2.0f : (float((cal_raw >> 8) & 0xFFu) * 0.1f);

    threadgroup uint  node_tok[16];
    threadgroup uint  node_depth[16];
    threadgroup uint  node_parent[16];
    threadgroup uint  node_mask[16];
    threadgroup float node_logp[16];
    threadgroup uint  node_on_chain[16];
    threadgroup float node_chain_lp[16];

    threadgroup uint  pool_tok[64];
    threadgroup uint  pool_par[64];
    threadgroup uint  pool_dep[64];
    threadgroup float pool_lp[64];
    threadgroup float pool_clp[64];
    threadgroup uint  pool_used[64];
    threadgroup uint  pool_sz;

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_n;
    threadgroup uint  shared_u;
    threadgroup uint  shared_eff_hist[1];

    if (tid == 0u) {
        uint eh = 0u;
        const uint max_h = min(hist_len, P);
        for (uint h = 0u; h < max_h; ++h) {
            const uint htok = hist_toks[h];
            if (htok == eos1 || htok == eos2) break;
            eh++;
        }
        shared_eff_hist[0] = eh;
        node_tok[0] = anchor_tok;
        node_depth[0] = 0u;
        node_parent[0] = 0u;
        node_mask[0] = 1u;
        node_logp[0] = 0.0f;
        node_on_chain[0] = (eh > 0u) ? 1u : 0u;
        node_chain_lp[0] = 0.0f;
        pool_sz = 0u;
        shared_n = 1u;
        shared_u = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eff_hist = shared_eff_hist[0];

    for (uint iter = 0u; iter + 1u < M_tree; ++iter) {
        const uint cur_n = shared_n;
        if (cur_n >= M_tree) break;
        const uint u = shared_u;
        const bool prev_is_eos = (u < cur_n) && (node_tok[u] == eos1 || node_tok[u] == eos2);
        const bool do_score = (u < cur_n) && (node_depth[u] < P) && !prev_is_eos;

        if (do_score) {
            const uint pos_i = node_depth[u];
            const uint prev_tok = node_tok[u];
            const uint j = simd_id;
            const uint cand = top_ids[uint64_t(pos_i) * 16u + uint64_t(j)];
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * 16u + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            if (do_score) {
                const uint pos_i = node_depth[u];
                const float base_lp = node_logp[u];
                const float inv_temp = (p.u[6] != 0u) ? (float(p.u[6]) * 0.01f) : 1.0f;
                const bool in16 = (simd_lane < 16u);
                const float sc_raw = in16 ? cand_sc[simd_lane] : -INFINITY;
                const uint  tok    = in16 ? cand_id[simd_lane] : eos1;
                const float sc     = in16 ? (sc_raw * inv_temp) : -INFINITY;
                const float sc_mn  = in16 ? sc : INFINITY;
                const float mx = simd_max(sc);
                const float mn = simd_min(sc_mn);
                const float ex = in16 ? exp(sc - mx) : 0.0f;
                const float sum_e = simd_sum(ex);
                const float tail_mass = tail_k * exp(mn - mx);
                const float lse = mx + log(max(sum_e + tail_mass, 1e-20f));
                const float decay = pow(gamma, float(pos_i));
                const float log_decay = log(max(decay, 1e-6f));

                bool elig = in16 && (tok != eos1) && (tok != eos2);
                if (elig) {
                    for (uint c = 1u; c < cur_n; ++c) {
                        if (node_parent[c] == u && node_tok[c] == tok) { elig = false; break; }
                    }
                }
                const uint max_fan = (pos_i == 0u) ? 4u : ((pos_i == 1u) ? 3u : 2u);
                const uint p_start = pool_sz;
                uint top0_tok = 0xFFFFFFFFu;
                for (uint f = 0u; f < max_fan; ++f) {
                    float bv = elig ? sc_raw : -INFINITY;
                    uint  bj = elig ? simd_lane : 16u;
                    #pragma unroll
                    for (uint offset = 8u; offset > 0u; offset >>= 1) {
                        const float ov = simd_shuffle_down(bv, offset);
                        const uint  oj = simd_shuffle_down(bj, offset);
                        if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
                    }
                    const uint win_j = simd_broadcast_first(bj);
                    if (win_j >= 16u) break;
                    const uint  win_tok = simd_shuffle(tok, ushort(win_j));
                    const float win_s   = simd_shuffle(sc, ushort(win_j));
                    if (f == 0u) top0_tok = win_tok;
                    if (tok == win_tok) elig = false;
                    if (simd_lane == 0u && pool_sz < 64u) {
                        const float lp = base_lp + (win_s - lse) + log_decay;
                        pool_tok[pool_sz] = win_tok;
                        pool_par[pool_sz] = u;
                        pool_dep[pool_sz] = pos_i + 1u;
                        pool_lp[pool_sz] = lp;
                        pool_clp[pool_sz] = -INFINITY;
                        pool_used[pool_sz] = 0u;
                        pool_sz++;
                    }
                }

                // Joint agreement-aware lookup chain competition (lossless, Splash kLookupPrior!)
                if (node_on_chain[u] != 0u && pos_i < eff_hist) {
                    const uint htok = hist_toks[pos_i];
                    const bool in_cand = simd_any(in16 && (tok == htok));
                    const uint agr = (htok == top0_tok) ? 0u : (in_cand ? 1u : 2u);
                    const uint db = (pos_i == 0u) ? 0u : (pos_i == 1u) ? 1u : (pos_i <= 3u) ? 2u : 3u;
                    const float rate = kLookupPrior[hist_lb][db][agr];
                    const float clp = node_chain_lp[u] + log(max(rate, 1e-6f));
                    if (simd_lane == 0u) {
                        uint found_pi = 64u;
                        for (uint pi = p_start; pi < pool_sz; ++pi) {
                            if (pool_tok[pi] == htok) { found_pi = pi; break; }
                        }
                        if (found_pi < 64u) {
                            pool_lp[found_pi] = max(pool_lp[found_pi], clp);
                            pool_clp[found_pi] = clp;
                        } else if (pool_sz < 64u) {
                            bool exists = false;
                            for (uint c = 1u; c < cur_n; ++c) {
                                if (node_parent[c] == u && node_tok[c] == htok) { exists = true; break; }
                            }
                            if (!exists) {
                                pool_tok[pool_sz] = htok;
                                pool_par[pool_sz] = u;
                                pool_dep[pool_sz] = pos_i + 1u;
                                pool_lp[pool_sz] = clp;
                                pool_clp[pool_sz] = clp;
                                pool_used[pool_sz] = 0u;
                                pool_sz++;
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Parallel pool argmax across 32 lanes (pool_sz <= 64, tie-break lower pi)
            const uint p_sz = pool_sz;
            float blp = -INFINITY;
            uint  bpi = 64u;
            if (simd_lane < p_sz && pool_used[simd_lane] == 0u) {
                blp = pool_lp[simd_lane];
                bpi = simd_lane;
            }
            const uint pi1 = simd_lane + 32u;
            if (pi1 < p_sz && pool_used[pi1] == 0u) {
                const float lp1 = pool_lp[pi1];
                if (lp1 > blp) { blp = lp1; bpi = pi1; }
            }
            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1) {
                const float olp = simd_shuffle_down(blp, offset);
                const uint  opi = simd_shuffle_down(bpi, offset);
                if (olp > blp || (olp == blp && opi < bpi)) { blp = olp; bpi = opi; }
            }
            if (simd_lane == 0u) {
                if (bpi < 64u) {
                    pool_used[bpi] = 1u;
                    const uint idx = shared_n;
                    const uint par = pool_par[bpi];
                    const uint dep = pool_dep[bpi];
                    const uint ptok = pool_tok[bpi];
                    node_tok[idx] = ptok;
                    node_depth[idx] = dep;
                    node_parent[idx] = par;
                    node_mask[idx] = node_mask[par] | (1u << idx);
                    node_logp[idx] = pool_lp[bpi];
                    const bool on_c = (node_on_chain[par] != 0u) && (dep <= eff_hist) && (ptok == hist_toks[dep - 1u]);
                    node_on_chain[idx] = on_c ? 1u : 0u;
                    node_chain_lp[idx] = on_c ? ((pool_clp[bpi] > -1e30f) ? pool_clp[bpi] : pool_lp[bpi]) : -INFINITY;
                    shared_n = idx + 1u;
                    shared_u = idx;
                } else {
                    shared_u = 16u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane_id = p.u[10];
    if (tid < M_tree) {
        const uint n_valid = shared_n;
        if (tid < n_valid) {
            tok_in_buf[tid] = node_tok[tid];
            pos_buf[tid] = mg_tag_pos(lane_id, base_pos + node_depth[tid]);
            tree_msk[tid] = node_mask[tid];
            parents_buf[tid] = node_parent[tid];
        } else {
            tok_in_buf[tid] = anchor_tok;
            pos_buf[tid] = mg_tag_pos(lane_id, base_pos);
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

// Race-free vectorized row gather for batched DFlash2 trace compaction & ragged prefill cutoff.
// grid = (ceilDiv(row_elems / 4, 256), T, 1), tpg = (256, 1, 1)
kernel void mg_gather_trace_rows(
    device const bfloat *src_trace [[buffer(0)]],
    device bfloat       *dst_trace [[buffer(1)]],
    device const uint   *row_map   [[buffer(2)]],
    constant MGParams   &p         [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    const uint row_elems4 = p.u[0] >> 2;
    const uint T = p.u[1];
    const uint col4 = gid.x * 256u + tid;
    const uint t = gid.y;
    if (t >= T || col4 >= row_elems4) return;
    const uint src_row = row_map[t];
    ((device bfloat4 *)dst_trace)[uint64_t(t) * uint64_t(row_elems4) + uint64_t(col4)] =
        ((device const bfloat4 *)src_trace)[uint64_t(src_row) * uint64_t(row_elems4) + uint64_t(col4)];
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
        const uint cp = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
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
        const uint cp = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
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


// ============================================================================
// 21. Climb 6 Part B: 16Q/TG 4-SG GQA 16:1 Attention Winners (M=1 SAL & M=2..8 2p)
// ============================================================================
// M=1 Decode, 16 Q heads/TG, 4 SGs (tpg=128): 8 lanes/Q head, 16-key batched softmax,
// 1-dispatch deterministic SAL + inline attn_gate + inline x_sum!
// grid = (2, 1, num_splits), tpg = (128, 1, 1)
kernel void cand_attn_m1_16q_4sg_sal(
    device const float            *Q        [[buffer(0)]],
    device const bfloat           *K_cache  [[buffer(1)]],
    device const bfloat           *V_cache  [[buffer(2)]],
    device const float            *Gate     [[buffer(3)]],
    device bfloat                 *Out_bf16 [[buffer(4)]],
    device float                  *x_sum    [[buffer(5)]],
    device coherent(device) float *PartO    [[buffer(6)]],
    device coherent(device) float *PartML   [[buffer(7)]],
    device atomic_uint            *locks    [[buffer(8)]],
    device bfloat                 *x_t16    [[buffer(9)]],
    constant MGParams             &p        [[buffer(11)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint kvh = gid.x;
    const uint sp = gid.z;
    if (kvh >= 2u || sp >= num_splits) return;

    const uint q_loc = tid >> 3;  // 0..15
    const uint d_grp = tid & 7u;  // 0..7 -> 4 float4/lane
    const uint qh = kvh * 16u + q_loc;

    const uint start_p = (is_sliding != 0u && base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    const uint total_keys = base_pos - start_p + 1u;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = (device const float4 *)Q + (uint64_t(qh) * 32ull) + uint64_t(d_grp * 4u);
    float4 qv[4];
    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { qv[i] = Q4[i] * scale_log2; ac[i] = float4(0.0f); }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;

    const uint ld_k0 = tid >> 5;  // 0..3
    const uint ld_l  = tid & 31u; // 0..31

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
        const uint blk_len = min(16u, k_end - step_blk);
        #pragma unroll
        for (uint u = 0u; u < 16u; u += 4u) {
            const uint b = u + ld_k0;
            if (b < blk_len) {
                const uint kp = start_p + step_blk + b;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[b][ld_l] = K4[off4 + ld_l];
                sV[b][ld_l] = V4[off4 + ld_l];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float mx = m_i;
        for (uint b = 0u; b < blk_len; ++b) {
            float dotp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
            const float s = simd8_sum(dotp);
            sc[b] = s;
            mx = max(mx, s);
        }
        const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] *= a;
        l_i *= a;
        m_i = mx;
        for (uint b = 0u; b < blk_len; ++b) {
            const float bt = exp2(sc[b] - mx);
            l_i += bt;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint64_t sp_base = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 512ull;
    device coherent(device) float4 *Po4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sp_base + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[i] = ac[i];
    if (d_grp == 0u) {
        const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 16ull + uint64_t(q_loc);
        PartML[ml_idx * 2ull] = m_i;
        PartML[ml_idx * 2ull + 1ull] = l_i;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[kvh], 1u, memory_order_relaxed);
        if (prev == num_splits - 1u) {
            atomic_store_explicit(&locks[kvh], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    float m_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
        const float mv = PartML[ml_idx * 2ull];
        const float lv = PartML[ml_idx * 2ull + 1ull];
        if (lv > 0.0f) m_max = max(m_max, mv);
    }

    float4 os[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float l_sum = 0.0f;
    {
        #pragma clang fp reassociate(off)
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
            const float mv = PartML[ml_idx * 2ull];
            const float lv = PartML[ml_idx * 2ull + 1ull];
            if (lv > 0.0f) {
                const float w = exp2(mv - m_max);
                const uint64_t sb = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 512ull + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
                device coherent(device) float4 *Ps4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sb;
                #pragma unroll
                for (int i = 0; i < 4; ++i) os[i] = os[i] + Ps4[i] * w;
                l_sum = l_sum + lv * w;
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint t16_tot = p.u[5];
    const uint t16_row = p.u[6];
    const uint skip_ob = p.u[7];
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    device const float4 *G4 = (device const float4 *)Gate + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O4 = (device bfloat4 *)Out_bf16 + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bfloat4 ob = bfloat4((os[i] * inv_l) / (1.0f + exp2(-G4[i] * l2e)));
        if (skip_ob == 0u) O4[i] = ob;
        if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
            if (t16_row == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s += (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    }
    const uint gs64_mode = p.u[8];
    if (gs64_mode == 1u) {
        float g64 = part_s;
        g64 += simd_shuffle_xor(g64, 2u);
        g64 += simd_shuffle_xor(g64, 1u);
        if ((tid & 3u) == 0u) {
            const uint grp64 = kvh * 32u + (tid >> 2);
            x_sum[grp64] = g64;
            if (t16_tot >= 2u && t16_tot <= 16u && t16_row == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64u + uint64_t(grp64)] = 0.0f;
            }
        }
    } else if (gs64_mode == 0u) {
        const float g256 = simd16_sum(part_s);
        if ((tid & 15u) == 0u) {
            const uint grp = kvh * 8u + (tid >> 4);
            x_sum[grp] = g256;
            if (t16_tot >= 2u && t16_tot <= 16u && t16_row == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(grp)] = 0.0f;
            }
        }
    }
}

// M=2..8 Tree Verify / Speculative Decode 2-pass split: 16 Q heads/TG x 2 tokens/TG (tpg=128)
// Uses exact same buffer slots 0..6 as mg_attn_gqa16_split[_m8] -> feeds mg_attn_gqa16_merge_gate!
// grid = (2, ceilDiv(M, 2), num_splits), tpg = (128, 1, 1)
kernel void cand_attn_m8_16q_4sg_2p(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *PartO    [[buffer(3)]],
    device float        *PartML   [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];

    const uint kvh = gid.x;
    const uint m_base = gid.y * 2u;
    const uint sp = gid.z;
    if (kvh >= 2u || m_base >= M || sp >= num_splits) return;
    const uint m_cnt = min(2u, M - m_base);

    const uint q_loc = tid >> 3;  // 0..15
    const uint d_grp = tid & 7u;  // 0..7 (4 float4/lane)
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    const uint ld_k0 = tid >> 5;  // 0..3
    const uint ld_l  = tid & 31u; // 0..31

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    device float4 *Po4 = (device float4 *)PartO;
    const uint64_t idx0 = (uint64_t(gm0) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[idx0 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac0[i];
    if (d_grp == 0u) { PartML[idx0 * 2ull] = m0; PartML[idx0 * 2ull + 1ull] = l0; }
    if (m_cnt == 2u) {
        const uint64_t idx1 = (uint64_t(gm1) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) Po4[idx1 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac1[i];
        if (d_grp == 0u) { PartML[idx1 * 2ull] = m1; PartML[idx1 * 2ull + 1ull] = l1; }
    }
}

// Climb 16 Step 2: 1-Pass Deterministic SAL M=2..8 Attention (16 Q heads/TG x 2 tokens/TG, tpg=128)
// Skips Out_bf16 (writes x_t16 + x_sum directly); fast path num_splits==1 bypasses PartO/PartML/locks.
// grid = (2, ceilDiv(M, 2), num_splits), tpg = (128, 1, 1)
kernel void cand_attn_m8_16q_4sg_sal(
    device const float            *Q        [[buffer(0)]],
    device const bfloat           *K_cache  [[buffer(1)]],
    device const bfloat           *V_cache  [[buffer(2)]],
    device coherent(device) float *PartO    [[buffer(3)]],
    device coherent(device) float *PartML   [[buffer(4)]],
    device const uint             *pos_buf  [[buffer(5)]],
    device const uint             *tree_msk [[buffer(6)]],
    device const float            *Gate     [[buffer(7)]],
    device atomic_uint            *locks    [[buffer(8)]],
    device float                  *x_sum    [[buffer(9)]],
    device bfloat                 *x_t16    [[buffer(10)]],
    constant MGParams             &p        [[buffer(11)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint t16_tot = p.u[7];
    const uint t16_row_base = p.u[8];

    const uint kvh = gid.x;
    const uint m_base = gid.y * 2u;
    const uint sp = gid.z;
    if (kvh >= 2u || m_base >= M || sp >= num_splits) return;
    const uint m_cnt = min(2u, M - m_base);

    const uint q_loc = tid >> 3;  // 0..15
    const uint d_grp = tid & 7u;  // 0..7 (4 float4/lane)
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    const uint ld_k0 = tid >> 5;  // 0..3
    const uint ld_l  = tid & 31u; // 0..31

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    if (num_splits > 1u) {
        device coherent(device) uint4 *Po16 = reinterpret_cast<device coherent(device) uint4 *>(PartO);
        const uint idx0 = (gm0 * 32u + qh) * num_splits + sp;
        if (l0 > 0.0f) {
            const float il0 = 1.0f / l0;
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac0[0] * il0)), as_type<uint2>(bfloat4(ac0[1] * il0)));
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac0[2] * il0)), as_type<uint2>(bfloat4(ac0[3] * il0)));
        } else {
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(0u);
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(0u);
        }
        if (d_grp == 0u) { PartML[idx0 * 2u] = m0; PartML[idx0 * 2u + 1u] = l0; }
        if (m_cnt == 2u) {
            const uint idx1 = (gm1 * 32u + qh) * num_splits + sp;
            if (l1 > 0.0f) {
                const float il1 = 1.0f / l1;
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac1[0] * il1)), as_type<uint2>(bfloat4(ac1[1] * il1)));
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac1[2] * il1)), as_type<uint2>(bfloat4(ac1[3] * il1)));
            } else {
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(0u);
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(0u);
            }
            if (d_grp == 0u) { PartML[idx1 * 2u] = m1; PartML[idx1 * 2u + 1u] = l1; }
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint lock_idx = gid.y * 2u + kvh;
        threadgroup uint tg_is_last[1];
        if (tid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
            if (prev == num_splits - 1u) {
                atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
                tg_is_last[0] = 1u;
            } else {
                tg_is_last[0] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_is_last[0] == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        device coherent(device) float2 *ML2 = reinterpret_cast<device coherent(device) float2 *>(PartML);
        const uint lane_base = tid & 24u;
        const uint base0 = (gm0 * 32u + qh) * num_splits;
        const uint base1 = (gm1 * 32u + qh) * num_splits;
        if (num_splits <= 8u) {
            const float2 ml0 = (d_grp < num_splits) ? ML2[base0 + d_grp] : float2(-INFINITY, 0.0f);
            float lm0 = (ml0.y > 0.0f) ? ml0.x : -INFINITY;
            lm0 = max(lm0, simd_shuffle_xor(lm0, 4));
            lm0 = max(lm0, simd_shuffle_xor(lm0, 2));
            lm0 = max(lm0, simd_shuffle_xor(lm0, 1));
            const float w0_lane = (ml0.y > 0.0f) ? (ml0.y * exp2(ml0.x - lm0)) : 0.0f;
            const float l_sum0 = simd8_sum(w0_lane);

            float w1_lane = 0.0f, l_sum1 = 0.0f;
            if (m_cnt == 2u) {
                const float2 ml1 = (d_grp < num_splits) ? ML2[base1 + d_grp] : float2(-INFINITY, 0.0f);
                float lm1 = (ml1.y > 0.0f) ? ml1.x : -INFINITY;
                lm1 = max(lm1, simd_shuffle_xor(lm1, 4));
                lm1 = max(lm1, simd_shuffle_xor(lm1, 2));
                lm1 = max(lm1, simd_shuffle_xor(lm1, 1));
                w1_lane = (ml1.y > 0.0f) ? (ml1.y * exp2(ml1.x - lm1)) : 0.0f;
                l_sum1 = simd8_sum(w1_lane);
            }

            float4 os0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            float4 os1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            {
                #pragma clang fp reassociate(off)
                uint s = 0u;
                for (; s + 3u < num_splits; s += 4u) {
                    const float wa0 = simd_shuffle(w0_lane, lane_base | s);
                    const float wa1 = simd_shuffle(w0_lane, lane_base | (s + 1u));
                    const float wa2 = simd_shuffle(w0_lane, lane_base | (s + 2u));
                    const float wa3 = simd_shuffle(w0_lane, lane_base | (s + 3u));
                    if (wa0 > 0.0f && wa1 > 0.0f && wa2 > 0.0f && wa3 > 0.0f) {
                        const uint4 a0 = Po16[(base0 + s) * 16u + d_grp * 2u];
                        const uint4 a1 = Po16[(base0 + s + 1u) * 16u + d_grp * 2u];
                        const uint4 a2 = Po16[(base0 + s + 2u) * 16u + d_grp * 2u];
                        const uint4 a3 = Po16[(base0 + s + 3u) * 16u + d_grp * 2u];
                        const uint4 b0 = Po16[(base0 + s) * 16u + d_grp * 2u + 1u];
                        const uint4 b1 = Po16[(base0 + s + 1u) * 16u + d_grp * 2u + 1u];
                        const uint4 b2 = Po16[(base0 + s + 2u) * 16u + d_grp * 2u + 1u];
                        const uint4 b3 = Po16[(base0 + s + 3u) * 16u + d_grp * 2u + 1u];
                        os0[0] = fma(float4(as_type<bfloat4>(a0.xy)), wa0, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a1.xy)), wa1, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a2.xy)), wa2, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a3.xy)), wa3, os0[0]);
                        os0[1] = fma(float4(as_type<bfloat4>(a0.zw)), wa0, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a1.zw)), wa1, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a2.zw)), wa2, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a3.zw)), wa3, os0[1]);
                        os0[2] = fma(float4(as_type<bfloat4>(b0.xy)), wa0, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b1.xy)), wa1, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b2.xy)), wa2, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b3.xy)), wa3, os0[2]);
                        os0[3] = fma(float4(as_type<bfloat4>(b0.zw)), wa0, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b1.zw)), wa1, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b2.zw)), wa2, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b3.zw)), wa3, os0[3]);
                    } else {
                        const float ws[4] = {wa0, wa1, wa2, wa3};
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            if (ws[u] > 0.0f) {
                                const uint4 p0 = Po16[(base0 + s + u) * 16u + d_grp * 2u];
                                const uint4 p1 = Po16[(base0 + s + u) * 16u + d_grp * 2u + 1u];
                                os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), ws[u], os0[0]);
                                os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), ws[u], os0[1]);
                                os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), ws[u], os0[2]);
                                os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), ws[u], os0[3]);
                            }
                        }
                    }
                    if (m_cnt == 2u) {
                        const float wb0 = simd_shuffle(w1_lane, lane_base | s);
                        const float wb1 = simd_shuffle(w1_lane, lane_base | (s + 1u));
                        const float wb2 = simd_shuffle(w1_lane, lane_base | (s + 2u));
                        const float wb3 = simd_shuffle(w1_lane, lane_base | (s + 3u));
                        if (wb0 > 0.0f && wb1 > 0.0f && wb2 > 0.0f && wb3 > 0.0f) {
                            const uint4 c0 = Po16[(base1 + s) * 16u + d_grp * 2u];
                            const uint4 c1 = Po16[(base1 + s + 1u) * 16u + d_grp * 2u];
                            const uint4 c2 = Po16[(base1 + s + 2u) * 16u + d_grp * 2u];
                            const uint4 c3 = Po16[(base1 + s + 3u) * 16u + d_grp * 2u];
                            const uint4 d0 = Po16[(base1 + s) * 16u + d_grp * 2u + 1u];
                            const uint4 d1 = Po16[(base1 + s + 1u) * 16u + d_grp * 2u + 1u];
                            const uint4 d2 = Po16[(base1 + s + 2u) * 16u + d_grp * 2u + 1u];
                            const uint4 d3 = Po16[(base1 + s + 3u) * 16u + d_grp * 2u + 1u];
                            os1[0] = fma(float4(as_type<bfloat4>(c0.xy)), wb0, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c1.xy)), wb1, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c2.xy)), wb2, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c3.xy)), wb3, os1[0]);
                            os1[1] = fma(float4(as_type<bfloat4>(c0.zw)), wb0, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c1.zw)), wb1, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c2.zw)), wb2, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c3.zw)), wb3, os1[1]);
                            os1[2] = fma(float4(as_type<bfloat4>(d0.xy)), wb0, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d1.xy)), wb1, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d2.xy)), wb2, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d3.xy)), wb3, os1[2]);
                            os1[3] = fma(float4(as_type<bfloat4>(d0.zw)), wb0, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d1.zw)), wb1, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d2.zw)), wb2, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d3.zw)), wb3, os1[3]);
                        } else {
                            const float ws[4] = {wb0, wb1, wb2, wb3};
                            #pragma unroll
                            for (uint u = 0u; u < 4u; ++u) {
                                if (ws[u] > 0.0f) {
                                    const uint4 q0v = Po16[(base1 + s + u) * 16u + d_grp * 2u];
                                    const uint4 q1v = Po16[(base1 + s + u) * 16u + d_grp * 2u + 1u];
                                    os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), ws[u], os1[0]);
                                    os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), ws[u], os1[1]);
                                    os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), ws[u], os1[2]);
                                    os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), ws[u], os1[3]);
                                }
                            }
                        }
                    }
                }
                for (; s < num_splits; ++s) {
                    const float wa = simd_shuffle(w0_lane, lane_base | s);
                    if (wa > 0.0f) {
                        const uint4 p0 = Po16[(base0 + s) * 16u + d_grp * 2u];
                        const uint4 p1 = Po16[(base0 + s) * 16u + d_grp * 2u + 1u];
                        os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), wa, os0[0]);
                        os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), wa, os0[1]);
                        os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), wa, os0[2]);
                        os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), wa, os0[3]);
                    }
                    if (m_cnt == 2u) {
                        const float wb = simd_shuffle(w1_lane, lane_base | s);
                        if (wb > 0.0f) {
                            const uint4 q0v = Po16[(base1 + s) * 16u + d_grp * 2u];
                            const uint4 q1v = Po16[(base1 + s) * 16u + d_grp * 2u + 1u];
                            os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), wb, os1[0]);
                            os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), wb, os1[1]);
                            os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), wb, os1[2]);
                            os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), wb, os1[3]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ac0[i] = os0[i]; ac1[i] = os1[i]; }
            l0 = l_sum0; l1 = l_sum1;
        } else {
            float m_max0 = -INFINITY;
            for (uint s = d_grp; s < num_splits; s += 8u) {
                const float2 ml = ML2[base0 + s];
                if (ml.y > 0.0f) m_max0 = max(m_max0, ml.x);
            }
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 4));
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 2));
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 1));
            float4 os0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            float l_sum0 = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint sb = 0u; sb < num_splits; sb += 8u) {
                    const uint s_l = sb + d_grp;
                    const float2 ml = (s_l < num_splits) ? ML2[base0 + s_l] : float2(-INFINITY, 0.0f);
                    const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max0)) : 0.0f;
                    l_sum0 += simd8_sum(w_l);
                    const uint lim = min(8u, num_splits - sb);
                    uint k = 0u;
                    for (; k + 3u < lim; k += 4u) {
                        const float wa0 = simd_shuffle(w_l, lane_base | k);
                        const float wa1 = simd_shuffle(w_l, lane_base | (k + 1u));
                        const float wa2 = simd_shuffle(w_l, lane_base | (k + 2u));
                        const float wa3 = simd_shuffle(w_l, lane_base | (k + 3u));
                        if (wa0 > 0.0f && wa1 > 0.0f && wa2 > 0.0f && wa3 > 0.0f) {
                            const uint4 a0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u];
                            const uint4 a1 = Po16[(base0 + sb + k + 1u) * 16u + d_grp * 2u];
                            const uint4 a2 = Po16[(base0 + sb + k + 2u) * 16u + d_grp * 2u];
                            const uint4 a3 = Po16[(base0 + sb + k + 3u) * 16u + d_grp * 2u];
                            const uint4 b0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u + 1u];
                            const uint4 b1 = Po16[(base0 + sb + k + 1u) * 16u + d_grp * 2u + 1u];
                            const uint4 b2 = Po16[(base0 + sb + k + 2u) * 16u + d_grp * 2u + 1u];
                            const uint4 b3 = Po16[(base0 + sb + k + 3u) * 16u + d_grp * 2u + 1u];
                            os0[0] = fma(float4(as_type<bfloat4>(a0.xy)), wa0, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a1.xy)), wa1, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a2.xy)), wa2, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a3.xy)), wa3, os0[0]);
                            os0[1] = fma(float4(as_type<bfloat4>(a0.zw)), wa0, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a1.zw)), wa1, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a2.zw)), wa2, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a3.zw)), wa3, os0[1]);
                            os0[2] = fma(float4(as_type<bfloat4>(b0.xy)), wa0, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b1.xy)), wa1, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b2.xy)), wa2, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b3.xy)), wa3, os0[2]);
                            os0[3] = fma(float4(as_type<bfloat4>(b0.zw)), wa0, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b1.zw)), wa1, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b2.zw)), wa2, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b3.zw)), wa3, os0[3]);
                        } else {
                            const float ws[4] = {wa0, wa1, wa2, wa3};
                            #pragma unroll
                            for (uint u = 0u; u < 4u; ++u) {
                                if (ws[u] > 0.0f) {
                                    const uint4 p0 = Po16[(base0 + sb + k + u) * 16u + d_grp * 2u];
                                    const uint4 p1 = Po16[(base0 + sb + k + u) * 16u + d_grp * 2u + 1u];
                                    os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), ws[u], os0[0]);
                                    os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), ws[u], os0[1]);
                                    os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), ws[u], os0[2]);
                                    os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), ws[u], os0[3]);
                                }
                            }
                        }
                    }
                    for (; k < lim; ++k) {
                        const float wk = simd_shuffle(w_l, lane_base | k);
                        if (wk > 0.0f) {
                            const uint4 p0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u];
                            const uint4 p1 = Po16[(base0 + sb + k) * 16u + d_grp * 2u + 1u];
                            os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), wk, os0[0]);
                            os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), wk, os0[1]);
                            os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), wk, os0[2]);
                            os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), wk, os0[3]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac0[i] = os0[i];
            l0 = l_sum0;
            if (m_cnt == 2u) {
                float m_max1 = -INFINITY;
                for (uint s = d_grp; s < num_splits; s += 8u) {
                    const float2 ml = ML2[base1 + s];
                    if (ml.y > 0.0f) m_max1 = max(m_max1, ml.x);
                }
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 4));
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 2));
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 1));
                float4 os1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
                float l_sum1 = 0.0f;
                {
                    #pragma clang fp reassociate(off)
                    for (uint sb = 0u; sb < num_splits; sb += 8u) {
                        const uint s_l = sb + d_grp;
                        const float2 ml = (s_l < num_splits) ? ML2[base1 + s_l] : float2(-INFINITY, 0.0f);
                        const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max1)) : 0.0f;
                        l_sum1 += simd8_sum(w_l);
                        const uint lim = min(8u, num_splits - sb);
                        uint k = 0u;
                        for (; k + 3u < lim; k += 4u) {
                            const float wb0 = simd_shuffle(w_l, lane_base | k);
                            const float wb1 = simd_shuffle(w_l, lane_base | (k + 1u));
                            const float wb2 = simd_shuffle(w_l, lane_base | (k + 2u));
                            const float wb3 = simd_shuffle(w_l, lane_base | (k + 3u));
                            if (wb0 > 0.0f && wb1 > 0.0f && wb2 > 0.0f && wb3 > 0.0f) {
                                const uint4 c0 = Po16[(base1 + sb + k) * 16u + d_grp * 2u];
                                const uint4 c1 = Po16[(base1 + sb + k + 1u) * 16u + d_grp * 2u];
                                const uint4 c2 = Po16[(base1 + sb + k + 2u) * 16u + d_grp * 2u];
                                const uint4 c3 = Po16[(base1 + sb + k + 3u) * 16u + d_grp * 2u];
                                const uint4 d0 = Po16[(base1 + sb + k) * 16u + d_grp * 2u + 1u];
                                const uint4 d1 = Po16[(base1 + sb + k + 1u) * 16u + d_grp * 2u + 1u];
                                const uint4 d2 = Po16[(base1 + sb + k + 2u) * 16u + d_grp * 2u + 1u];
                                const uint4 d3 = Po16[(base1 + sb + k + 3u) * 16u + d_grp * 2u + 1u];
                                os1[0] = fma(float4(as_type<bfloat4>(c0.xy)), wb0, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c1.xy)), wb1, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c2.xy)), wb2, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c3.xy)), wb3, os1[0]);
                                os1[1] = fma(float4(as_type<bfloat4>(c0.zw)), wb0, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c1.zw)), wb1, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c2.zw)), wb2, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c3.zw)), wb3, os1[1]);
                                os1[2] = fma(float4(as_type<bfloat4>(d0.xy)), wb0, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d1.xy)), wb1, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d2.xy)), wb2, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d3.xy)), wb3, os1[2]);
                                os1[3] = fma(float4(as_type<bfloat4>(d0.zw)), wb0, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d1.zw)), wb1, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d2.zw)), wb2, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d3.zw)), wb3, os1[3]);
                            } else {
                                const float ws[4] = {wb0, wb1, wb2, wb3};
                                #pragma unroll
                                for (uint u = 0u; u < 4u; ++u) {
                                    if (ws[u] > 0.0f) {
                                        const uint4 q0v = Po16[(base1 + sb + k + u) * 16u + d_grp * 2u];
                                        const uint4 q1v = Po16[(base1 + sb + k + u) * 16u + d_grp * 2u + 1u];
                                        os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), ws[u], os1[0]);
                                        os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), ws[u], os1[1]);
                                        os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), ws[u], os1[2]);
                                        os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), ws[u], os1[3]);
                                    }
                                }
                            }
                        }
                        for (; k < lim; ++k) {
                            const float wk = simd_shuffle(w_l, lane_base | k);
                            if (wk > 0.0f) {
                                const uint4 q0v = Po16[(base1 + sb + k) * 16u + d_grp * 2u];
                                const uint4 q1v = Po16[(base1 + sb + k) * 16u + d_grp * 2u + 1u];
                                os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), wk, os1[0]);
                                os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), wk, os1[1]);
                                os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), wk, os1[2]);
                                os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), wk, os1[3]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = os1[i];
                l1 = l_sum1;
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    const uint gs64_mode = p.u[9];
    const uint out_linear_bf16 = p.u[10];
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    const bool do_zero = (out_linear_bf16 == 0u && t16_row_base == 0u && gid.y == 0u && t16_tot >= 2u && t16_tot < padM);
    const uint grp = kvh * 8u + (tid >> 4);
    const uint grp64 = kvh * 32u + (tid >> 2);

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    device const float4 *G0 = (device const float4 *)Gate + uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O0 = (device bfloat4 *)x_t16 + uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 sig0 = 1.0f / (1.0f + exp2(-G0[i] * l2e));
        const bfloat4 ob0 = bfloat4((ac0[i] * inv_l0) * sig0);
        if (out_linear_bf16 != 0u) {
            O0[i] = ob0;
            if (out_linear_bf16 == 1u) part_s0 += (float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w));
        } else {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            if (t16_tot >= 2u && t16_tot <= 16u) {
                t16_k64_store_bf4_m16(x_t16, t16_row_base + gm0, col, 4096u, ob0);
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
                }
            }
            part_s0 += (float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w));
        }
    }
    if (out_linear_bf16 != 2u) {
        if (gs64_mode != 0u) {
            float g64_0 = part_s0;
            g64_0 += simd_shuffle_xor(g64_0, 2u);
            g64_0 += simd_shuffle_xor(g64_0, 1u);
            if ((tid & 3u) == 0u) {
                x_sum[uint64_t(gm0) * 64ull + uint64_t(grp64)] = g64_0;
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64ull + uint64_t(grp64)] = 0.0f;
                }
            }
        } else {
            const float g256_0 = simd16_sum(part_s0);
            if ((tid & 15u) == 0u) {
                x_sum[uint64_t(gm0) * 16ull + uint64_t(grp)] = g256_0;
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
                }
            }
        }
    }

    if (m_cnt == 2u) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device const float4 *G1 = (device const float4 *)Gate + uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
        device bfloat4 *O1 = (device bfloat4 *)x_t16 + uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
        float part_s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 sig1 = 1.0f / (1.0f + exp2(-G1[i] * l2e));
            const bfloat4 ob1 = bfloat4((ac1[i] * inv_l1) * sig1);
            if (out_linear_bf16 != 0u) {
                O1[i] = ob1;
                if (out_linear_bf16 == 1u) part_s1 += (float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w));
            } else {
                const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
                if (t16_tot >= 2u && t16_tot <= 16u) {
                    t16_k64_store_bf4_m16(x_t16, t16_row_base + gm1, col, 4096u, ob1);
                }
                part_s1 += (float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w));
            }
        }
        if (out_linear_bf16 != 2u) {
            if (gs64_mode != 0u) {
                float g64_1 = part_s1;
                g64_1 += simd_shuffle_xor(g64_1, 2u);
                g64_1 += simd_shuffle_xor(g64_1, 1u);
                if ((tid & 3u) == 0u) {
                    x_sum[uint64_t(gm1) * 64ull + uint64_t(grp64)] = g64_1;
                }
            } else {
                const float g256_1 = simd16_sum(part_s1);
                if ((tid & 15u) == 0u) {
                    x_sum[uint64_t(gm1) * 16ull + uint64_t(grp)] = g256_1;
                }
            }
        }
    }
}

// ============================================================================
// Climb 7: Hybrid GPU + Public CoreML ANE Prefill Kernels
// ============================================================================
// 1. Dedicated Post-Norm + Residual Add (+ optional ANE join / ANE X/8 write) + Next Pre-Norm.
//    Keeps hot decode mg_post_res_prenorm_f32 lean with 0 extra bindings/registers!
//    p.u[10] = ane_flags: bit 0 = join ane_y into v before sum_sq1 (isfinite guard);
//                         bit 1 = write half(yf * ane_in_scale) to ane_x [1, H, 1, S] (and zero tail M..S-1)
//    p.u[11] = ane_y_stride_h (S), p.u[12] = ane_x_stride_h (S),
//    p.u[13] = as_type<uint>(ane_out_scale), p.u[14] = as_type<uint>(ane_in_scale) (0 -> 0.125f)
kernel void mg_ane_post_res_prenorm_f32(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device bfloat       *x_t16     [[buffer(7)]],
    device const half   *ane_y     [[buffer(8)]],
    device half         *ane_x     [[buffer(9)]],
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
    const uint ane_flags = p.u[10];
    const uint ane_y_stride_h = p.u[11];
    const uint ane_x_stride_h = p.u[12];
    const float ane_out_scale = as_type<float>(p.u[13]);
    const float ane_in_scale = (p.u[14] != 0u) ? as_type<float>(p.u[14]) : 0.125f;
    const bool join_ane_y = (ane_flags & 1u) != 0u;
    const bool write_ane_x = (ane_flags & 2u) != 0u;
    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];
    threadgroup float sg_gsum[7][32];
    if (gid >= M) {
        if (write_ane_x && gid < ane_x_stride_h) {
            if (H == 6656u) {
                for (uint i = 0u; i < 6u; ++i) {
                    ane_x[uint64_t(i * 1024u + tid) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(0.0h);
                }
                if (tid < 512u) {
                    ane_x[uint64_t(6144u + tid) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(0.0h);
                }
            } else {
                for (uint d = tid; d < H; d += 1024u) {
                    ane_x[uint64_t(d) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(0.0h);
                }
            }
        }
        return;
    }

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        device float        *hr = h + r0;
        device const float  *xr = x_in + r0;
        device bfloat       *ob = out_bf16 + r0;
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        device bfloat       *tr = trace_buf +
            (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 6656u;

        float reg[7];
        float sum_sq1 = 0.0f;
        if (join_ane_y) {
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float v = xr[idx];
                const uint64_t a_off = uint64_t(idx) * uint64_t(ane_y_stride_h) + uint64_t(gid);
                const float av = float(ane_y[a_off]);
                if (isfinite(av)) v = fma(av, ane_out_scale, v);
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float v = xr[idx];
                const uint64_t a_off = uint64_t(idx) * uint64_t(ane_y_stride_h) + uint64_t(gid);
                const float av = float(ane_y[a_off]);
                if (isfinite(av)) v = fma(av, ane_out_scale, v);
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        } else {
            for (uint i = 0u; i < 6u; ++i) {
                const float v = xr[i * 1024u + tid];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const float v = xr[6144u + tid];
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        }

        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 32u; ++k) tot1 += sg_buf1[k];
        const float inv1 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);

        float sum_sq2 = 0.0f;
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx = i * 1024u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[i] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[i] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (tid < 512u) {
            const uint idx = 6144u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[6] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[6] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }

        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot2 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 32u; ++k) tot2 += sg_buf2[k];
            const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);

            const bool emit_t16 = (M <= 8u);
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float w2 = float(w_next[idx]);
                if (centered2 != 0u) w2 += 1.0f;
                const float yf = reg[i] * inv2 * w2;
                const bfloat ov = bfloat(yf);
                ob[idx] = ov;
                if (write_ane_x) {
                    ane_x[uint64_t(idx) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(yf * ane_in_scale);
                }
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                    if (gid == 0u && M < 8u) {
                        for (uint zr = M; zr < 8u; ++zr) {
                            x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                        }
                    }
                }
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
            float ov6_f = 0.0f;
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float w2 = float(w_next[idx]);
                if (centered2 != 0u) w2 += 1.0f;
                const float yf = reg[6] * inv2 * w2;
                const bfloat ov = bfloat(yf);
                ob[idx] = ov;
                if (write_ane_x) {
                    ane_x[uint64_t(idx) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(yf * ane_in_scale);
                }
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                    if (gid == 0u && M < 8u) {
                        for (uint zr = M; zr < 8u; ++zr) {
                            x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                        }
                    }
                }
                ov6_f = float(ov);
            }
            const float gs6 = simd_sum(ov6_f);
            if (simd_lane == 0u) sg_gsum[6][simd_id] = gs6;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 3;
                x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                    ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                     (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                    ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                     (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
                if (emit_t16 && gid == 0u && M < 8u) {
                    for (uint zr = M; zr < 8u; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                }
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        const uint64_t t_base = uint64_t(trace_row_off + gid) * uint64_t(5u * H) + tr_slot_safe * uint64_t(H);
        float sum_sq1 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            float v = x_in[row_off + d];
            if (join_ane_y) {
                const uint64_t a_off = uint64_t(d) * uint64_t(ane_y_stride_h) + uint64_t(gid);
                const float av = float(ane_y[a_off]);
                if (isfinite(av)) v = fma(av, ane_out_scale, v);
            }
            sum_sq1 = fma(v, v, sum_sq1);
        }
        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 32u; ++k) tot1 += sg_buf1[k];
        const float inv1 = rsqrt(tot1 / float(H) + eps1);

        float sum_sq2 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            float v = x_in[row_off + d];
            if (join_ane_y) {
                const uint64_t a_off = uint64_t(d) * uint64_t(ane_y_stride_h) + uint64_t(gid);
                const float av = float(ane_y[a_off]);
                if (isfinite(av)) v = fma(av, ane_out_scale, v);
            }
            const float wt1 = (centered1 != 0u) ? (1.0f + float(w_post[d])) : float(w_post[d]);
            const float hn = h[row_off + d] + v * inv1 * wt1;
            h[row_off + d] = hn;
            if (trace_slot < 5u) trace_buf[t_base + d] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[uint64_t(trace_row_off + gid) * uint64_t(5u * H) + uint64_t(ts) * uint64_t(H) + d] = bfloat(hn);
                    }
                }
            }
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot2 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 32u; ++k) tot2 += sg_buf2[k];
            const float inv2 = rsqrt(tot2 / float(H) + eps2);
            for (uint d = tid; d < H; d += 1024u) {
                const float wt2 = (centered2 != 0u) ? (1.0f + float(w_next[d])) : float(w_next[d]);
                const float yf = h[row_off + d] * inv2 * wt2;
                const bfloat ov = bfloat(yf);
                out_bf16[row_off + d] = ov;
                if (write_ane_x) {
                    ane_x[uint64_t(d) * uint64_t(ane_x_stride_h) + uint64_t(gid)] = half(yf * ane_in_scale);
                }
            }
        }
    }
}

// 2. Repack trailing output rows [row_start .. row_start + F_ane) of wp_tiled Q4 (gate_proj / up_proj)
//    directly from Private MGLinearDesc { wp, wso } into Shared W_i8 [F_ane, H] + S_f16 [F_ane].
//    Exact dequant: w = fma(so.x, float(q4), so.y). grid = (F_ane, 1, 1), tpg = (256, 1, 1)
kernel void mg_ane_repack_q4_w8_rows(
    device const MGLinearDesc *descs [[buffer(0)]],
    device char               *W_i8  [[buffer(1)]],
    device half               *S_f16 [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint gid                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint desc_idx = p.u[0];
    const uint row_start = p.u[1];
    const uint F_ane = p.u[2];
    const uint H = p.u[3];
    if (gid >= F_ane) return;

    const MGLinearDesc d = descs[desc_idx];
    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    device const uint *wp32 = (device const uint *)d.wp;
    device const uint *wso32 = reinterpret_cast<device const uint *>(d.wso);
    const uint G = H >> 8;
    const uint row = row_start + gid;
    const uint nt = row >> 5;
    const uint r = row & 31u;
    const uint w_idx = tid >> 3;
    const uint shift = (tid & 7u) << 2;
    const uint sub_s = tid >> 6;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    float mx = 0.0f;
    if (is_int8) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const char q8 = as_type<char>(d.wp[tidx * 8192ull + uint64_t(r) * 256ull + uint64_t(tid)]);
            const float2 so = mg_unpack_bf16_sc_mid(wso32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q8), so.y);
            mx = max(mx, fabs(w));
        }
    } else if (is_gs64) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            mx = max(mx, fabs(w));
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            mx = max(mx, fabs(w));
        }
    }

    threadgroup float sg_max[8];
    const float sm = simd_max(mx);
    if (simd_lane == 0u) sg_max[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_abs = sg_max[0];
    #pragma unroll
    for (uint k = 1u; k < 8u; ++k) max_abs = max(max_abs, sg_max[k]);

    const half s_h = half(max_abs / 127.0f);
    const float s_f = float(s_h);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
    if (tid == 0u) S_f16[gid] = s_h;

    device char *dst_row = W_i8 + uint64_t(gid) * uint64_t(H);
    if (is_int8) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const char q8 = as_type<char>(d.wp[tidx * 8192ull + uint64_t(r) * 256ull + uint64_t(tid)]);
            const float2 so = mg_unpack_bf16_sc_mid(wso32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q8), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(g) << 8) + uint64_t(tid)] = char(q);
        }
    } else if (is_gs64) {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(g) << 8) + uint64_t(tid)] = char(q);
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            const uint64_t tidx = nt_g + uint64_t(g);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(g) << 8) + uint64_t(tid)] = char(q);
        }
    }
}

// 3. Repack trailing input cols [col_start .. col_start + F_ane) of wp_tiled Q4 (down_proj)
//    directly from Private MGLinearDesc { wp, wso } into Shared W_i8 [H, F_ane] + S_f16 [H].
//    Exact dequant: w = fma(so.x, float(q4), so.y). grid = (H, 1, 1), tpg = (256, 1, 1)
kernel void mg_ane_repack_q4_w8_cols(
    device const MGLinearDesc *descs [[buffer(0)]],
    device char               *W_i8  [[buffer(1)]],
    device half               *S_f16 [[buffer(2)]],
    constant MGParams         &p     [[buffer(11)]],
    uint gid                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint desc_idx = p.u[0];
    const uint col_start = p.u[1];
    const uint F_ane = p.u[2];
    const uint K_full = p.u[3];
    const uint H = p.u[4];
    if (gid >= H) return;

    const MGLinearDesc d = descs[desc_idx];
    const bool is_int8 = (d.flags & 2ull) != 0ull;
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    device const uint *wp32 = (device const uint *)d.wp;
    device const uint *wso32 = reinterpret_cast<device const uint *>(d.wso);
    const uint G_full = K_full >> 8;
    const uint g_start = col_start >> 8;
    const uint G_ane = F_ane >> 8;
    const uint nt = gid >> 5;
    const uint r = gid & 31u;
    const uint w_idx = tid >> 3;
    const uint shift = (tid & 7u) << 2;
    const uint sub_s = tid >> 6;
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G_full);

    float mx = 0.0f;
    if (is_int8) {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const char q8 = as_type<char>(d.wp[tidx * 8192ull + uint64_t(r) * 256ull + uint64_t(tid)]);
            const float2 so = mg_unpack_bf16_sc_mid(wso32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q8), so.y);
            mx = max(mx, fabs(w));
        }
    } else if (is_gs64) {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            mx = max(mx, fabs(w));
        }
    } else {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            mx = max(mx, fabs(w));
        }
    }

    threadgroup float sg_max[8];
    const float sm = simd_max(mx);
    if (simd_lane == 0u) sg_max[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_abs = sg_max[0];
    #pragma unroll
    for (uint k = 1u; k < 8u; ++k) max_abs = max(max_abs, sg_max[k]);

    const half s_h = half(max_abs / 127.0f);
    const float s_f = float(s_h);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
    if (tid == 0u) S_f16[gid] = s_h;

    device char *dst_row = W_i8 + uint64_t(gid) * uint64_t(F_ane);
    if (is_int8) {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const char q8 = as_type<char>(d.wp[tidx * 8192ull + uint64_t(r) * 256ull + uint64_t(tid)]);
            const float2 so = mg_unpack_bf16_sc_mid(wso32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q8), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(ga) << 8) + uint64_t(tid)] = char(q);
        }
    } else if (is_gs64) {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(ga) << 8) + uint64_t(tid)] = char(q);
        }
    } else {
        for (uint ga = 0u; ga < G_ane; ++ga) {
            const uint64_t tidx = nt_g + uint64_t(g_start + ga);
            const uint packed = wp32[tidx * 1024ull + uint64_t(r) * 32ull + uint64_t(w_idx)];
            const uint q4 = (packed >> shift) & 15u;
            const float2 so = float2(d.wso[tidx * 32ull + uint64_t(r)]);
            const float w = fma(so.x, float(q4), so.y);
            const int q = int(clamp(rint(w * inv_s), -127.0f, 127.0f));
            dst_row[(uint64_t(ga) << 8) + uint64_t(tid)] = char(q);
        }
    }
}

// ============================================================================
// 26. Climb 13B: Runtime-Agnostic E-Sorted Candidate Selector Latent Compaction
//     Computes exact E[r] = ||P[r,:]||_2 * rms(A[:,r]) * rms(B[:,r]) on GPU,
//     sorts r in 0..255 descending, and compacts P/A/B into tight BF16 or INT8 buffers.
// ============================================================================
kernel void mg_selector_energy_part(
    device const bfloat *A      [[buffer(0)]],
    device const bfloat *B      [[buffer(1)]],
    device float        *part_a [[buffer(2)]],
    device float        *part_b [[buffer(3)]],
    constant MGParams   &p      [[buffer(11)]],
    uint gid                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    const uint V = p.u[0];
    const uint n_chunks = p.u[1];
    if (gid >= n_chunks || tid >= 256u) return;

    const uint chunk = (V + n_chunks - 1u) / n_chunks;
    const uint v0 = min(gid * chunk, V);
    const uint v1 = min(v0 + chunk, V);
    float sa = 0.0f;
    float sb = 0.0f;
    for (uint v = v0; v < v1; ++v) {
        const uint64_t off = (uint64_t(v) << 8) + uint64_t(tid);
        const float va = float(A[off]);
        const float vb = float(B[off]);
        sa = fma(va, va, sa);
        sb = fma(vb, vb, sb);
    }
    const uint64_t po = (uint64_t(gid) << 8) + uint64_t(tid);
    part_a[po] = sa;
    part_b[po] = sb;
}

kernel void mg_selector_energy_rank(
    device const bfloat *P        [[buffer(0)]],
    device const float  *part_a   [[buffer(1)]],
    device const float  *part_b   [[buffer(2)]],
    device uint         *rank_out [[buffer(3)]],
    constant MGParams   &p        [[buffer(11)]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint V = p.u[0];
    const uint H = p.u[1];
    const uint n_chunks = p.u[2];
    if (tid >= 256u) return;

    device const bfloat4 *P4 = (device const bfloat4 *)P + uint64_t(tid) * uint64_t(H >> 2);
    float sp = 0.0f;
    for (uint k4 = 0u; k4 < (H >> 2); ++k4) {
        const float4 v = float4(P4[k4]);
        sp = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sp))));
    }
    float sa = 0.0f;
    float sb = 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        const uint64_t po = (uint64_t(c) << 8) + uint64_t(tid);
        sa += part_a[po];
        sb += part_b[po];
    }
    const float inv_v = 1.0f / float(V);
    const float energy = sqrt(sp) * sqrt(sa * inv_v) * sqrt(sb * inv_v);

    threadgroup float tg_e[256];
    threadgroup uint  tg_i[256];
    tg_e[tid] = energy;
    tg_i[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0u);
                const float ea = tg_e[tid];
                const float eb = tg_e[ixj];
                const uint  ia = tg_i[tid];
                const uint  ib = tg_i[ixj];
                const bool a_gt_b = (ea > eb) || (ea == eb && ia < ib);
                const bool do_swap = desc ? (!a_gt_b) : a_gt_b;
                if (do_swap) {
                    tg_e[tid] = eb; tg_e[ixj] = ea;
                    tg_i[tid] = ib; tg_i[ixj] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    rank_out[tid] = tg_i[tid];
}

// mode=0: compact P [256, H] -> [R, H] BF16 (grid=(R,1,1), tpg=256)
// mode=1: compact codebook [V, 256] -> [V, R] BF16 (grid=(ceilDiv(V,4),1,1), tpg=256)
// mode=2: compact+quantize codebook [V, 256] -> [V, R] int8 + [V] half scale (grid=(V,1,1), tpg=256)
kernel void mg_compact_selector_latents(
    device const bfloat *src      [[buffer(0)]],
    device uchar        *dst      [[buffer(1)]],
    device const uint   *rank_idx [[buffer(2)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint mode = p.u[0];
    const uint R = p.u[1];
    const uint dim = p.u[2]; // H for mode=0, V for mode=1/2

    if (mode == 0u) {
        if (gid >= R) return;
        const uint r_old = rank_idx[gid];
        const uint h4 = dim >> 2;
        device const bfloat4 *s4 = (device const bfloat4 *)src + uint64_t(r_old) * uint64_t(h4);
        device bfloat4 *d4 = (device bfloat4 *)dst + uint64_t(gid) * uint64_t(h4);
        for (uint k = tid; k < h4; k += 256u) d4[k] = s4[k];
        return;
    }

    threadgroup uint tg_r[256];
    if (tid < R) tg_r[tid] = rank_idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (mode == 1u) {
        const uint v0 = gid * 4u;
        device bfloat *dst_bf = (device bfloat *)dst;
        for (uint w = 0u; w < 4u; ++w) {
            const uint v = v0 + w;
            if (v >= dim) break;
            if (tid < R) {
                dst_bf[uint64_t(v) * uint64_t(R) + uint64_t(tid)] =
                    src[(uint64_t(v) << 8) + uint64_t(tg_r[tid])];
            }
        }
        return;
    }

    // mode == 2: symmetric per-row INT8 + half scale
    if (gid >= dim) return;
    const float val = (tid < R) ? float(src[(uint64_t(gid) << 8) + uint64_t(tg_r[tid])]) : 0.0f;
    threadgroup float sg_m[8];
    const float sm = simd_max(fabs(val));
    if (simd_lane == 0u) sg_m[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = sg_m[0];
    #pragma unroll
    for (uint k = 1u; k < 8u; ++k) mx = max(mx, sg_m[k]);
    const half sc_h = half(mx * (1.0f / 127.0f));
    const float sc_f = float(sc_h);
    const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (tid < R) {
        device char *dst_i8 = (device char *)dst;
        dst_i8[uint64_t(gid) * uint64_t(R) + uint64_t(tid)] = char(int(clamp(rint(val * inv_s), -127.0f, 127.0f)));
    }
    if (tid == 0u) {
        device half *dst_sc = (device half *)(dst + uint64_t(dim) * uint64_t(R));
        dst_sc[gid] = sc_h;
    }
}

// ============================================================================
// Climb 14: Runtime Layer Activation Telemetry (Opt-in --dump-layer-stats)
//   mode == 0: 1 TG (256 threads) reduces all M rows of (h_in, h_mid, h_out)
//              deterministically (0 atomics) into stats[slot * 16 + 0..10].
//   mode == 1: finalize n_slots float accumulators -> int64_t fixed-point (x1e6)
//              in out_i64[slot * 16 + 0..13] for exact Firelang JSON output.
// ============================================================================
inline int64_t mg_stats_to_i64_1e6(float v) {
    if (!isfinite(v)) return 0ll;
    const float sc = clamp(v * 1000000.0f, -9.0e15f, 9.0e15f);
    return int64_t(rint(sc));
}

kernel void mg_layer_act_stats(
    device const float *h_in     [[buffer(0)]],
    device const float *h_mid    [[buffer(1)]],
    device const float *h_out    [[buffer(2)]],
    device float       *stats    [[buffer(3)]],
    device int64_t     *out_i64  [[buffer(4)]],
    constant MGParams  &p        [[buffer(11)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint mode = p.u[3];
    if (mode == 1u) {
        const uint n_slots = p.u[0];
        for (uint s = tid; s < n_slots; s += 256u) {
            const uint64_t sb = uint64_t(s) * 16ull;
            device int64_t *dst = out_i64 + sb;
            const float cnt = stats[sb + 0u];
            if (!(cnt > 0.0f) || !isfinite(cnt)) {
                for (uint k = 0u; k < 16u; ++k) dst[k] = 0ll;
                const float nf = stats[sb + 11u];
                if (isfinite(nf) && nf > 0.0f) dst[14] = int64_t(rint(nf));
            } else {
                const float inv_c = 1.0f / cnt;
                const float s_ni = stats[sb + 1u];
                const float s_nm = stats[sb + 2u];
                const float s_no = stats[sb + 3u];
                const float s_da = stats[sb + 4u];
                const float s_df = stats[sb + 5u];
                const float s_dt = stats[sb + 6u];
                const float m_ca = stats[sb + 7u] * inv_c;
                const float m_cf = stats[sb + 8u] * inv_c;
                const float m_ct = stats[sb + 9u] * inv_c;
                const float m_ang = stats[sb + 10u] * inv_c;
                const float bi_a = 1.0f - m_ca;
                const float bi_f = 1.0f - m_cf;
                const float bi_t = 1.0f - m_ct;
                const float rel_a = (s_ni > 1e-12f) ? (s_da / s_ni) : 0.0f;
                const float rel_f = (s_nm > 1e-12f) ? (s_df / s_nm) : 0.0f;
                const float rel_t = (s_ni > 1e-12f) ? (s_dt / s_ni) : 0.0f;
                const float nf = stats[sb + 11u];
                dst[0]  = int64_t(rint(cnt));
                dst[1]  = mg_stats_to_i64_1e6(bi_a);
                dst[2]  = mg_stats_to_i64_1e6(bi_f);
                dst[3]  = mg_stats_to_i64_1e6(bi_t);
                dst[4]  = mg_stats_to_i64_1e6(rel_a);
                dst[5]  = mg_stats_to_i64_1e6(rel_f);
                dst[6]  = mg_stats_to_i64_1e6(rel_t);
                dst[7]  = mg_stats_to_i64_1e6(m_ang);
                dst[8]  = mg_stats_to_i64_1e6(s_ni * inv_c);
                dst[9]  = mg_stats_to_i64_1e6(s_nm * inv_c);
                dst[10] = mg_stats_to_i64_1e6(s_no * inv_c);
                dst[11] = mg_stats_to_i64_1e6(m_ca);
                dst[12] = mg_stats_to_i64_1e6(m_cf);
                dst[13] = mg_stats_to_i64_1e6(m_ct);
                dst[14] = (isfinite(nf) && nf > 0.0f) ? int64_t(rint(nf)) : 0ll;
                dst[15] = 0ll;
            }
        }
        return;
    }

    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint slot = p.u[2];
    threadgroup float sg_red[9][8];
    float acc[10];
    for (uint k = 0u; k < 10u; ++k) acc[k] = 0.0f;
    float valid_rows = 0.0f;
    float nonfinite_rows = 0.0f;

    for (uint r = 0u; r < M; ++r) {
        const uint64_t row_off = uint64_t(r) * uint64_t(H);
        float n2_in = 0.0f, n2_mid = 0.0f, n2_out = 0.0f;
        float d2_attn = 0.0f, d2_ffn = 0.0f, d2_tot = 0.0f;
        float dot_attn = 0.0f, dot_ffn = 0.0f, dot_tot = 0.0f;

        for (uint d = tid; d < H; d += 256u) {
            const float a = h_in[row_off + d];
            const float b = h_mid[row_off + d];
            const float c = h_out[row_off + d];
            const float da = b - a;
            const float df = c - b;
            const float dt = c - a;
            n2_in    = fma(a, a, n2_in);
            n2_mid   = fma(b, b, n2_mid);
            n2_out   = fma(c, c, n2_out);
            d2_attn  = fma(da, da, d2_attn);
            d2_ffn   = fma(df, df, d2_ffn);
            d2_tot   = fma(dt, dt, d2_tot);
            dot_attn = fma(a, b, dot_attn);
            dot_ffn  = fma(b, c, dot_ffn);
            dot_tot  = fma(a, c, dot_tot);
        }

        const float r0 = simd_sum(n2_in);
        const float r1 = simd_sum(n2_mid);
        const float r2 = simd_sum(n2_out);
        const float r3 = simd_sum(d2_attn);
        const float r4 = simd_sum(d2_ffn);
        const float r5 = simd_sum(d2_tot);
        const float r6 = simd_sum(dot_attn);
        const float r7 = simd_sum(dot_ffn);
        const float r8 = simd_sum(dot_tot);
        if (simd_lane == 0u) {
            sg_red[0][simd_id] = r0;
            sg_red[1][simd_id] = r1;
            sg_red[2][simd_id] = r2;
            sg_red[3][simd_id] = r3;
            sg_red[4][simd_id] = r4;
            sg_red[5][simd_id] = r5;
            sg_red[6][simd_id] = r6;
            sg_red[7][simd_id] = r7;
            sg_red[8][simd_id] = r8;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float t[9];
            #pragma unroll
            for (uint k = 0u; k < 9u; ++k) {
                t[k] = ((sg_red[k][0] + sg_red[k][1]) + (sg_red[k][2] + sg_red[k][3])) +
                       ((sg_red[k][4] + sg_red[k][5]) + (sg_red[k][6] + sg_red[k][7]));
            }
            const float ni = sqrt(max(t[0], 0.0f));
            const float nm = sqrt(max(t[1], 0.0f));
            const float no = sqrt(max(t[2], 0.0f));
            const float da = sqrt(max(t[3], 0.0f));
            const float df = sqrt(max(t[4], 0.0f));
            const float dt = sqrt(max(t[5], 0.0f));
            const bool fin = isfinite(ni) && isfinite(nm) && isfinite(no) &&
                             isfinite(da) && isfinite(df) && isfinite(dt) &&
                             isfinite(t[6]) && isfinite(t[7]) && isfinite(t[8]);
            if (!fin) {
                nonfinite_rows += 1.0f;
            } else {
                const bool zi = (ni <= 1e-12f);
                const bool zm = (nm <= 1e-12f);
                const bool zo = (no <= 1e-12f);
                const float ca = (!zi && !zm) ? clamp(t[6] / (ni * nm), -1.0f, 1.0f) : ((zi && zm) ? 1.0f : 0.0f);
                const float cf = (!zm && !zo) ? clamp(t[7] / (nm * no), -1.0f, 1.0f) : ((zm && zo) ? 1.0f : 0.0f);
                const float ct = (!zi && !zo) ? clamp(t[8] / (ni * no), -1.0f, 1.0f) : ((zi && zo) ? 1.0f : 0.0f);
                const float ang = acos(ct) * 0.3183098861837907f;
                valid_rows += 1.0f;
                acc[0] += ni;
                acc[1] += nm;
                acc[2] += no;
                acc[3] += da;
                acc[4] += df;
                acc[5] += dt;
                acc[6] += ca;
                acc[7] += cf;
                acc[8] += ct;
                acc[9] += ang;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && M > 0u) {
        const uint64_t sb = uint64_t(slot) * 16ull;
        stats[sb + 0u] += valid_rows;
        for (uint k = 0u; k < 10u; ++k) {
            stats[sb + 1u + k] += acc[k];
        }
        stats[sb + 11u] += nonfinite_rows;
    }
}

// ============================================================================
// 20. Climb 15: Loop-Adapter Skip-Blend & Low-Rank LoRA Kernels
// ============================================================================
// h[m, c] <- h[m, c] + float(alpha[c]) * (h_anchor[m, c] - h[m, c])
// grid = (ceilDiv(H, 256), M, 1), tpg = (256, 1, 1)
kernel void mg_loop_skip_blend_f32(
    device float        *h        [[buffer(0)]],
    device const float  *h_anchor [[buffer(1)]],
    device const bfloat *alpha    [[buffer(2)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint m = gid.y;
    const uint c = gid.x * 256u + tid;
    if (m >= M || c >= H) return;
    const uint64_t idx = uint64_t(m) * uint64_t(H) + uint64_t(c);
    const float hv = h[idx];
    const float ha = h_anchor[idx];
    const float a = float(alpha[c]);
    h[idx] = fma(a, ha - hv, hv);
}

// LoRA down projection: Z[m, r] = dot(X[m], A[r]) (mode=0) or SwiGLU(dot(X[m], A[r]), dot(X[m], A[R_z+r])) (mode=1)
// 1 SIMDgroup (32 lanes) per (m, r), 4 SGs/TG (tpg=128). grid = (ceilDiv(R_z, 4), M, 1).
kernel void mg_lora_down_f32(
    device const void   *X [[buffer(0)]],
    device const bfloat *A [[buffer(1)]],
    device float        *Z [[buffer(2)]],
    constant MGParams   &p [[buffer(11)]],
    uint2 gid              [[threadgroup_position_in_grid]],
    uint simd_lane         [[thread_index_in_simdgroup]],
    uint simd_id           [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint R_z = p.u[2];
    const uint mode = p.u[3];
    const uint x_f16_div8 = p.u[4];
    const uint r = gid.x * 4u + simd_id;
    const uint m = gid.y;
    if (r >= R_z || m >= M) return;

    const uint64_t x_row = uint64_t(m) * uint64_t(K);
    const uint64_t a0_row = uint64_t(r) * uint64_t(K);
    const uint64_t a1_row = uint64_t(R_z + r) * uint64_t(K);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((K & 3u) == 0u) {
        const uint k4 = K >> 2;
        device const bfloat4 *ag4 = reinterpret_cast<device const bfloat4 *>(A + a0_row);
        device const bfloat4 *au4 = reinterpret_cast<device const bfloat4 *>(A + a1_row);
        if (x_f16_div8 != 0u) {
            device const half4 *xh4 = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(X) + x_row);
            for (uint i = simd_lane; i < k4; i += 32u) {
                const float4 xv = float4(xh4[i]) * 8.0f;
                acc_g += dot(xv, float4(ag4[i]));
                if (mode != 0u) acc_u += dot(xv, float4(au4[i]));
            }
        } else {
            device const bfloat4 *xbf4 = reinterpret_cast<device const bfloat4 *>(reinterpret_cast<device const bfloat *>(X) + x_row);
            for (uint i = simd_lane; i < k4; i += 32u) {
                const float4 xv = float4(xbf4[i]);
                acc_g += dot(xv, float4(ag4[i]));
                if (mode != 0u) acc_u += dot(xv, float4(au4[i]));
            }
        }
    } else {
        device const bfloat *ag = A + a0_row;
        device const bfloat *au = A + a1_row;
        if (x_f16_div8 != 0u) {
            device const half *xh = reinterpret_cast<device const half *>(X) + x_row;
            for (uint i = simd_lane; i < K; i += 32u) {
                const float xv = float(xh[i]) * 8.0f;
                acc_g = fma(xv, float(ag[i]), acc_g);
                if (mode != 0u) acc_u = fma(xv, float(au[i]), acc_u);
            }
        } else {
            device const bfloat *xbf = reinterpret_cast<device const bfloat *>(X) + x_row;
            for (uint i = simd_lane; i < K; i += 32u) {
                const float xv = float(xbf[i]);
                acc_g = fma(xv, float(ag[i]), acc_g);
                if (mode != 0u) acc_u = fma(xv, float(au[i]), acc_u);
            }
        }
    }

    const float g = simd_sum(acc_g);
    const float u = (mode != 0u) ? simd_sum(acc_u) : 0.0f;
    if (simd_lane == 0u) {
        const float out_v = (mode != 0u) ? ((g / (1.0f + exp(-g))) * u) : g;
        Z[uint64_t(m) * uint64_t(R_z) + uint64_t(r)] = out_v;
    }
}

// LoRA up projection + add: Y[m, n] += dot(Z[m], B[n])
// 1 SIMDgroup (32 lanes) per (m, n), 8 SGs/TG (tpg=256), Z[m] staged in threadgroup memory.
// grid = (ceilDiv(N_tot, 8), M, 1), tpg = (256, 1, 1)
kernel void mg_lora_up_add_f32(
    device const float  *Z  [[buffer(0)]],
    device const bfloat *B  [[buffer(1)]],
    device float        *Y0 [[buffer(2)]],
    device float        *Y1 [[buffer(3)]],
    device float        *Y2 [[buffer(4)]],
    device float        *Y3 [[buffer(5)]],
    constant MGParams   &p  [[buffer(11)]],
    uint2 gid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint simd_lane          [[thread_index_in_simdgroup]],
    uint simd_id            [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N_tot = p.u[1];
    const uint R_z = p.u[2];
    const uint split_qkvg = p.u[3];
    const uint m = gid.y;
    const uint n = gid.x * 8u + simd_id;
    if (m >= M) return;

    threadgroup float sZ[256];
    const uint64_t z_row = uint64_t(m) * uint64_t(R_z);
    for (uint r = tid; r < R_z && r < 256u; r += 256u) {
        sZ[r] = Z[z_row + uint64_t(r)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n >= N_tot) return;
    device const bfloat *b_row = B + uint64_t(n) * uint64_t(R_z);
    float acc = 0.0f;
    for (uint r = simd_lane; r < R_z; r += 32u) {
        const float zv = (r < 256u) ? sZ[r] : Z[z_row + uint64_t(r)];
        acc = fma(zv, float(b_row[r]), acc);
    }
    const float val = simd_sum(acc);
    if (simd_lane == 0u) {
        if (split_qkvg == 0u) {
            Y0[uint64_t(m) * uint64_t(N_tot) + uint64_t(n)] += val;
        } else if (n < 4096u) {
            Y0[uint64_t(m) * 4096ull + uint64_t(n)] += val;
        } else if (n < 4352u) {
            Y1[uint64_t(m) * 256ull + uint64_t(n - 4096u)] += val;
        } else if (n < 4608u) {
            Y2[uint64_t(m) * 256ull + uint64_t(n - 4352u)] += val;
        } else {
            Y3[uint64_t(m) * 4096ull + uint64_t(n - 4608u)] += val;
        }
    }
}

// ============================================================================
// 27. Lossless T > 0 GPU Sampling (AR + DFlash2 Optimal-Coupling Rejection)
// ============================================================================
inline float mg_u01_splitmix(uint64_t seed, uint64_t step, uint64_t stream) {
    uint64_t z = seed + (step * 0x9e3779b97f4a7c15ull) + (stream * 0xbf58476d1ce4e5b9ull) + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return float(z >> 40) * (1.0f / 16777216.0f);
}

inline float mg_tg_reduce_max(float v, uint lid, uint simd, uint lane, threadgroup float *sm) {
    v = simd_max(v);
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float x = (lane < 8u) ? sm[lane] : -INFINITY;
        x = simd_max(x);
        if (lane == 0u) sm[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    (void)lid;
    const float result = sm[0];
    // All SIMD groups must consume the result before scratch is reused.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

inline float mg_tg_reduce_sum(float v, uint lid, uint simd, uint lane, threadgroup float *sm) {
    v = simd_sum(v);
    if (lane == 0u) sm[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float x = (lane < 8u) ? sm[lane] : 0.0f;
        x = simd_sum(x);
        if (lane == 0u) sm[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    (void)lid;
    const float result = sm[0];
    // All SIMD groups must consume the result before scratch is reused.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

inline void mg_row_dist_stats(
    device const float *row, uint V, float inv_temp, float top_p,
    uint lid, uint simd, uint lane, threadgroup float *sm,
    thread float &out_mx, thread float &out_inv_se, thread float &out_tau, thread float &out_knorm)
{
    float lmx = -INFINITY;
    for (uint i = lid; i < V; i += 256u) {
        const float v = row[i] * inv_temp;
        if (isfinite(v)) lmx = max(lmx, v);
    }
    const float mx = mg_tg_reduce_max(lmx, lid, simd, lane, sm);

    float lse = 0.0f;
    for (uint i = lid; i < V; i += 256u) {
        const float v = row[i] * inv_temp;
        if (isfinite(v)) lse += metal::precise::exp(v - mx);
    }
    const float se = mg_tg_reduce_sum(lse, lid, simd, lane, sm);
    const float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;

    float tau = 0.0f;
    float knorm = 1.0f;
    if (top_p > 0.0f && top_p < 1.0f && inv_se > 0.0f) {
        float lo = 0.0f, hi = inv_se;
        for (uint it = 0u; it < 20u; ++it) {
            const float mid = 0.5f * (lo + hi);
            float ms = 0.0f;
            for (uint i = lid; i < V; i += 256u) {
                const float v = row[i] * inv_temp;
                if (isfinite(v)) {
                    const float pr = metal::precise::exp(v - mx) * inv_se;
                    if (pr >= mid) ms += pr;
                }
            }
            const float tot = mg_tg_reduce_sum(ms, lid, simd, lane, sm);
            if (tot >= top_p) lo = mid; else hi = mid;
        }
        tau = lo;
        float ks = 0.0f;
        for (uint i = lid; i < V; i += 256u) {
            const float v = row[i] * inv_temp;
            if (isfinite(v)) {
                const float pr = metal::precise::exp(v - mx) * inv_se;
                if (pr >= tau) ks += pr;
            }
        }
        const float kt = mg_tg_reduce_sum(ks, lid, simd, lane, sm);
        if (kt > 0.0f) knorm = 1.0f / kt; else tau = 0.0f;
    }
    out_mx = mx; out_inv_se = inv_se; out_tau = tau; out_knorm = knorm;
}

inline uint mg_row_sample_cdf(
    device const float *row, uint V, float inv_temp,
    float mx, float inv_se, float tau, float knorm,
    device const uint *q_ids, device const float *q_probs, uint top_k, bool q_sub, float u01,
    uint lid, uint simd, uint lane, threadgroup float *sm, threadgroup uint *tg_tok)
{
    bool use_sub = q_sub;
    auto prob_fn = [&](uint i) -> float {
        const float v = row[i] * inv_temp;
        if (!isfinite(v)) return 0.0f;
        const float pr = metal::precise::exp(v - mx) * inv_se;
        const float pv = (pr >= tau) ? (pr * knorm) : 0.0f;
        if (!use_sub) return pv;
        float qv = 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            if (q_ids[k] == i) { qv = q_probs[k]; break; }
        }
        return max(0.0f, pv - qv);
    };

    float z = 1.0f;
    if (use_sub) {
        float lz = 0.0f;
        for (uint i = lid; i < V; i += 256u) lz += prob_fn(i);
        z = mg_tg_reduce_sum(lz, lid, simd, lane, sm);
        if (z <= 1e-12f) {
            use_sub = false;
            z = 1.0f;
        }
    }

    const float target = u01 * z;
    float run = 0.0f;
    const uint n_chunks = (V + 255u) >> 8u;
    uint last_pos = 0u;
    bool has_pos = false;

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        const uint idx = ch * 256u + lid;
        const float w = (idx < V) ? prob_fn(idx) : 0.0f;
        if (idx < V && w > 0.0f) { last_pos = idx; has_pos = true; }
        const float c_inc = simd_prefix_inclusive_sum(w);
        const float s_tot = simd_shuffle(c_inc, 31u);
        if (lane == 0u) sm[simd] = s_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_off = 0.0f;
        for (uint s = 0u; s < simd; ++s) sg_off += sm[s];
        const float ch_tot = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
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

    const uint lp = simd_max(has_pos ? last_pos : 0u);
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

// Exact GPU T>0 AR sampler on already-softcapped logits[M, V].
// u0=M, u1=V, u2=temp_bits, u3=top_p_bits, u4=seed_lo, u5=seed_hi, u6=step_lo, u7=step_hi
// grid = (M, 1, 1), tpg = (256, 1, 1)
kernel void mg_ar_sample_logits(
    device const float *logits  [[buffer(0)]],
    device uint        *out_tok [[buffer(1)]],
    constant MGParams  &p       [[buffer(11)]],
    uint row_i                  [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]],
    uint simd                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint V = p.u[1];
    if (row_i >= M || V == 0u) return;
    const float temp = as_type<float>(p.u[2]);
    const float top_p = as_type<float>(p.u[3]);
    const float inv_temp = 1.0f / max(temp, 1e-6f);
    const uint64_t seed = uint64_t(p.u[4]) | (uint64_t(p.u[5]) << 32u);
    const uint64_t step = uint64_t(p.u[6]) | (uint64_t(p.u[7]) << 32u);

    threadgroup float sm[8];
    threadgroup uint tg_tok[8];
    float mx, inv_se, tau, knorm;
    device const float *row = logits + uint64_t(row_i) * uint64_t(V);
    mg_row_dist_stats(row, V, inv_temp, top_p, lid, simd, lane, sm, mx, inv_se, tau, knorm);
    const float u = mg_u01_splitmix(seed, step, uint64_t(row_i) + 1ull);
    const uint tok = mg_row_sample_cdf(row, V, inv_temp, mx, inv_se, tau, knorm,
                                       nullptr, nullptr, 0u, false, u, lid, simd, lane, sm, tg_tok);
    if (lid == 0u) out_tok[row_i] = tok;
}

inline uint mg_tg_reduce_sum_u32(uint v, uint simd, uint lane, threadgroup uint *tg_u) {
    v = simd_sum(v);
    if (lane == 0u) tg_u[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        uint x = (lane < 8u) ? tg_u[lane] : 0u;
        x = simd_sum(x);
        if (lane == 0u) tg_u[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint result = tg_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Batched per-row T>=0 AR sampler on softcapped logits[M, V] via batch_meta[2560 + r*8].
// samp_meta[r] = {temp_bits, top_p_bits, top_k, seed_lo, seed_hi, step_lo, step_hi, min_p_bits}
// Hardcodes stream = 1ull so every dynamic batch slot reproduces B=1 sampling bit-for-bit.
// u0=M, u1=V, u2=meta_row_off
// grid = (M, 1, 1), tpg = (256, 1, 1)
kernel void mg_ar_sample_logits_batched(
    device const float *logits     [[buffer(0)]],
    device uint        *out_tok    [[buffer(1)]],
    device const uint  *batch_meta [[buffer(2)]],
    constant MGParams  &p          [[buffer(11)]],
    uint row_i                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint simd                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint V = p.u[1];
    const uint meta_row_off = p.u[2];
    if (row_i >= M || V == 0u || (meta_row_off + row_i) >= 64u) return;

    const uint meta_idx = meta_row_off + row_i;
    const uint sb = 2560u + meta_idx * 8u;
    const uint temp_bits = batch_meta[sb + 0u];
    device const float *row = logits + uint64_t(row_i) * uint64_t(V);

    threadgroup float sm[8];
    threadgroup uint tg_tok[8];

    if ((temp_bits & 0x7FFFFFFFu) == 0u) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint idx = lid; idx < V; idx += 256u) {
            const float v = row[idx];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sm[simd] = bv; tg_tok[simd] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float fv = sm[0];
            uint fi = tg_tok[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sm[s] > fv || (sm[s] == fv && tg_tok[s] < fi)) { fv = sm[s]; fi = tg_tok[s]; }
            }
            out_tok[meta_idx] = (fi == 0xFFFFFFFFu) ? 0u : fi;
        }
        return;
    }

    const float temp = as_type<float>(temp_bits);
    const float top_p = as_type<float>(batch_meta[sb + 1u]);
    const uint top_k = batch_meta[sb + 2u];
    const uint64_t seed = uint64_t(batch_meta[sb + 3u]) | (uint64_t(batch_meta[sb + 4u]) << 32u);
    const uint64_t step = uint64_t(batch_meta[sb + 5u]) | (uint64_t(batch_meta[sb + 6u]) << 32u);
    const float min_p = as_type<float>(batch_meta[sb + 7u]);
    const float inv_temp = 1.0f / max(temp, 1e-6f);

    float mx, inv_se, tau, knorm;
    const bool use_extra = ((top_k > 0u && top_k < V) || min_p > 0.0f);
    if (!use_extra) {
        mg_row_dist_stats(row, V, inv_temp, top_p, lid, simd, lane, sm, mx, inv_se, tau, knorm);
    } else {
        float lmx = -INFINITY;
        float lneg_mn = -INFINITY;
        for (uint i = lid; i < V; i += 256u) {
            const float v = row[i] * inv_temp;
            if (isfinite(v)) {
                lmx = max(lmx, v);
                lneg_mn = max(lneg_mn, -v);
            }
        }
        mx = mg_tg_reduce_max(lmx, lid, simd, lane, sm);
        const float mn = -mg_tg_reduce_max(lneg_mn, lid, simd, lane, sm);

        float lse = 0.0f;
        for (uint i = lid; i < V; i += 256u) {
            const float v = row[i] * inv_temp;
            if (isfinite(v)) lse += metal::precise::exp(v - mx);
        }
        const float se = mg_tg_reduce_sum(lse, lid, simd, lane, sm);
        inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;

        tau = 0.0f;
        knorm = 1.0f;
        if (inv_se > 0.0f) {
            if (top_k == 1u) {
                tau = max(tau, inv_se);
            } else if (top_k > 1u && top_k < V) {
                float lo = max(mn, mx - 104.0f), hi = mx;
                for (uint it = 0u; it < 24u; ++it) {
                    const float mid = 0.5f * lo + 0.5f * hi;
                    uint lc = 0u;
                    for (uint i = lid; i < V; i += 256u) {
                        const float v = row[i] * inv_temp;
                        if (isfinite(v) && v >= mid) lc += 1u;
                    }
                    const uint tot_c = mg_tg_reduce_sum_u32(lc, simd, lane, tg_tok);
                    if (tot_c >= top_k) lo = mid; else hi = mid;
                }
                tau = max(tau, metal::precise::exp(lo - mx) * inv_se);
            }
            if (min_p > 0.0f) {
                tau = max(tau, min(min_p, 1.0f) * inv_se);
            }
            if (top_p > 0.0f && top_p < 1.0f) {
                float mpre = 0.0f;
                for (uint i = lid; i < V; i += 256u) {
                    const float v = row[i] * inv_temp;
                    if (isfinite(v)) {
                        const float pr = metal::precise::exp(v - mx) * inv_se;
                        if (pr >= tau) mpre += pr;
                    }
                }
                const float mass_pre = mg_tg_reduce_sum(mpre, lid, simd, lane, sm);
                const float target_mass = top_p * mass_pre;
                float lo = tau, hi = inv_se;
                for (uint it = 0u; it < 20u; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    float ms = 0.0f;
                    for (uint i = lid; i < V; i += 256u) {
                        const float v = row[i] * inv_temp;
                        if (isfinite(v)) {
                            const float pr = metal::precise::exp(v - mx) * inv_se;
                            if (pr >= mid) ms += pr;
                        }
                    }
                    const float tot = mg_tg_reduce_sum(ms, lid, simd, lane, sm);
                    if (tot >= target_mass) lo = mid; else hi = mid;
                }
                tau = max(tau, lo);
            }
            float ks = 0.0f;
            for (uint i = lid; i < V; i += 256u) {
                const float v = row[i] * inv_temp;
                if (isfinite(v)) {
                    const float pr = metal::precise::exp(v - mx) * inv_se;
                    if (pr >= tau) ks += pr;
                }
            }
            const float kt = mg_tg_reduce_sum(ks, lid, simd, lane, sm);
            if (kt > 0.0f) knorm = 1.0f / kt; else tau = 0.0f;
        }
    }

    const float u = mg_u01_splitmix(seed, step, 1ull);
    const uint tok = mg_row_sample_cdf(row, V, inv_temp, mx, inv_se, tau, knorm,
                                       nullptr, nullptr, 0u, false, u, lid, simd, lane, sm, tg_tok);
    if (lid == 0u) out_tok[meta_idx] = tok;
}

// Conditional sampled draft chain selector for lossless T>0 DFlash2.
// Computes exact candidate_selector scores in 16 SGs, applies softmax(score * scale / temp),
// writes q_probs[P, K_top] and samples chain[1..P].
// u0=P, u1=anchor_tok, u2=K_top(16), u3=rank, u4=temp_bits, u5=scale_bits,
// u6=seed_lo, u7=seed_hi, u8=step_lo, u9=step_hi, u11=int8_mode, u12=v_cb
// grid = (1, 1, 1), tpg = (512, 1, 1)
kernel void mg_draft_select_chain_sample(
    device const float  *top_vals   [[buffer(0)]],
    device const uint   *top_ids    [[buffer(1)]],
    device const float  *P_h        [[buffer(2)]],
    device const bfloat *A_pred     [[buffer(3)]],
    device const bfloat *B_succ     [[buffer(4)]],
    device uint         *out_chain  [[buffer(5)]],
    device float        *out_qprobs [[buffer(6)]],
    constant MGParams   &p          [[buffer(11)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint anchor_tok = p.u[1];
    const uint K_top = min(p.u[2], 16u);
    const uint rank = p.u[3];
    const uint int8_mode = p.u[11];
    const uint v_cb = p.u[12];
    const uint rank4 = rank >> 2;
    const float temp = as_type<float>(p.u[4]);
    const float logit_scale = as_type<float>(p.u[5]);
    const float eff_inv_temp = logit_scale / max(temp, 1e-6f);
    const uint64_t seed = uint64_t(p.u[6]) | (uint64_t(p.u[7]) << 32u);
    const uint64_t step = uint64_t(p.u[8]) | (uint64_t(p.u[9]) << 32u);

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
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    const float4 ap = float4(A4[c4]) * P4[c4];
                    acc += dot(ap, float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mx = -INFINITY;
            for (uint k = 0u; k < K_top; ++k) {
                const float s = cand_sc[k] * eff_inv_temp;
                if (isfinite(s)) mx = max(mx, s);
            }
            float q[16];
            float sm = 0.0f;
            for (uint k = 0u; k < K_top; ++k) {
                const float s = cand_sc[k] * eff_inv_temp;
                const float e = isfinite(s) ? metal::precise::exp(s - mx) : 0.0f;
                q[k] = e;
                sm += e;
            }
            const float inv_s = (sm > 0.0f) ? (1.0f / sm) : (1.0f / float(max(K_top, 1u)));
            for (uint k = 0u; k < K_top; ++k) {
                q[k] = (sm > 0.0f) ? (q[k] * inv_s) : inv_s;
                out_qprobs[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(k)] = q[k];
            }
            const float u = mg_u01_splitmix(seed, step, uint64_t(pos_i) + 101ull);
            float run = 0.0f;
            uint pick = K_top - 1u;
            for (uint k = 0u; k < K_top; ++k) {
                run += q[k];
                if (u < run) { pick = k; break; }
            }
            const uint chosen = cand_id[pick];
            out_chain[pos_i + 1u] = chosen;
            shared_prev = chosen;
        }
        if (pos_i + 1u < P) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Lossless Leviathan/Chen optimal-coupling speculative rejection sampler for DFlash2 chain.
// Reads already-softcapped tgt_logits[blockR, V], proposed chain[blockR], top_ids[P, K_top], q_probs[P, K_top].
// Writes out_meta[0] = kAcc (0..P), out_meta[1..kAcc+1] = emitted tokens (exact marginal p(x)!).
// u0=blockR, u1=V, u2=temp_bits, u3=top_p_bits, u4=K_top(16), u5=P(blockR-1),
// u6=seed_lo, u7=seed_hi, u8=step_lo, u9=step_hi
// grid = (1, 1, 1), tpg = (256, 1, 1)
kernel void mg_spec_verify_sample(
    device const float *tgt_logits [[buffer(0)]],
    device const uint  *chain_toks [[buffer(1)]],
    device const uint  *top_ids    [[buffer(2)]],
    device const float *q_probs    [[buffer(3)]],
    device uint        *out_meta   [[buffer(4)]],
    constant MGParams  &p          [[buffer(11)]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint simd                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint K = p.u[0];
    const uint V = p.u[1];
    const float temp = as_type<float>(p.u[2]);
    const float top_p = as_type<float>(p.u[3]);
    const uint top_k = min(p.u[4], 16u);
    const uint P = p.u[5];
    const float inv_temp = 1.0f / max(temp, 1e-6f);
    const uint64_t seed = uint64_t(p.u[6]) | (uint64_t(p.u[7]) << 32u);
    const uint64_t step = uint64_t(p.u[8]) | (uint64_t(p.u[9]) << 32u);
    const uint n_valid = min(K, P + 1u);
    if (n_valid == 0u || V == 0u || top_k == 0u) return;

    threadgroup float sm[8];
    threadgroup uint tg_tok[8];

    for (uint i = 0u; i < n_valid; ++i) {
        device const float *row = tgt_logits + uint64_t(i) * uint64_t(V);
        float mx, inv_se, tau, knorm;
        mg_row_dist_stats(row, V, inv_temp, top_p, lid, simd, lane, sm, mx, inv_se, tau, knorm);

        if (i + 1u < n_valid) {
            const uint d = chain_toks[i + 1u];
            const float v_d = (d < V) ? (row[d] * inv_temp) : -INFINITY;
            const float p_raw = isfinite(v_d) ? (metal::precise::exp(v_d - mx) * inv_se) : 0.0f;
            const float p_d = (p_raw >= tau) ? (p_raw * knorm) : 0.0f;

            device const uint  *ti = top_ids + uint64_t(i) * uint64_t(top_k);
            device const float *qp = q_probs + uint64_t(i) * uint64_t(top_k);
            float q_d = 0.0f;
            for (uint k = 0u; k < top_k; ++k) {
                if (ti[k] == d) { q_d = qp[k]; break; }
            }

            const float u_acc = mg_u01_splitmix(seed, step, uint64_t(i) * 2ull + 1001ull);
            if (q_d > 0.0f && u_acc * q_d < p_d) {
                if (lid == 0u) out_meta[1u + i] = d;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            const float u_res = mg_u01_splitmix(seed, step, uint64_t(i) * 2ull + 1002ull);
            const uint tok = mg_row_sample_cdf(row, V, inv_temp, mx, inv_se, tau, knorm,
                                               ti, qp, top_k, true, u_res, lid, simd, lane, sm, tg_tok);
            if (lid == 0u) {
                out_meta[0] = i;
                out_meta[1u + i] = tok;
            }
            return;
        } else {
            const float u_bon = mg_u01_splitmix(seed, step, uint64_t(i) * 2ull + 1002ull);
            const uint tok = mg_row_sample_cdf(row, V, inv_temp, mx, inv_se, tau, knorm,
                                               nullptr, nullptr, 0u, false, u_bon, lid, simd, lane, sm, tg_tok);
            if (lid == 0u) {
                out_meta[0] = i;
                out_meta[1u + i] = tok;
            }
            return;
        }
    }
}

// CLS Stage-1 Telemetry Kernel (2-pass exact per-row softmax over vocab V)
// Matches mk_cls_stage1_telemetry in src/mega/cls/cls.metal mathematically:
//   1 threadgroup (256 threads = 8 simdgroups) per row in 0..M-1.
//   Outputs 6 little-endian f32 (24 bytes) per row:
//     (nll_bits, entropy_bits, p1, p2, p3, p4)
//   Tie-preserving simd+TG top-4 merge, scalar lid, zero NaN propagation.
//   p.u[0] = M (rows), p.u[1] = V (vocab), p.u[2] = x_stride (0 => V),
//   p.u[3] = y_stride (0 => 6), p.u[4] = tgt_off, p.u[5] = out_row_off.
// ============================================================================
constant float MG_CLS_LOG2E = 1.4426950408889634f;

inline bool mg_cls_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

inline bool mg_cls_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

inline float4 mg_cls_top4_insert(float4 t, float v) {
    if (v > t.w) {
        if (v > t.z) {
            if (v > t.y) {
                if (v > t.x) {
                    t = float4(v, t.x, t.y, t.z);
                } else {
                    t = float4(t.x, v, t.y, t.z);
                }
            } else {
                t = float4(t.x, t.y, v, t.z);
            }
        } else {
            t = float4(t.x, t.y, t.z, v);
        }
    }
    return t;
}

inline float4 mg_cls_top4_merge(float4 a, float4 b) {
    float out[4];
    uint ia = 0u;
    uint ib = 0u;
    #pragma unroll
    for (uint idx = 0u; idx < 4u; ++idx) {
        const float va = (ia == 0u) ? a.x : ((ia == 1u) ? a.y : ((ia == 2u) ? a.z : a.w));
        const float vb = (ib == 0u) ? b.x : ((ib == 1u) ? b.y : ((ib == 2u) ? b.z : b.w));
        if (va >= vb) {
            out[idx] = va;
            ia++;
        } else {
            out[idx] = vb;
            ib++;
        }
    }
    return float4(out[0], out[1], out[2], out[3]);
}

inline float4 mg_cls_simd_top4_reduce(float4 t) {
    #pragma unroll
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        const float4 other = float4(
            simd_shuffle_down(t.x, delta),
            simd_shuffle_down(t.y, delta),
            simd_shuffle_down(t.z, delta),
            simd_shuffle_down(t.w, delta)
        );
        t = mg_cls_top4_merge(t, other);
    }
    return t;
}

kernel void mg_cls_telemetry(
    device const float *logits    [[buffer(0)]],
    device const uint  *targets   [[buffer(1)]],
    device float       *out_stats [[buffer(2)]],
    constant MGParams  &p         [[buffer(11)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]],
    uint simd                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    const uint M = p.u[0];
    const uint V = p.u[1];
    threadgroup float4 tg_top4[8];
    threadgroup uint tg_nan[8];
    threadgroup float tg_se[8];
    threadgroup float tg_sve[8];
    if (row >= M || V == 0u) return;

    const uint x_stride = (p.u[2] != 0u) ? p.u[2] : V;
    const uint y_stride = (p.u[3] != 0u) ? p.u[3] : 6u;
    const uint tgt_off = p.u[4];
    const uint out_row_off = p.u[5];
    device const float *row_logits = logits + uint64_t(row) * uint64_t(x_stride);
    device float *out = out_stats + uint64_t(out_row_off + row) * uint64_t(y_stride);

    // Pass 1: exact row max + tie-preserving top-4 logit values + IEEE NaN check.
    float4 top4 = float4(-INFINITY);
    uint local_nan = 0u;
    for (uint j = lid; j < V; j += 256u) {
        const float v = row_logits[j];
        if (mg_cls_is_nan(v)) {
            local_nan = 1u;
        } else {
            top4 = mg_cls_top4_insert(top4, v);
        }
    }
    top4 = mg_cls_simd_top4_reduce(top4);
    local_nan = simd_max(local_nan);

    if (lane == 0u) {
        tg_top4[simd] = top4;
        tg_nan[simd] = local_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float4 sg = (lane < 8u) ? tg_top4[lane] : float4(-INFINITY);
        uint nv = (lane < 8u) ? tg_nan[lane] : 0u;
        #pragma unroll
        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            const float4 other = float4(
                simd_shuffle_down(sg.x, delta),
                simd_shuffle_down(sg.y, delta),
                simd_shuffle_down(sg.z, delta),
                simd_shuffle_down(sg.w, delta)
            );
            sg = mg_cls_top4_merge(sg, other);
        }
        nv = simd_max(nv);
        if (lane == 0u) {
            tg_top4[0] = sg;
            tg_nan[0] = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 global_top4 = tg_top4[0];
    const float max_val = global_top4.x;
    if (tg_nan[0] != 0u || !mg_cls_is_finite(max_val)) {
        if (lid == 0u) {
            for (uint k = 0u; k < 6u; ++k) out[k] = 0.0f;
        }
        return;
    }

    // Pass 2: exact sum(exp(v - max)) and sum((v - max) * exp(v - max)) in FP32.
    float local_se = 0.0f;
    float local_sve = 0.0f;
    for (uint j = lid; j < V; j += 256u) {
        const float diff = row_logits[j] - max_val;
        const float e = metal::precise::exp(diff);
        local_se += e;
        if (e > 0.0f) local_sve += diff * e;
    }
    local_se = simd_sum(local_se);
    local_sve = simd_sum(local_sve);

    if (lane == 0u) {
        tg_se[simd] = local_se;
        tg_sve[simd] = local_sve;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float sum_exp = 0.0f;
        float sum_v_exp = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            sum_exp += tg_se[s];
            sum_v_exp += tg_sve[s];
        }
        const bool valid = mg_cls_is_finite(sum_exp) && (sum_exp > 0.0f) && mg_cls_is_finite(sum_v_exp);
        const float inv_se = valid ? (1.0f / sum_exp) : 0.0f;
        const float log_se = valid ? metal::precise::log(sum_exp) : 0.0f;
        float h_bits = valid ? metal::max(0.0f, (log_se - sum_v_exp * inv_se) * MG_CLS_LOG2E) : 0.0f;
        if (!mg_cls_is_finite(h_bits)) h_bits = 0.0f;

        const uint target = targets[tgt_off + row];
        float nll_bits = 0.0f;
        if (valid && target < V) {
            const float tl = row_logits[target];
            if (mg_cls_is_finite(tl)) {
                const float raw_nll = metal::max(0.0f, (max_val + log_se - tl) * MG_CLS_LOG2E);
                if (mg_cls_is_finite(raw_nll)) nll_bits = raw_nll;
            }
        }

        const float p1 = (valid && mg_cls_is_finite(global_top4.x)) ? (metal::precise::exp(global_top4.x - max_val) * inv_se) : 0.0f;
        const float p2 = (valid && mg_cls_is_finite(global_top4.y)) ? (metal::precise::exp(global_top4.y - max_val) * inv_se) : 0.0f;
        const float p3 = (valid && mg_cls_is_finite(global_top4.z)) ? (metal::precise::exp(global_top4.z - max_val) * inv_se) : 0.0f;
        const float p4 = (valid && mg_cls_is_finite(global_top4.w)) ? (metal::precise::exp(global_top4.w - max_val) * inv_se) : 0.0f;

        out[0] = nll_bits;
        out[1] = h_bits;
        out[2] = mg_cls_is_finite(p1) ? p1 : 0.0f;
        out[3] = mg_cls_is_finite(p2) ? p2 : 0.0f;
        out[4] = mg_cls_is_finite(p3) ? p3 : 0.0f;
        out[5] = mg_cls_is_finite(p4) ? p4 : 0.0f;
    }
}

// ============================================================================
// 26. PR 2: Batched B=1..64 Decode / Verify / Draft Kernels (O(1) Dispatches)
//     Shared batch_meta (64 KiB u32 array, eng[363]):
//       [0..511]:     target lane_meta[64][8] = {rowOff, mB, basePos, kvLane, packQ, nSp_sl, nSp_gl, attnMode}
//       [512..767]:   target row_to_slot[256]
//       [768..1023]:  target row_to_local[256]
//       [1024..1535]: draft  draft_meta[64][8] = {lane, anchorTok, anchorPos, ctxLen, histPack, nSp, 0, 0}
//       [1536..1791]: compact_meta[64][4] = {lane, basePos, depth, 0}
//       [2048..2303]: commit_row_to_lane[256]
//       [2304..2559]: commit_row_to_pos[256]
// ============================================================================

// 26.1 Batched Target Q/K Head RMSNorm + Q*3.87 + RoPE + KV Cache Write
// grid = (17, totalM, 1), tpg = (32, 1, 1)
kernel void mg_qk_norm_rope_kv_batched(
    device float          *Q          [[buffer(0)]],
    device const float    *K_in       [[buffer(1)]],
    device const float    *V_in       [[buffer(2)]],
    device const MGKvDesc *kv_descs   [[buffer(3)]],
    device const uint     *pos_buf    [[buffer(4)]],
    device bfloat         *Q_pk       [[buffer(5)]],
    device const uint     *batch_meta [[buffer(6)]],
    constant MGParams     &p          [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]])
{
    const uint totalM = p.u[0];
    const uint step_idx = p.u[1];
    const uint n_steps = p.u[2];
    const uint use_pos_buf = p.u[3];
    const float eps = as_type<float>(p.u[4]);
    const float q_scale = as_type<float>(p.u[5]);
    const float theta = as_type<float>(p.u[6]);
    const uint cas_mode = p.u[7]; // 0=legacy, 1=cascade (fp32 Q), 2=cascade (fp32 Q + contiguous Q_pk)
    const uint sl_mask = (p.u[8] != 0u) ? p.u[8] : 4095u;

    const uint pair_id = gid.x;
    const uint r = gid.y;
    if (pair_id >= 17u || r >= totalM) return;

    uint slot;
    uint local_m;
    if (cas_mode != 0u) {
        const uint pk = batch_meta[4096u + r];
        slot = pk >> 16;
        local_m = pk & 0xFFFFu;
    } else {
        slot = batch_meta[512u + r];
        local_m = batch_meta[768u + r];
    }
    const uint mB = batch_meta[slot * 8u + 1u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint pack_q_bf16 = (cas_mode != 0u) ? 0u : batch_meta[slot * 8u + 4u];
    const uint pfx_len = (cas_mode != 0u) ? batch_meta[3072u + kv_lane] : 0u;

    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint d0 = simd_lane;
    const uint d1 = simd_lane + 32u;

    const uint pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[kv_lane * 16u + local_m]) : (base_pos + local_m);

    float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
    if (is_sliding != 0u) {
        const float neg_log2_t = -log2(theta) * (1.0f / 64.0f);
        const float fpos = float(pos);
        sn0 = sincos(fpos * exp2(neg_log2_t * float(d0)), cs0);
        sn1 = sincos(fpos * exp2(neg_log2_t * float(d1)), cs1);
    }

    if (pair_id < 16u) {
        device bfloat *Q_pk_lane = Q_pk + uint64_t(kv_lane) * 65536ull;
        const uint cas_padM = (totalM + 3u) & ~3u;
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint hid = (pair_id << 1) + sub;
            const uint64_t qoff = uint64_t(r) * 4096ull + uint64_t(hid) * 128ull;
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
            if (cas_mode == 2u) {
                Q[qoff + d0] = a0;
                Q[qoff + d0 + 64u] = b0;
                Q[qoff + d1] = a1;
                Q[qoff + d1 + 64u] = b1;
                const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
                const uint kvh = hid >> 4;
                const uint ql = hid & 15u;
                const uint64_t pk_off = ((uint64_t(kvh) * uint64_t(cas_padM) + uint64_t(r)) * 16ull + uint64_t(ql)) * 128ull;
                Q_pk[pk_off + d0] = bfloat(a0 * scale_log2);
                Q_pk[pk_off + d0 + 64u] = bfloat(b0 * scale_log2);
                Q_pk[pk_off + d1] = bfloat(a1 * scale_log2);
                Q_pk[pk_off + d1 + 64u] = bfloat(b1 * scale_log2);
                if (r == totalM - 1u) {
                    for (uint zr = totalM; zr < cas_padM; ++zr) {
                        const uint64_t z_off = ((uint64_t(kvh) * uint64_t(cas_padM) + uint64_t(zr)) * 16ull + uint64_t(ql)) * 128ull;
                        Q_pk[z_off + d0] = 0.0bf;
                        Q_pk[z_off + d0 + 64u] = 0.0bf;
                        Q_pk[z_off + d1] = 0.0bf;
                        Q_pk[z_off + d1 + 64u] = 0.0bf;
                    }
                }
            } else if (pack_q_bf16 != 0u) {
                const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
                const uint m_pad = (mB + 3u) & ~3u;
                const uint kvh = hid >> 4;
                const uint ql = hid & 15u;
                const uint64_t pk_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(local_m)) * 16ull + uint64_t(ql)) * 128ull;
                Q_pk_lane[pk_off + d0] = bfloat(a0 * scale_log2);
                Q_pk_lane[pk_off + d0 + 64u] = bfloat(b0 * scale_log2);
                Q_pk_lane[pk_off + d1] = bfloat(a1 * scale_log2);
                Q_pk_lane[pk_off + d1 + 64u] = bfloat(b1 * scale_log2);
                if (local_m == mB - 1u) {
                    for (uint zm = mB; zm < m_pad; ++zm) {
                        const uint64_t z_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(zm)) * 16ull + uint64_t(ql)) * 128ull;
                        Q_pk_lane[z_off + d0] = 0.0bf;
                        Q_pk_lane[z_off + d0 + 64u] = 0.0bf;
                        Q_pk_lane[z_off + d1] = 0.0bf;
                        Q_pk_lane[z_off + d1 + 64u] = 0.0bf;
                    }
                }
            } else {
                Q[qoff + d0] = a0;
                Q[qoff + d0 + 64u] = b0;
                Q[qoff + d1] = a1;
                Q[qoff + d1 + 64u] = b1;
            }
        }
    } else {
        const uint kv_phys = (base_pos + local_m) - pfx_len;
        const uint kv_slot = (is_sliding != 0u) ? (kv_phys & sl_mask) : kv_phys;
        for (uint kvh = 0u; kvh < 2u; ++kvh) {
            const uint64_t koff = uint64_t(r) * 256ull + uint64_t(kvh) * 128ull;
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
            const uint64_t dst_off = uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull;
            kd.kc[dst_off + d0] = bfloat(a0);
            kd.kc[dst_off + d0 + 64u] = bfloat(b0);
            kd.kc[dst_off + d1] = bfloat(a1);
            kd.kc[dst_off + d1 + 64u] = bfloat(b1);
            kd.vc[dst_off + d0] = bfloat(V_in[koff + d0]);
            kd.vc[dst_off + d0 + 64u] = bfloat(V_in[koff + d0 + 64u]);
            kd.vc[dst_off + d1] = bfloat(V_in[koff + d1]);
            kd.vc[dst_off + d1 + 64u] = bfloat(V_in[koff + d1 + 64u]);
        }
    }
}

// 26.2 Batched M=1 AR Attention (1-pass direct when nSp==1, deterministic SAL when nSp>1)
// grid = (2, nAct, nSp_max), tpg = (128, 1, 1)
kernel void cand_attn_m1_16q_4sg_sal_batched(
    device const float            *Q          [[buffer(0)]],
    device const MGKvDesc         *kv_descs   [[buffer(1)]],
    device const float            *Gate       [[buffer(2)]],
    device bfloat                 *Out_bf16   [[buffer(3)]],
    device float                  *x_sum      [[buffer(4)]],
    device coherent(device) float *PartO_all  [[buffer(5)]],
    device coherent(device) float *PartML_all [[buffer(6)]],
    device atomic_uint            *locks      [[buffer(7)]],
    device bfloat                 *x_t16      [[buffer(8)]],
    device const uint             *batch_meta [[buffer(9)]],
    constant MGParams             &p          [[buffer(11)]],
    uint3 gid                                 [[threadgroup_position_in_grid]],
    uint lid                                  [[thread_index_in_threadgroup]])
{
    const uint nAct = p.u[0];
    const uint step_idx = p.u[1];
    const uint n_steps = p.u[2];
    const uint t16_tot = p.u[3];
    const uint skip_ob = p.u[4];
    const uint gs64_mode = p.u[5];
    const uint partO_f32_stride = p.u[6];
    const uint partML_f32_stride = p.u[7];

    const uint kvh = gid.x;
    const uint slot = gid.y;
    const uint sp = gid.z;
    if (kvh >= 2u || slot >= nAct) return;

    const uint attn_mode = batch_meta[slot * 8u + 7u];
    if (attn_mode != 0u) return;

    const uint row_off = batch_meta[slot * 8u + 0u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint num_splits = batch_meta[slot * 8u + ((is_sliding != 0u) ? 5u : 6u)];
    if (sp >= num_splits) return;

    const uint q_loc = lid >> 3;
    const uint d_grp = lid & 7u;
    const uint qh = kvh * 16u + q_loc;

    const uint start_p = (is_sliding != 0u && base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    const uint total_keys = base_pos - start_p + 1u;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = (device const float4 *)Q + (uint64_t(row_off) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    float4 qv[4];
    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { qv[i] = Q4[i] * scale_log2; ac[i] = float4(0.0f); }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)kd.kc;
    device const bfloat4 *V4 = (device const bfloat4 *)kd.vc;

    const uint ld_k0 = lid >> 5;
    const uint ld_l  = lid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
        const uint blk_len = min(16u, k_end - step_blk);
        #pragma unroll
        for (uint u = 0u; u < 16u; u += 4u) {
            const uint b = u + ld_k0;
            if (b < blk_len) {
                const uint kp = start_p + step_blk + b;
                const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                sK[b][ld_l] = K4[off4 + ld_l];
                sV[b][ld_l] = V4[off4 + ld_l];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float mx = m_i;
        for (uint b = 0u; b < blk_len; ++b) {
            float dotp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
            const float s = simd8_sum(dotp);
            sc[b] = s;
            mx = max(mx, s);
        }
        const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] *= a;
        l_i *= a;
        m_i = mx;
        for (uint b = 0u; b < blk_len; ++b) {
            const float bt = exp2(sc[b] - mx);
            l_i += bt;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 os[4];
    float l_sum;
    if (num_splits == 1u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) os[i] = ac[i];
        l_sum = l_i;
    } else {
        device coherent(device) float *PartO = PartO_all + uint64_t(kv_lane) * uint64_t(partO_f32_stride);
        device coherent(device) float *PartML = PartML_all + uint64_t(kv_lane) * uint64_t(partML_f32_stride);
        const uint64_t sp_base = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 512ull;
        device coherent(device) float4 *Po4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sp_base + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) Po4[i] = ac[i];
        if (d_grp == 0u) {
            const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 16ull + uint64_t(q_loc);
            PartML[ml_idx * 2ull] = m_i;
            PartML[ml_idx * 2ull + 1ull] = l_i;
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint lock_idx = kv_lane * 8u + kvh;
        threadgroup uint tg_is_last[1];
        if (lid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
            if (prev == num_splits - 1u) {
                atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
                tg_is_last[0] = 1u;
            } else {
                tg_is_last[0] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_is_last[0] == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        float m_max = -INFINITY;
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
            const float mv = PartML[ml_idx * 2ull];
            const float lv = PartML[ml_idx * 2ull + 1ull];
            if (lv > 0.0f) m_max = max(m_max, mv);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) os[i] = float4(0.0f);
        l_sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < num_splits; ++s) {
                const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
                const float mv = PartML[ml_idx * 2ull];
                const float lv = PartML[ml_idx * 2ull + 1ull];
                if (lv > 0.0f) {
                    const float w = exp2(mv - m_max);
                    const uint64_t sb = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 512ull + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
                    device coherent(device) float4 *Ps4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sb;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) os[i] = os[i] + Ps4[i] * w;
                    l_sum = l_sum + lv * w;
                }
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    device const float4 *G4 = (device const float4 *)Gate + uint64_t(row_off) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O4 = (device bfloat4 *)Out_bf16 + uint64_t(row_off) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bfloat4 ob = bfloat4((os[i] * inv_l) / (1.0f + exp2(-G4[i] * l2e)));
        if (skip_ob == 0u) O4[i] = ob;
        if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            t16_k64_store_bf4_m16(x_t16, row_off, col, 4096u, ob);
            if (row_off == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s += (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    }
    if (gs64_mode == 1u) {
        float g64 = part_s;
        g64 += simd_shuffle_xor(g64, 2u);
        g64 += simd_shuffle_xor(g64, 1u);
        if ((lid & 3u) == 0u) {
            const uint grp64 = kvh * 32u + (lid >> 2);
            x_sum[uint64_t(row_off) * 64ull + uint64_t(grp64)] = g64;
            if (t16_tot >= 2u && t16_tot <= 16u && row_off == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64ull + uint64_t(grp64)] = 0.0f;
            }
        }
    } else if (gs64_mode == 0u) {
        const float g256 = simd16_sum(part_s);
        if ((lid & 15u) == 0u) {
            const uint grp = kvh * 8u + (lid >> 4);
            x_sum[uint64_t(row_off) * 16ull + uint64_t(grp)] = g256;
            if (t16_tot >= 2u && t16_tot <= 16u && row_off == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
            }
        }
    }
}

// 26.3 Batched M=2..8 1-Pass SAL Attention (short/medium ctx DFlash2)
// grid = (2, nAct * maxPairs, nSp_max), tpg = (128, 1, 1)
kernel void cand_attn_m8_16q_4sg_sal_batched(
    device const float            *Q          [[buffer(0)]],
    device const MGKvDesc         *kv_descs   [[buffer(1)]],
    device coherent(device) float *PartO_all  [[buffer(2)]],
    device coherent(device) float *PartML_all [[buffer(3)]],
    device const uint             *pos_all    [[buffer(4)]],
    device const uint             *msk_all    [[buffer(5)]],
    device const float            *Gate       [[buffer(6)]],
    device atomic_uint            *locks      [[buffer(7)]],
    device float                  *x_sum      [[buffer(8)]],
    device bfloat                 *out_buf    [[buffer(9)]],
    device const uint             *batch_meta [[buffer(10)]],
    constant MGParams             &p          [[buffer(11)]],
    uint3 gid                                 [[threadgroup_position_in_grid]],
    uint lid                                  [[thread_index_in_threadgroup]])
{
    const uint nAct = p.u[0];
    const uint step_idx = p.u[1];
    const uint n_steps = p.u[2];
    const uint max_pairs = p.u[3];
    const uint use_tree_mask = p.u[4];
    const uint use_pos_buf = p.u[5];
    const uint t16_tot = p.u[6];
    const uint gs64_mode = p.u[7];
    const uint out_linear_bf16 = p.u[8];
    const uint partO_f32_stride = p.u[9];
    const uint partML_f32_stride = p.u[10];

    const uint kvh = gid.x;
    const uint slot = gid.y / max_pairs;
    const uint pair = gid.y % max_pairs;
    const uint sp = gid.z;
    if (kvh >= 2u || slot >= nAct) return;

    const uint attn_mode = batch_meta[slot * 8u + 7u];
    if (attn_mode != 1u) return;

    const uint row_off = batch_meta[slot * 8u + 0u];
    const uint M = batch_meta[slot * 8u + 1u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint m_base = pair * 2u;
    if (m_base >= M) return;

    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint num_splits = batch_meta[slot * 8u + ((is_sliding != 0u) ? 5u : 6u)];
    if (sp >= num_splits) return;

    const uint m_cnt = min(2u, M - m_base);
    const uint q_loc = lid >> 3;
    const uint d_grp = lid & 7u;
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    const uint gr0 = row_off + gm0;
    const uint gr1 = row_off + gm1;
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(gr0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(gr1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    device const uint *pos_buf = pos_all + uint64_t(kv_lane) * 16ull;
    device const uint *tree_msk = msk_all + uint64_t(kv_lane) * 16ull;
    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)kd.kc;
    device const bfloat4 *V4 = (device const bfloat4 *)kd.vc;
    const uint ld_k0 = lid >> 5;
    const uint ld_l  = lid & 31u;

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint kv_slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    if (num_splits > 1u) {
        device coherent(device) float *PartO = PartO_all + uint64_t(kv_lane) * uint64_t(partO_f32_stride);
        device coherent(device) float *PartML = PartML_all + uint64_t(kv_lane) * uint64_t(partML_f32_stride);
        device coherent(device) uint4 *Po16 = reinterpret_cast<device coherent(device) uint4 *>(PartO);
        const uint idx0 = (gm0 * 32u + qh) * num_splits + sp;
        if (l0 > 0.0f) {
            const float il0 = 1.0f / l0;
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac0[0] * il0)), as_type<uint2>(bfloat4(ac0[1] * il0)));
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac0[2] * il0)), as_type<uint2>(bfloat4(ac0[3] * il0)));
        } else {
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(0u);
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(0u);
        }
        if (d_grp == 0u) { PartML[idx0 * 2u] = m0; PartML[idx0 * 2u + 1u] = l0; }
        if (m_cnt == 2u) {
            const uint idx1 = (gm1 * 32u + qh) * num_splits + sp;
            if (l1 > 0.0f) {
                const float il1 = 1.0f / l1;
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac1[0] * il1)), as_type<uint2>(bfloat4(ac1[1] * il1)));
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac1[2] * il1)), as_type<uint2>(bfloat4(ac1[3] * il1)));
            } else {
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(0u);
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(0u);
            }
            if (d_grp == 0u) { PartML[idx1 * 2u] = m1; PartML[idx1 * 2u + 1u] = l1; }
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint lock_idx = (kv_lane * 4u + pair) * 2u + kvh;
        threadgroup uint tg_is_last[1];
        if (lid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
            if (prev == num_splits - 1u) {
                atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
                tg_is_last[0] = 1u;
            } else {
                tg_is_last[0] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_is_last[0] == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        device coherent(device) float2 *ML2 = reinterpret_cast<device coherent(device) float2 *>(PartML);
        const uint lane_base = lid & 24u;
        const uint base0 = (gm0 * 32u + qh) * num_splits;
        const uint base1 = (gm1 * 32u + qh) * num_splits;

        float m_max0 = -INFINITY;
        for (uint s = d_grp; s < num_splits; s += 8u) {
            const float2 ml = ML2[base0 + s];
            if (ml.y > 0.0f) m_max0 = max(m_max0, ml.x);
        }
        m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 4));
        m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 2));
        m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 1));
        float4 os0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float l_sum0 = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint sb = 0u; sb < num_splits; sb += 8u) {
                const uint s_l = sb + d_grp;
                const float2 ml = (s_l < num_splits) ? ML2[base0 + s_l] : float2(-INFINITY, 0.0f);
                const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max0)) : 0.0f;
                l_sum0 += simd8_sum(w_l);
                const uint lim = min(8u, num_splits - sb);
                for (uint k = 0u; k < lim; ++k) {
                    const float wk = simd_shuffle(w_l, lane_base | k);
                    if (wk > 0.0f) {
                        const uint4 p0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u];
                        const uint4 p1 = Po16[(base0 + sb + k) * 16u + d_grp * 2u + 1u];
                        os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), wk, os0[0]);
                        os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), wk, os0[1]);
                        os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), wk, os0[2]);
                        os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), wk, os0[3]);
                    }
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac0[i] = os0[i];
        l0 = l_sum0;

        if (m_cnt == 2u) {
            float m_max1 = -INFINITY;
            for (uint s = d_grp; s < num_splits; s += 8u) {
                const float2 ml = ML2[base1 + s];
                if (ml.y > 0.0f) m_max1 = max(m_max1, ml.x);
            }
            m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 4));
            m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 2));
            m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 1));
            float4 os1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            float l_sum1 = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint sb = 0u; sb < num_splits; sb += 8u) {
                    const uint s_l = sb + d_grp;
                    const float2 ml = (s_l < num_splits) ? ML2[base1 + s_l] : float2(-INFINITY, 0.0f);
                    const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max1)) : 0.0f;
                    l_sum1 += simd8_sum(w_l);
                    const uint lim = min(8u, num_splits - sb);
                    for (uint k = 0u; k < lim; ++k) {
                        const float wk = simd_shuffle(w_l, lane_base | k);
                        if (wk > 0.0f) {
                            const uint4 q0v = Po16[(base1 + sb + k) * 16u + d_grp * 2u];
                            const uint4 q1v = Po16[(base1 + sb + k) * 16u + d_grp * 2u + 1u];
                            os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), wk, os1[0]);
                            os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), wk, os1[1]);
                            os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), wk, os1[2]);
                            os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), wk, os1[3]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac1[i] = os1[i];
            l1 = l_sum1;
        }
    }

    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    const bool do_zero = (out_linear_bf16 == 0u && row_off == 0u && pair == 0u && t16_tot >= 2u && t16_tot < padM);
    const uint grp = kvh * 8u + (lid >> 4);
    const uint grp64 = kvh * 32u + (lid >> 2);

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    device const float4 *G0 = (device const float4 *)Gate + uint64_t(gr0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O0 = (device bfloat4 *)out_buf + uint64_t(gr0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 sig0 = 1.0f / (1.0f + exp2(-G0[i] * l2e));
        const bfloat4 ob0 = bfloat4((ac0[i] * inv_l0) * sig0);
        if (out_linear_bf16 != 0u) {
            O0[i] = ob0;
            if (out_linear_bf16 == 1u) part_s0 += (float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w));
        } else {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            if (t16_tot >= 2u && t16_tot <= 16u) {
                t16_k64_store_bf4_m16(out_buf, gr0, col, 4096u, ob0);
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(out_buf, zr, col, 4096u, bfloat4(0.0bf));
                }
            }
            part_s0 += (float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w));
        }
    }
    if (out_linear_bf16 != 2u) {
        if (gs64_mode != 0u) {
            float g64_0 = part_s0;
            g64_0 += simd_shuffle_xor(g64_0, 2u);
            g64_0 += simd_shuffle_xor(g64_0, 1u);
            if ((lid & 3u) == 0u) {
                x_sum[uint64_t(gr0) * 64ull + uint64_t(grp64)] = g64_0;
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64ull + uint64_t(grp64)] = 0.0f;
                }
            }
        } else {
            const float g256_0 = simd16_sum(part_s0);
            if ((lid & 15u) == 0u) {
                x_sum[uint64_t(gr0) * 16ull + uint64_t(grp)] = g256_0;
                if (do_zero) {
                    for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
                }
            }
        }
    }

    if (m_cnt == 2u) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device const float4 *G1 = (device const float4 *)Gate + uint64_t(gr1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
        device bfloat4 *O1 = (device bfloat4 *)out_buf + uint64_t(gr1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
        float part_s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 sig1 = 1.0f / (1.0f + exp2(-G1[i] * l2e));
            const bfloat4 ob1 = bfloat4((ac1[i] * inv_l1) * sig1);
            if (out_linear_bf16 != 0u) {
                O1[i] = ob1;
                if (out_linear_bf16 == 1u) part_s1 += (float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w));
            } else {
                const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
                if (t16_tot >= 2u && t16_tot <= 16u) {
                    t16_k64_store_bf4_m16(out_buf, gr1, col, 4096u, ob1);
                }
                part_s1 += (float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w));
            }
        }
        if (out_linear_bf16 != 2u) {
            if (gs64_mode != 0u) {
                float g64_1 = part_s1;
                g64_1 += simd_shuffle_xor(g64_1, 2u);
                g64_1 += simd_shuffle_xor(g64_1, 1u);
                if ((lid & 3u) == 0u) x_sum[uint64_t(gr1) * 64ull + uint64_t(grp64)] = g64_1;
            } else {
                const float g256_1 = simd16_sum(part_s1);
                if ((lid & 15u) == 0u) x_sum[uint64_t(gr1) * 16ull + uint64_t(grp)] = g256_1;
            }
        }
    }
}

// 26.4 Batched M=2..16 2-Pass Split Attention (M3 fallback & M=9..16 verify)
// grid = (2, nAct * maxPairs, nSp_max), tpg = (128, 1, 1)
kernel void cand_attn_m8_16q_4sg_2p_batched(
    device const float    *Q          [[buffer(0)]],
    device const MGKvDesc *kv_descs   [[buffer(1)]],
    device float          *PartO_all  [[buffer(2)]],
    device float          *PartML_all [[buffer(3)]],
    device const uint     *pos_all    [[buffer(4)]],
    device const uint     *msk_all    [[buffer(5)]],
    device const uint     *batch_meta [[buffer(6)]],
    constant MGParams     &p          [[buffer(11)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]])
{
    const uint nAct = p.u[0];
    const uint step_idx = p.u[1];
    const uint n_steps = p.u[2];
    const uint max_pairs = p.u[3];
    const uint use_tree_mask = p.u[4];
    const uint use_pos_buf = p.u[5];
    const uint partO_f32_stride = p.u[6];
    const uint partML_f32_stride = p.u[7];

    const uint kvh = gid.x;
    const uint slot = gid.y / max_pairs;
    const uint pair = gid.y % max_pairs;
    const uint sp = gid.z;
    if (kvh >= 2u || slot >= nAct) return;

    const uint attn_mode = batch_meta[slot * 8u + 7u];
    if (attn_mode != 3u) return;

    const uint row_off = batch_meta[slot * 8u + 0u];
    const uint M = batch_meta[slot * 8u + 1u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint m_base = pair * 2u;
    if (m_base >= M) return;

    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint num_splits = batch_meta[slot * 8u + ((is_sliding != 0u) ? 5u : 6u)];
    if (sp >= num_splits) return;

    const uint m_cnt = min(2u, M - m_base);
    const uint q_loc = lid >> 3;
    const uint d_grp = lid & 7u;
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(row_off + gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(row_off + gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    device const uint *pos_buf = pos_all + uint64_t(kv_lane) * 16ull;
    device const uint *tree_msk = msk_all + uint64_t(kv_lane) * 16ull;
    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)kd.kc;
    device const bfloat4 *V4 = (device const bfloat4 *)kd.vc;
    const uint ld_k0 = lid >> 5;
    const uint ld_l  = lid & 31u;

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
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
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = min_start + step_blk + b;
                    const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint kv_slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(K4[off4 + d_grp * 4u + uint(i)]));
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(V4[off4 + d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    device float *PartO = PartO_all + uint64_t(kv_lane) * uint64_t(partO_f32_stride);
    device float *PartML = PartML_all + uint64_t(kv_lane) * uint64_t(partML_f32_stride);
    device float4 *Po4 = (device float4 *)PartO;
    const uint64_t idx0 = (uint64_t(gm0) * 32ull + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[idx0 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac0[i];
    if (d_grp == 0u) { PartML[idx0 * 2ull] = m0; PartML[idx0 * 2ull + 1ull] = l0; }
    if (m_cnt == 2u) {
        const uint64_t idx1 = (uint64_t(gm1) * 32ull + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) Po4[idx1 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac1[i];
        if (d_grp == 0u) { PartML[idx1 * 2ull] = m1; PartML[idx1 * 2ull + 1ull] = l1; }
    }
}

// 26.5 Batched Split-K Merge + Sigmoid Gate + Inline x_sum / X_t16
// grid = (16, totalM, 1), tpg = (64, 1, 1)
kernel void mg_attn_gqa16_merge_gate_batched(
    device const float *PartO_all  [[buffer(0)]],
    device const float *PartML_all [[buffer(1)]],
    device const float *Gate       [[buffer(2)]],
    device bfloat      *Out_bf16   [[buffer(3)]],
    device float       *x_sum      [[buffer(4)]],
    device bfloat      *x_t16      [[buffer(5)]],
    device const uint  *batch_meta [[buffer(6)]],
    constant MGParams  &p          [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint totalM = p.u[0];
    const uint is_sliding = p.u[1];
    const uint skip_ob = p.u[2];
    const uint t16_mode = p.u[3]; // 0 or 1: no t16; 2..16: totalM for t16; 255: M5 NAX (no t16, no x_sum)
    const uint gs64_mode = p.u[4];
    const uint partO_f32_stride = p.u[5];
    const uint partML_f32_stride = p.u[6];

    threadgroup float sg_s[2];
    const uint grp = gid.x;
    const uint qh = grp * 2u + simd_id;
    const uint r = gid.y;
    if (qh >= 32u || r >= totalM) return;

    const uint slot = batch_meta[512u + r];
    const uint attn_mode = batch_meta[slot * 8u + 7u];
    if (attn_mode < 2u) return;

    const uint local_m = batch_meta[768u + r];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint num_splits = batch_meta[slot * 8u + ((is_sliding != 0u) ? 5u : 6u)];
    if (num_splits == 0u) return;

    device const float *part_o = PartO_all + uint64_t(kv_lane) * uint64_t(partO_f32_stride);
    device const float *part_ml = PartML_all + uint64_t(kv_lane) * uint64_t(partML_f32_stride);

    const uint64_t base_idx = (uint64_t(local_m) * 32ull + uint64_t(qh)) * uint64_t(num_splits);
    device const float2 *ml2 = reinterpret_cast<device const float2 *>(part_ml) + base_idx;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float4 o_sum = float4(0.0f);
    float l_sum = 0.0f;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            o_sum = fma(((device const float4 *)part_o)[(base_idx + sp) * 32ull + simd_lane], w, o_sum);
            l_sum = fma(ml.y, w, l_sum);
        }
    }
    const float4 o_norm = (l_sum > 0.0f) ? (o_sum / l_sum) : float4(0.0f);
    const uint64_t q_off4 = (uint64_t(r) * 4096ull + uint64_t(qh) * 128ull) >> 2;
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    if (skip_ob == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    if (t16_mode == 255u) return;

    const uint t16_tot = (t16_mode >= 2u && t16_mode <= 16u) ? t16_mode : 0u;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    if (t16_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, r, col, 4096u, ob);
        if (r == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
        }
    }
    const float ob_es = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float hs64 = simd16_sum(ob_es);
        if ((simd_lane & 15u) == 0u) {
            const uint g64 = qh * 2u + (simd_lane >> 4);
            x_sum[uint64_t(r) * 64ull + uint64_t(g64)] = hs64;
            if (t16_tot != 0u && t16_tot < padM && r == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64ull + uint64_t(g64)] = 0.0f;
            }
        }
    } else {
        const float hs = simd_sum(ob_es);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            x_sum[uint64_t(r) * 16ull + uint64_t(grp)] = sg_s[0] + sg_s[1];
            if (t16_tot != 0u && t16_tot < padM && r == 0u) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
            }
        }
    }
}

// 26.6 Batched KV Compaction Across All Active Lanes
// grid = (nSteps, nCompact, 1), tpg = (256, 1, 1)
kernel void mg_compact_kv_all_batched(
    device const MGKvDesc *kv_descs   [[buffer(0)]],
    device const uint     *path_all   [[buffer(1)]],
    device const uint     *batch_meta [[buffer(2)]],
    constant MGParams     &p          [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]])
{
    const uint n_steps = p.u[0];
    const uint n_compact = p.u[1];
    const uint sl_mask = (p.u[2] != 0u) ? p.u[2] : 4095u;
    const uint step = gid.x;
    const uint c = gid.y;
    if (step >= n_steps || c >= n_compact) return;

    const uint lane = batch_meta[1536u + c * 4u + 0u];
    const uint base_pos = batch_meta[1536u + c * 4u + 1u];
    const uint depth = batch_meta[1536u + c * 4u + 2u];
    const uint pfx_len = batch_meta[1536u + c * 4u + 3u];
    const uint pbase = base_pos - pfx_len;
    const MGKvDesc kd = kv_descs[uint64_t(lane) * uint64_t(n_steps) + uint64_t(step)];
    const uint is_sl = kd.is_sliding;
    device const uint *path_buf = path_all + uint64_t(lane) * 16ull;

    for (uint d = 1u; d <= depth; ++d) {
        const uint src_node = path_buf[d];
        if (src_node == d) continue;
        const uint dst_slot = (is_sl != 0u) ? ((pbase + d) & sl_mask) : (pbase + d);
        const uint src_slot = (is_sl != 0u) ? ((pbase + src_node) & sl_mask) : (pbase + src_node);
        kd.kc[uint64_t(dst_slot) * 256ull + uint64_t(lid)] = kd.kc[uint64_t(src_slot) * 256ull + uint64_t(lid)];
        kd.vc[uint64_t(dst_slot) * 256ull + uint64_t(lid)] = kd.vc[uint64_t(src_slot) * 256ull + uint64_t(lid)];
    }
}

// 26.7 Batched Draft Dynamic Conv (1 dispatch for all nAct * blockR rows!)
// grid = (H / 256, totalRows, 1), tpg = (256, 1, 1)
kernel void mg_draft_conv_dyn_batched(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device bfloat       *out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    device bfloat       *x_t16    [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint totalRows = p.u[0];
    const uint H = p.u[1];
    const uint stage = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint skip_ob = p.u[4];
    const uint no_t16 = p.u[5]; // 0=emit t16+xsum, 1=no t16 (emit xsum), 2=M5 NAX (no t16, no xsum)
    const uint blockR = p.u[6];
    const uint groups = H >> 8;
    const uint g = gid.x;
    const uint r = gid.y;
    threadgroup float sg_s[8];
    if (r >= totalRows || g >= groups) return;

    const uint c = (g << 8) + lid;
    const uint64_t idx = uint64_t(r) * uint64_t(H) + uint64_t(c);
    const uint local_r = (blockR > 0u) ? (r % blockR) : r;
    const uint cg = c >> 4;
    const uint dyn_groups = H >> 4;

    const uint64_t bk0 = uint64_t(stage * 2u) * uint64_t(H) + uint64_t(c);
    const uint64_t bk1 = uint64_t(stage * 2u + 1u) * uint64_t(H) + uint64_t(c);
    const uint64_t dn0 = uint64_t((r * 2u + stage) * 2u) * uint64_t(dyn_groups) + uint64_t(cg);
    const uint64_t dn1 = uint64_t((r * 2u + stage) * 2u + 1u) * uint64_t(dyn_groups) + uint64_t(cg);

    const float w0 = float(base_k[bk0]) + dyn[dn0];
    float acc = w0 * inp[idx];
    if (local_r >= 1u) {
        const float w1 = float(base_k[bk1]) + dyn[dn1];
        acc = fma(w1, inp[uint64_t(r - 1u) * uint64_t(H) + uint64_t(c)], acc);
    }

    if (stage == 0u) {
        const bfloat ob = bfloat(acc);
        if (skip_ob == 0u) out_bf16[idx] = ob;
        if (no_t16 == 2u) return;
        const bool emit_t16 = (no_t16 == 0u) && (totalRows >= 2u && totalRows <= 16u);
        const uint padR = (totalRows <= 8u) ? 8u : 16u;
        if (emit_t16) {
            x_t16[t16_k64_flat_idx_m16(r, c, H)] = ob;
            if (r == 0u && totalRows < padR) {
                for (uint zr = totalRows; zr < padR; ++zr) x_t16[t16_k64_flat_idx_m16(zr, c, H)] = bfloat(0.0f);
            }
        }
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gs64_mode != 0u) {
            if (lid < 4u) {
                x_sum[uint64_t(r) * uint64_t(groups << 2) + uint64_t((g << 2) + lid)] =
                    sg_s[lid * 2u] + sg_s[lid * 2u + 1u];
                if (emit_t16 && r == 0u && totalRows < padR) {
                    for (uint zr = totalRows; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups << 2) + uint64_t((g << 2) + lid)] = 0.0f;
                }
            }
        } else if (lid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
            if (emit_t16 && r == 0u && totalRows < padR) {
                for (uint zr = totalRows; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups) + uint64_t(g)] = 0.0f;
            }
        }
    } else {
        stream[idx] += acc;
    }
}

// 26.8 Batched Fused Draft Q + K Head RMSNorm + RoPE
// grid = (40, totalRows, 1), tpg = (64, 1, 1)
kernel void mg_draft_qk_norm_rope_batched(
    device float        *Q          [[buffer(0)]],
    device const float  *K_in       [[buffer(1)]],
    device const float  *V_in       [[buffer(2)]],
    device const bfloat *q_norm     [[buffer(3)]],
    device const bfloat *k_norm     [[buffer(4)]],
    device bfloat       *K_blk      [[buffer(5)]],
    device bfloat       *V_blk      [[buffer(6)]],
    device const uint   *batch_meta [[buffer(7)]],
    constant MGParams   &p          [[buffer(11)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint lid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint totalRows = p.u[0];
    const uint blockR = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const float theta = as_type<float>(p.u[3]);
    const uint h = gid.x;
    const uint r = gid.y;
    if (h >= 40u || r >= totalRows) return;

    const uint k_slot = r / blockR;
    const uint local_r = r % blockR;
    const uint anchor_pos = batch_meta[1024u + k_slot * 8u + 2u];
    const uint pos = anchor_pos + local_r;

    const float inv_freq = exp(-log(theta) * (float(lid * 2u) / 128.0f));
    const float ang = float(pos) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);

    threadgroup float sg_buf[2];
    if (h < 32u) {
        const uint64_t off = uint64_t(r) * 4096ull + uint64_t(h) * 128ull;
        float a = Q[off + lid];
        float b = Q[off + lid + 64u];
        const float sq = simd_sum(a * a + b * b);
        if (simd_lane == 0u) sg_buf[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
        a = a * inv * float(q_norm[lid]);
        b = b * inv * float(q_norm[lid + 64u]);
        Q[off + lid] = a * cs - b * sn;
        Q[off + lid + 64u] = b * cs + a * sn;
    } else {
        const uint kvh = h - 32u;
        const uint64_t off = uint64_t(r) * 1024ull + uint64_t(kvh) * 128ull;
        float a = K_in[off + lid];
        float b = K_in[off + lid + 64u];
        const float sq = simd_sum(a * a + b * b);
        if (simd_lane == 0u) sg_buf[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
        a = a * inv * float(k_norm[lid]);
        b = b * inv * float(k_norm[lid + 64u]);
        K_blk[off + lid] = bfloat(a * cs - b * sn);
        K_blk[off + lid + 64u] = bfloat(b * cs + a * sn);
        V_blk[off + lid] = bfloat(V_in[off + lid]);
        V_blk[off + lid + 64u] = bfloat(V_in[off + lid + 64u]);
    }
}

// 26.9 Batched Draft GQA 4:1 Attention (M3 fallback & blockR > 8)
// grid = (8, totalRows, 1), tpg = (128, 1, 1)
kernel void mg_draft_attn_gqa4_batched(
    device const float  *Q          [[buffer(0)]],
    device const bfloat *K_ring_all [[buffer(1)]],
    device const bfloat *V_ring_all [[buffer(2)]],
    device const bfloat *K_blk_all  [[buffer(3)]],
    device const bfloat *V_blk_all  [[buffer(4)]],
    device bfloat       *Out_bf16   [[buffer(5)]],
    device float        *x_sum      [[buffer(6)]],
    device const uint   *batch_meta [[buffer(7)]],
    constant MGParams   &p          [[buffer(11)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint lid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint totalRows = p.u[0];
    const uint blockR = p.u[1];
    const uint gs64_mode = p.u[2];
    const uint skip_xsum = p.u[3];
    const uint kvh = gid.x;
    const uint r = gid.y;
    threadgroup bfloat4 sK[8][32];
    threadgroup bfloat4 sV[8][32];
    threadgroup float sg_s[4];
    if (kvh >= 8u || r >= totalRows) return;

    const uint k_slot = r / blockR;
    const uint local_r = r % blockR;
    const uint lane = batch_meta[1024u + k_slot * 8u + 0u];
    const uint anchor_pos = batch_meta[1024u + k_slot * 8u + 2u];
    const uint ctx_len = batch_meta[1024u + k_slot * 8u + 3u];
    const uint qh = kvh * 4u + simd_id;

    const uint q_pos = anchor_pos + local_r;
    const uint start_p = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(r) * 4096ull + uint64_t(qh) * 128ull) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    device const bfloat4 *Kr4 = (device const bfloat4 *)(K_ring_all + uint64_t(lane) * 2097152ull);
    device const bfloat4 *Vr4 = (device const bfloat4 *)(V_ring_all + uint64_t(lane) * 2097152ull);
    device const bfloat4 *Kb4 = (device const bfloat4 *)(K_blk_all + uint64_t(k_slot * blockR) * 1024ull);
    device const bfloat4 *Vb4 = (device const bfloat4 *)(V_blk_all + uint64_t(k_slot * blockR) * 1024ull);

    if (ctx_len > start_p) {
        const uint ring_keys = ctx_len - start_p;
        const uint ld_s0 = lid >> 5;
        const uint ld_l  = lid & 31u;
        for (uint step_blk = 0u; step_blk < ring_keys; step_blk += 8u) {
            const uint blk_len = min(8u, ring_keys - step_blk);
            if (ld_s0 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s0) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024ull + uint64_t(kvh) * 128ull) >> 2;
                sK[ld_s0][ld_l] = Kr4[off4 + ld_l];
                sV[ld_s0][ld_l] = Vr4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 4u;
            if (ld_s1 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s1) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024ull + uint64_t(kvh) * 128ull) >> 2;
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

    for (uint b = 0u; b < blockR; ++b) {
        const uint64_t kv_off4 = (uint64_t(b) * 1024ull + uint64_t(kvh) * 128ull) >> 2;
        const float4 k4 = float4(Kb4[kv_off4 + simd_lane]);
        const float score = simd_sum(dot(q4, k4)) * scale_log2;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
        const float beta = exp2(score - m_new);
        const float4 v4 = float4(Vb4[kv_off4 + simd_lane]);
        acc = fma(v4, beta, acc * alpha);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
    }

    const float4 o_norm = (l_i > 0.0f) ? (acc / l_i) : float4(0.0f);
    const bfloat4 ob = bfloat4(o_norm);
    ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    if (skip_xsum != 0u) return;

    const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float s64 = simd16_sum(elem_s);
        if ((simd_lane & 15u) == 0u) {
            const uint half_id = simd_lane >> 4;
            x_sum[uint64_t(r) * 64ull + uint64_t(qh * 2u + half_id)] = s64;
        }
    } else {
        const float hs = simd_sum(elem_s);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 2u) {
            x_sum[uint64_t(r) * 16ull + uint64_t(kvh * 2u + lid)] = sg_s[lid * 2u] + sg_s[lid * 2u + 1u];
        }
    }
}

// 26.10 Batched Draft Tree Selector (1 dispatch for all nAct lanes!)
// grid = (nAct, 1, 1), tpg = (512, 1, 1)
kernel void mg_draft_select_tree_batched(
    device const float  *top_vals_all [[buffer(0)]],
    device const uint   *top_ids_all  [[buffer(1)]],
    device const float  *P_h_all      [[buffer(2)]],
    device const bfloat *A_pred       [[buffer(3)]],
    device const bfloat *B_succ       [[buffer(4)]],
    device const uint   *hist_all     [[buffer(5)]],
    device uint         *tok_in_all   [[buffer(6)]],
    device uint         *pos_all      [[buffer(7)]],
    device uint         *msk_all      [[buffer(8)]],
    device uint         *par_all      [[buffer(9)]],
    device const uint   *batch_meta   [[buffer(10)]],
    constant MGParams   &p            [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint nAct = p.u[1];
    if (gid >= nAct) return;

    const uint P = p.u[0];
    const uint M_tree = min(p.u[3], 16u);
    const uint rank = p.u[5];
    const uint rank4 = rank >> 2;
    const uint eos1 = p.u[7];
    const uint eos2 = p.u[8];
    const uint cal_raw = p.u[9];
    const uint int8_mode = p.u[11];
    const uint v_cb = p.u[12];
    const float gamma = (cal_raw == 0u) ? 0.92f : (float(cal_raw & 0xFFu) * 0.01f);
    const float tail_k = (cal_raw == 0u) ? 2.0f : (float((cal_raw >> 8) & 0xFFu) * 0.1f);

    const uint lane_id = batch_meta[1024u + gid * 8u + 0u];
    const uint anchor_tok = batch_meta[1024u + gid * 8u + 1u];
    const uint base_pos = batch_meta[1024u + gid * 8u + 2u];
    const uint hist_pack = batch_meta[1024u + gid * 8u + 4u];

    const uint hist_len = min(hist_pack & 15u, 7u);
    const uint hist_mlen_raw = (hist_pack >> 4) & 127u;
    const uint hist_mlen = (hist_len > 0u && hist_mlen_raw < 3u) ? 3u : hist_mlen_raw;
    const uint hist_lb = (hist_mlen >= 64u) ? 5u : (hist_mlen >= 32u) ? 4u : (hist_mlen >= 16u) ? 3u :
                         (hist_mlen >= 8u) ? 2u : (hist_mlen >= 4u) ? 1u : 0u;

    const uint p_off = gid * P;
    device const float *top_vals = top_vals_all + uint64_t(p_off) * 16ull;
    device const uint  *top_ids  = top_ids_all  + uint64_t(p_off) * 16ull;
    device const float *P_h      = P_h_all      + uint64_t(p_off) * uint64_t(rank);
    device const uint  *hist_toks   = hist_all   + uint64_t(lane_id) * 16ull;
    device uint        *tok_in_buf  = tok_in_all + uint64_t(gid) * uint64_t(M_tree);
    device uint        *pos_buf     = pos_all    + uint64_t(lane_id) * 16ull;
    device uint        *tree_msk    = msk_all    + uint64_t(lane_id) * 16ull;
    device uint        *parents_buf = par_all    + uint64_t(lane_id) * 16ull;

    threadgroup uint  node_tok[16];
    threadgroup uint  node_depth[16];
    threadgroup uint  node_parent[16];
    threadgroup uint  node_mask[16];
    threadgroup float node_logp[16];
    threadgroup uint  node_on_chain[16];
    threadgroup float node_chain_lp[16];

    threadgroup uint  pool_tok[64];
    threadgroup uint  pool_par[64];
    threadgroup uint  pool_dep[64];
    threadgroup float pool_lp[64];
    threadgroup float pool_clp[64];
    threadgroup uint  pool_used[64];
    threadgroup uint  pool_sz[1];

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_n[1];
    threadgroup uint  shared_u[1];
    threadgroup uint  shared_eff_hist[1];

    if (lid == 0u) {
        uint eh = 0u;
        const uint max_h = min(hist_len, P);
        for (uint h = 0u; h < max_h; ++h) {
            const uint htok = hist_toks[h];
            if (htok == eos1 || htok == eos2) break;
            eh++;
        }
        shared_eff_hist[0] = eh;
        node_tok[0] = anchor_tok;
        node_depth[0] = 0u;
        node_parent[0] = 0u;
        node_mask[0] = 1u;
        node_logp[0] = 0.0f;
        node_on_chain[0] = (eh > 0u) ? 1u : 0u;
        node_chain_lp[0] = 0.0f;
        pool_sz[0] = 0u;
        shared_n[0] = 1u;
        shared_u[0] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eff_hist = shared_eff_hist[0];

    for (uint iter = 0u; iter + 1u < M_tree; ++iter) {
        const uint cur_n = shared_n[0];
        if (cur_n >= M_tree) break;
        const uint u = shared_u[0];
        const bool prev_is_eos = (u < cur_n) && (node_tok[u] == eos1 || node_tok[u] == eos2);
        const bool do_score = (u < cur_n) && (node_depth[u] < P) && !prev_is_eos;

        if (do_score) {
            const uint pos_i = node_depth[u];
            const uint prev_tok = node_tok[u];
            const uint j = simd_id;
            const uint cand = top_ids[uint64_t(pos_i) * 16ull + uint64_t(j)];
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * 16ull + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            if (do_score) {
                const uint pos_i = node_depth[u];
                const float base_lp = node_logp[u];
                const float inv_temp = (p.u[6] != 0u) ? (float(p.u[6]) * 0.01f) : 1.0f;
                const bool in16 = (simd_lane < 16u);
                const float sc_raw = in16 ? cand_sc[simd_lane] : -INFINITY;
                const uint  tok    = in16 ? cand_id[simd_lane] : eos1;
                const float sc     = in16 ? (sc_raw * inv_temp) : -INFINITY;
                const float sc_mn  = in16 ? sc : INFINITY;
                const float mx = simd_max(sc);
                const float mn = simd_min(sc_mn);
                const float ex = in16 ? exp(sc - mx) : 0.0f;
                const float sum_e = simd_sum(ex);
                const float tail_mass = tail_k * exp(mn - mx);
                const float lse = mx + log(max(sum_e + tail_mass, 1e-20f));
                const float decay = pow(gamma, float(pos_i));
                const float log_decay = log(max(decay, 1e-6f));

                bool elig = in16 && (tok != eos1) && (tok != eos2);
                if (elig) {
                    for (uint c = 1u; c < cur_n; ++c) {
                        if (node_parent[c] == u && node_tok[c] == tok) { elig = false; break; }
                    }
                }
                const uint max_fan = (pos_i == 0u) ? 4u : ((pos_i == 1u) ? 3u : 2u);
                const uint p_start = pool_sz[0];
                uint top0_tok = 0xFFFFFFFFu;
                for (uint f = 0u; f < max_fan; ++f) {
                    float bv = elig ? sc_raw : -INFINITY;
                    uint  bj = elig ? simd_lane : 16u;
                    #pragma unroll
                    for (uint offset = 8u; offset > 0u; offset >>= 1) {
                        const float ov = simd_shuffle_down(bv, offset);
                        const uint  oj = simd_shuffle_down(bj, offset);
                        if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
                    }
                    const uint win_j = simd_broadcast_first(bj);
                    if (win_j >= 16u) break;
                    const uint  win_tok = simd_shuffle(tok, ushort(win_j));
                    const float win_s   = simd_shuffle(sc, ushort(win_j));
                    if (f == 0u) top0_tok = win_tok;
                    if (tok == win_tok) elig = false;
                    if (simd_lane == 0u && pool_sz[0] < 64u) {
                        const uint ps = pool_sz[0];
                        const float lp = base_lp + (win_s - lse) + log_decay;
                        pool_tok[ps] = win_tok;
                        pool_par[ps] = u;
                        pool_dep[ps] = pos_i + 1u;
                        pool_lp[ps] = lp;
                        pool_clp[ps] = -INFINITY;
                        pool_used[ps] = 0u;
                        pool_sz[0] = ps + 1u;
                    }
                }

                if (node_on_chain[u] != 0u && pos_i < eff_hist) {
                    const uint htok = hist_toks[pos_i];
                    const bool in_cand = simd_any(in16 && (tok == htok));
                    const uint agr = (htok == top0_tok) ? 0u : (in_cand ? 1u : 2u);
                    const uint db = (pos_i == 0u) ? 0u : (pos_i == 1u) ? 1u : (pos_i <= 3u) ? 2u : 3u;
                    const float rate = kLookupPrior[hist_lb][db][agr];
                    const float clp = node_chain_lp[u] + log(max(rate, 1e-6f));
                    if (simd_lane == 0u) {
                        const uint cur_psz = pool_sz[0];
                        uint found_pi = 64u;
                        for (uint pi = p_start; pi < cur_psz; ++pi) {
                            if (pool_tok[pi] == htok) { found_pi = pi; break; }
                        }
                        if (found_pi < 64u) {
                            pool_lp[found_pi] = max(pool_lp[found_pi], clp);
                            pool_clp[found_pi] = clp;
                        } else if (cur_psz < 64u) {
                            bool exists = false;
                            for (uint c = 1u; c < cur_n; ++c) {
                                if (node_parent[c] == u && node_tok[c] == htok) { exists = true; break; }
                            }
                            if (!exists) {
                                pool_tok[cur_psz] = htok;
                                pool_par[cur_psz] = u;
                                pool_dep[cur_psz] = pos_i + 1u;
                                pool_lp[cur_psz] = clp;
                                pool_clp[cur_psz] = clp;
                                pool_used[cur_psz] = 0u;
                                pool_sz[0] = cur_psz + 1u;
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint p_sz = pool_sz[0];
            float blp = -INFINITY;
            uint  bpi = 64u;
            if (simd_lane < p_sz && pool_used[simd_lane] == 0u) {
                blp = pool_lp[simd_lane];
                bpi = simd_lane;
            }
            const uint pi1 = simd_lane + 32u;
            if (pi1 < p_sz && pool_used[pi1] == 0u) {
                const float lp1 = pool_lp[pi1];
                if (lp1 > blp) { blp = lp1; bpi = pi1; }
            }
            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1) {
                const float olp = simd_shuffle_down(blp, offset);
                const uint  opi = simd_shuffle_down(bpi, offset);
                if (olp > blp || (olp == blp && opi < bpi)) { blp = olp; bpi = opi; }
            }
            if (simd_lane == 0u) {
                if (bpi < 64u) {
                    pool_used[bpi] = 1u;
                    const uint idx = shared_n[0];
                    const uint par = pool_par[bpi];
                    const uint dep = pool_dep[bpi];
                    const uint ptok = pool_tok[bpi];
                    node_tok[idx] = ptok;
                    node_depth[idx] = dep;
                    node_parent[idx] = par;
                    node_mask[idx] = node_mask[par] | (1u << idx);
                    node_logp[idx] = pool_lp[bpi];
                    const bool on_c = (node_on_chain[par] != 0u) && (dep <= eff_hist) && (ptok == hist_toks[dep - 1u]);
                    node_on_chain[idx] = on_c ? 1u : 0u;
                    node_chain_lp[idx] = on_c ? ((pool_clp[bpi] > -1e30f) ? pool_clp[bpi] : pool_lp[bpi]) : -INFINITY;
                    shared_n[0] = idx + 1u;
                    shared_u[0] = idx;
                } else {
                    shared_u[0] = 16u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < M_tree) {
        const uint n_valid = shared_n[0];
        if (lid < n_valid) {
            tok_in_buf[lid] = node_tok[lid];
            pos_buf[lid] = mg_tag_pos(lane_id, base_pos + node_depth[lid]);
            tree_msk[lid] = node_mask[lid];
            parents_buf[lid] = node_parent[lid];
        } else {
            tok_in_buf[lid] = anchor_tok;
            pos_buf[lid] = mg_tag_pos(lane_id, base_pos);
            tree_msk[lid] = 1u | (1u << lid);
            parents_buf[lid] = 0u;
        }
    }
}

// 26.11 Batched Draft Chain Selector (1 dispatch for all nAct lanes!)
// grid = (nAct, 1, 1), tpg = (512, 1, 1)
kernel void mg_draft_select_chain_batched(
    device const float  *top_vals_all [[buffer(0)]],
    device const uint   *top_ids_all  [[buffer(1)]],
    device const float  *P_h_all      [[buffer(2)]],
    device const bfloat *A_pred       [[buffer(3)]],
    device const bfloat *B_succ       [[buffer(4)]],
    device uint         *out_all      [[buffer(5)]],
    device const uint   *batch_meta   [[buffer(6)]],
    constant MGParams   &p            [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint nAct = p.u[1];
    if (gid >= nAct) return;

    const uint P = p.u[0];
    const uint K_top = p.u[2];
    const uint rank = p.u[3];
    const uint int8_mode = p.u[4];
    const uint v_cb = p.u[5];
    const uint blockR = P + 1u;
    const uint rank4 = rank >> 2;
    const uint anchor_tok = batch_meta[1024u + gid * 8u + 1u];

    const uint p_off = gid * P;
    device const float *top_vals = top_vals_all + uint64_t(p_off) * uint64_t(K_top);
    device const uint  *top_ids  = top_ids_all  + uint64_t(p_off) * uint64_t(K_top);
    device const float *P_h      = P_h_all      + uint64_t(p_off) * uint64_t(rank);
    device uint        *out_chain = out_all + uint64_t(gid) * uint64_t(blockR);

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_prev[1];

    if (lid == 0u) {
        out_chain[0] = anchor_tok;
        shared_prev[0] = anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos_i = 0u; pos_i < P; ++pos_i) {
        const uint prev_tok = shared_prev[0];
        const uint j = simd_id;
        if (j < K_top) {
            const uint cand = top_ids[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)];
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    const float4 ap = float4(A4[c4]) * P4[c4];
                    acc += dot(ap, float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float best_sc = -INFINITY;
            uint best_tok = 0u;
            for (uint k = 0u; k < K_top; ++k) {
                if (cand_sc[k] > best_sc) {
                    best_sc = cand_sc[k];
                    best_tok = cand_id[k];
                }
            }
            out_chain[pos_i + 1u] = best_tok;
            shared_prev[0] = best_tok;
        }
        if (pos_i + 1u < P) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 26.12 Batched Draft Context Commit K-Norm + RoPE + Ring Write (1 dispatch/layer!)
// grid = (8, totalT, 1), tpg = (64, 1, 1)
kernel void mg_draft_knorm_rope_kv_batched(
    device const float  *K_in       [[buffer(0)]],
    device const float  *V_in       [[buffer(1)]],
    device const bfloat *k_norm     [[buffer(2)]],
    device bfloat       *K_ring_all [[buffer(3)]],
    device bfloat       *V_ring_all [[buffer(4)]],
    device const uint   *batch_meta [[buffer(5)]],
    constant MGParams   &p          [[buffer(11)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint lid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint totalT = p.u[0];
    const float eps = as_type<float>(p.u[1]);
    const float theta = as_type<float>(p.u[2]);
    const uint kvh = gid.x;
    const uint r = gid.y;
    if (kvh >= 8u || r >= totalT) return;

    const uint lane = batch_meta[2048u + r];
    const uint pos = batch_meta[2304u + r];

    const uint64_t src_off = uint64_t(r) * 1024ull + uint64_t(kvh) * 128ull;
    float a = K_in[src_off + lid];
    float b = K_in[src_off + lid + 64u];

    threadgroup float sg_buf[2];
    const float sq = simd_sum(a * a + b * b);
    if (simd_lane == 0u) sg_buf[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
    a = a * inv * float(k_norm[lid]);
    b = b * inv * float(k_norm[lid + 64u]);

    const float inv_freq = exp(-log(theta) * (float(lid * 2u) / 128.0f));
    const float ang = float(pos) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float ra = a * cs - b * sn;
    const float rb = b * cs + a * sn;

    const uint slot = pos & 2047u;
    const uint64_t dst_off = uint64_t(lane) * 2097152ull + uint64_t(slot) * 1024ull + uint64_t(kvh) * 128ull;
    K_ring_all[dst_off + lid] = bfloat(ra);
    K_ring_all[dst_off + lid + 64u] = bfloat(rb);
    V_ring_all[dst_off + lid] = bfloat(V_in[src_off + lid]);
    V_ring_all[dst_off + lid + 64u] = bfloat(V_in[src_off + lid + 64u]);
}

// ============================================================================
// 27. PR 5: Apple10 M=1 Roofline Winners, M=2..4 Multi-Row h4f GEMV, & W8A8 Quant
// ============================================================================
inline void mg_m5_unpack_q4_h4(uint a, thread half4 &q0, thread half4 &q1) {
    const ushort4 u0 = ushort4(a & 15u, (a >> 4) & 15u, (a >> 8) & 15u, (a >> 12) & 15u) | ushort4(0x6400u);
    const ushort4 u1 = ushort4((a >> 16) & 15u, (a >> 20) & 15u, (a >> 24) & 15u, (a >> 28) & 15u) | ushort4(0x6400u);
    q0 = as_type<half4>(u0) - half4(1024.0h);
    q1 = as_type<half4>(u1) - half4(1024.0h);
}

inline float mg_m5_silu_f32(float g) {
    return g / (1.0f + exp2(-g * 1.4426950408889634f));
}

inline float mg_m5_softcap_f32(float v, uint apply_softcap, float mult, float softcap) {
    return (apply_softcap != 0u) ? (softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f))) : v;
}

// 27.1 Track A: M=1 Vectorized uint4 8-lane GEMV (4 parallel rows/SG, 16 or 32 rows/TG, SK=1 zero-SAL fast path)
template <uint R_LOOP, uint QMODE>
kernel void mg_m5_m1_u4_8lane_impl(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr uint ROWS_TG = 16u * R_LOOP;
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.y;
    const uint row_tg = gid.x * ROWS_TG;
    if (row_tg >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint nt = row_tg >> 5;
    const uint grp = simd_lane >> 3;
    const uint l8  = simd_lane & 7u;
    const uint r_loc = (row_tg & 31u) + simd_id * (4u * R_LOOP) + grp;
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[R_LOOP];
    #pragma unroll
    for (uint rl = 0u; rl < R_LOOP; ++rl) acc[rl] = 0.0f;

    if constexpr (QMODE == 2u) {
        const uint sub_s = l8 >> 1;
        device const uint4 *wp_u4   = reinterpret_cast<device const uint4 *>(d.wp);
        device const uint  *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            const uint col4 = (g << 6) + (l8 << 3);
            const float4 x0 = float4(X4[col4 + 0u]), x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]), x3 = float4(X4[col4 + 3u]);
            const float4 x4 = float4(X4[col4 + 4u]), x5 = float4(X4[col4 + 5u]);
            const float4 x6 = float4(X4[col4 + 6u]), x7 = float4(X4[col4 + 7u]);
            const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint rl = 0u; rl < R_LOOP; ++rl) {
                const uint r = r_loc + rl * 4u;
                device const uint4 *pw = wp_u4 + tidx * 512ull + uint64_t(r) * 16ull + uint64_t(l8) * 2ull;
                const uint4 w0 = pw[0], w1 = pw[1];
                const float2 so = mg_unpack_bf16_sc_mid(wso_u32[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)]);
                const float d0 = q8_raw_dot_u32x2(w0.xy, x0, x1) + q8_raw_dot_u32x2(w0.zw, x2, x3)
                               + q8_raw_dot_u32x2(w1.xy, x4, x5) + q8_raw_dot_u32x2(w1.zw, x6, x7);
                acc[rl] = fma(so.y, xsum, fma(so.x, d0, acc[rl]));
            }
        }
    } else {
        const uint sub_s = l8 >> 1;
        device const uint4 *wp_u4 = reinterpret_cast<device const uint4 *>(d.wp);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            const uint col4 = (g << 6) + (l8 << 3);
            const float4 x0 = float4(X4[col4 + 0u]), x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]), x3 = float4(X4[col4 + 3u]);
            const float4 x4 = float4(X4[col4 + 4u]), x5 = float4(X4[col4 + 5u]);
            const float4 x6 = float4(X4[col4 + 6u]), x7 = float4(X4[col4 + 7u]);
            const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint rl = 0u; rl < R_LOOP; ++rl) {
                const uint r = r_loc + rl * 4u;
                const uint4 w = wp_u4[tidx * 256ull + uint64_t(r) * 8ull + uint64_t(l8)];
                const float2 so = (QMODE == 1u)
                    ? float2(d.wso[tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r)])
                    : float2(d.wso[tidx * 32ull + uint64_t(r)]);
                const float d0 = q4_h4f_raw_dot_u32(w.x, x0, x1) + q4_h4f_raw_dot_u32(w.y, x2, x3)
                               + q4_h4f_raw_dot_u32(w.z, x4, x5) + q4_h4f_raw_dot_u32(w.w, x6, x7);
                acc[rl] = fma(so.y, xsum, fma(so.x, d0, acc[rl]));
            }
        }
    }

    float tot[R_LOOP];
    #pragma unroll
    for (uint rl = 0u; rl < R_LOOP; ++rl) tot[rl] = simd8_sum(acc[rl]);

    if (SK == 1u) {
        if (l8 == 0u) {
            #pragma unroll
            for (uint rl = 0u; rl < R_LOOP; ++rl) {
                const uint col = row_tg + simd_id * (4u * R_LOOP) + rl * 4u + grp;
                if (col < N) Y[uint64_t(col)] = mg_m5_softcap_f32(tot[rl], apply_softcap, mult, softcap);
            }
        }
        return;
    }

    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * uint64_t(ROWS_TG);
    const uint64_t my_off = tile_base + uint64_t(sk) * uint64_t(ROWS_TG);
    if (l8 == 0u) {
        #pragma unroll
        for (uint rl = 0u; rl < R_LOOP; ++rl) {
            PartSal[my_off + uint64_t(simd_id * (4u * R_LOOP) + rl * 4u + grp)] = tot[rl];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (lid < ROWS_TG && row_tg + lid < N) {
        float sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                sum = sum + PartSal[tile_base + uint64_t(s) * uint64_t(ROWS_TG) + uint64_t(lid)];
            }
        }
        Y[uint64_t(row_tg + lid)] = mg_m5_softcap_f32(sum, apply_softcap, mult, softcap);
    }
}

// 27.2 Track A: M=1 Pre-Scaled Q8 Single GEMV (r4_n16, SK=1, ZERO SAL, ZERO xsum)
kernel void mg_m5_m1_q8_presc_r4(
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
    const uint row_tg = gid * 16u;
    if (row_tg >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + simd_id * 4u;
    const uint sub_s = simd_lane >> 3;
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;
    device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(d.wp);
    device const uint *wso_u32 = reinterpret_cast<device const uint *>(d.wso);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0u; g < G; ++g) {
        const uint64_t tidx = nt_g_base + uint64_t(g);
        const uint col4 = (g << 6) + (simd_lane << 1);
        const float4 x0 = float4(X4[col4]);
        const float4 x1 = float4(X4[col4 + 1u]);
        const uint64_t wp_off = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
        const uint64_t wso_off = tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint2 a = wp_u2[wp_off + r * 32u];
            const float2 so = mg_unpack_bf16_sc_mid(wso_u32[wso_off + r]);
            acc[r] += dot(x0, fma(float4(as_type<char4>(a.x)), so.x, so.y))
                    + dot(x1, fma(float4(as_type<char4>(a.y)), so.x, so.y));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float tot = simd_sum(acc[r]);
        const uint col = row_tg + simd_id * 4u + r;
        if (simd_lane == 0u && col < N) {
            Y[uint64_t(col)] = mg_m5_softcap_f32(tot, apply_softcap, mult, softcap);
        }
    }
}

// 27.3 Track A: M=1 Pre-Scaled Multi-Projection GEMV with in-TG KS-split (16 rows/TG, ZERO SAL)
template <uint QMODE, uint KS>
kernel void mg_m5_m1_multi_ks_impl(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    constant MGParams         &p      [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    constexpr uint R_PER_SG = 4u;
    constexpr uint ROWS_TG = 16u;
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint n_glob = gid * ROWS_TG;
    uint pi = 0u, row_tg = 0u, acc_n = 0u;
    bool found = false;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; row_tg = n_glob - acc_n; found = true; break; }
        acc_n += Ni;
    }
    if (!found) return;
    const MGLinearDesc d = descs[desc_base + pi];
    if (row_tg >= d.N) return;

    const uint ks = simd_id >> 2;
    const uint sg_n = simd_id & 3u;
    const uint G = K >> 8;
    const uint g_beg = (ks * G) / KS;
    const uint g_end = ((ks + 1u) * G) / KS;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + sg_n * R_PER_SG;
    const uint sub_s = simd_lane >> 3;
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float acc[R_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (QMODE == 2u) {
        device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(d.wp);
        device const uint *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
            const uint64_t wp_off = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
            const uint64_t wso_off = tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base);
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint2 a = wp_u2[wp_off + r * 32u];
                const float2 so = mg_unpack_bf16_sc_mid(wso_u32[wso_off + r]);
                acc[r] += dot(x0, fma(float4(as_type<char4>(a.x)), so.x, so.y))
                        + dot(x1, fma(float4(as_type<char4>(a.y)), so.x, so.y));
            }
        }
    } else {
        device const uint *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
            const uint64_t wp_off = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
            const uint64_t wso_off = (QMODE == 1u)
                ? (tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base))
                : (tidx * 32ull + uint64_t(r_base));
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                half4 q0, q1;
                mg_m5_unpack_q4_h4(wp_u32[wp_off + r * 32u], q0, q1);
                const float2 so = float2(d.wso[wso_off + r]);
                acc[r] += dot(x0, fma(float4(q0), so.x, so.y)) + dot(x1, fma(float4(q1), so.x, so.y));
            }
        }
    }

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    float tot[R_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r) tot[r] = simd_sum(acc[r]);

    if constexpr (KS == 1u) {
        (void)lid;
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint col = row_tg + sg_n * R_PER_SG + r;
                if (col < d.N) Y[uint64_t(col)] = tot[r];
            }
        }
    } else {
        threadgroup float sRed[KS][ROWS_TG];
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) sRed[ks][sg_n * R_PER_SG + r] = tot[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < ROWS_TG && row_tg + lid < d.N) {
            float s = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < KS; ++k) s += sRed[k][lid];
            Y[uint64_t(row_tg + lid)] = s;
        }
    }
}

// 27.4 Track A: M=1 Fused Gate+Up+SwiGLU with in-TG KS-split (ZERO SAL, ZERO locks!)
template <uint R_PER_SG, uint KS, uint QMODE>
kernel void mg_m5_gu_m1_ks_impl(
    device const bfloat       *X_bf16   [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint gid                            [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr uint ROWS_TG = R_PER_SG * 4u;
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint row_tg = gid * ROWS_TG;
    if (row_tg >= N) return;

    const uint ks = simd_id >> 2;
    const uint sg_n = simd_id & 3u;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + sg_n * R_PER_SG;
    const uint sub_s = simd_lane >> 3;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint g_beg = (ks * G) / KS;
    const uint g_end = ((ks + 1u) * G) / KS;
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    float acc_g[R_PER_SG], acc_u[R_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    if constexpr (R_PER_SG <= 4u) {
        if constexpr (QMODE == 2u) {
            device const uint2 *wpg = reinterpret_cast<device const uint2 *>(dg.wp);
            device const uint2 *wpu = reinterpret_cast<device const uint2 *>(du.wp);
            device const uint *wsog = reinterpret_cast<device const uint *>(dg.wso);
            device const uint *wsou = reinterpret_cast<device const uint *>(du.wso);
            for (uint g = g_beg; g < g_end; ++g) {
                const uint64_t tidx = nt_g_base + uint64_t(g);
                const uint64_t wp_off  = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
                const uint64_t wso_off = tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base);
                const uint col4 = (g << 6) + (simd_lane << 1);
                const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                #pragma unroll
                for (uint r = 0u; r < R_PER_SG; ++r) {
                    const float2 sg_so = mg_unpack_bf16_sc_mid(wsog[wso_off + r]);
                    const float2 su_so = mg_unpack_bf16_sc_mid(wsou[wso_off + r]);
                    acc_g[r] = fma(sg_so.y, xsum, fma(sg_so.x, q8_raw_dot_u32x2(wpg[wp_off + r * 32u], x0, x1), acc_g[r]));
                    acc_u[r] = fma(su_so.y, xsum, fma(su_so.x, q8_raw_dot_u32x2(wpu[wp_off + r * 32u], x0, x1), acc_u[r]));
                }
            }
        } else {
            device const uint *wpg = reinterpret_cast<device const uint *>(dg.wp);
            device const uint *wpu = reinterpret_cast<device const uint *>(du.wp);
            for (uint g = g_beg; g < g_end; ++g) {
                const uint64_t tidx = nt_g_base + uint64_t(g);
                const uint64_t wp_off  = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
                const uint64_t wso_off = (QMODE == 1u)
                    ? (tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base))
                    : (tidx * 32ull + uint64_t(r_base));
                const uint col4 = (g << 6) + (simd_lane << 1);
                const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                #pragma unroll
                for (uint r = 0u; r < R_PER_SG; ++r) {
                    const float2 sg_so = float2(dg.wso[wso_off + r]);
                    const float2 su_so = float2(du.wso[wso_off + r]);
                    acc_g[r] = fma(sg_so.y, xsum, fma(sg_so.x, q4_h4f_raw_dot_u32(wpg[wp_off + r * 32u], x0, x1), acc_g[r]));
                    acc_u[r] = fma(su_so.y, xsum, fma(su_so.x, q4_h4f_raw_dot_u32(wpu[wp_off + r * 32u], x0, x1), acc_u[r]));
                }
            }
        }
    } else {
        for (uint pass = 0u; pass < 2u; ++pass) {
            const MGLinearDesc d = (pass == 0u) ? dg : du;
            float loc[R_PER_SG];
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) loc[r] = 0.0f;
            if constexpr (QMODE == 2u) {
                device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(d.wp);
                device const uint *wso_u32 = reinterpret_cast<device const uint *>(d.wso);
                for (uint g = g_beg; g < g_end; ++g) {
                    const uint64_t tidx = nt_g_base + uint64_t(g);
                    const uint64_t wp_off  = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
                    const uint64_t wso_off = tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base);
                    const uint col4 = (g << 6) + (simd_lane << 1);
                    const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
                    const float4 xs = x0 + x1;
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    #pragma unroll
                    for (uint r = 0u; r < R_PER_SG; ++r) {
                        const float2 so = mg_unpack_bf16_sc_mid(wso_u32[wso_off + r]);
                        loc[r] = fma(so.y, xsum, fma(so.x, q8_raw_dot_u32x2(wp_u2[wp_off + r * 32u], x0, x1), loc[r]));
                    }
                }
            } else {
                device const uint *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
                for (uint g = g_beg; g < g_end; ++g) {
                    const uint64_t tidx = nt_g_base + uint64_t(g);
                    const uint64_t wp_off  = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
                    const uint64_t wso_off = (QMODE == 1u)
                        ? (tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base))
                        : (tidx * 32ull + uint64_t(r_base));
                    const uint col4 = (g << 6) + (simd_lane << 1);
                    const float4 x0 = float4(X4[col4]), x1 = float4(X4[col4 + 1u]);
                    const float4 xs = x0 + x1;
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    #pragma unroll
                    for (uint r = 0u; r < R_PER_SG; ++r) {
                        const float2 so = float2(d.wso[wso_off + r]);
                        loc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(wp_u32[wp_off + r * 32u], x0, x1), loc[r]));
                    }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                if (pass == 0u) acc_g[r] = loc[r]; else acc_u[r] = loc[r];
            }
        }
    }

    float g_tot[R_PER_SG], u_tot[R_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r) {
        g_tot[r] = simd_sum(acc_g[r]);
        u_tot[r] = simd_sum(acc_u[r]);
    }

    threadgroup float2 sRed[KS][ROWS_TG];
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r) {
            sRed[ks][sg_n * R_PER_SG + r] = float2(g_tot[r], u_tot[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < ROWS_TG && row_tg + lid < N) {
        float gs = 0.0f, us = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < KS; ++k) {
            const float2 v = sRed[k][lid];
            gs += v.x;
            us += v.y;
        }
        out_bf16[uint64_t(row_tg + lid)] = bfloat(mg_m5_silu_f32(gs) * us);
    }
}

// Track A explicit instantiations (9 PSOs)
template [[host_name("mg_m5_m1_g256_u4_n32")]]
kernel void mg_m5_m1_u4_8lane_impl<2u, 0u>(
    device const bfloat *, device const MGLinearDesc *, device float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint);
template [[host_name("mg_m5_m1_g64_u4_n32")]]
kernel void mg_m5_m1_u4_8lane_impl<2u, 1u>(
    device const bfloat *, device const MGLinearDesc *, device float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint);
template [[host_name("mg_m5_m1_q8_u4_n16")]]
kernel void mg_m5_m1_u4_8lane_impl<1u, 2u>(
    device const bfloat *, device const MGLinearDesc *, device float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint);
template [[host_name("mg_m5_m1_g64_multi_ks1")]]
kernel void mg_m5_m1_multi_ks_impl<1u, 1u>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    constant MGParams &, uint, uint, uint, uint);
template [[host_name("mg_m5_m1_q8_multi_ks2")]]
kernel void mg_m5_m1_multi_ks_impl<2u, 2u>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    constant MGParams &, uint, uint, uint, uint);
template [[host_name("mg_m5_gu_m1_g256_r4_ks2")]]
kernel void mg_m5_gu_m1_ks_impl<4u, 2u, 0u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *,
    constant MGParams &, uint, uint, uint, uint);
template [[host_name("mg_m5_gu_m1_g64_r4_ks2")]]
kernel void mg_m5_gu_m1_ks_impl<4u, 2u, 1u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *,
    constant MGParams &, uint, uint, uint, uint);
template [[host_name("mg_m5_gu_m1_q8_r8_ks4")]]
kernel void mg_m5_gu_m1_ks_impl<8u, 4u, 2u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *,
    constant MGParams &, uint, uint, uint, uint);

// 27.5 Track B: Multi-Row Register-Tiled Vectorized GEMV (h4f_m2 & h4f_m4, ZERO X_t16, ZERO x_sum!)
//      MODE_MATH: 0 = pure FP32 pre-scaled dot, 1 = half4 dot w/ FP32 group accum
template <uint M_TILE, uint R_PER_SG, uint QMODE>
__attribute__((always_inline)) inline void mg_m5_h4f_mrow_kloop(
    device const bfloat *X_bf16,
    device const uchar  *wp,
    device const half2  *wso,
    uint M, uint K, uint nt, uint r_base,
    uint g_beg, uint g_end, uint simd_lane,
    thread float (&acc)[R_PER_SG][M_TILE])
{
    const uint G = K >> 8;
    const uint k4 = K >> 2;
    const uint sub_s = simd_lane >> 3;
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;

    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_TILE; ++m) acc[r][m] = 0.0f;

    for (uint g = g_beg; g < g_end; ++g) {
        const uint64_t tidx = nt_g_base + uint64_t(g);
        const uint col4 = (g << 6) + (simd_lane << 1);
        float4 x0[M_TILE], x1[M_TILE];
        #pragma unroll
        for (uint m = 0u; m < M_TILE; ++m) {
            const uint rm = (m < M) ? m : 0u;
            const uint64_t off = uint64_t(rm) * uint64_t(k4) + uint64_t(col4);
            x0[m] = float4(X4[off]);
            x1[m] = float4(X4[off + 1u]);
        }
        if constexpr (QMODE == 2u) {
            device const uint2 *tile_wp  = reinterpret_cast<device const uint2 *>(wp) + tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
            device const uint  *tile_wso = reinterpret_cast<device const uint *>(wso) + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base);
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint2 a = tile_wp[r * 32u];
                const float2 so = mg_unpack_bf16_sc_mid(tile_wso[r]);
                const float4 w0 = fma(float4(as_type<char4>(a.x)), so.x, so.y);
                const float4 w1 = fma(float4(as_type<char4>(a.y)), so.x, so.y);
                #pragma unroll
                for (uint m = 0u; m < M_TILE; ++m) acc[r][m] += dot(x0[m], w0) + dot(x1[m], w1);
            }
        } else {
            device const uint  *tile_wp  = reinterpret_cast<device const uint *>(wp) + tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = (QMODE == 1u)
                ? (wso + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base))
                : (wso + tidx * 32ull  + uint64_t(r_base));
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                half4 q0, q1;
                mg_m5_unpack_q4_h4(tile_wp[r * 32u], q0, q1);
                const float2 so = float2(tile_wso[r]);
                const float4 w0 = fma(float4(q0), so.x, so.y);
                const float4 w1 = fma(float4(q1), so.x, so.y);
                #pragma unroll
                for (uint m = 0u; m < M_TILE; ++m) acc[r][m] += dot(x0[m], w0) + dot(x1[m], w1);
            }
        }
    }
}

template <uint M_TILE, uint R_PER_SG, uint NSG, uint QMODE>
kernel void mg_m5_h4f_single_impl(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr uint ROWS_TG = R_PER_SG * NSG;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.y;
    const uint row_tg = gid.x * ROWS_TG;
    if (row_tg >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + simd_id * R_PER_SG;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);

    float acc[R_PER_SG][M_TILE];
    mg_m5_h4f_mrow_kloop<M_TILE, R_PER_SG, QMODE>(
        X_bf16, d.wp, d.wso, M, K, nt, r_base, g_beg, g_end, simd_lane, acc);

    float tot[R_PER_SG][M_TILE];
    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_TILE; ++m) tot[r][m] = simd_sum(acc[r][m]);

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint col = row_tg + simd_id * R_PER_SG + r;
                if (col < N) {
                    #pragma unroll
                    for (uint m = 0u; m < M_TILE; ++m) {
                        if (m < M) Y[uint64_t(m) * uint64_t(N) + uint64_t(col)] = mg_m5_softcap_f32(tot[r][m], apply_softcap, mult, softcap);
                    }
                }
            }
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = uint64_t(ROWS_TG) * uint64_t(M_TILE);
    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r) {
            const uint lr = simd_id * R_PER_SG + r;
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) {
                PartSal[my_off + uint64_t(m) * uint64_t(ROWS_TG) + uint64_t(lr)] = tot[r][m];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const uint total_e = ROWS_TG * M_TILE;
    for (uint e = lid; e < total_e; e += NSG * 32u) {
        const uint m = e / ROWS_TG;
        const uint lr = e - m * ROWS_TG;
        const uint col = row_tg + lr;
        if (m < M && col < N) {
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + uint64_t(e)];
            }
            Y[uint64_t(m) * uint64_t(N) + uint64_t(col)] = mg_m5_softcap_f32(sum, apply_softcap, mult, softcap);
        }
    }
}

template <uint M_TILE, uint R_PER_SG, uint NSG, uint QMODE>
kernel void mg_m5_h4f_multi_impl(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device coherent(device) float *PartSal [[buffer(6)]],
    device atomic_uint            *locks   [[buffer(7)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr uint ROWS_TG = R_PER_SG * NSG;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    if (sk >= SK) return;

    const uint n_glob = gid.x * ROWS_TG;
    uint pi = 0u, row_tg = 0u, acc_n = 0u;
    bool found = false;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; row_tg = n_glob - acc_n; found = true; break; }
        acc_n += Ni;
    }
    if (!found) return;
    const MGLinearDesc d = descs[desc_base + pi];
    if (row_tg >= d.N) return;

    const uint G = K >> 8;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + simd_id * R_PER_SG;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);

    float acc[R_PER_SG][M_TILE];
    mg_m5_h4f_mrow_kloop<M_TILE, R_PER_SG, QMODE>(
        X_bf16, d.wp, d.wso, M, K, nt, r_base, g_beg, g_end, simd_lane, acc);

    float tot[R_PER_SG][M_TILE];
    #pragma unroll
    for (uint r = 0u; r < R_PER_SG; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_TILE; ++m) tot[r][m] = simd_sum(acc[r][m]);

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint col = row_tg + simd_id * R_PER_SG + r;
                if (col < d.N) {
                    #pragma unroll
                    for (uint m = 0u; m < M_TILE; ++m) {
                        if (m < M) Y[uint64_t(m) * uint64_t(d.N) + uint64_t(col)] = tot[r][m];
                    }
                }
            }
        }
        return;
    }

    constexpr uint64_t TILE_ELEMS = uint64_t(ROWS_TG) * uint64_t(M_TILE);
    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_ELEMS;
    const uint64_t my_off = tile_base + uint64_t(sk) * TILE_ELEMS;
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r) {
            const uint lr = simd_id * R_PER_SG + r;
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) {
                PartSal[my_off + uint64_t(m) * uint64_t(ROWS_TG) + uint64_t(lr)] = tot[r][m];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const uint total_e = ROWS_TG * M_TILE;
    for (uint e = lid; e < total_e; e += NSG * 32u) {
        const uint m = e / ROWS_TG;
        const uint lr = e - m * ROWS_TG;
        const uint col = row_tg + lr;
        if (m < M && col < d.N) {
            float sum = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) sum = sum + PartSal[tile_base + uint64_t(s) * TILE_ELEMS + uint64_t(e)];
            }
            Y[uint64_t(m) * uint64_t(d.N) + uint64_t(col)] = sum;
        }
    }
}

template <uint M_TILE, uint R_PER_SG, uint NSG, uint QMODE, uint INTERLEAVE>
kernel void mg_m5_h4f_gu_impl(
    device const bfloat           *X_bf16   [[buffer(0)]],
    device const MGLinearDesc     *descs    [[buffer(1)]],
    device bfloat                 *out_bf16 [[buffer(2)]],
    device coherent(device) float *PartSal  [[buffer(3)]],
    device atomic_uint            *locks    [[buffer(4)]],
    constant MGParams             &p        [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]],
    uint simd_lane                          [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]])
{
    constexpr uint ROWS_TG = R_PER_SG * NSG;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    const uint row_tg = gid.x * ROWS_TG;
    if (row_tg >= N || sk >= SK) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint nt = row_tg >> 5;
    const uint r_base = (row_tg & 31u) + simd_id * R_PER_SG;
    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);

    float tot_g[R_PER_SG][M_TILE], tot_u[R_PER_SG][M_TILE];

    if constexpr (INTERLEAVE == 1u) {
        const uint k4 = K >> 2;
        const uint sub_s = simd_lane >> 3;
        const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);
        float acc_g[R_PER_SG][M_TILE], acc_u[R_PER_SG][M_TILE];
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r)
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) { acc_g[r][m] = 0.0f; acc_u[r][m] = 0.0f; }

        device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const uint64_t wp_off = tidx * 1024ull + uint64_t(r_base) * 32ull + uint64_t(simd_lane);
            const uint64_t wso_off = (QMODE == 0u)
                ? (tidx * 32ull + uint64_t(r_base))
                : (tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(r_base));
            float4 x0[M_TILE], x1[M_TILE];
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) {
                const uint rm = (m < M) ? m : 0u;
                const uint64_t off = uint64_t(rm) * uint64_t(k4) + uint64_t(col4);
                x0[m] = float4(X4[off]); x1[m] = float4(X4[off + 1u]);
            }
            if constexpr (QMODE == 2u) {
                device const uint2 *wpg = reinterpret_cast<device const uint2 *>(dg.wp);
                device const uint2 *wpu = reinterpret_cast<device const uint2 *>(du.wp);
                device const uint *wsog = reinterpret_cast<device const uint *>(dg.wso);
                device const uint *wsou = reinterpret_cast<device const uint *>(du.wso);
                #pragma unroll
                for (uint r = 0u; r < R_PER_SG; ++r) {
                    const uint2 ag = wpg[wp_off + r * 32u], au = wpu[wp_off + r * 32u];
                    const float2 sg = mg_unpack_bf16_sc_mid(wsog[wso_off + r]);
                    const float2 su = mg_unpack_bf16_sc_mid(wsou[wso_off + r]);
                    const float4 wg0 = fma(float4(as_type<char4>(ag.x)), sg.x, sg.y);
                    const float4 wg1 = fma(float4(as_type<char4>(ag.y)), sg.x, sg.y);
                    const float4 wu0 = fma(float4(as_type<char4>(au.x)), su.x, su.y);
                    const float4 wu1 = fma(float4(as_type<char4>(au.y)), su.x, su.y);
                    #pragma unroll
                    for (uint m = 0u; m < M_TILE; ++m) {
                        acc_g[r][m] += dot(x0[m], wg0) + dot(x1[m], wg1);
                        acc_u[r][m] += dot(x0[m], wu0) + dot(x1[m], wu1);
                    }
                }
            } else {
                device const uint *wpg = reinterpret_cast<device const uint *>(dg.wp);
                device const uint *wpu = reinterpret_cast<device const uint *>(du.wp);
                #pragma unroll
                for (uint r = 0u; r < R_PER_SG; ++r) {
                    half4 qg0, qg1, qu0, qu1;
                    mg_m5_unpack_q4_h4(wpg[wp_off + r * 32u], qg0, qg1);
                    mg_m5_unpack_q4_h4(wpu[wp_off + r * 32u], qu0, qu1);
                    const float2 sg = float2(dg.wso[wso_off + r]);
                    const float2 su = float2(du.wso[wso_off + r]);
                    const float4 wg0 = fma(float4(qg0), sg.x, sg.y), wg1 = fma(float4(qg1), sg.x, sg.y);
                    const float4 wu0 = fma(float4(qu0), su.x, su.y), wu1 = fma(float4(qu1), su.x, su.y);
                    #pragma unroll
                    for (uint m = 0u; m < M_TILE; ++m) {
                        acc_g[r][m] += dot(x0[m], wg0) + dot(x1[m], wg1);
                        acc_u[r][m] += dot(x0[m], wu0) + dot(x1[m], wu1);
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r)
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) {
                tot_g[r][m] = simd_sum(acc_g[r][m]);
                tot_u[r][m] = simd_sum(acc_u[r][m]);
            }
    } else {
        float acc[R_PER_SG][M_TILE];
        mg_m5_h4f_mrow_kloop<M_TILE, R_PER_SG, QMODE>(
            X_bf16, dg.wp, dg.wso, M, K, nt, r_base, g_beg, g_end, simd_lane, acc);
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r)
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) tot_g[r][m] = simd_sum(acc[r][m]);

        mg_m5_h4f_mrow_kloop<M_TILE, R_PER_SG, QMODE>(
            X_bf16, du.wp, du.wso, M, K, nt, r_base, g_beg, g_end, simd_lane, acc);
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r)
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) tot_u[r][m] = simd_sum(acc[r][m]);
    }

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < R_PER_SG; ++r) {
                const uint col = row_tg + simd_id * R_PER_SG + r;
                if (col < N) {
                    #pragma unroll
                    for (uint m = 0u; m < M_TILE; ++m) {
                        if (m < M) out_bf16[uint64_t(m) * uint64_t(N) + uint64_t(col)] =
                            bfloat(mg_m5_silu_f32(tot_g[r][m]) * tot_u[r][m]);
                    }
                }
            }
        }
        return;
    }

    constexpr uint64_t HALF_E = uint64_t(ROWS_TG) * uint64_t(M_TILE);
    constexpr uint64_t SHARD_E = HALF_E * 2ull;
    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * SHARD_E;
    const uint64_t my_off = tile_base + uint64_t(sk) * SHARD_E;
    if (simd_lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < R_PER_SG; ++r) {
            const uint lr = simd_id * R_PER_SG + r;
            #pragma unroll
            for (uint m = 0u; m < M_TILE; ++m) {
                const uint64_t e = uint64_t(m) * uint64_t(ROWS_TG) + uint64_t(lr);
                PartSal[my_off + e] = tot_g[r][m];
                PartSal[my_off + HALF_E + e] = tot_u[r][m];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint tg_is_last[1];
    if (lid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const uint total_e = ROWS_TG * M_TILE;
    for (uint e = lid; e < total_e; e += NSG * 32u) {
        const uint m = e / ROWS_TG;
        const uint lr = e - m * ROWS_TG;
        const uint col = row_tg + lr;
        if (m < M && col < N) {
            float sg = 0.0f, su = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint s = 0u; s < SK; ++s) {
                    const uint64_t b = tile_base + uint64_t(s) * SHARD_E + uint64_t(e);
                    sg = sg + PartSal[b];
                    su = su + PartSal[b + HALF_E];
                }
            }
            out_bf16[uint64_t(m) * uint64_t(N) + uint64_t(col)] = bfloat(mg_m5_silu_f32(sg) * su);
        }
    }
}

// Track B explicit instantiations (18 PSOs: 3 QMODEs x {single, multi, gu} x {m2, m4}, pure FP32 exact)
// M=2 gu uses interleaved gate+up for Q4 (16 accumulators fit in regs); M=4 gu uses 2-pass (0 reg spill).
#define MG_M5_INST_H4F(QNAME, QM, GU_IL_M2) \
    template [[host_name("mg_m5_h4f_" QNAME "_m2")]] \
    kernel void mg_m5_h4f_single_impl<2u, 4u, 4u, QM>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint); \
    template [[host_name("mg_m5_h4f_" QNAME "_m2_multi")]] \
    kernel void mg_m5_h4f_multi_impl<2u, 4u, 4u, QM>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint); \
    template [[host_name("mg_m5_h4f_" QNAME "_m2_gu")]] \
    kernel void mg_m5_h4f_gu_impl<2u, 4u, 4u, QM, GU_IL_M2>( \
        device const bfloat *, device const MGLinearDesc *, device bfloat *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint); \
    template [[host_name("mg_m5_h4f_" QNAME "_m4")]] \
    kernel void mg_m5_h4f_single_impl<4u, 4u, 4u, QM>( \
        device const bfloat *, device const MGLinearDesc *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint); \
    template [[host_name("mg_m5_h4f_" QNAME "_m4_multi")]] \
    kernel void mg_m5_h4f_multi_impl<4u, 4u, 4u, QM>( \
        device const bfloat *, device const MGLinearDesc *, \
        device float *, device float *, device float *, device float *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint); \
    template [[host_name("mg_m5_h4f_" QNAME "_m4_gu")]] \
    kernel void mg_m5_h4f_gu_impl<4u, 4u, 4u, QM, 0u>( \
        device const bfloat *, device const MGLinearDesc *, device bfloat *, \
        device coherent(device) float *, device atomic_uint *, constant MGParams &, uint2, uint, uint, uint);

MG_M5_INST_H4F("g256", 0u, 1u)
MG_M5_INST_H4F("g64",  1u, 1u)
MG_M5_INST_H4F("q8",   2u, 0u)
#undef MG_M5_INST_H4F

// 27.6 Track D Stage A: Dynamic Per-Group-64 Symmetric INT8 Activation Quantizer (--w8a8)
// buf0: X (bfloat[M, K]), buf5: qa (signed char[M, K]),
// buf6: sa (float[K/64, sa_stride]), buf7: ra (short[K/64, sa_stride])
// u0=M, u1=K, u2=sa_stride; grid=(ceilDiv(M*(K/64), 8), 1, 1), tg=(256, 1, 1)
kernel void mg_a8_quant_g64(
    device const bfloat *X  [[buffer(0)]],
    device signed char  *qa [[buffer(5)]],
    device float        *sa [[buffer(6)]],
    device short        *ra [[buffer(7)]],
    constant MGParams   &p  [[buffer(11)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint sa_stride = p.u[2];
    if (M == 0u || K == 0u || (K & 63u) != 0u || sa_stride < M) return;
    const uint groups = K >> 6u;
    const uint64_t sg_global = uint64_t(tgid) * 8ull + uint64_t(sg);
    const uint64_t total_sg = uint64_t(M) * uint64_t(groups);
    if (sg_global >= total_sg) return;

    const uint r = uint(sg_global / uint64_t(groups));
    const uint g = uint(sg_global - uint64_t(r) * uint64_t(groups));
    const uint64_t x_off = uint64_t(r) * uint64_t(K) + uint64_t(g) * 64ull + uint64_t(lane) * 2ull;
    const float x0 = float(X[x_off]);
    const float x1 = float(X[x_off + 1ull]);

    const float amax = simd_max(max(fabs(x0), fabs(x1)));
    const bool has_bad = simd_any(!isfinite(x0) || !isfinite(x1));
    const bool finite_nz = !has_bad && (amax > 0.0f) && isfinite(amax);
    const float inv_raw = finite_nz ? (127.0f / amax) : 0.0f;
    const bool ok = finite_nz && isfinite(inv_raw);
    const float scale = ok ? (amax / 127.0f) : 0.0f;
    const float inv_s = ok ? inv_raw : 0.0f;

    const int q0 = ok ? int(clamp(rint(x0 * inv_s), -127.0f, 127.0f)) : 0;
    const int q1 = ok ? int(clamp(rint(x1 * inv_s), -127.0f, 127.0f)) : 0;

    const ushort packed = ushort(uint(uchar(q0 & 0xff)) | (uint(uchar(q1 & 0xff)) << 8u));
    *reinterpret_cast<device ushort *>(qa + x_off) = packed;

    const int rsum = simd_sum(q0 + q1);
    if (lane == 0u) {
        const uint64_t m_idx = uint64_t(g) * uint64_t(sa_stride) + uint64_t(r);
        sa[m_idx] = scale;
        ra[m_idx] = short(rsum);
    }
}

// ============================================================================
// 28. PR 6b: Shared-Prefix Cascade Kernels (MSL 3.2 Stage 1 + Online-Softmax Stage 2 Merge)
//     batch_meta layout extensions:
//       [3072..3135]:  lane_pfx_len[64] (indexed by kv_lane; 0 = unattached)
//       [4096..16383]: cas_row_packed[r] = (slot << 16) | local_m
// ============================================================================

// 28.1 MSL 3.2 Stage 1 Shared-Prefix Split-K Attention (--force-m3 fallback)
// grid = (2, tileM, S_pfx), tpg = (128, 1, 1)
kernel void mg_m3_cascade_prefix(
    device const float    *Q            [[buffer(0)]],
    device const MGKvDesc *pfx_kv_descs [[buffer(1)]],
    device float          *PartO        [[buffer(2)]],
    device float          *PartML       [[buffer(3)]],
    device const uint     *pos_all      [[buffer(4)]],
    device const uint     *batch_meta   [[buffer(5)]],
    constant MGParams     &p            [[buffer(11)]],
    uint3 gid                           [[threadgroup_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]])
{
    const uint totalM = p.u[0];
    const uint row_start = p.u[1];
    const uint tileM = p.u[2];
    const uint step_idx = p.u[3];
    const uint S_pfx = p.u[4];
    const uint use_pos_buf = p.u[5];

    const uint kvh = gid.x;
    const uint local_r = gid.y;
    const uint sp = gid.z;
    if (kvh >= 2u || local_r >= tileM || sp >= S_pfx) return;
    const uint gr = row_start + local_r;
    if (gr >= totalM) return;

    const uint q_loc = lid >> 3;
    const uint d_grp = lid & 7u;
    const uint qh = kvh * 16u + q_loc;
    const uint64_t p_idx = (uint64_t(local_r) * 32ull + uint64_t(qh)) * uint64_t(S_pfx) + uint64_t(sp);

    const uint pk = batch_meta[4096u + gr];
    const uint slot = pk >> 16;
    const uint local_m = pk & 0xFFFFu;
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint pfx_r = batch_meta[3072u + kv_lane];

    const MGKvDesc pkd = pfx_kv_descs[step_idx];
    const uint is_sliding = pkd.is_sliding;
    const uint cp_r = (use_pos_buf != 0u) ? mg_untag_pos(pos_all[kv_lane * 16u + local_m]) : (base_pos + local_m);
    const uint st_r = (is_sliding != 0u && cp_r >= 2047u) ? (cp_r - 2047u) : 0u;

    if (pfx_r == 0u || st_r >= pfx_r) {
        if (d_grp == 0u) {
            PartML[p_idx * 2ull] = -INFINITY;
            PartML[p_idx * 2ull + 1ull] = 0.0f;
        }
        return;
    }

    const uint total_keys = pfx_r - st_r;
    const uint chunk = (total_keys + S_pfx - 1u) / S_pfx;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);
    if (k_beg >= k_end) {
        if (d_grp == 0u) {
            PartML[p_idx * 2ull] = -INFINITY;
            PartML[p_idx * 2ull + 1ull] = 0.0f;
        }
        return;
    }

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = (device const float4 *)Q + (uint64_t(gr) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    float4 qv[4];
    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { qv[i] = Q4[i] * scale_log2; ac[i] = float4(0.0f); }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)pkd.kc;
    device const bfloat4 *V4 = (device const bfloat4 *)pkd.vc;
    const uint ld_k0 = lid >> 5;
    const uint ld_l = lid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
        const uint blk_len = min(16u, k_end - step_blk);
        #pragma unroll
        for (uint u = 0u; u < 16u; u += 4u) {
            const uint b = u + ld_k0;
            if (b < blk_len) {
                const uint kp = st_r + step_blk + b;
                const uint kv_slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                sK[b][ld_l] = K4[off4 + ld_l];
                sV[b][ld_l] = V4[off4 + ld_l];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float mx = m_i;
        for (uint b = 0u; b < blk_len; ++b) {
            float dotp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
            const float s = simd8_sum(dotp);
            sc[b] = s;
            mx = max(mx, s);
        }
        const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] *= a;
        l_i *= a;
        m_i = mx;
        for (uint b = 0u; b < blk_len; ++b) {
            const float bt = exp2(sc[b] - mx);
            l_i += bt;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4 *Po4 = reinterpret_cast<device float4 *>(PartO) + p_idx * 32ull + uint64_t(d_grp * 4u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[i] = ac[i];
    if (d_grp == 0u) {
        PartML[p_idx * 2ull] = m_i;
        PartML[p_idx * 2ull + 1ull] = l_i;
    }
}

// 28.2 Stage 2 Online-Softmax Cascade Merge + Per-Lane Tail Scan + Sigmoid Gate + X_t16/x_sum
// Handles both prefix-attached (pfx_r > 0) and unattached (pfx_r == 0) rows in the same tick!
// grid = (2, tileM, 1), tpg = (128, 1, 1)
kernel void mg_attn_gqa16_cascade_merge(
    device const float    *Q          [[buffer(0)]],
    device const MGKvDesc *kv_descs   [[buffer(1)]],
    device const float    *PartO      [[buffer(2)]],
    device const float    *PartML     [[buffer(3)]],
    device const float    *Gate       [[buffer(4)]],
    device bfloat         *Out_bf16   [[buffer(5)]],
    device float          *x_sum      [[buffer(6)]],
    device bfloat         *x_t16      [[buffer(7)]],
    device const uint     *pos_all    [[buffer(8)]],
    device const uint     *msk_all    [[buffer(9)]],
    device const uint     *batch_meta [[buffer(10)]],
    constant MGParams     &p          [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]])
{
    const uint totalM = p.u[0];
    const uint row_start = p.u[1];
    const uint tileM = p.u[2];
    const uint step_idx = p.u[3];
    const uint n_steps = p.u[4];
    const uint S_pfx = p.u[5];
    const uint sl_mask = (p.u[6] != 0u) ? p.u[6] : 4095u;
    const uint use_tree_mask = p.u[7];
    const uint use_pos_buf = p.u[8];
    const uint t16_tot = p.u[9];
    const uint skip_ob = p.u[10];
    const uint gs64_mode = p.u[11];

    const uint kvh = gid.x;
    const uint local_r = gid.y;
    if (kvh >= 2u || local_r >= tileM) return;
    const uint gr = row_start + local_r;
    if (gr >= totalM) return;

    const uint q_loc = lid >> 3;
    const uint d_grp = lid & 7u;
    const uint qh = kvh * 16u + q_loc;

    const uint pk = batch_meta[4096u + gr];
    const uint slot = pk >> 16;
    const uint local_m = pk & 0xFFFFu;
    const uint M = batch_meta[slot * 8u + 1u];
    const uint base_pos = batch_meta[slot * 8u + 2u];
    const uint kv_lane = batch_meta[slot * 8u + 3u];
    const uint pfx_r = batch_meta[3072u + kv_lane];

    const MGKvDesc kd = kv_descs[uint64_t(kv_lane) * uint64_t(n_steps) + uint64_t(step_idx)];
    const uint is_sliding = kd.is_sliding;
    const uint cp_r = (use_pos_buf != 0u) ? mg_untag_pos(pos_all[kv_lane * 16u + local_m]) : (base_pos + local_m);
    const uint st_r = (is_sliding != 0u && cp_r >= 2047u) ? (cp_r - 2047u) : 0u;
    const uint msk_r = (use_tree_mask != 0u) ? msk_all[kv_lane * 16u + local_m] : 0u;

    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) ac[i] = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (S_pfx > 0u && pfx_r > 0u && st_r < pfx_r) {
        const uint64_t base_idx = (uint64_t(local_r) * 32ull + uint64_t(qh)) * uint64_t(S_pfx);
        device const float2 *ml2 = reinterpret_cast<device const float2 *>(PartML) + base_idx;
        for (uint sp = 0u; sp < S_pfx; ++sp) {
            const float2 ml = ml2[sp];
            if (ml.y > 0.0f) m_i = max(m_i, ml.x);
        }
        if (m_i != -INFINITY) {
            device const float4 *Po4 = reinterpret_cast<device const float4 *>(PartO);
            {
                #pragma clang fp reassociate(off)
                for (uint sp = 0u; sp < S_pfx; ++sp) {
                    const float2 ml = ml2[sp];
                    if (ml.y > 0.0f) {
                        const float w = exp2(ml.x - m_i);
                        const uint64_t po_off = (base_idx + uint64_t(sp)) * 32ull + uint64_t(d_grp * 4u);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac[i] = ac[i] + Po4[po_off + uint64_t(i)] * w;
                        l_i = l_i + ml.y * w;
                    }
                }
            }
        }
    }

    const uint tail_beg = max(st_r, pfx_r);
    const uint tail_end = (use_tree_mask != 0u) ? (base_pos + M - 1u) : cp_r;
    const uint n_tail = (tail_end >= tail_beg) ? (tail_end - tail_beg + 1u) : 0u;

    if (n_tail > 0u) {
        const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
        device const float4 *Q4 = (device const float4 *)Q + (uint64_t(gr) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
        float4 qv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[i] = Q4[i] * scale_log2;

        threadgroup bfloat4 sK[16][32];
        threadgroup bfloat4 sV[16][32];
        device const bfloat4 *K4 = (device const bfloat4 *)kd.kc;
        device const bfloat4 *V4 = (device const bfloat4 *)kd.vc;
        const uint ld_k0 = lid >> 5;
        const uint ld_l = lid & 31u;

        for (uint step_blk = 0u; step_blk < n_tail; step_blk += 16u) {
            const uint blk_len = min(16u, n_tail - step_blk);
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = tail_beg + step_blk + b;
                    const uint tail_idx = kp - pfx_r;
                    const uint kv_slot = (is_sliding != 0u) ? (tail_idx & sl_mask) : tail_idx;
                    const uint64_t off4 = (uint64_t(kv_slot) * 256ull + uint64_t(kvh) * 128ull) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float mx = m_i;
            for (uint b = 0u; b < blk_len; ++b) {
                const uint kp = tail_beg + step_blk + b;
                bool ok = true;
                if (use_tree_mask != 0u && kp >= base_pos) {
                    ok = (((msk_r >> (kp - base_pos)) & 1u) != 0u);
                }
                float s = -INFINITY;
                if (ok) {
                    float dotp = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
                    s = simd8_sum(dotp);
                }
                sc[b] = s;
                mx = max(mx, s);
            }
            const float a = (m_i == -INFINITY || mx == -INFINITY) ? 0.0f : exp2(m_i - mx);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] *= a;
            l_i *= a;
            m_i = mx;
            if (mx != -INFINITY) {
                for (uint b = 0u; b < blk_len; ++b) {
                    const float bt = (sc[b] == -INFINITY) ? 0.0f : exp2(sc[b] - mx);
                    l_i += bt;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    device const float4 *G4 = (device const float4 *)Gate + uint64_t(gr) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O4 = (device bfloat4 *)Out_bf16 + uint64_t(gr) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bfloat4 ob = bfloat4((ac[i] * inv_l) / (1.0f + exp2(-G4[i] * l2e)));
        if (skip_ob == 0u) O4[i] = ob;
        if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            t16_k64_store_bf4_m16(x_t16, gr, col, 4096u, ob);
            if (gr == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s += (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    }
    if (gs64_mode == 1u) {
        float g64 = part_s;
        g64 += simd_shuffle_xor(g64, 2u);
        g64 += simd_shuffle_xor(g64, 1u);
        if ((lid & 3u) == 0u) {
            const uint grp64 = kvh * 32u + (lid >> 2);
            x_sum[uint64_t(gr) * 64ull + uint64_t(grp64)] = g64;
            if (t16_tot >= 2u && t16_tot <= 16u && gr == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 64ull + uint64_t(grp64)] = 0.0f;
            }
        }
    } else if (gs64_mode == 0u) {
        const float g256 = simd16_sum(part_s);
        if ((lid & 15u) == 0u) {
            const uint grp = kvh * 8u + (lid >> 4);
            x_sum[uint64_t(gr) * 16ull + uint64_t(grp)] = g256;
            if (t16_tot >= 2u && t16_tot <= 16u && gr == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
            }
        }
    }
}
