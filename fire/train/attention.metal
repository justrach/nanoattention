#include <metal_stdlib>
using namespace metal;

// [4,256,H,128]. Contiguous query groups share each key/value head.
enum : uint {
#ifdef FIRE_COMPACT
    attn_q_heads = 4, attn_kv_heads = 1,
#else
    attn_q_heads = 24, attn_kv_heads = 4,
#endif
#ifdef FIRE_SEGMENT8
    attn_segment = 8,
#else
    attn_segment = 256,
#endif
    attn_group = attn_q_heads / attn_kv_heads,
    attn_q_width = attn_q_heads * 128, attn_kv_width = attn_kv_heads * 128
};

// Rotate pairs from the two halves of a head, never across a sequence boundary.
kernel void attn_rope(device bfloat *q [[buffer(0)]],
                      device bfloat *k [[buffer(1)]],
                      constant uint *params [[buffer(11)]],
                      uint idx [[thread_position_in_grid]]) {
    constexpr uint heads = attn_q_heads + attn_kv_heads;
    const uint token = idx / (heads*64), h = idx / 64 % heads, i = idx % 64;
    device bfloat *p = (h < attn_q_heads ? q + token*attn_q_width + h*128
                      : k + token*attn_kv_width + (h-attn_q_heads)*128) + i;
    const float theta = (params[0] ? -1.f : 1.f) * float(token % attn_segment)
        * exp2(-13.287712379549449f * (float(i) / 64.f));
    float c, s = sincos(theta, c);
    const float a = float(p[0]), b = float(p[64]);
    p[0] = bfloat(a*c - b*s);
    p[64] = bfloat(a*s + b*c);
}

// 32 x 32 output tile per SIMD group. Inputs are strided head views. Score and
// KV reductions remain in FP32, while the output activations are rounded to BF16.
template<bool score, bool transposeLeft, typename T>
inline void attn_tile(device const bfloat *a, device const bfloat *b, device T *c, uint3 tg) {
    const uint row = tg.y * 32, col = tg.x * 32;
    if (score && col > row) return; // never read by the row reductions
    const uint head = tg.z, batch = head / attn_q_heads;
    const uint qHead = head % attn_q_heads, kvHead = qHead / attn_group;
    const uint qBase = batch*256*attn_q_width + qHead*128;
    const uint kvBase = batch*256*attn_kv_width + kvHead*128;
    const uint aStride = score ? attn_q_width : 256;
    const uint bStride = transposeLeft ? attn_q_width : attn_kv_width;
    const uint cStride = score ? 256 : attn_q_width;
    const uint start = transposeLeft ? row : 0;
    const uint end = score ? 128 : (transposeLeft ? 256 : row + 32);
    a += score ? qBase : head*256*256;
    b += transposeLeft ? qBase : kvBase;
    c += score ? head*256*256 : qBase;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll(disable)
    for (uint k = start; k < end; k += 8) {
        simdgroup_bfloat8x8 lhs[4], rhs[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint x = row + 8*i, y = col + 8*i;
            simdgroup_load(lhs[i], a + (transposeLeft ? k*aStride + x : x*aStride + k),
                           aStride, ulong2(0), transposeLeft);
            simdgroup_load(rhs[i], b + (score ? y*bStride + k : k*bStride + y),
                           bStride, ulong2(0), score);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<T,8,8> tile;
            tile.thread_elements()[0] = T(acc[i][j].thread_elements()[0]);
            tile.thread_elements()[1] = T(acc[i][j].thread_elements()[1]);
            simdgroup_store(tile, c + (row + i*8)*cStride + col + j*8, cStride);
        }
    }
}

// Q K^T or dO V^T
kernel void attn_score(device const bfloat *a [[buffer(0)]],
                       device const bfloat *b [[buffer(1)]],
                       device float *c [[buffer(2)]],
                       uint3 tg [[threadgroup_position_in_grid]]) {
    attn_tile<true,false>(a,b,c,tg);
}

// P V or dS K
kernel void attn_mix(device const bfloat *a [[buffer(0)]],
                     device const bfloat *b [[buffer(1)]],
                     device bfloat *c [[buffer(2)]],
                     uint3 tg [[threadgroup_position_in_grid]]) {
    attn_tile<false,false>(a,b,c,tg);
}

// dS^T Q or P^T dO, per query head
kernel void attn_split(device const bfloat *a [[buffer(0)]],
                       device const bfloat *b [[buffer(1)]],
                       device float *c [[buffer(2)]],
                       uint3 tg [[threadgroup_position_in_grid]]) {
    attn_tile<false,true>(a,b,c,tg);
}

kernel void attn_merge(device const float *pieces [[buffer(0)]],
                       device bfloat *result [[buffer(1)]],
                       uint idx [[thread_position_in_grid]]) {
    const uint base = (idx / 128)*attn_group*128 + idx%128;
    float v = 0.f;
    #pragma unroll
    for (uint i = 0; i < attn_group; ++i) v += pieces[base + 128*i];
    result[idx] = bfloat(v);
}

constant float attn_inv_sqrt_dim = 0.08838834764831844f;

// row is a flattened batch/head/query index. col stays local to [0,256).
inline bool attn_visible(uint row, uint col) {
    const uint local = row % 256;
    return col <= local && col / attn_segment == local / attn_segment;
}

kernel void attn_softmax(device const float *scores [[buffer(0)]],
                         device bfloat *prob [[buffer(1)]],
                         uint idx [[thread_position_in_grid]]) {
    const uint row = idx / 32, lane = idx % 32;
    float x[8], peak = -INFINITY, sum = 0.f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint col = lane + 32*i;
        x[i] = attn_visible(row, col) ? scores[row*256 + col] * attn_inv_sqrt_dim : -INFINITY;
        peak = max(peak, x[i]);
    }
    peak = simd_max(peak);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        x[i] = exp(x[i] - peak);
        sum += x[i];
    }
    const float inv = 1.f / simd_sum(sum);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) prob[row*256 + lane + 32*i] = bfloat(x[i]*inv);
}

kernel void attn_dsoftmax(device const float *dp [[buffer(0)]],
                          device const bfloat *prob [[buffer(1)]],
                          device bfloat *ds [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    const uint row = idx / 32, lane = idx % 32;
    float p[8], d[8], sum = 0.f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint col = lane + 32*i;
        p[i] = float(prob[row*256 + col]);
        d[i] = attn_visible(row, col) ? dp[row*256 + col] : 0.f;
        sum += p[i]*d[i];
    }
    const float correction = simd_sum(sum);
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        ds[row*256 + lane + 32*i] = bfloat(p[i] * (d[i] - correction) * attn_inv_sqrt_dim);
}
