#include <metal_stdlib>
using namespace metal;

// Give the compact lookup a distinct pipeline name so a 3B shader cannot
// accidentally index 20M buffers (or vice versa).
#ifdef FIRE_COMPACT
#define dec_lookup dec_lookup_20m
constant uint dec_heads = 4;
constant uint dec_kv_heads = 1;
#else
constant uint dec_heads = 24;
constant uint dec_kv_heads = 4;
#endif
constant uint dec_head_total = dec_heads + dec_kv_heads;
constant uint dec_width = 128 * dec_heads;
constant uint dec_kv_width = 128 * dec_kv_heads;

// Prompts are right-aligned logically, without ever appending padding to KV.
// A lane waiting for its prompt only overwrites position zero.
inline uint position(device const uint *tokens, uint row, constant uint *p) {
    return uint(max(int(p[0]) + int(tokens[row]) - int(p[1]), 0));
}

kernel void dec_lookup(device const uint *tokens [[buffer(0)]],
                       device const bfloat4 *weights [[buffer(1)]],
                       device bfloat4 *x [[buffer(2)]],
                       constant uint *p [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    const uint stride = dec_width / 4;
    const uint row = i / stride, t = position(tokens, row, p);
    const uint id = tokens[32 + 512 * row + t];
    x[i] = weights[(id & 8191) * stride + i % stride];
}

// M=32 can starve the GPU with one threadgroup per tile. Let eight SIMD
// groups reduce disjoint slices of K in parallel. The next kernel adds the
// partial results in a fixed order in FP32 before conversion to BF16.
kernel void dec_split(device const bfloat *x [[buffer(0)]],
                      device const bfloat *w [[buffer(1)]],
                      device float *partial [[buffer(2)]],
                      constant uint *p [[buffer(11)]],
                      uint2 tg [[threadgroup_position_in_grid]]) {
    const uint n = p[0], k = p[1], start = tg.y * (k / 8), col = 32 * tg.x;
    simdgroup_float8x8 sum[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            sum[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll(disable)
    for (uint t = start; t < start + k / 8; t += 8) {
        simdgroup_bfloat8x8 lhs[4], rhs[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(lhs[i], x + 8*i*k + t, k);
            simdgroup_load(rhs[i], w + (col + 8*i)*k + t, k, ulong2(0), true);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(sum[i][j], lhs[i], rhs[j], sum[i][j]);
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(sum[i][j], partial + (32*tg.y + 8*i)*n + col + 8*j, n);
    }
}

kernel void dec_reduce(device const float4 *partials [[buffer(0)]],
                       device bfloat4 *out [[buffer(1)]],
                       constant uint *p [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    float4 sum = 0;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) sum += partials[i + j*8*p[0]];
    out[i] = bfloat4(sum);
}

// Append one KV entry per batch lane. The bound cache window is one layer.
kernel void dec_append(device bfloat *q [[buffer(0)]],
                       device const bfloat *k [[buffer(1)]],
                       device const bfloat *v [[buffer(2)]],
                       device bfloat *cache [[buffer(3)]],
                       device const uint *tokens [[buffer(4)]],
                       constant uint *p [[buffer(11)]],
                       uint index [[thread_position_in_grid]]) {
    const uint row = index / (dec_head_total*64), h = index / 64 % dec_head_total, i = index % 64;
    const uint t = position(tokens, row, p);
    const uint j = h < dec_heads ? row*dec_width + h*128 + i
                                 : row*dec_kv_width + (h-dec_heads)*128 + i;
    const float theta = float(t) * exp2(-13.287712379549449f * (float(i) / 64.f));
    float c, s = sincos(theta, c);
    const float a = float(h < dec_heads ? q[j] : k[j]);
    const float b = float(h < dec_heads ? q[j+64] : k[j+64]);
    const bfloat u = bfloat(a*c - b*s), z = bfloat(a*s + b*c);
    if (h < dec_heads) {
        q[j] = u;
        q[j+64] = z;
    } else {
        const uint base = ((row*dec_kv_heads + h-dec_heads)*512 + t)*256 + i;
        cache[base] = u;
        cache[base+64] = z;
        cache[base+128] = v[j];
        cache[base+192] = v[j+64];
    }
}

// Four SIMD groups cooperate on a query. Half-open valid range [0, end).
kernel void dec_attend(device const bfloat4 *q [[buffer(0)]],
                       device const bfloat4 *cache [[buffer(1)]],
                       device bfloat4 *out [[buffer(2)]],
                       device const uint *tokens [[buffer(3)]],
                       constant uint *p [[buffer(11)]],
                       uint head [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[512], partial[4];
    threadgroup float4 values[128];
    const uint lane = tid % 32, sg = tid / 32;
    const uint end = position(tokens, head / dec_heads, p) + 1;
    const uint base = (head / (dec_heads / dec_kv_heads)) * 512 * 64 + lane;
    const float4 x = float4(q[head*32 + lane]);
    float peak = -INFINITY;
    for (uint t = sg; t < end; t += 4) {
        const float dotp = simd_sum(dot(x, float4(cache[base + 64*t])));
        const float score = dotp * 0.08838834764831844f;
        if (lane == 0) scores[t] = score;
        peak = max(peak, score);
    }
    if (lane == 0) partial[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(lane < 4 ? partial[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint t = tid; t < end; t += 128) {
        float v = exp(scores[t] - peak);
        scores[t] = v;
        sum += v;
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.f / simd_sum(lane < 4 ? partial[lane] : 0.f);
    float4 acc = 0;
    for (uint t = sg; t < end; t += 4) {
        const float prob = float(bfloat(scores[t]*inv));
        acc += prob * float4(cache[base + 64*t + 32]);
    }
    values[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
        out[head*32 + lane] = bfloat4((values[lane] + values[32+lane]) +
                                      (values[64+lane] + values[96+lane]));
}

// One SIMD group per row, choose the first maximal token on ties.
// Invalid numbers leave a sentinel. Lookup bounds its input even after a fault.
kernel void dec_select(device const bfloat *logits [[buffer(0)]],
                       device uint *tokens [[buffer(1)]],
                       constant uint *p [[buffer(11)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    float best = -INFINITY;
    uint id = 8192;
    bool bad = false;
    for (uint i = lane; i < 8192; i += 32) {
        const bfloat val = logits[row*8192 + i];
        bad |= (as_type<ushort>(val) & 0x7f80u) == 0x7f80u;
        if (float(val) > best) {
            best = float(val);
            id = i;
        }
    }
    const float peak = simd_max(best);
    const uint token = simd_min(best == peak ? id : 8192u);
    const bool invalid = simd_any(bad);
    if (lane == 0 && tokens[row] > 0)
        tokens[32 + row*512 + position(tokens, row, p) + 1] = invalid ? 8192u : token;
}
