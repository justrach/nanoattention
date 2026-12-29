// Fire supplies the dispatch groups, tensor metadata and bias corrections.
// SIMD reductions avoid device atomics and have fixed summation order.
#include <metal_stdlib>
using namespace metal;

inline uint train_mix(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float train_random(uint x) {
    // Exactly representable, strictly inside (0,1) even at the endpoints.
    return (float(train_mix(x) >> 9) + 0.5f) * 0x1p-23f;
}

kernel void train_init(device bfloat *weight [[buffer(0)]],
                       device float *master [[buffer(2)]],
                       device float *m [[buffer(3)]],
                       device float *v [[buffer(4)]],
                       constant uint *p [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    // Mix both coordinates. XORing the raw index with a tensor-dependent
    // constant would permute whole blocks of otherwise identical weights.
    const uint key = train_mix(i) + train_mix(p[1] ^ 0x3c6ef372u);
    const uint kind = p[3];
    float x = 1.0f;
    if (kind == 0) {
        const float r = sqrt(-2.0f * log(train_random(key)));
        x = as_type<float>(p[2]) * r * cos(6.28318530718f * train_random(key ^ 0xc0ffee83u));
    } else if (kind != 3) {
        x = (2.0f * train_random(key) - 1.0f) * as_type<float>(p[2]);
    }
    master[i] = x;
    weight[i] = bfloat(x);
    m[i] = 0;
    v[i] = 0;
}

// All reductions here dispatch exactly 256 threads per group.
inline float train_block_sum(float x, threadgroup float *s, uint local) {
    const float subtotal = simd_sum(x);
    if ((local & 31u) == 0u) s[local >> 5] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(local < 8u ? s[local] : 0.0f);
}

kernel void train_squares(device const float4 *grad [[buffer(1)]],
                          device float *out [[buffer(6)]],
                          constant uint *p [[buffer(11)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    float x = 0.0f;
    for (uint j = 0; j < 2; ++j) {
        const uint i = 512u * gid + j * 256u + tid;
        if (i < p[0] / 4u) {
            const float4 g = grad[i];
            x += dot(g,g);
        }
    }
    const float sum = train_block_sum(x, sums, tid);
    if (tid == 0) out[p[1] + gid] = sum;
}

kernel void train_sum(device const float *partials [[buffer(6)]],
                      device float *out [[buffer(7)]],
                      constant uint *p [[buffer(11)]],
                      uint gid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    float x = 0.0f;
    for (uint i = 2048u * gid + tid; i < min(2048u * (gid+1u), p[0]); i += 256u)
        x += partials[i];
    const float sum = train_block_sum(x, sums, tid);
    if (tid == 0) {
        if (p[1] == 0u) out[gid] = sum;
        else {
            const float norm = sqrt(sum);
            out[0] = norm;
            out[1] = isfinite(norm) ? 1.0f / max(norm, 1.0f) : 0.0f;
        }
    }
}

// Parameter, master copy and moments are updated in the same streaming pass.
// FP32 gradients are read twice overall: squares, then the clipped update.
kernel void train_adam(device bfloat4 *weight [[buffer(0)]],
                       device const float4 *grad [[buffer(1)]],
                       device float4 *master [[buffer(2)]],
                       device float4 *m [[buffer(3)]],
                       device float4 *v [[buffer(4)]],
                       device const float *norm [[buffer(5)]],
                       constant uint *p [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p[0]/4u || !(norm[1] > 0.0f)) return;
    const float4 g = grad[i] * norm[1];
    const float4 m1 = 0.90f*m[i] + 0.10f*g;
    const float4 v1 = 0.95f*v[i] + 0.05f*(g*g);
    const float4 denom = sqrt(v1) * as_type<float>(p[2]) + 1e-8f;
    const float4 updated = master[i] * as_type<float>(p[3]) - (as_type<float>(p[1])*m1)/denom;
    m[i] = m1;
    v[i] = v1;
    master[i] = updated;
    weight[i] = bfloat4(updated);
}
