#include <metal_stdlib>
using namespace metal;

#ifdef FIRE_COMPACT
constant constexpr uint flow_width = 512;
#else
constant constexpr uint flow_width = 3072;
#endif

// A row denotes the final prompt position in its own 256-token window.
// Continuations and windows without targets use UINT_MAX.
inline bool flow_active(uint row, uint s) {
    return row / 256u == s;
}

inline uint flow_mix(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float flow_uniform(uint x) {
    return (float(flow_mix(x) >> 9) + 0.5f) * 0x1p-23f;
}

// Launch width / 256 groups. Each channel owns all four examples and all
// four parameter gradients. The detached answer representation z never
// enters the causal language model. h and dh are the final RMSNorm outputs
// and their CE gradients immediately before RMSNorm backward.
kernel void flow_step(device const bfloat *h [[buffer(0)]],
                      device bfloat *dh [[buffer(1)]],
                      device const float *z [[buffer(2)]],
                      device const uint *rows [[buffer(3)]],
                      device const bfloat *w [[buffer(4)]],
                      device float *dw [[buffer(5)]],
                      device float *errors [[buffer(6)]],
                      constant uint *p [[buffer(11)]],
                      uint i [[thread_position_in_grid]]) {
    constexpr uint width = flow_width;
    uint active = 0;
    for (uint s = 0; s < 4u; ++s) active += flow_active(rows[s], s);
    const float inv = 1.0f / float(max(active, 1u));
    const float scale = (2.0f * 0.1f / float(width)) * inv;
    const float4 coeff(w[i], w[width+i], w[2*width+i], w[3*width+i]);
    float4 grad = 0.0f;
    float sum = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        if (!flow_active(rows[s], s)) continue;
        // Fixed seed and absolute optimizer step make replay deterministic.
        const uint key = flow_mix(123u) + flow_mix(p[0] ^ 0x3c6ef372u)
                       + flow_mix(s ^ 0xd1b54a35u);
        const float t = flow_uniform(key);
        const uint ctr = key + flow_mix(i+1u);
        const float noise = sqrt(-2.0f * log(flow_uniform(ctr)))
                          * cos(6.28318530718f * flow_uniform(ctr ^ 0xc0ffee83u));
        const uint idx = rows[s] * width + i;
        const float target = z[s * width + i];
        const float xt = mix(noise, target, t);
        const float4 x(float(h[idx]), xt, t, 1.0f);
        const float error = dot(coeff, x) - (target - noise);
        const float dv = scale * error;
        sum += error * error;
        grad += dv * x;
        dh[idx] = bfloat(float(dh[idx]) + dv * coeff.x);
    }
    for (uint k = 0; k < 4u; ++k) dw[k * width + i] = grad[k];
    errors[i] = sum * inv;
}

// One 256-thread group, after a barrier. Report unweighted MSE in
// millionths. UINT_MAX flags nonfinite or unrepresentable diagnostics.
kernel void flow_mean(device const uint *rows [[buffer(3)]],
                      device const float *errors [[buffer(6)]],
                      device uint *out [[buffer(7)]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float sum = 0.0f;
    for (uint i = tid; i < flow_width; i += 256u) sum += errors[i];
    const float subtotal = simd_sum(sum);
    if ((tid & 31u) == 0u) partial[tid >> 5] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(tid < 8u ? partial[tid] : 0.0f);
    if (tid == 0u) {
        uint active = 0;
        for (uint s = 0; s < 4u; ++s) active += flow_active(rows[s], s);
        const float micro = total * (1.0e6f / float(flow_width)) + 0.5f;
        out[0] = isfinite(micro) && micro < 0x1p32f ? uint(micro) : 0xffffffffu;
        out[1] = active;
    }
}
