#include <metal_stdlib>
using namespace metal;

// One thread per scalar. Fire launches exactly the number of BF16 elements.
kernel void je_silu(device const bfloat* x [[buffer(0)]],
                    device bfloat* y [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    const float v = float(x[i]);
    y[i] = bfloat(v / (1.0f + exp(-v)));
}

kernel void je_silu_b(device const bfloat* x [[buffer(0)]],
                      device const bfloat* dy [[buffer(1)]],
                      device bfloat* dx [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    const float v = float(x[i]);
    const float s = 1.0f / (1.0f + exp(-v));
    dx[i] = bfloat(float(dy[i]) * s * (1.0f + v * (1.0f - s)));
}

// Each group has eight SIMD groups. Reduce both lanes of each BF16 pair
// in FP32. The two passes use disjoint scratch to avoid a reuse hazard.
template<typename T>
inline T je_row_mean(T sum, uint tid, threadgroup T* scratch) {
    const T subtotal = simd_sum(sum);
    const uint lane = tid & 31u;
    if (!lane) scratch[tid >> 5] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 8u ? scratch[lane] : T(0)) * (1.0f / 512.0f);
}

// LayerNorm without affine parameters. One 256-thread group per row.
// Center before squaring for accuracy on nearly constant latent states.
kernel void je_norm(device const bfloat2* x [[buffer(0)]],
                    device bfloat2* y [[buffer(1)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float means[8], variances[8];
    const uint i = row * 256 + tid;
    const float2 v = float2(x[i]);
    const float2 c = v - je_row_mean(v.x + v.y, tid, means);
    const float variance = je_row_mean(dot(c, c), tid, variances);
    y[i] = bfloat2(c * rsqrt(variance + 1e-5f));
}

// Recompute centered inputs instead of differentiating rounded BF16 outputs.
kernel void je_norm_b(device const bfloat2* x [[buffer(0)]],
                      device const bfloat2* dy [[buffer(1)]],
                      device bfloat2* dx [[buffer(2)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 means[8], moments[8];
    const uint i = row * 256 + tid;
    const float2 v = float2(x[i]), grad = float2(dy[i]);
    const float2 mean = je_row_mean(float2(v.x + v.y, grad.x + grad.y), tid, means);
    const float2 c = v - mean.x;
    const float2 m = je_row_mean(float2(dot(c, c), dot(c, grad)), tid, moments);
    const float inv = rsqrt(m.x + 1e-5f);
    dx[i] = bfloat2(inv * (grad - mean.y - c * (inv * inv * m.y)));
}

// One thread per four parameters. Copy first without reading uninitialized
// state. All subsequent updates use the FP32 master, never its BF16 shadow.
kernel void je_ema(device const float4* online [[buffer(0)]],
                   device float4* target [[buffer(1)]],
                   device bfloat4* shadow [[buffer(2)]],
                   constant uint* p [[buffer(11)]],
                   uint i [[thread_position_in_grid]]) {
    float4 next = online[i];
    if (p[0] != 0) next = 0.995f * target[i] + 0.005f * next;
    target[i] = next;
    shadow[i] = bfloat4(next);
}

// Optional fixed skip. Fold sixteen signed 512-wide slices, apply an
// unscaled Walsh-Hadamard transform and add it to the normalized latent.
// Each unit feature maps to a vector with RMS 1. This path has no weights.
kernel void je_anchor(device const bfloat* input [[buffer(0)]],
                      device bfloat* latent [[buffer(1)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[512];
    for (uint j = tid; j < 512u; j += 256u) {
        float sum = 0;
        for (uint offset = j; offset < 8192u; offset += 512u) {
            uint r = offset * 2654435769u;
            sum += ((r >> 31) ? -1.f : 1.f) * float(input[row * 8192u + offset]);
        }
        v[j] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 1; s < 512u; s <<= 1) {
        uint j = 2u * (tid & ~(s - 1u)) + (tid & (s - 1u));
        float a = v[j], b = v[j+s];
        v[j] = a+b;
        v[j+s] = a-b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = tid; j < 512u; j += 256u) {
        uint i = row * 512u + j;
        latent[i] = bfloat(float(latent[i]) + v[j]);
    }
}
