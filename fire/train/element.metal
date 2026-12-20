// M = 4 x 256 packed tokens. RMS width 512 or 3072, SwiGLU width 1280 or 7680.
// Each row reduction uses 256 threads (8 SIMD groups). Inputs and outputs
// are BF16, internal arithmetic and parameter gradients are FP32.
#include <metal_stdlib>
using namespace metal;

inline float2 elemReduce(float2 s, uint tid, threadgroup float2 *partial) {
    float2 group = simd_sum(s);
    if ((tid & 31u) == 0u) partial[tid >> 5] = group;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31u;
    return simd_sum(lane < 8 ? partial[lane] : float2(0));
}

// Each thread owns two channels at compact width, twelve at full width.
#ifdef FIRE_COMPACT
using RmsStorage = bfloat2;
using RmsVector = float2;
constant constexpr uint rmsSteps = 1;
#else
using RmsStorage = bfloat4;
using RmsVector = float4;
constant constexpr uint rmsSteps = 3;
#endif
constant constexpr uint rmsWidth = 256 * rmsSteps * (sizeof(RmsStorage) / sizeof(bfloat));

kernel void train_rms_f(
    device const RmsStorage *x [[buffer(0)]],
    device const RmsStorage *w [[buffer(1)]],
    device RmsStorage *y [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float2 partial[8];
    const uint base = (256 * rmsSteps) * row + tid;
    RmsVector xs[rmsSteps];
    float ss = 0;
    for (uint i = 0; i < rmsSteps; ++i) {
        xs[i] = RmsVector(x[base + i * 256]);
        ss += dot(xs[i], xs[i]);
    }
    float inv = rsqrt(elemReduce(float2(ss, 0), tid, partial).x / float(rmsWidth) + 1e-5f);
    for (uint i = 0; i < rmsSteps; ++i)
        y[base + i * 256] = RmsStorage(xs[i] * inv * RmsVector(w[tid + i * 256]));
}

kernel void train_rms_dx(
    device const RmsStorage *x [[buffer(0)]],
    device const RmsStorage *w [[buffer(1)]],
    device const RmsStorage *dy [[buffer(2)]],
    device RmsStorage *dx [[buffer(3)]],
    device float *scales [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float2 partial[8];
    const uint base = (256 * rmsSteps) * row + tid;
    RmsVector xs[rmsSteps], grad[rmsSteps];
    float2 s = 0;
    for (uint i = 0; i < rmsSteps; ++i) {
        xs[i] = RmsVector(x[base + i * 256]);
        grad[i] = RmsVector(dy[base + i * 256]) * RmsVector(w[tid + i * 256]);
        s += float2(dot(xs[i], xs[i]), dot(xs[i], grad[i]));
    }
    float2 mean = elemReduce(s, tid, partial) / float(rmsWidth);
    float inv = rsqrt(mean.x + 1e-5f);
    if (tid == 0) scales[row] = inv;
    float coeff = inv * inv * mean.y;
    for (uint i = 0; i < rmsSteps; ++i)
        dx[base + i * 256] = RmsStorage(inv * (grad[i] - coeff * xs[i]));
}

// One SIMD group per 32 channels and 32 rows. Contiguous loads across
// channels, then a small deterministic reduction instead of floating atomics.
kernel void train_rms_dw_partial(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *dy [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *partials [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    const uint start = (index / rmsWidth) * 32;
    float sum = 0;
    for (uint r = start; r < start + 32; ++r) {
        const uint off = r * rmsWidth + index % rmsWidth;
        sum += float(x[off]) * float(dy[off]) * scales[r];
    }
    partials[index] = sum;
}

kernel void train_rms_dw(
    device const float *partials [[buffer(0)]],
    device float *dw [[buffer(1)]],
    uint col [[thread_position_in_grid]])
{
    float sum = 0;
    for (uint i = 0; i < 32; ++i) sum += partials[rmsWidth * i + col];
    dw[col] = sum;
}

kernel void train_swiglu_f(
    device const bfloat4 *gate [[buffer(0)]],
    device const bfloat4 *up [[buffer(1)]],
    device bfloat4 *y [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    float4 g = float4(gate[i]);
    float4 sig = 1.f / (1.f + exp(-g));
    y[i] = bfloat4(g * sig * float4(up[i]));
}

kernel void train_swiglu_b(
    device const bfloat4 *gate [[buffer(0)]],
    device const bfloat4 *up [[buffer(1)]],
    device const bfloat4 *dy [[buffer(2)]],
    device bfloat4 *dgate [[buffer(3)]],
    device bfloat4 *dup [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    float4 g = float4(gate[i]), u = float4(up[i]), d = float4(dy[i]);
    float4 sig = 1.f / (1.f + exp(-g));
    dgate[i] = bfloat4(d * u * sig * (1.f + g * (1.f - sig)));
    dup[i] = bfloat4(d * g * sig);
}

kernel void train_add(
    device const bfloat4 *x [[buffer(0)]],
    device const bfloat4 *y [[buffer(1)]],
    device bfloat4 *out [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = bfloat4(float4(x[i]) + float4(y[i]));
}

kernel void train_accumulate(
    device bfloat4 *dest [[buffer(0)]],
    device const bfloat4 *other [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    dest[i] = bfloat4(float4(dest[i]) + float4(other[i]));
}
