#include <metal_stdlib>
using namespace metal;

// One group per token, 256 lanes per group, three channels per lane.
// Reduce in FP32 before casting outputs to BF16.
template<typename T>
inline T d_mix_mean(T sum, uint tid, threadgroup T* partial) {
    const T subtotal = simd_sum(sum);
    const uint lane = tid & 31u;
    if (!lane) partial[tid >> 5] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 8u ? partial[lane] : T(0)) * (1.0f / 768.0f);
}

// A normalized input at t writes to t+d for channels 384..575 and to
// t-d for channels 576..767. Assign clipped inputs to the vacant output
// slots at the other end of the SAME sequence and write exact zeros there.
// Each output has one writer. Backward uses this same map to gather dy.
inline int d_mix_position(uint row, uint col, int d) {
    const int offset = col < 384u ? 0 : (col < 576u ? d : -d);
    return int(row & 63u) + offset;
}

inline uint d_mix_index(uint row, uint col, int position) {
    const uint dest = (row & ~63u) | (uint(position) & 63u);
    return dest * 768u + col;
}

// Subtract a common BF16 reference before reducing the mean. A large
// nearly constant row otherwise loses its small residual to FP32 rounding
// when dividing by 768. This translation leaves LayerNorm unchanged.
inline float3 d_mix_values(device const bfloat* x, uint row, uint tid) {
    const uint base = row * 768u;
    const uint i = base + tid;
    return float3(float(x[i]), float(x[i + 256u]), float(x[i + 512u])) - float(x[base]);
}

// The shift requires distinct input and output buffers. Dilation zero
// gives the final head's plain unweighted LayerNorm.
kernel void d_mix(device const bfloat* x [[buffer(0)]],
                  device bfloat* out [[buffer(1)]],
                  constant uint* p [[buffer(11)]],
                  uint row [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float means[8], variances[8];
    const float3 v = d_mix_values(x, row, tid);
    const float3 c = v - d_mix_mean(v.x + v.y + v.z, tid, means);
    const float3 y = c * rsqrt(d_mix_mean(dot(c, c), tid, variances) + 1e-5f);
    for (uint k = 0; k < 3u; ++k) {
        const uint col = tid + k * 256u;
        const int pos = d_mix_position(row, col, int(p[0]));
        out[d_mix_index(row, col, pos)] = bfloat(uint(pos) < 64u ? y[k] : 0.0f);
    }
}

kernel void d_mix_b(device const bfloat* x [[buffer(0)]],
                    device const bfloat* dy [[buffer(1)]],
                    device bfloat* dx [[buffer(2)]],
                    constant uint* p [[buffer(11)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 means[8], moments[8];
    const uint i = row * 768u + tid;
    const float3 v = d_mix_values(x, row, tid);
    float3 g;
    for (uint k = 0; k < 3u; ++k) {
        const uint col = tid + k * 256u;
        const int pos = d_mix_position(row, col, int(p[0]));
        g[k] = uint(pos) < 64u ? float(dy[d_mix_index(row, col, pos)]) : 0.0f;
    }
    const float2 sums(v.x + v.y + v.z, g.x + g.y + g.z);
    const float2 mean = d_mix_mean(sums, tid, means);
    const float3 c = v - mean.x;
    const float2 m = d_mix_mean(float2(dot(c, c), dot(c, g)), tid, moments);
    const float inv = rsqrt(m.x + 1e-5f);
    const float3 grad = inv * (g - mean.y - c * (inv * inv * m.y));
    for (uint k = 0; k < 3u; ++k) dx[i + k * 256u] = bfloat(grad[k]);
}

kernel void d_add(device const bfloat* x [[buffer(0)]],
                  device const bfloat* branch [[buffer(1)]],
                  device bfloat* y [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    y[i] = bfloat(float(x[i]) + float(branch[i]));
}
