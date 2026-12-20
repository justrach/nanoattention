#include <metal_stdlib>
using namespace metal;

// One group per example. Snapshot the full window before overwriting xy.
// Only the original ANSWER -> first token boundary gives a prompt-only row.
kernel void target_pack(device ushort2* xy [[buffer(0)]],
                        device uint* rows [[buffer(1)]],
                        device uint* lengths [[buffer(2)]],
                        constant uint* p [[buffer(11)]],
                        uint example [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort2 original[256];
    threadgroup ushort code[256];
    uint base = example * 256;
    original[tid] = xy[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) {
        uint first = 0;
        while (first < 256 && original[first].y == 0xffff) ++first;
        uint n = 0;
        if (first < 256 && original[first].x == 3) {
            for (uint j = first; j < 256 && n < 255; ++j) {
                ushort y = original[j].y;
                if (y != 0xffff && y != 2) code[++n] = y;
            }
        }
        code[0] = 1;  // BOS
        rows[p[0] * 4 + example] = n ? base + first : 0xffffffffu;
        lengths[example] = n;
        for (uint j = n + 1; j < 256; ++j) code[j] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xy[base + tid] = ushort2(code[tid], 0xffff);
}

inline float target_sum(float x, uint tid, threadgroup float* partial) {
    float subtotal = simd_sum(x);
    if (!(tid & 31)) partial[tid >> 5] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum((tid & 31) < 8 ? partial[tid & 31] : 0.f);
}

// Average only the hidden states at code positions 1..n. Normalize the
// pooled vector without an affine scale. Inactive windows get a zero vector.
kernel void target_pool(device const bfloat4* hidden [[buffer(0)]],
                        device const uint* lengths [[buffer(1)]],
                        device float4* targets [[buffer(2)]],
                        constant uint* p [[buffer(11)]],
                        uint example [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint n = lengths[example];
    float4 v[3] = {};
    for (uint j = 1; j <= n; ++j) {
        uint offset = (example * 256 + j) * 768 + tid;
        for (uint k = 0; k < 3; ++k) v[k] += float4(hidden[offset + 256 * k]);
    }
    float ss = 0;
    for (uint k = 0; k < 3; ++k) {
        v[k] /= float(max(n, 1u));
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(target_sum(ss, tid, partial) / 3072.f + 1e-5f);
    uint out = (p[0] * 4 + example) * 768 + tid;
    for (uint k = 0; k < 3; ++k) targets[out + 256 * k] = v[k] * inv;
}

// Welford accumulation across active examples, then average the population
// variances over all 3072 coordinates. Equal targets have zero variance.
kernel void target_variance(device const float4* targets [[buffer(0)]],
                            device const uint* rows [[buffer(1)]],
                            device uint* stats [[buffer(2)]],
                            constant uint* p [[buffer(11)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint count = 0;
    float4 mean[3] = {}, m2[3] = {};
    for (uint i = 0; i < p[0] * 4; ++i) {
        if (rows[i] == 0xffffffffu) continue;
        ++count;
        for (uint k = 0; k < 3; ++k) {
            float4 x = targets[i * 768 + 256 * k + tid];
            float4 delta = x - mean[k];
            mean[k] += delta / float(count);
            m2[k] += delta * (x - mean[k]);
        }
    }
    float ss = dot(m2[0] + m2[1] + m2[2], float4(1.f));
    float variance = target_sum(ss, tid, partial) / (3072.f * float(max(count, 1u)));
    if (!tid) {
        stats[0] = count;
        stats[1] = variance >= 0.f && variance < 2.f ? uint(variance * 1e9f + .5f) : 0xffffffffu;
    }
}
