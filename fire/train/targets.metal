#include <metal_stdlib>
using namespace metal;

#ifdef FIRE_COMPACT
constant constexpr uint target_width = 512, target_threads = 128;
#else
constant constexpr uint target_width = 3072, target_threads = 256;
#endif
constant constexpr uint target_stride = target_width / 4;
constant constexpr uint target_chunks = target_stride / target_threads;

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
    return simd_sum((tid & 31) < target_threads / 32 ? partial[tid & 31] : 0.f);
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
    float4 v[target_chunks] = {};
    for (uint j = 1; j <= n; ++j) {
        uint offset = (example * 256 + j) * target_stride + tid;
        for (uint k = 0; k < target_chunks; ++k) v[k] += float4(hidden[offset + target_threads * k]);
    }
    float ss = 0;
    for (uint k = 0; k < target_chunks; ++k) {
        v[k] /= float(max(n, 1u));
        ss += dot(v[k], v[k]);
    }
    float inv = rsqrt(target_sum(ss, tid, partial) / float(target_width) + 1e-5f);
    uint out = (p[0] * 4 + example) * target_stride + tid;
    for (uint k = 0; k < target_chunks; ++k) targets[out + target_threads * k] = v[k] * inv;
}

// Welford accumulation across active examples, then average the population
// variances over all coordinates. Equal targets have zero variance.
kernel void target_variance(device const float4* targets [[buffer(0)]],
                            device const uint* rows [[buffer(1)]],
                            device uint* stats [[buffer(2)]],
                            constant uint* p [[buffer(11)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint count = 0;
    float4 mean[target_chunks] = {}, m2[target_chunks] = {};
    for (uint i = 0; i < p[0] * 4; ++i) {
        if (rows[i] == 0xffffffffu) continue;
        ++count;
        for (uint k = 0; k < target_chunks; ++k) {
            float4 x = targets[i * target_stride + target_threads * k + tid];
            float4 delta = x - mean[k];
            mean[k] += delta / float(count);
            m2[k] += delta * (x - mean[k]);
        }
    }
    float4 sum = m2[0];
    for (uint k = 1; k < target_chunks; ++k) sum += m2[k];
    float ss = dot(sum, float4(1.f));
    float variance = target_sum(ss, tid, partial) / (float(target_width) * float(max(count, 1u)));
    if (!tid) {
        stats[0] = count;
        stats[1] = variance >= 0.f && variance < 2.f ? uint(variance * 1e9f + .5f) : 0xffffffffu;
    }
}
