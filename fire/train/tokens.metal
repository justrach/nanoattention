#include <metal_stdlib>
using namespace metal;

// One startup pass over uint16 IDs. Validate before dispatching training work.
kernel void tok_check(device const ushort* ids [[buffer(0)]],
                      device atomic_uint* bad [[buffer(1)]],
                      constant uint* p [[buffer(11)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p[0] && ids[i] >= 8192) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

// One SIMD group per update validates both vocabulary bounds and the mask.
// Every row is an input. Only the target can carry the 0xffff ignore marker.
kernel void tok_sft_check(device const ushort2* corpus [[buffer(0)]],
                          device atomic_uint* bad [[buffer(1)]],
                          uint update [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    bool invalid = false;
    bool active = false;
    for (uint i = lane; i < 1024; i += 32) {
        ushort2 pair = corpus[update * 1024 + i];
        invalid |= pair.x >= 8192 || (pair.y >= 8192 && pair.y != 0xffff);
        active |= pair.y != 0xffff;
    }
    bool reject = simd_any(invalid) || !simd_any(active);
    if (lane == 0 && reject) atomic_store_explicit(bad, 1u, memory_order_relaxed);
}

// Fire binds the selected 4 KiB update at buffer 0, including for resumed runs.
kernel void tok_sft_batch(device const ushort2* corpus [[buffer(0)]],
                          device ushort2* xy [[buffer(1)]],
                          device uint* supervised [[buffer(2)]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint count = 0;
    for (uint i = lane; i < 1024; i += 32) {
        ushort2 pair = corpus[i];
        xy[i] = pair;
        count += pair.y != 0xffff;
    }
    count = simd_sum(count);
    if (lane == 0) supervised[0] = count;
}

// Four independent windows of 257 tokens, shifted by one within each window.
kernel void tok_gather(device const ushort* corpus [[buffer(0)]],
                       device ushort2* xy [[buffer(1)]],
                       device uint* supervised [[buffer(2)]],
                       constant uint* offsets [[buffer(11)]],
                       uint row [[thread_position_in_grid]]) {
    uint start = offsets[row / 256] + row % 256;
    xy[row] = ushort2(corpus[start], corpus[start + 1]);
    if (row == 0) supervised[0] = 1024;
}

#ifdef FIRE_COMPACT
constant uint tok_vectors = 512 / 4;
#else
constant uint tok_vectors = 3072 / 4;
#endif

kernel void tok_fetch(device const ushort2* xy [[buffer(0)]],
                      device const bfloat4* weights [[buffer(1)]],
                      device bfloat4* x [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint id = xy[i / tok_vectors].x;
    x[i] = weights[(id & 8191u) * tok_vectors + i % tok_vectors];
}

// Build ascending lists of rows sharing an ID. Only the first row owns writes.
// This avoids atomics and nondeterministic summation when tokens repeat.
kernel void tok_link(device const ushort2* xy [[buffer(0)]],
                     device ushort2* links [[buffer(1)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    ushort id = xy[row].x;
    uint first = row;
    uint next = 1024;
    for (uint j = lane; j < 1024; j += 32) {
        if (xy[j].x == id) {
            first = min(j, first);
            if (j > row) next = min(j, next);
        }
    }
    first = simd_min(first);
    next = simd_min(next);
    if (lane == 0) links[row] = ushort2(first, next);
}

kernel void tok_scatter(device const ushort2* xy [[buffer(0)]],
                        device const ushort2* links [[buffer(1)]],
                        device const bfloat4* dx [[buffer(2)]],
                        device float4* dw [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint row = i / tok_vectors, col = i % tok_vectors;
    if (links[row].x != row) return;
    uint dest = (uint(xy[row].x) & 8191u) * tok_vectors + col;
    float4 acc = dw[dest];
    do {
        acc += float4(dx[row * tok_vectors + col]);
        row = links[row].y;
    } while (row < 1024);
    dw[dest] = acc;
}

// One 256-thread group per row. Keep the 32 logits per thread in registers.
kernel void tok_ce(device const ushort2* xy [[buffer(0)]],
                   device const bfloat4* logits [[buffer(1)]],
                   device bfloat4* dlogits [[buffer(2)]],
                   device float* losses [[buffer(3)]],
                   device const uint* supervised [[buffer(4)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[8], sums[8];
    uint target = xy[row].y;
    float4 z[8];
    float4 peak = -INFINITY;
    uint base = row * 2048 + tid;
    if (target == 0xffff) {
        if (!tid) losses[row] = 0.0f;
        for (uint i = 0; i < 8; i++) dlogits[base + 256 * i] = bfloat4(0);
        return;
    }
    float scale = 1.0f / float(supervised[0]);
    for (uint i = 0; i < 8; i++) {
        z[i] = float4(logits[base + 256 * i]);
        peak = max(peak, z[i]);
    }
    float m = simd_max(max(max(peak.x, peak.y), max(peak.z, peak.w)));
    if (lane == 0) peaks[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(lane < 8 ? peaks[lane] : -INFINITY);
    float4 total = 0;
    for (uint i = 0; i < 8; i++) {
        z[i] = exp(z[i] - m);
        total += z[i];
    }
    float sum = simd_sum((total.x + total.y) + (total.z + total.w));
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8 ? sums[lane] : 0.0f);
    if (!tid) {
        float label = float(logits[row * 2048 + ((target & 8191u) >> 2)][target & 3]);
        losses[row] = xy[row].x < 8192 && target < 8192 ? (m - label) + log(sum) : NAN;
    }
    for (uint i = 0; i < 8; i++) {
        float4 grad = z[i] / sum;
        if ((target >> 2) == 256 * i + tid) grad[target & 3] -= 1.0f;
        dlogits[base + 256 * i] = bfloat4(grad * scale);
    }
}

kernel void tok_mean(device const float4* losses [[buffer(0)]],
                     device uint* out [[buffer(1)]],
                     device const uint* supervised [[buffer(2)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8];
    float4 v = losses[tid];
    float s = simd_sum((v.x + v.y) + (v.z + v.w));
    if (lane == 0) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = simd_sum(lane < 8 ? sums[lane] : 0.0f) * (1.0e6f / float(supervised[0]));
    if (!tid) out[0] = s >= 0.0f && s < 4294967295.0f ? uint(s + .5f) : 0xffffffffu;
}
