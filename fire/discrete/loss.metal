#include <metal_stdlib>
using namespace metal;

// 16 sequences of 64 positions. Vocabulary rows always have 1024 columns.
// 0 is the absorbing mask, 1 is PAD, 2 is EOS. All three kernels use
// 256 threads per group, with a Fire Metal.barrier between dispatches.

// One group. Accumulate in units of 1/25 so that normalization depends
// only on the counts of PAD and non-PAD labels, never on reduction order.
kernel void d_count(device const ushort *gold [[buffer(0)]],
                    device const ushort *state [[buffer(1)]],
                    device float *normalizer [[buffer(2)]],
                    constant uint *p [[buffer(11)]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint2 partial[8];
    const uint vocab = p[0];
    uint2 counts(0);
    for (uint i = tid; i < 1024; i += 256) {
        const uint y = gold[i], x = state[i];
        counts.x += x == 0 ? (y == 1 ? 1u : 25u) : 0u;
        counts.y += uint(y == 0 || y >= vocab || x >= vocab);
    }
    const uint2 subtotal = simd_sum(counts);
    if ((tid & 31) == 0) partial[tid / 32] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 total = simd_sum(tid < 8 ? partial[tid] : uint2(0));
    if (!tid)
        normalizer[0] = vocab < 3 || vocab > 1024 || total.y ? 0.f : float(total.x) / 25.f;
}

// One group per position. stats holds the contribution to the batch mean
// CE, correct non-PAD predictions, non-PAD mask count, and invalid flag.
kernel void d_loss(device const bfloat4 *logits [[buffer(0)]],
                   device const ushort *gold [[buffer(1)]],
                   device const ushort *state [[buffer(2)]],
                   device bfloat4 *dlogits [[buffer(3)]],
                   device float4 *stats [[buffer(4)]],
                   device const float *normalizer [[buffer(5)]],
                   constant uint *p [[buffer(11)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float peaks[8], sums[8];
    threadgroup uint winners[8], faults[8];
    const uint lane = tid & 31, group = tid / 32;
    const uint vocab = p[0], y = gold[row], x = state[row];
    const uint index = row * 256 + tid;
    const bfloat4 raw = logits[index];
    // Check exponent bits, including in masked-out columns and visible rows.
    // Metal fast math can assume floating-point expressions are finite.
    const ushort4 exponent = as_type<ushort4>(raw) & ushort4(0x7f80u);
    const bool bad = simd_any(any(exponent == ushort4(0x7f80u)));
    const uint4 ids = 4u * tid + uint4(0, 1, 2, 3);
    const float4 z = select(float4(-INFINITY), float4(raw), (ids > 0u) & (ids < vocab));
    const float best = simd_max(max(max(z.x, z.y), max(z.z, z.w)));
    if (!lane) {
        peaks[group] = best;
        faults[group] = uint(bad);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool fault = simd_any(lane < 8 ? faults[lane] != 0 : false);
    const float denom = normalizer[0];
    const bool invalid = fault || vocab < 3 || vocab > 1024 || y == 0 || y >= vocab ||
                         x >= vocab || !(denom > 0.f) || as_type<uint>(denom) >= 0x7f800000u;
    if (invalid || x != 0) {
        dlogits[index] = bfloat4(0);
        if (!tid) stats[row] = float4(0, 0, 0, float(invalid));
        return;
    }

    const float peak = simd_max(lane < 8 ? peaks[lane] : -INFINITY);
    const float4 e = exp(z - peak);
    const float subtotal = simd_sum((e.x + e.y) + (e.z + e.w));
    const uint4 matches = select(uint4(1024), ids, z == peak);
    const uint first = simd_min(min(min(matches.x, matches.y), min(matches.z, matches.w)));
    if (!lane) {
        sums[group] = subtotal;
        winners[group] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(lane < 8 ? sums[lane] : 0.f);
    const uint argmax = simd_min(lane < 8 ? winners[lane] : 1024u);
    const float factor = (y == 1 ? 0.04f : 1.f) / denom;
    if (!tid) {
        const float label = float(logits[row * 256 + y / 4][y & 3]);
        const float loss = ((peak - label) + log(sum)) * factor;
        stats[row] = float4(loss, float(y != 1 && argmax == y), float(y != 1), 0.f);
    }
    const float4 target = select(float4(0), float4(1), ids == y);
    dlogits[index] = bfloat4((e / sum - target) * factor);
}

// One group. CE is already normalized by the full weighted mask count.
kernel void d_reduce(device const float4 *stats [[buffer(0)]],
                     device uint *metrics [[buffer(1)]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 partial[8];
    const float4 subtotal = simd_sum((stats[tid] + stats[tid + 256]) +
                                     (stats[tid + 512] + stats[tid + 768]));
    if ((tid & 31) == 0) partial[tid / 32] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 total = simd_sum(tid < 8 ? partial[tid] : float4(0));
    if (!tid) {
        const float micro = total.x * 1e6f + 0.5f;
        const bool invalid = total.w != 0.f || as_type<uint>(micro) >= as_type<uint>(0x1p32f);
        metrics[0] = invalid ? 0xffffffffu : uint(micro);
        metrics[1] = invalid ? 0u : uint(total.y);
        metrics[2] = invalid ? 0u : uint(total.z);
        metrics[3] = uint(invalid);
    }
}
