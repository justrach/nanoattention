#include <metal_stdlib>
using namespace metal;

// A single SIMD group compares all logits with the labeled one. Ties use
// the lowest vocabulary index, just as in the incremental decoder.
kernel void fit_correct(device const ushort2 *xy [[buffer(0)]],
                        device const bfloat *logits [[buffer(1)]],
                        device atomic_uint *hits [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint y = xy[row].y;
    if (y >= 8192) return;
    device const bfloat *z = logits + row * 8192;
    float score = float(z[y]);
    bool lost = !isfinite(score);
    for (uint i = lane; i < 8192; i += 32) {
        float v = float(z[i]);
        lost |= v > score || (v == score && i < y);
    }
    if (!simd_any(lost) && lane == 0)
        atomic_fetch_add_explicit(hits, 1u, memory_order_relaxed);
}
