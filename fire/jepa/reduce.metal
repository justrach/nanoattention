#include <metal_stdlib>
using namespace metal;
// One group per batch. Unscaled squared error is zero at padded coordinates.
kernel void j_reduce(device const float *errors [[buffer(0)]],
                     device uint *micro [[buffer(1)]],
                     constant uint *p [[buffer(11)]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float s = 0;
    for (uint i = tid; i < 65536; i += 256) s += errors[i];
    s = simd_sum(s);
    if ((tid & 31u) == 0u) partial[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(tid < 8u ? partial[tid] : 0.0f);
    if (tid == 0) {
        float loss = total * (1.e6f / (512.0f * float(p[0]))) + 0.5f;
        micro[0] = isfinite(loss) && loss < 4294967296.0f ? uint(loss) : 0xffffffffu;
    }
}
