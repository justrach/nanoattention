#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// A Fire dispatch covers 64 columns x 64 rows with four SIMD groups.
// Dense row-major buffers. Fire supplies M=tokens, N=outputs, K=inputs.
// The slices below are views, so transpose modes never materialize a copy.
template<bool TA, bool TB, typename Out>
inline void train_mm(device bfloat *a, device bfloat *b, device Out *c,
                     int rows, int cols, int inner, uint2 tg) {
    constexpr auto spec = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), TA, TB, false);
    matmul2d<spec, execution_simdgroups<4>> op;
    const int col = int(tg.x * 64u);
    const int row = int(tg.y * 64u);
    using shape = dextents<int32_t, 2>;
    using matrix = tensor<device bfloat, shape, tensor_inline>;
    auto lhs = matrix(a, shape(TA ? rows : inner, TA ? inner : rows));
    auto rhs = matrix(b, shape(TB ? inner : cols, TB ? cols : inner));
    auto x = lhs.slice(TA ? row : 0, TA ? 0 : row);
    auto y = rhs.slice(TB ? 0 : col, TB ? col : 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x), decltype(y), float>();
    op.run(x, y, acc);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            c[(row + idx[1]) * cols + col + idx[0]] = Out(acc[i]);
        }
    }
}

kernel void train_forward(device bfloat *x [[buffer(0)]], device bfloat *w [[buffer(1)]],
                          device bfloat *out [[buffer(2)]], constant uint *p [[buffer(11)]],
                          uint2 tg [[threadgroup_position_in_grid]]) {
    train_mm<false, true>(x, w, out, p[0], p[1], p[2], tg);
}

kernel void train_dx(device bfloat *dy [[buffer(0)]], device bfloat *w [[buffer(1)]],
                     device bfloat *dx [[buffer(2)]], constant uint *p [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]]) {
    train_mm<false, false>(dy, w, dx, p[0], p[2], p[1], tg);
}

kernel void train_dw(device bfloat *dy [[buffer(0)]], device bfloat *x [[buffer(1)]],
                     device float *dw [[buffer(2)]], constant uint *p [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]]) {
    train_mm<true, false>(dy, x, dw, p[1], p[2], p[0], tg);
}
