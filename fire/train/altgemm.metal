#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Dense BF16 matrix product with FP32 accumulators. No implicit padding:
// Fire must dispatch exactly one 128-thread group per 64x64 output tile,
// with a reduction dimension divisible by 32.
template <bool TA, bool TB, typename Out>
inline void alt_product(device const bfloat *a, device const bfloat *b, device Out *c,
                        uint m, uint n, uint k, uint2 tile, uint tid,
                        threadgroup bfloat *as, threadgroup bfloat *bs) {
    constexpr uint lda = TA ? 72 : 40;
    constexpr uint ldb = TB ? 40 : 72;
    const uint row = tile.y * 64, col = tile.x * 64;
    const uint warp = tid / 32;
    const uint wr = (warp / 2) * 32, wc = (warp % 2) * 32;
    simdgroup_float8x8 sum[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            sum[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    for (uint base = 0; base < k; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint l = 0; l < 2; l++) {
            const uint load = (tid + 128 * l) * 8;
            const uint ar = load / (TA ? 64 : 32), ac = load % (TA ? 64 : 32);
            const uint br = load / (TB ? 32 : 64), bc = load % (TB ? 32 : 64);
            const uint ai = TA ? (base + ar) * m + row + ac : (row + ar) * k + base + ac;
            const uint bi = TB ? (col + br) * k + base + bc : (base + br) * n + col + bc;
            *(threadgroup uint4 *)(as + ar * lda + ac) = *(device const uint4 *)(a + ai);
            *(threadgroup uint4 *)(bs + br * ldb + bc) = *(device const uint4 *)(b + bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint v = 0; v < 32; v += 8) {
            simdgroup_bfloat8x8 x[4], y[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint r = wr + i * 8;
                simdgroup_load(x[i], as + (TA ? v * lda + r : r * lda + v), lda, ulong2(0), TA);
                uint s = wc + i * 8;
                simdgroup_load(y[i], bs + (TB ? s * ldb + v : v * ldb + s), ldb, ulong2(0), TB);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(sum[i][j], x[i], y[j], sum[i][j]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            simdgroup_matrix<Out,8,8> result;
            result.thread_elements()[0] = Out(sum[i][j].thread_elements()[0]);
            result.thread_elements()[1] = Out(sum[i][j].thread_elements()[1]);
            simdgroup_store(result, c + (row + wr + 8*i)*n + col + wc + 8*j, n);
        }
    }
}

kernel void alt_forward(device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                        device bfloat *y [[buffer(2)]], constant uint *p [[buffer(11)]],
                        uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[2560], b[2560];
    alt_product<false,true>(x,w,y,p[0],p[1],p[2],tile,tid,a,b);
}

kernel void alt_dx(device const bfloat *dy [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                   device bfloat *dx [[buffer(2)]], constant uint *p [[buffer(11)]],
                   uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[2560], b[2560];
    alt_product<false,false>(dy,w,dx,p[0],p[2],p[1],tile,tid,a,b);
}

kernel void alt_dw(device const bfloat *dy [[buffer(0)]], device const bfloat *x [[buffer(1)]],
                   device float *dw [[buffer(2)]], constant uint *p [[buffer(11)]],
                   uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat a[2560], b[2560];
    alt_product<true,false>(dy,x,dw,p[1],p[2],p[0],tile,tid,a,b);
}
