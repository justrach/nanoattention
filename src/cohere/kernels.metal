// Cohere Transcribe 2.0 Nano Metal kernels (macOS + iOS Apple7+ safe).
// Constraints honored across all kernels:
//   - Threadgroup SRAM strictly <= 16 KB
//   - Only unconditional threadgroup_barrier(mem_flags::mem_threadgroup)
//   - No Apple9-only bfloat intrinsics; accumulation in float32
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct CK {
    ulong w;
    ulong s;
    ulong b;
    ulong bias;
    ulong w2;
    ulong s2;
    ulong b2;
    ulong bias2;
    ulong w3;
    ulong s3;
    ulong b3;
    ulong bias3;
    uint rows;
    uint x;
    uint xs;
    uint y;
    uint ys;
    uint n;
    uint m;
    uint flags;
    uint z;
    uint zs;
    uint v;
    uint vs;
    uint heads;
    uint kv_heads;
    uint dim;
    uint group_size;
    uint pos;
    uint y2;
    uint y3;
    uint m2;
    uint m3;
    float scale;
    float eps;
    float theta;
};

constant uint CO_BIAS = 1;
constant uint CO_SILU = 2;
constant uint CO_ADD = 4;
constant uint CO_SCALE = 8;
constant uint CO_NO_ROPE = 16;
constant uint CO_INDIRECT_TOK = 32;
constant uint CO_MEL_NORM = 64;
constant uint CO_NORM = 128;
constant uint CO_ARGMAX = 256;
constant uint CO_HALF_OUT = 512;

inline float co_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float co_silu(float x) { return x / (1.0f + exp(-x)); }

kernel void co_probe(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    if (id < p.rows) arena[p.y + id] = float(id) * p.scale;
}

// ---- Dense F32 linear (used for subsampling 1x1 convs) ---------------------
constant uint CO_K = 32;
constant uint CO_LD = CO_K + 8;
constant uint CO_N = 64;
constant uint CO_M = 32;

kernel void co_linear_f32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float wt[CO_N * CO_LD]; // 64 * 40 * 4 = 10,240 B <= 16 KB
    const uint tiles = p.m / CO_N;
    const uint r0 = group.x / tiles * CO_M, c0 = group.x % tiles * CO_N;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint to = tid / 2, tk = (tid % 2) * 16;
    const ulong orow = ulong(c0 + to);
    for (uint k = 0; k < p.n; k += CO_K) {
        threadgroup float *dst = wt + to * CO_LD + tk;
        const device float *fw = reinterpret_cast<const device float *>(wbuf + p.w) + orow * p.n + k + tk;
        #pragma unroll
        for (uint e = 0; e < 16; ++e) dst[e] = fw[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0; kf < CO_K; kf += 8) {
            simdgroup_float8x8 af[4], bf[2];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], arena + p.x + ulong(r0 + i * 8) * p.xs + k + kf, p.xs);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], wt + (simd * 16 + j * 8) * CO_LD + kf, CO_LD, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = r0 + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e) {
            const uint col = c0 + simd * 16 + j * 8 + fc + e;
            float value = acc[i][j].thread_elements()[e];
            if (p.flags & CO_BIAS) value += bias[col];
            if (p.flags & CO_SILU) value = co_silu(value);
            device float *out = arena + p.y + ulong(row) * p.ys + col;
            if (p.flags & CO_ADD) *out = *out + p.scale * value;
            else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
        }
    }
}

// ---- Affine Q8 linear: 8x32 (low-M) and 32x32 (high weight reuse) ----------
kernel void co_linear_q8_8x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p.m / 32;
    const uint tile_row = group.x / tiles * 8;
    const uint tile_col = group.x % tiles * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const uint groups_per_row = p.n / p.group_size;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k / p.group_size;
        const float2 scale(scales[g], scales[g + groups_per_row]);
        const float2 bias(biases[g], biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 x, w;
            simdgroup_load(x, arena + p.x + ulong(tile_row) * p.xs + k + kk, p.xs);
            const uint offset = k + kk + fr;
            const float2 value = float2(codes[offset], codes[p.n + offset]) * scale + bias;
            w.thread_elements()[0] = value.x;
            w.thread_elements()[1] = value.y;
            simdgroup_multiply_accumulate(acc, x, w, acc);
        }
    }
    const uint row = tile_row + fr;
    if (row >= p.rows) return;
    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint e = 0; e < 2; ++e) {
        float value = acc.thread_elements()[e];
        if (p.flags & CO_BIAS) value += output_bias[col + e];
        if (p.flags & CO_SILU) value = co_silu(value);
        device float *out = arena + p.y + ulong(row) * p.ys + col + e;
        if (p.flags & CO_ADD) *out += p.scale * value;
        else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
    }
}

kernel void co_linear_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                         constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p.m / 32;
    const uint tile_row = group.x / tiles * 32;
    const uint tile_col = group.x % tiles * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const uint groups_per_row = p.n / p.group_size;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k / p.group_size;
        const float2 scale(scales[g], scales[g + groups_per_row]);
        const float2 bias(biases[g], biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 w;
            const uint offset = k + kk + fr;
            const float2 value = float2(codes[offset], codes[p.n + offset]) * scale + bias;
            w.thread_elements()[0] = value.x;
            w.thread_elements()[1] = value.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 x;
                simdgroup_load(x, arena + p.x + ulong(tile_row + i * 8) * p.xs + k + kk, p.xs);
                simdgroup_multiply_accumulate(acc[i], x, w, acc[i]);
            }
        }
    }
    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float value = acc[i].thread_elements()[e];
            if (p.flags & CO_BIAS) value += output_bias[col + e];
            if (p.flags & CO_SILU) value = co_silu(value);
            device float *out = arena + p.y + ulong(row) * p.ys + col + e;
            if (p.flags & CO_ADD) *out += p.scale * value;
            else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
        }
    }
}

// Fused SwiGLU Q8 GEMM: computes silu(W_gate x + b_gate) * (W_up x + b_up)
// loading x once per 32x32 tile. Uses p.w/s/b/bias for gate and p.w2/s2/b2/bias2 for up.
kernel void co_linear_q8_swiglu(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p.m / 32;
    const uint tile_row = group.x / tiles * 32;
    const uint tile_col = group.x % tiles * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint groups_per_row = p.n / p.group_size;

    const device uchar *g_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    const device uchar *u_codes = wbuf + p.w2 + ulong(col) * p.n;
    const device half *u_scales = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *u_biases = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc_g[4], acc_u[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        acc_g[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k / p.group_size;
        const float2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const float2 gb(g_biases[g], g_biases[g + groups_per_row]);
        const float2 us(u_scales[g], u_scales[g + groups_per_row]);
        const float2 ub(u_biases[g], u_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 wg, wu;
            const uint offset = k + kk + fr;
            const float2 gv = float2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            const float2 uv = float2(u_codes[offset], u_codes[p.n + offset]) * us + ub;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            wu.thread_elements()[0] = uv.x; wu.thread_elements()[1] = uv.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 x;
                simdgroup_load(x, arena + p.x + ulong(tile_row + i * 8) * p.xs + k + kk, p.xs);
                simdgroup_multiply_accumulate(acc_g[i], x, wg, acc_g[i]);
                simdgroup_multiply_accumulate(acc_u[i], x, wu, acc_u[i]);
            }
        }
    }
    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float gv = acc_g[i].thread_elements()[e];
            float uv = acc_u[i].thread_elements()[e];
            if (p.flags & CO_BIAS) {
                gv += gbias[col + e];
                uv += ubias[col + e];
            }
            arena[p.y + ulong(row) * p.ys + col + e] = co_silu(gv) * uv;
        }
    }
}

// Fused Conformer pw1 + GLU: pw1 has [2 * m, n], outputs val * sigmoid(gate) into [rows, m].
kernel void co_linear_q8_glu(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                             constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p.m / 32;
    const uint tile_row = group.x / tiles * 32;
    const uint tile_col = group.x % tiles * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint col_gate = col + p.m;
    const uint groups_per_row = p.n / p.group_size;

    const device uchar *v_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *v_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *v_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    const device uchar *g_codes = wbuf + p.w + ulong(col_gate) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col_gate) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col_gate) * groups_per_row;

    simdgroup_float8x8 acc_v[4], acc_g[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        acc_v[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k / p.group_size;
        const float2 vs(v_scales[g], v_scales[g + groups_per_row]);
        const float2 vb(v_biases[g], v_biases[g + groups_per_row]);
        const float2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const float2 gb(g_biases[g], g_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 wv, wg;
            const uint offset = k + kk + fr;
            const float2 vv = float2(v_codes[offset], v_codes[p.n + offset]) * vs + vb;
            const float2 gv = float2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            wv.thread_elements()[0] = vv.x; wv.thread_elements()[1] = vv.y;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 x;
                simdgroup_load(x, arena + p.x + ulong(tile_row + i * 8) * p.xs + k + kk, p.xs);
                simdgroup_multiply_accumulate(acc_v[i], x, wv, acc_v[i]);
                simdgroup_multiply_accumulate(acc_g[i], x, wg, acc_g[i]);
            }
        }
    }
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float vv = acc_v[i].thread_elements()[e] + bias[col + e];
            float gv = acc_g[i].thread_elements()[e] + bias[col_gate + e];
            arena[p.y + ulong(row) * p.ys + col + e] = vv * co_sigmoid(gv);
        }
    }
}

// ---- Hill-climb 32x64 shared-X tiled Q8 kernels (4.6 KB TG SRAM, iOS-safe) ---
// One threadgroup (128 threads = 4 simdgroups) stages x[32][32] ONCE in threadgroup
// memory (xs[32][36] = 4,608 B) and computes 32x64 outputs (4x2 8x8 MMA tiles/simdgroup).
constant uint CO_Q8_LD = 36;

kernel void co_linear_q8_32x64(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[32 * CO_Q8_LD]; // 4,608 B <= 16 KB
    const uint tiles = p.m / 64;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 64 + simd * 16;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint groups_per_row = p.n / p.group_size;

    const uint lr = tid / 4;
    const uint lc = (tid % 4) * 8;
    const uint col0 = tile_col + fc;
    const uint col1 = tile_col + 8 + fc;
    const device uchar *c0 = wbuf + p.w + ulong(col0) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(col1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col0) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col1) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col1) * groups_per_row;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const device float *src = arena + p.x + ulong(tile_row + lr) * p.xs + k + lc;
        threadgroup float *dst = xs + lr * CO_Q8_LD + lc;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) dst[e] = src[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = k / p.group_size;
        const float2 sc0(s0[g], s0[g + groups_per_row]);
        const float2 bi0(b0[g], b0[g + groups_per_row]);
        const float2 sc1(s1[g], s1[g + groups_per_row]);
        const float2 bi1(b1[g], b1[g + groups_per_row]);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 x[4], w0, w1;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(x[i], xs + (i * 8) * CO_Q8_LD + kk, CO_Q8_LD);
            const uint offset = k + kk + fr;
            const float2 v0 = float2(c0[offset], c0[p.n + offset]) * sc0 + bi0;
            const float2 v1 = float2(c1[offset], c1[p.n + offset]) * sc1 + bi1;
            w0.thread_elements()[0] = v0.x; w0.thread_elements()[1] = v0.y;
            w1.thread_elements()[0] = v1.x; w1.thread_elements()[1] = v1.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], x[i], w0, acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], x[i], w1, acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                float value = acc[i][j].thread_elements()[e];
                if (p.flags & CO_BIAS) value += output_bias[col + e];
                if (p.flags & CO_SILU) value = co_silu(value);
                device float *out = arena + p.y + ulong(row) * p.ys + col + e;
                if (p.flags & CO_ADD) *out += p.scale * value;
                else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
            }
        }
    }
}

kernel void co_linear_q8_swiglu_32x64(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[32 * CO_Q8_LD];
    const uint tiles = p.m / 64;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 64 + simd * 16;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint groups_per_row = p.n / p.group_size;

    const uint lr = tid / 4;
    const uint lc = (tid % 4) * 8;
    const uint col0 = tile_col + fc;
    const uint col1 = tile_col + 8 + fc;

    const device uchar *gc0 = wbuf + p.w + ulong(col0) * p.n;
    const device uchar *gc1 = wbuf + p.w + ulong(col1) * p.n;
    const device half *gs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col0) * groups_per_row;
    const device half *gb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col0) * groups_per_row;
    const device half *gs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col1) * groups_per_row;
    const device half *gb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col1) * groups_per_row;

    const device uchar *uc0 = wbuf + p.w2 + ulong(col0) * p.n;
    const device uchar *uc1 = wbuf + p.w2 + ulong(col1) * p.n;
    const device half *us0 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col0) * groups_per_row;
    const device half *ub0 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col0) * groups_per_row;
    const device half *us1 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col1) * groups_per_row;
    const device half *ub1 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col1) * groups_per_row;

    simdgroup_float8x8 acc_g[4][2], acc_u[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k = 0; k < p.n; k += 32) {
        const device float *src = arena + p.x + ulong(tile_row + lr) * p.xs + k + lc;
        threadgroup float *dst = xs + lr * CO_Q8_LD + lc;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) dst[e] = src[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = k / p.group_size;
        const float2 g_s0(gs0[g], gs0[g + groups_per_row]), g_b0(gb0[g], gb0[g + groups_per_row]);
        const float2 g_s1(gs1[g], gs1[g + groups_per_row]), g_b1(gb1[g], gb1[g + groups_per_row]);
        const float2 u_s0(us0[g], us0[g + groups_per_row]), u_b0(ub0[g], ub0[g + groups_per_row]);
        const float2 u_s1(us1[g], us1[g + groups_per_row]), u_b1(ub1[g], ub1[g + groups_per_row]);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 x[4], wg0, wg1, wu0, wu1;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(x[i], xs + (i * 8) * CO_Q8_LD + kk, CO_Q8_LD);
            const uint offset = k + kk + fr;
            const float2 gv0 = float2(gc0[offset], gc0[p.n + offset]) * g_s0 + g_b0;
            const float2 gv1 = float2(gc1[offset], gc1[p.n + offset]) * g_s1 + g_b1;
            const float2 uv0 = float2(uc0[offset], uc0[p.n + offset]) * u_s0 + u_b0;
            const float2 uv1 = float2(uc1[offset], uc1[p.n + offset]) * u_s1 + u_b1;
            wg0.thread_elements()[0] = gv0.x; wg0.thread_elements()[1] = gv0.y;
            wg1.thread_elements()[0] = gv1.x; wg1.thread_elements()[1] = gv1.y;
            wu0.thread_elements()[0] = uv0.x; wu0.thread_elements()[1] = uv0.y;
            wu1.thread_elements()[0] = uv1.x; wu1.thread_elements()[1] = uv1.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc_g[i][0], x[i], wg0, acc_g[i][0]);
                simdgroup_multiply_accumulate(acc_g[i][1], x[i], wg1, acc_g[i][1]);
                simdgroup_multiply_accumulate(acc_u[i][0], x[i], wu0, acc_u[i][0]);
                simdgroup_multiply_accumulate(acc_u[i][1], x[i], wu1, acc_u[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                float gv = acc_g[i][j].thread_elements()[e];
                float uv = acc_u[i][j].thread_elements()[e];
                if (p.flags & CO_BIAS) {
                    gv += gbias[col + e];
                    uv += ubias[col + e];
                }
                arena[p.y + ulong(row) * p.ys + col + e] = co_silu(gv) * uv;
            }
        }
    }
}

kernel void co_linear_q8_glu_32x64(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                   constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[32 * CO_Q8_LD];
    const uint tiles = p.m / 64;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 64 + simd * 16;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint groups_per_row = p.n / p.group_size;

    const uint lr = tid / 4;
    const uint lc = (tid % 4) * 8;
    const uint col0 = tile_col + fc;
    const uint col1 = tile_col + 8 + fc;
    const uint gcol0 = col0 + p.m;
    const uint gcol1 = col1 + p.m;

    const device uchar *vc0 = wbuf + p.w + ulong(col0) * p.n;
    const device uchar *vc1 = wbuf + p.w + ulong(col1) * p.n;
    const device half *vs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col0) * groups_per_row;
    const device half *vb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col0) * groups_per_row;
    const device half *vs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col1) * groups_per_row;
    const device half *vb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col1) * groups_per_row;

    const device uchar *gc0 = wbuf + p.w + ulong(gcol0) * p.n;
    const device uchar *gc1 = wbuf + p.w + ulong(gcol1) * p.n;
    const device half *gs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(gcol0) * groups_per_row;
    const device half *gb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(gcol0) * groups_per_row;
    const device half *gs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(gcol1) * groups_per_row;
    const device half *gb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(gcol1) * groups_per_row;

    simdgroup_float8x8 acc_v[4][2], acc_g[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) {
        acc_v[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k = 0; k < p.n; k += 32) {
        const device float *src = arena + p.x + ulong(tile_row + lr) * p.xs + k + lc;
        threadgroup float *dst = xs + lr * CO_Q8_LD + lc;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) dst[e] = src[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = k / p.group_size;
        const float2 v_s0(vs0[g], vs0[g + groups_per_row]), v_b0(vb0[g], vb0[g + groups_per_row]);
        const float2 v_s1(vs1[g], vs1[g + groups_per_row]), v_b1(vb1[g], vb1[g + groups_per_row]);
        const float2 g_s0(gs0[g], gs0[g + groups_per_row]), g_b0(gb0[g], gb0[g + groups_per_row]);
        const float2 g_s1(gs1[g], gs1[g + groups_per_row]), g_b1(gb1[g], gb1[g + groups_per_row]);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 x[4], wv0, wv1, wg0, wg1;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(x[i], xs + (i * 8) * CO_Q8_LD + kk, CO_Q8_LD);
            const uint offset = k + kk + fr;
            const float2 vv0 = float2(vc0[offset], vc0[p.n + offset]) * v_s0 + v_b0;
            const float2 vv1 = float2(vc1[offset], vc1[p.n + offset]) * v_s1 + v_b1;
            const float2 gv0 = float2(gc0[offset], gc0[p.n + offset]) * g_s0 + g_b0;
            const float2 gv1 = float2(gc1[offset], gc1[p.n + offset]) * g_s1 + g_b1;
            wv0.thread_elements()[0] = vv0.x; wv0.thread_elements()[1] = vv0.y;
            wv1.thread_elements()[0] = vv1.x; wv1.thread_elements()[1] = vv1.y;
            wg0.thread_elements()[0] = gv0.x; wg0.thread_elements()[1] = gv0.y;
            wg1.thread_elements()[0] = gv1.x; wg1.thread_elements()[1] = gv1.y;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc_v[i][0], x[i], wv0, acc_v[i][0]);
                simdgroup_multiply_accumulate(acc_v[i][1], x[i], wv1, acc_v[i][1]);
                simdgroup_multiply_accumulate(acc_g[i][0], x[i], wg0, acc_g[i][0]);
                simdgroup_multiply_accumulate(acc_g[i][1], x[i], wg1, acc_g[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const float vv = acc_v[i][j].thread_elements()[e] + bias[col + e];
                const float gv = acc_g[i][j].thread_elements()[e] + bias[col + p.m + e];
                arena[p.y + ulong(row) * p.ys + col + e] = vv * co_sigmoid(gv);
            }
        }
    }
}

// ---- Hill-climb 16x32 register-lean Q8 kernels (0 B TG SRAM, iOS-safe) -----
// One threadgroup (128 threads = 4 simdgroups, 2x the row concurrency of 32x32)
// computes 16x32 outputs (2x1 8x8 MMA tiles/simdgroup) using bitshift group index.
kernel void co_linear_q8_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const float2 scale(scales[g], scales[g + groups_per_row]);
        const float2 bias(biases[g], biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 w, x0, x1;
            const uint offset = k + kk + fr;
            const float2 value = float2(codes[offset], codes[p.n + offset]) * scale + bias;
            w.thread_elements()[0] = value.x;
            w.thread_elements()[1] = value.y;
            simdgroup_load(x0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(x1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_multiply_accumulate(acc[0], x0, w, acc[0]);
            simdgroup_multiply_accumulate(acc[1], x1, w, acc[1]);
        }
    }

    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float value = acc[i].thread_elements()[e];
            if (p.flags & CO_BIAS) value += output_bias[col + e];
            if (p.flags & CO_SILU) value = co_silu(value);
            device float *out = arena + p.y + ulong(row) * p.ys + col + e;
            if (p.flags & CO_ADD) *out += p.scale * value;
            else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
        }
    }
}

kernel void co_linear_q8_swiglu_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device uchar *g_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *u_codes = wbuf + p.w2 + ulong(col) * p.n;
    const device half *u_scales = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *u_biases = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const float2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const float2 gb(g_biases[g], g_biases[g + groups_per_row]);
        const float2 us(u_scales[g], u_scales[g + groups_per_row]);
        const float2 ub(u_biases[g], u_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 wg, wu, x0, x1;
            const uint offset = k + kk + fr;
            const float2 gv = float2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            const float2 uv = float2(u_codes[offset], u_codes[p.n + offset]) * us + ub;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            wu.thread_elements()[0] = uv.x; wu.thread_elements()[1] = uv.y;
            simdgroup_load(x0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(x1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
            simdgroup_multiply_accumulate(acc_u[0], x0, wu, acc_u[0]);
            simdgroup_multiply_accumulate(acc_u[1], x1, wu, acc_u[1]);
        }
    }

    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float gv = acc_g[i].thread_elements()[e];
            float uv = acc_u[i].thread_elements()[e];
            if (p.flags & CO_BIAS) {
                gv += gbias[col + e];
                uv += ubias[col + e];
            }
            arena[p.y + ulong(row) * p.ys + col + e] = co_silu(gv) * uv;
        }
    }
}

kernel void co_linear_q8_glu_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                   constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint col_gate = col + p.m;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device uchar *v_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *v_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *v_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *g_codes = wbuf + p.w + ulong(col_gate) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col_gate) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col_gate) * groups_per_row;

    simdgroup_float8x8 acc_v[2], acc_g[2];
    acc_v[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_v[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const float2 vs(v_scales[g], v_scales[g + groups_per_row]);
        const float2 vb(v_biases[g], v_biases[g + groups_per_row]);
        const float2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const float2 gb(g_biases[g], g_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 wv, wg, x0, x1;
            const uint offset = k + kk + fr;
            const float2 vv = float2(v_codes[offset], v_codes[p.n + offset]) * vs + vb;
            const float2 gv = float2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            wv.thread_elements()[0] = vv.x; wv.thread_elements()[1] = vv.y;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            simdgroup_load(x0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(x1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_multiply_accumulate(acc_v[0], x0, wv, acc_v[0]);
            simdgroup_multiply_accumulate(acc_v[1], x1, wv, acc_v[1]);
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
        }
    }

    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float vv = acc_v[i].thread_elements()[e] + bias[col + e];
            float gv = acc_g[i].thread_elements()[e] + bias[col_gate + e];
            arena[p.y + ulong(row) * p.ys + col + e] = vv * co_sigmoid(gv);
        }
    }
}

// ---- Half-MMA 0-barrier 16x32 Q8 kernels (0 B TG SRAM, Apple7+ safe) -------
kernel void co_linear_q8_half_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 scale(scales[g], scales[g + groups_per_row]);
        const half2 bias(biases[g], biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 fx0, fx1;
            simdgroup_load(fx0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(fx1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_half8x8 x0, x1, w;
            x0.thread_elements()[0] = half(fx0.thread_elements()[0]);
            x0.thread_elements()[1] = half(fx0.thread_elements()[1]);
            x1.thread_elements()[0] = half(fx1.thread_elements()[0]);
            x1.thread_elements()[1] = half(fx1.thread_elements()[1]);
            const uint offset = k + kk + fr;
            const half2 value = half2(codes[offset], codes[p.n + offset]) * scale + bias;
            w.thread_elements()[0] = value.x;
            w.thread_elements()[1] = value.y;
            simdgroup_multiply_accumulate(acc[0], x0, w, acc[0]);
            simdgroup_multiply_accumulate(acc[1], x1, w, acc[1]);
        }
    }

    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float value = acc[i].thread_elements()[e];
            if (p.flags & CO_BIAS) value += output_bias[col + e];
            if (p.flags & CO_SILU) value = co_silu(value);
            device float *out = arena + p.y + ulong(row) * p.ys + col + e;
            if (p.flags & CO_ADD) *out += p.scale * value;
            else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
        }
    }
}

kernel void co_linear_q8_swiglu_half_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device uchar *g_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *u_codes = wbuf + p.w2 + ulong(col) * p.n;
    const device half *u_scales = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *u_biases = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const half2 gb(g_biases[g], g_biases[g + groups_per_row]);
        const half2 us(u_scales[g], u_scales[g + groups_per_row]);
        const half2 ub(u_biases[g], u_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 fx0, fx1;
            simdgroup_load(fx0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(fx1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_half8x8 x0, x1, wg, wu;
            x0.thread_elements()[0] = half(fx0.thread_elements()[0]);
            x0.thread_elements()[1] = half(fx0.thread_elements()[1]);
            x1.thread_elements()[0] = half(fx1.thread_elements()[0]);
            x1.thread_elements()[1] = half(fx1.thread_elements()[1]);
            const uint offset = k + kk + fr;
            const half2 gv = half2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            const half2 uv = half2(u_codes[offset], u_codes[p.n + offset]) * us + ub;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            wu.thread_elements()[0] = uv.x; wu.thread_elements()[1] = uv.y;
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
            simdgroup_multiply_accumulate(acc_u[0], x0, wu, acc_u[0]);
            simdgroup_multiply_accumulate(acc_u[1], x1, wu, acc_u[1]);
        }
    }

    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float gv = acc_g[i].thread_elements()[e];
            float uv = acc_u[i].thread_elements()[e];
            if (p.flags & CO_BIAS) {
                gv += gbias[col + e];
                uv += ubias[col + e];
            }
            arena[p.y + ulong(row) * p.ys + col + e] = co_silu(gv) * uv;
        }
    }
}

kernel void co_linear_q8_glu_half_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint col_gate = col + p.m;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device uchar *v_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *v_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *v_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *g_codes = wbuf + p.w + ulong(col_gate) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col_gate) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col_gate) * groups_per_row;

    simdgroup_float8x8 acc_v[2], acc_g[2];
    acc_v[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_v[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 vs(v_scales[g], v_scales[g + groups_per_row]);
        const half2 vb(v_biases[g], v_biases[g + groups_per_row]);
        const half2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const half2 gb(g_biases[g], g_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 fx0, fx1;
            simdgroup_load(fx0, arena + p.x + ulong(tile_row + 0) * p.xs + k + kk, p.xs);
            simdgroup_load(fx1, arena + p.x + ulong(tile_row + 8) * p.xs + k + kk, p.xs);
            simdgroup_half8x8 x0, x1, wv, wg;
            x0.thread_elements()[0] = half(fx0.thread_elements()[0]);
            x0.thread_elements()[1] = half(fx0.thread_elements()[1]);
            x1.thread_elements()[0] = half(fx1.thread_elements()[0]);
            x1.thread_elements()[1] = half(fx1.thread_elements()[1]);
            const uint offset = k + kk + fr;
            const half2 vv = half2(v_codes[offset], v_codes[p.n + offset]) * vs + vb;
            const half2 gv = half2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            wv.thread_elements()[0] = vv.x; wv.thread_elements()[1] = vv.y;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            simdgroup_multiply_accumulate(acc_v[0], x0, wv, acc_v[0]);
            simdgroup_multiply_accumulate(acc_v[1], x1, wv, acc_v[1]);
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
        }
    }

    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float vv = acc_v[i].thread_elements()[e] + bias[col + e];
            float gv = acc_g[i].thread_elements()[e] + bias[col_gate + e];
            arena[p.y + ulong(row) * p.ys + col + e] = vv * co_sigmoid(gv);
        }
    }
}

// ---- Native-half-input 0-barrier 16x32 / 16x64 / 32x32 Q8 MMA kernels (0 B TG SRAM, Apple7+ safe) ----
kernel void co_linear_q8_hx_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x) + ulong(tile_row) * p.xs;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (p.group_size == 64u && (p.n & 63u) == 0u) {
        for (uint k = 0; k < p.n; k += 64) {
            const uint g = k >> 6u;
            const half2 scale(scales[g], scales[g + groups_per_row]);
            const half2 bias(biases[g], biases[g + groups_per_row]);
            #pragma unroll
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 x0, x1, w;
                simdgroup_load(x0, hx + 0 * p.xs + k + kk, p.xs);
                simdgroup_load(x1, hx + 8 * p.xs + k + kk, p.xs);
                const uint offset = k + kk + fr;
                const half2 value = half2(codes[offset], codes[p.n + offset]) * scale + bias;
                w.thread_elements()[0] = value.x;
                w.thread_elements()[1] = value.y;
                simdgroup_multiply_accumulate(acc[0], x0, w, acc[0]);
                simdgroup_multiply_accumulate(acc[1], x1, w, acc[1]);
            }
        }
    } else {
        for (uint k = 0; k < p.n; k += 32) {
            const uint g = k >> gshift;
            const half2 scale(scales[g], scales[g + groups_per_row]);
            const half2 bias(biases[g], biases[g + groups_per_row]);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 x0, x1, w;
                simdgroup_load(x0, hx + 0 * p.xs + k + kk, p.xs);
                simdgroup_load(x1, hx + 8 * p.xs + k + kk, p.xs);
                const uint offset = k + kk + fr;
                const half2 value = half2(codes[offset], codes[p.n + offset]) * scale + bias;
                w.thread_elements()[0] = value.x;
                w.thread_elements()[1] = value.y;
                simdgroup_multiply_accumulate(acc[0], x0, w, acc[0]);
                simdgroup_multiply_accumulate(acc[1], x1, w, acc[1]);
            }
        }
    }

    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    if (p.flags & CO_HALF_OUT) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const uint row = tile_row + i * 8 + fr;
            if (row >= p.rows) continue;
            float v0 = acc[i].thread_elements()[0];
            float v1 = acc[i].thread_elements()[1];
            if (p.flags & CO_BIAS) { v0 += output_bias[col + 0]; v1 += output_bias[col + 1]; }
            if (p.flags & CO_SILU) { v0 = co_silu(v0); v1 = co_silu(v1); }
            if (p.flags & CO_SCALE) { v0 *= p.scale; v1 *= p.scale; }
            *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0, v1);
        }
        return;
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2; ++e) {
            float value = acc[i].thread_elements()[e];
            if (p.flags & CO_BIAS) value += output_bias[col + e];
            if (p.flags & CO_SILU) value = co_silu(value);
            device float *out = arena + p.y + ulong(row) * p.ys + col + e;
            if (p.flags & CO_ADD) *out += p.scale * value;
            else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
        }
    }
}

kernel void co_linear_q8_qkv_hx_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device half *hx = reinterpret_cast<const device half *>(arena + p.x) + ulong(tile_row) * p.xs;
    const device uchar *qc = wbuf + p.w + ulong(col) * p.n;
    const device half *qs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *qb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *kc = wbuf + p.w2 + ulong(col) * p.n;
    const device half *ks = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *kb = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;
    const device uchar *vc = wbuf + p.w3 + ulong(col) * p.n;
    const device half *vs = reinterpret_cast<const device half *>(wbuf + p.s3) + ulong(col) * groups_per_row;
    const device half *vb = reinterpret_cast<const device half *>(wbuf + p.b3) + ulong(col) * groups_per_row;

    simdgroup_float8x8 aq[2], ak[2], av[2];
    aq[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); aq[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    ak[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); ak[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    av[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); av[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 qsc(qs[g], qs[g + groups_per_row]), qbi(qb[g], qb[g + groups_per_row]);
        const half2 ksc(ks[g], ks[g + groups_per_row]), kbi(kb[g], kb[g + groups_per_row]);
        const half2 vsc(vs[g], vs[g + groups_per_row]), vbi(vb[g], vb[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, wq, wk, wv;
            simdgroup_load(x0, hx + 0 * p.xs + k + kk, p.xs);
            simdgroup_load(x1, hx + 8 * p.xs + k + kk, p.xs);
            const uint offset = k + kk + fr;
            const half2 qval = half2(qc[offset], qc[p.n + offset]) * qsc + qbi;
            const half2 kval = half2(kc[offset], kc[p.n + offset]) * ksc + kbi;
            const half2 vval = half2(vc[offset], vc[p.n + offset]) * vsc + vbi;
            wq.thread_elements()[0] = qval.x; wq.thread_elements()[1] = qval.y;
            wk.thread_elements()[0] = kval.x; wk.thread_elements()[1] = kval.y;
            wv.thread_elements()[0] = vval.x; wv.thread_elements()[1] = vval.y;
            simdgroup_multiply_accumulate(aq[0], x0, wq, aq[0]);
            simdgroup_multiply_accumulate(aq[1], x1, wq, aq[1]);
            simdgroup_multiply_accumulate(ak[0], x0, wk, ak[0]);
            simdgroup_multiply_accumulate(ak[1], x1, wk, ak[1]);
            simdgroup_multiply_accumulate(av[0], x0, wv, av[0]);
            simdgroup_multiply_accumulate(av[1], x1, wv, av[1]);
        }
    }

    device half *hq = reinterpret_cast<device half *>(arena + p.y);
    device half *hk = reinterpret_cast<device half *>(arena + p.y2);
    device half *hv = reinterpret_cast<device half *>(arena + p.y3);
    const device float *qb_f = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *kb_f = reinterpret_cast<const device float *>(wbuf + p.bias2);
    const device float *vb_f = reinterpret_cast<const device float *>(wbuf + p.bias3);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        float q0 = aq[i].thread_elements()[0], q1 = aq[i].thread_elements()[1];
        float k0 = ak[i].thread_elements()[0], k1 = ak[i].thread_elements()[1];
        float v0 = av[i].thread_elements()[0], v1 = av[i].thread_elements()[1];
        if (p.flags & 1u) { q0 += qb_f[col]; q1 += qb_f[col + 1]; }
        if (p.flags & 2u) { k0 += kb_f[col]; k1 += kb_f[col + 1]; }
        if (p.flags & 4u) { v0 += vb_f[col]; v1 += vb_f[col + 1]; }
        const ulong roff = ulong(row) * p.ys + col;
        *(reinterpret_cast<device half2 *>(hq + roff)) = half2(q0, q1);
        *(reinterpret_cast<device half2 *>(hk + roff)) = half2(k0, k1);
        *(reinterpret_cast<device half2 *>(hv + roff)) = half2(v0, v1);
    }
}

kernel void co_linear_q8_swiglu_hx_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device half *hx = reinterpret_cast<const device half *>(arena + p.x) + ulong(tile_row) * p.xs;
    const device uchar *g_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *u_codes = wbuf + p.w2 + ulong(col) * p.n;
    const device half *u_scales = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *u_biases = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;

    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const half2 gb(g_biases[g], g_biases[g + groups_per_row]);
        const half2 us(u_scales[g], u_scales[g + groups_per_row]);
        const half2 ub(u_biases[g], u_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, wg, wu;
            simdgroup_load(x0, hx + 0 * p.xs + k + kk, p.xs);
            simdgroup_load(x1, hx + 8 * p.xs + k + kk, p.xs);
            const uint offset = k + kk + fr;
            const half2 gv = half2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            const half2 uv = half2(u_codes[offset], u_codes[p.n + offset]) * us + ub;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            wu.thread_elements()[0] = uv.x; wu.thread_elements()[1] = uv.y;
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
            simdgroup_multiply_accumulate(acc_u[0], x0, wu, acc_u[0]);
            simdgroup_multiply_accumulate(acc_u[1], x1, wu, acc_u[1]);
        }
    }

    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        float g0 = acc_g[i].thread_elements()[0], g1 = acc_g[i].thread_elements()[1];
        float u0 = acc_u[i].thread_elements()[0], u1 = acc_u[i].thread_elements()[1];
        if (p.flags & CO_BIAS) {
            g0 += gbias[col + 0]; g1 += gbias[col + 1];
            u0 += ubias[col + 0]; u1 += ubias[col + 1];
        }
        *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(co_silu(g0) * u0, co_silu(g1) * u1);
    }
}

kernel void co_linear_q8_glu_hx_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint rtiles = (p.rows + 15) / 16;
    const uint tile_row = (group.x % rtiles) * 16;
    const uint tile_col = (group.x / rtiles) * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const uint col_gate = col + p.m;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const device half *hx = reinterpret_cast<const device half *>(arena + p.x) + ulong(tile_row) * p.xs;
    const device uchar *v_codes = wbuf + p.w + ulong(col) * p.n;
    const device half *v_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *v_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *g_codes = wbuf + p.w + ulong(col_gate) * p.n;
    const device half *g_scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col_gate) * groups_per_row;
    const device half *g_biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col_gate) * groups_per_row;

    simdgroup_float8x8 acc_v[2], acc_g[2];
    acc_v[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_v[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k >> gshift;
        const half2 vs(v_scales[g], v_scales[g + groups_per_row]);
        const half2 vb(v_biases[g], v_biases[g + groups_per_row]);
        const half2 gs(g_scales[g], g_scales[g + groups_per_row]);
        const half2 gb(g_biases[g], g_biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, wv, wg;
            simdgroup_load(x0, hx + 0 * p.xs + k + kk, p.xs);
            simdgroup_load(x1, hx + 8 * p.xs + k + kk, p.xs);
            const uint offset = k + kk + fr;
            const half2 vv = half2(v_codes[offset], v_codes[p.n + offset]) * vs + vb;
            const half2 gv = half2(g_codes[offset], g_codes[p.n + offset]) * gs + gb;
            wv.thread_elements()[0] = vv.x; wv.thread_elements()[1] = vv.y;
            wg.thread_elements()[0] = gv.x; wg.thread_elements()[1] = gv.y;
            simdgroup_multiply_accumulate(acc_v[0], x0, wv, acc_v[0]);
            simdgroup_multiply_accumulate(acc_v[1], x1, wv, acc_v[1]);
            simdgroup_multiply_accumulate(acc_g[0], x0, wg, acc_g[0]);
            simdgroup_multiply_accumulate(acc_g[1], x1, wg, acc_g[1]);
        }
    }

    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + i * 8 + fr;
        if (row >= p.rows) continue;
        const float v0 = acc_v[i].thread_elements()[0] + bias[col + 0];
        const float v1 = acc_v[i].thread_elements()[1] + bias[col + 1];
        const float g0 = acc_g[i].thread_elements()[0] + bias[col_gate + 0];
        const float g1 = acc_g[i].thread_elements()[1] + bias[col_gate + 1];
        *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0 * co_sigmoid(g0), v1 * co_sigmoid(g1));
    }
}

// ---- Half-staged 32x32 Q8 MMA (BK=32, simdgroup_half8x8 -> FP32 accum, 5,120 B - 7,680 B <= 16 KB Apple7+ safe) ----
constant uint CO_HALF_LD = 40;

kernel void co_linear_q8_half_32x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half xs[32 * CO_HALF_LD]; // 2,560 B
    threadgroup half ws[32 * CO_HALF_LD]; // 2,560 B -> 5,120 B total

    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 32;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const uint xr_base = tid >> 3;
    const uint xc = (tid & 7u) * 4u;
    const bool vec_x = (((p.x | p.xs) & 3u) == 0u);

    const uint wr = tid >> 2;
    const uint wk = (tid & 3u) * 8u;
    const uint w_row = tile_col + wr;
    const device uchar *c_ptr = wbuf + p.w + ulong(w_row) * p.n + wk;
    const device half *s_ptr = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(w_row) * groups_per_row;
    const device half *b_ptr = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(w_row) * groups_per_row;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = (simd >> 1) * 16;
    const uint sg_c = (simd & 1u) * 16;

    for (uint k = 0; k < p.n; k += 32) {
        if (vec_x) {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                const half4 xh = (row < p.rows)
                    ? half4(*(reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + k + xc)))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(xs + xr * CO_HALF_LD + xc)) = xh;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                threadgroup half *xdst = xs + xr * CO_HALF_LD + xc;
                if (row < p.rows) {
                    const device float *src = arena + p.x + ulong(row) * p.xs + k + xc;
                    xdst[0] = half(src[0]); xdst[1] = half(src[1]); xdst[2] = half(src[2]); xdst[3] = half(src[3]);
                } else {
                    *(reinterpret_cast<threadgroup half4 *>(xdst)) = half4(0);
                }
            }
        }

        const uint wg = k >> gshift;
        const half sc = s_ptr[wg];
        const half bi = b_ptr[wg];
        const device uchar *cw = c_ptr + k;
        threadgroup half4 *wdst = reinterpret_cast<threadgroup half4 *>(ws + wr * CO_HALF_LD + wk);
        const packed_uchar4 q0 = *(reinterpret_cast<const device packed_uchar4 *>(cw + 0));
        const packed_uchar4 q1 = *(reinterpret_cast<const device packed_uchar4 *>(cw + 4));
        wdst[0] = half4(q0) * sc + bi;
        wdst[1] = half4(q1) * sc + bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, w0, w1;
            simdgroup_load(x0, xs + (sg_r + 0) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(x1, xs + (sg_r + 8) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(w0, ws + (sg_c + 0) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(w1, ws + (sg_c + 8) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[0][0], x0, w0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], x0, w1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], x1, w0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], x1, w1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + sg_r + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + sg_c + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                float value = acc[i][j].thread_elements()[e];
                if (p.flags & CO_BIAS) value += output_bias[col + e];
                if (p.flags & CO_SILU) value = co_silu(value);
                device float *out = arena + p.y + ulong(row) * p.ys + col + e;
                if (p.flags & CO_ADD) *out += p.scale * value;
                else *out = (p.flags & CO_SCALE) ? value * p.scale : value;
            }
        }
    }
}

kernel void co_linear_q8_swiglu_half_32x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half xs[32 * CO_HALF_LD];  // 2,560 B
    threadgroup half wsg[32 * CO_HALF_LD]; // 2,560 B
    threadgroup half wsu[32 * CO_HALF_LD]; // 2,560 B -> 7,680 B total

    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 32;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const uint xr_base = tid >> 3;
    const uint xc = (tid & 7u) * 4u;
    const bool vec_x = (((p.x | p.xs) & 3u) == 0u);

    const uint wr = tid >> 2;
    const uint wk = (tid & 3u) * 8u;
    const uint w_row = tile_col + wr;
    const device uchar *gc_ptr = wbuf + p.w + ulong(w_row) * p.n + wk;
    const device half *gs_ptr = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(w_row) * groups_per_row;
    const device half *gb_ptr = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(w_row) * groups_per_row;
    const device uchar *uc_ptr = wbuf + p.w2 + ulong(w_row) * p.n + wk;
    const device half *us_ptr = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(w_row) * groups_per_row;
    const device half *ub_ptr = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(w_row) * groups_per_row;

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_r = (simd >> 1) * 16;
    const uint sg_c = (simd & 1u) * 16;

    for (uint k = 0; k < p.n; k += 32) {
        if (vec_x) {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                const half4 xh = (row < p.rows)
                    ? half4(*(reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + k + xc)))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(xs + xr * CO_HALF_LD + xc)) = xh;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                threadgroup half *xdst = xs + xr * CO_HALF_LD + xc;
                if (row < p.rows) {
                    const device float *src = arena + p.x + ulong(row) * p.xs + k + xc;
                    xdst[0] = half(src[0]); xdst[1] = half(src[1]); xdst[2] = half(src[2]); xdst[3] = half(src[3]);
                } else {
                    *(reinterpret_cast<threadgroup half4 *>(xdst)) = half4(0);
                }
            }
        }

        const uint wg = k >> gshift;
        const half gsc = gs_ptr[wg], gbi = gb_ptr[wg];
        const half usc = us_ptr[wg], ubi = ub_ptr[wg];
        const device uchar *cg = gc_ptr + k;
        const device uchar *cu = uc_ptr + k;
        threadgroup half4 *gdst = reinterpret_cast<threadgroup half4 *>(wsg + wr * CO_HALF_LD + wk);
        threadgroup half4 *udst = reinterpret_cast<threadgroup half4 *>(wsu + wr * CO_HALF_LD + wk);
        gdst[0] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cg + 0))) * gsc + gbi;
        gdst[1] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cg + 4))) * gsc + gbi;
        udst[0] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cu + 0))) * usc + ubi;
        udst[1] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cu + 4))) * usc + ubi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, g0, g1, u0, u1;
            simdgroup_load(x0, xs + (sg_r + 0) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(x1, xs + (sg_r + 8) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(g0, wsg + (sg_c + 0) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(g1, wsg + (sg_c + 8) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(u0, wsu + (sg_c + 0) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(u1, wsu + (sg_c + 8) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g[0][0], x0, g0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], x0, g1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], x1, g0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], x1, g1, acc_g[1][1]);
            simdgroup_multiply_accumulate(acc_u[0][0], x0, u0, acc_u[0][0]);
            simdgroup_multiply_accumulate(acc_u[0][1], x0, u1, acc_u[0][1]);
            simdgroup_multiply_accumulate(acc_u[1][0], x1, u0, acc_u[1][0]);
            simdgroup_multiply_accumulate(acc_u[1][1], x1, u1, acc_u[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const device float *gbias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *ubias = reinterpret_cast<const device float *>(wbuf + p.bias2);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + sg_r + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + sg_c + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                float gv = acc_g[i][j].thread_elements()[e];
                float uv = acc_u[i][j].thread_elements()[e];
                if (p.flags & CO_BIAS) {
                    gv += gbias[col + e];
                    uv += ubias[col + e];
                }
                arena[p.y + ulong(row) * p.ys + col + e] = co_silu(gv) * uv;
            }
        }
    }
}

kernel void co_linear_q8_glu_half_32x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half xs[32 * CO_HALF_LD];  // 2,560 B
    threadgroup half wsv[32 * CO_HALF_LD]; // 2,560 B
    threadgroup half wsg[32 * CO_HALF_LD]; // 2,560 B -> 7,680 B total

    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 32;
    const uint tile_col = (group.x % tiles) * 32;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;

    const uint xr_base = tid >> 3;
    const uint xc = (tid & 7u) * 4u;
    const bool vec_x = (((p.x | p.xs) & 3u) == 0u);

    const uint wr = tid >> 2;
    const uint wk = (tid & 3u) * 8u;
    const uint v_row = tile_col + wr;
    const uint g_row = v_row + p.m;
    const device uchar *vc_ptr = wbuf + p.w + ulong(v_row) * p.n + wk;
    const device half *vs_ptr = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(v_row) * groups_per_row;
    const device half *vb_ptr = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(v_row) * groups_per_row;
    const device uchar *gc_ptr = wbuf + p.w + ulong(g_row) * p.n + wk;
    const device half *gs_ptr = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(g_row) * groups_per_row;
    const device half *gb_ptr = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(g_row) * groups_per_row;

    simdgroup_float8x8 acc_v[2][2], acc_g[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) {
        acc_v[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_r = (simd >> 1) * 16;
    const uint sg_c = (simd & 1u) * 16;

    for (uint k = 0; k < p.n; k += 32) {
        if (vec_x) {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                const half4 xh = (row < p.rows)
                    ? half4(*(reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + k + xc)))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(xs + xr * CO_HALF_LD + xc)) = xh;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint xr = xr_base + i * 16;
                const uint row = tile_row + xr;
                threadgroup half *xdst = xs + xr * CO_HALF_LD + xc;
                if (row < p.rows) {
                    const device float *src = arena + p.x + ulong(row) * p.xs + k + xc;
                    xdst[0] = half(src[0]); xdst[1] = half(src[1]); xdst[2] = half(src[2]); xdst[3] = half(src[3]);
                } else {
                    *(reinterpret_cast<threadgroup half4 *>(xdst)) = half4(0);
                }
            }
        }

        const uint wg = k >> gshift;
        const half vsc = vs_ptr[wg], vbi = vb_ptr[wg];
        const half gsc = gs_ptr[wg], gbi = gb_ptr[wg];
        const device uchar *cv = vc_ptr + k;
        const device uchar *cg = gc_ptr + k;
        threadgroup half4 *vdst = reinterpret_cast<threadgroup half4 *>(wsv + wr * CO_HALF_LD + wk);
        threadgroup half4 *gdst = reinterpret_cast<threadgroup half4 *>(wsg + wr * CO_HALF_LD + wk);
        vdst[0] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cv + 0))) * vsc + vbi;
        vdst[1] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cv + 4))) * vsc + vbi;
        gdst[0] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cg + 0))) * gsc + gbi;
        gdst[1] = half4(*(reinterpret_cast<const device packed_uchar4 *>(cg + 4))) * gsc + gbi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 x0, x1, v0, v1, g0, g1;
            simdgroup_load(x0, xs + (sg_r + 0) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(x1, xs + (sg_r + 8) * CO_HALF_LD + kk, CO_HALF_LD);
            simdgroup_load(v0, wsv + (sg_c + 0) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(v1, wsv + (sg_c + 8) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(g0, wsg + (sg_c + 0) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_load(g1, wsg + (sg_c + 8) * CO_HALF_LD + kk, CO_HALF_LD, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_v[0][0], x0, v0, acc_v[0][0]);
            simdgroup_multiply_accumulate(acc_v[0][1], x0, v1, acc_v[0][1]);
            simdgroup_multiply_accumulate(acc_v[1][0], x1, v0, acc_v[1][0]);
            simdgroup_multiply_accumulate(acc_v[1][1], x1, v1, acc_v[1][1]);
            simdgroup_multiply_accumulate(acc_g[0][0], x0, g0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], x0, g1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], x1, g0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], x1, g1, acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = tile_row + sg_r + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint col = tile_col + sg_c + j * 8 + fc;
            #pragma unroll
            for (uint e = 0; e < 2; ++e) {
                float vv = acc_v[i][j].thread_elements()[e] + bias[col + e];
                float gv = acc_g[i][j].thread_elements()[e] + bias[col + p.m + e];
                arena[p.y + ulong(row) * p.ys + col + e] = vv * co_sigmoid(gv);
            }
        }
    }
}

// ---- Stage 4B: Optimized encoder native-half Q8 MMA kernels (<= 2,304 B <= 16 KB, Apple7+ safe) ----
constant uint CO_EPI_LINEAR = 0;
constant uint CO_EPI_SWIGLU = 1;
constant uint CO_EPI_GLU = 2;

template <uint TM, uint LD, uint BK>
inline void co_stage_hx_tile(device float *arena, constant CK &p, uint tile_row, uint k,
                             threadgroup half *xs, uint tid, bool vec_x) {
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    constexpr uint CHUNKS8 = TM * (BK / 8u);
    if (vec_x) {
        for (uint idx8 = tid; idx8 < CHUNKS8; idx8 += 128u) {
            const uint xr = idx8 / (BK / 8u);
            const uint xc = (idx8 % (BK / 8u)) * 8u;
            const uint row = tile_row + xr;
            const uint4 xh = (row < p.rows)
                ? *(reinterpret_cast<const device uint4 *>(hx + ulong(row) * p.xs + k + xc))
                : uint4(0);
            *(reinterpret_cast<threadgroup uint4 *>(xs + xr * LD + xc)) = xh;
        }
    } else {
        constexpr uint CHUNKS4 = TM * (BK / 4u);
        for (uint idx4 = tid; idx4 < CHUNKS4; idx4 += 128u) {
            const uint xr = idx4 / (BK / 4u);
            const uint xc = (idx4 % (BK / 4u)) * 4u;
            const uint row = tile_row + xr;
            threadgroup half *xdst = xs + xr * LD + xc;
            if (row < p.rows) {
                const device half *src = hx + ulong(row) * p.xs + k + xc;
                xdst[0] = src[0]; xdst[1] = src[1]; xdst[2] = src[2]; xdst[3] = src[3];
            } else {
                *(reinterpret_cast<threadgroup half4 *>(xdst)) = half4(0);
            }
        }
    }
}

template <uint BK, uint EPI>
kernel void co_linear_q8_xs_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TM = 16u;
    constexpr uint LD = BK + 8u;
    constexpr bool PAIRED = (EPI == CO_EPI_SWIGLU || EPI == CO_EPI_GLU);
    threadgroup half xs[TM * LD]; // 2,304 B for BK=64, 1,280 B for BK=32

    const uint rtiles = (p.rows + 15u) / 16u;
    const uint tile_row = (group.x % rtiles) * 16u;
    const uint tile_col = (group.x / rtiles) * 32u + simd * 8u;
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const bool vec_x = (((p.x & 3u) | (p.xs & 7u)) == 0u);

    const device uchar *c0 = wbuf + p.w + ulong(col) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    const ulong w2_col = (EPI == CO_EPI_GLU) ? ulong(col + p.m) : ulong(col);
    const ulong w2_off = (EPI == CO_EPI_GLU) ? p.w : p.w2;
    const ulong s2_off = (EPI == CO_EPI_GLU) ? p.s : p.s2;
    const ulong b2_off = (EPI == CO_EPI_GLU) ? p.b : p.b2;
    const device uchar *c1 = wbuf + w2_off + w2_col * p.n;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + s2_off) + w2_col * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + b2_off) + w2_col * groups_per_row;

    simdgroup_float8x8 acc0[2], acc1[PAIRED ? 2 : 1];
    acc0[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc0[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (PAIRED) {
        acc1[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k = 0; k < p.n; k += BK) {
        co_stage_hx_tile<TM, LD, BK>(arena, p, tile_row, k, xs, tid, vec_x);
        const uint g = k >> gshift;
        const half2 sc0(s0[g], s0[g + groups_per_row]);
        const half2 bi0(b0[g], b0[g + groups_per_row]);
        half2 sc1(0), bi1(0);
        if (PAIRED) {
            sc1 = half2(s1[g], s1[g + groups_per_row]);
            bi1 = half2(b1[g], b1[g + groups_per_row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 x0, x1, w0;
            simdgroup_load(x0, xs + 0u * LD + kk, LD);
            simdgroup_load(x1, xs + 8u * LD + kk, LD);
            const uint offset = k + kk + fr;
            const half2 v0 = half2(c0[offset], c0[p.n + offset]) * sc0 + bi0;
            w0.thread_elements()[0] = v0.x;
            w0.thread_elements()[1] = v0.y;
            simdgroup_multiply_accumulate(acc0[0], x0, w0, acc0[0]);
            simdgroup_multiply_accumulate(acc0[1], x1, w0, acc0[1]);
            if (PAIRED) {
                simdgroup_half8x8 w1;
                const half2 v1 = half2(c1[offset], c1[p.n + offset]) * sc1 + bi1;
                w1.thread_elements()[0] = v1.x;
                w1.thread_elements()[1] = v1.y;
                simdgroup_multiply_accumulate(acc1[0], x0, w1, acc1[0]);
                simdgroup_multiply_accumulate(acc1[1], x1, w1, acc1[1]);
            }
        }
        if (k + BK < p.n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float *bias0 = reinterpret_cast<const device float *>(wbuf + p.bias);
    if (EPI == CO_EPI_SWIGLU) {
        const device float *bias1 = reinterpret_cast<const device float *>(wbuf + p.bias2);
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            const uint row = tile_row + i * 8u + fr;
            if (row >= p.rows) continue;
            float g0 = acc0[i].thread_elements()[0], g1 = acc0[i].thread_elements()[1];
            float u0 = acc1[i].thread_elements()[0], u1 = acc1[i].thread_elements()[1];
            if (p.flags & CO_BIAS) {
                g0 += bias0[col + 0]; g1 += bias0[col + 1];
                u0 += bias1[col + 0]; u1 += bias1[col + 1];
            }
            *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(co_silu(g0) * u0, co_silu(g1) * u1);
        }
        return;
    }
    if (EPI == CO_EPI_GLU) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            const uint row = tile_row + i * 8u + fr;
            if (row >= p.rows) continue;
            const float v0 = acc0[i].thread_elements()[0] + bias0[col + 0];
            const float v1 = acc0[i].thread_elements()[1] + bias0[col + 1];
            const float g0 = acc1[i].thread_elements()[0] + bias0[col + p.m + 0];
            const float g1 = acc1[i].thread_elements()[1] + bias0[col + p.m + 1];
            *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0 * co_sigmoid(g0), v1 * co_sigmoid(g1));
        }
        return;
    }
    if (p.flags & CO_HALF_OUT) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            const uint row = tile_row + i * 8u + fr;
            if (row >= p.rows) continue;
            float v0 = acc0[i].thread_elements()[0], v1 = acc0[i].thread_elements()[1];
            if (p.flags & CO_BIAS) { v0 += bias0[col + 0]; v1 += bias0[col + 1]; }
            if (p.flags & CO_SILU) { v0 = co_silu(v0); v1 = co_silu(v1); }
            if (p.flags & CO_SCALE) { v0 *= p.scale; v1 *= p.scale; }
            *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0, v1);
        }
        return;
    }
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint row = tile_row + i * 8u + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint e = 0; e < 2u; ++e) {
            float v = acc0[i].thread_elements()[e];
            if (p.flags & CO_BIAS) v += bias0[col + e];
            if (p.flags & CO_SILU) v = co_silu(v);
            device float *out = arena + p.y + ulong(row) * p.ys + col + e;
            if (p.flags & CO_ADD) *out += p.scale * v;
            else *out = (p.flags & CO_SCALE) ? (v * p.scale) : v;
        }
    }
}

template <uint BK>
kernel void co_linear_q8_xs_qkv_16x32(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TM = 16u;
    constexpr uint LD = BK + 8u;
    threadgroup half xs[TM * LD]; // 2,304 B for BK=64, 1,280 B for BK=32

    const uint rtiles = (p.rows + 15u) / 16u;
    const uint tile_row = (group.x % rtiles) * 16u;
    const uint tile_col = (group.x / rtiles) * 32u + simd * 8u;
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const bool vec_x = (((p.x & 3u) | (p.xs & 7u)) == 0u);

    const device uchar *qc = wbuf + p.w + ulong(col) * p.n;
    const device half *qs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *qb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    const device uchar *kc = wbuf + p.w2 + ulong(col) * p.n;
    const device half *ks = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(col) * groups_per_row;
    const device half *kb = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(col) * groups_per_row;
    const device uchar *vc = wbuf + p.w3 + ulong(col) * p.n;
    const device half *vs = reinterpret_cast<const device half *>(wbuf + p.s3) + ulong(col) * groups_per_row;
    const device half *vb = reinterpret_cast<const device half *>(wbuf + p.b3) + ulong(col) * groups_per_row;

    simdgroup_float8x8 aq[2], ak[2], av[2];
    aq[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); aq[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    ak[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); ak[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    av[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); av[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n; k += BK) {
        co_stage_hx_tile<TM, LD, BK>(arena, p, tile_row, k, xs, tid, vec_x);
        const uint g = k >> gshift;
        const half2 qsc(qs[g], qs[g + groups_per_row]), qbi(qb[g], qb[g + groups_per_row]);
        const half2 ksc(ks[g], ks[g + groups_per_row]), kbi(kb[g], kb[g + groups_per_row]);
        const half2 vsc(vs[g], vs[g + groups_per_row]), vbi(vb[g], vb[g + groups_per_row]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 x0, x1, wq, wk, wv;
            simdgroup_load(x0, xs + 0u * LD + kk, LD);
            simdgroup_load(x1, xs + 8u * LD + kk, LD);
            const uint offset = k + kk + fr;
            const half2 qval = half2(qc[offset], qc[p.n + offset]) * qsc + qbi;
            const half2 kval = half2(kc[offset], kc[p.n + offset]) * ksc + kbi;
            const half2 vval = half2(vc[offset], vc[p.n + offset]) * vsc + vbi;
            wq.thread_elements()[0] = qval.x; wq.thread_elements()[1] = qval.y;
            wk.thread_elements()[0] = kval.x; wk.thread_elements()[1] = kval.y;
            wv.thread_elements()[0] = vval.x; wv.thread_elements()[1] = vval.y;
            simdgroup_multiply_accumulate(aq[0], x0, wq, aq[0]);
            simdgroup_multiply_accumulate(aq[1], x1, wq, aq[1]);
            simdgroup_multiply_accumulate(ak[0], x0, wk, ak[0]);
            simdgroup_multiply_accumulate(ak[1], x1, wk, ak[1]);
            simdgroup_multiply_accumulate(av[0], x0, wv, av[0]);
            simdgroup_multiply_accumulate(av[1], x1, wv, av[1]);
        }
        if (k + BK < p.n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device half *hq = reinterpret_cast<device half *>(arena + p.y);
    device half *hk = reinterpret_cast<device half *>(arena + p.y2);
    device half *hv = reinterpret_cast<device half *>(arena + p.y3);
    const device float *qb_f = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *kb_f = reinterpret_cast<const device float *>(wbuf + p.bias2);
    const device float *vb_f = reinterpret_cast<const device float *>(wbuf + p.bias3);
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint row = tile_row + i * 8u + fr;
        if (row >= p.rows) continue;
        float q0 = aq[i].thread_elements()[0], q1 = aq[i].thread_elements()[1];
        float k0 = ak[i].thread_elements()[0], k1 = ak[i].thread_elements()[1];
        float v0 = av[i].thread_elements()[0], v1 = av[i].thread_elements()[1];
        if (p.flags & 1u) { q0 += qb_f[col]; q1 += qb_f[col + 1]; }
        if (p.flags & 2u) { k0 += kb_f[col]; k1 += kb_f[col + 1]; }
        if (p.flags & 4u) { v0 += vb_f[col]; v1 += vb_f[col + 1]; }
        const ulong roff = ulong(row) * p.ys + col;
        *(reinterpret_cast<device half2 *>(hq + roff)) = half2(q0, q1);
        *(reinterpret_cast<device half2 *>(hk + roff)) = half2(k0, k1);
        *(reinterpret_cast<device half2 *>(hv + roff)) = half2(v0, v1);
    }
}

// 0-barrier 8x32 native-half kernels (0 B TG SRAM, 2x wave count vs 16x32, fast k+=64 path)
template <uint EPI>
kernel void co_linear_q8_hx_8x32_t(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                   constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr bool PAIRED = (EPI == CO_EPI_SWIGLU || EPI == CO_EPI_GLU);
    const uint rtiles = (p.rows + 7u) / 8u;
    const uint tile_row = (group.x % rtiles) * 8u;
    const uint tile_col = (group.x / rtiles) * 32u + simd * 8u;
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col = tile_col + fc;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x) + ulong(tile_row) * p.xs;

    const device uchar *c0 = wbuf + p.w + ulong(col) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;

    const ulong w2_col = (EPI == CO_EPI_GLU) ? ulong(col + p.m) : ulong(col);
    const ulong w2_off = (EPI == CO_EPI_GLU) ? p.w : p.w2;
    const ulong s2_off = (EPI == CO_EPI_GLU) ? p.s : p.s2;
    const ulong b2_off = (EPI == CO_EPI_GLU) ? p.b : p.b2;
    const device uchar *c1 = wbuf + w2_off + w2_col * p.n;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + s2_off) + w2_col * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + b2_off) + w2_col * groups_per_row;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (p.group_size == 64u && (p.n & 63u) == 0u) {
        for (uint k = 0; k < p.n; k += 64u) {
            const uint g = k >> 6u;
            const half2 sc0(s0[g], s0[g + groups_per_row]);
            const half2 bi0(b0[g], b0[g + groups_per_row]);
            half2 sc1(0), bi1(0);
            if (PAIRED) {
                sc1 = half2(s1[g], s1[g + groups_per_row]);
                bi1 = half2(b1[g], b1[g + groups_per_row]);
            }
            #pragma unroll
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 x0, w0;
                simdgroup_load(x0, hx + k + kk, p.xs);
                const uint offset = k + kk + fr;
                const half2 v0 = half2(c0[offset], c0[p.n + offset]) * sc0 + bi0;
                w0.thread_elements()[0] = v0.x; w0.thread_elements()[1] = v0.y;
                simdgroup_multiply_accumulate(acc0, x0, w0, acc0);
                if (PAIRED) {
                    simdgroup_half8x8 w1;
                    const half2 v1 = half2(c1[offset], c1[p.n + offset]) * sc1 + bi1;
                    w1.thread_elements()[0] = v1.x; w1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(acc1, x0, w1, acc1);
                }
            }
        }
    } else {
        for (uint k = 0; k < p.n; k += 32u) {
            const uint g = k >> gshift;
            const half2 sc0(s0[g], s0[g + groups_per_row]);
            const half2 bi0(b0[g], b0[g + groups_per_row]);
            half2 sc1(0), bi1(0);
            if (PAIRED) {
                sc1 = half2(s1[g], s1[g + groups_per_row]);
                bi1 = half2(b1[g], b1[g + groups_per_row]);
            }
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 x0, w0;
                simdgroup_load(x0, hx + k + kk, p.xs);
                const uint offset = k + kk + fr;
                const half2 v0 = half2(c0[offset], c0[p.n + offset]) * sc0 + bi0;
                w0.thread_elements()[0] = v0.x; w0.thread_elements()[1] = v0.y;
                simdgroup_multiply_accumulate(acc0, x0, w0, acc0);
                if (PAIRED) {
                    simdgroup_half8x8 w1;
                    const half2 v1 = half2(c1[offset], c1[p.n + offset]) * sc1 + bi1;
                    w1.thread_elements()[0] = v1.x; w1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(acc1, x0, w1, acc1);
                }
            }
        }
    }

    const uint row = tile_row + fr;
    if (row >= p.rows) return;
    const device float *bias0 = reinterpret_cast<const device float *>(wbuf + p.bias);
    if (EPI == CO_EPI_SWIGLU) {
        const device float *bias1 = reinterpret_cast<const device float *>(wbuf + p.bias2);
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        float g0 = acc0.thread_elements()[0], g1 = acc0.thread_elements()[1];
        float u0 = acc1.thread_elements()[0], u1 = acc1.thread_elements()[1];
        if (p.flags & CO_BIAS) {
            g0 += bias0[col + 0]; g1 += bias0[col + 1];
            u0 += bias1[col + 0]; u1 += bias1[col + 1];
        }
        *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(co_silu(g0) * u0, co_silu(g1) * u1);
        return;
    }
    if (EPI == CO_EPI_GLU) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        const float v0 = acc0.thread_elements()[0] + bias0[col + 0];
        const float v1 = acc0.thread_elements()[1] + bias0[col + 1];
        const float g0 = acc1.thread_elements()[0] + bias0[col + p.m + 0];
        const float g1 = acc1.thread_elements()[1] + bias0[col + p.m + 1];
        *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0 * co_sigmoid(g0), v1 * co_sigmoid(g1));
        return;
    }
    if (p.flags & CO_HALF_OUT) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        float v0 = acc0.thread_elements()[0], v1 = acc0.thread_elements()[1];
        if (p.flags & CO_BIAS) { v0 += bias0[col + 0]; v1 += bias0[col + 1]; }
        if (p.flags & CO_SILU) { v0 = co_silu(v0); v1 = co_silu(v1); }
        if (p.flags & CO_SCALE) { v0 *= p.scale; v1 *= p.scale; }
        *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v0, v1);
        return;
    }
    #pragma unroll
    for (uint e = 0; e < 2u; ++e) {
        float v = acc0.thread_elements()[e];
        if (p.flags & CO_BIAS) v += bias0[col + e];
        if (p.flags & CO_SILU) v = co_silu(v);
        device float *out = arena + p.y + ulong(row) * p.ys + col + e;
        if (p.flags & CO_ADD) *out += p.scale * v;
        else *out = (p.flags & CO_SCALE) ? (v * p.scale) : v;
    }
}

#define INST_CO_XS_16x32(BK, SUF) \
    template [[host_name("co_linear_q8_xs_16x32_" SUF)]] kernel void co_linear_q8_xs_16x32<BK, CO_EPI_LINEAR>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint); \
    template [[host_name("co_linear_q8_xs_swiglu_16x32_" SUF)]] kernel void co_linear_q8_xs_16x32<BK, CO_EPI_SWIGLU>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint); \
    template [[host_name("co_linear_q8_xs_glu_16x32_" SUF)]] kernel void co_linear_q8_xs_16x32<BK, CO_EPI_GLU>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint); \
    template [[host_name("co_linear_q8_xs_qkv_16x32_" SUF)]] kernel void co_linear_q8_xs_qkv_16x32<BK>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint);

INST_CO_XS_16x32(64, "64")
INST_CO_XS_16x32(32, "32")

template [[host_name("co_linear_q8_hx_8x32")]] kernel void co_linear_q8_hx_8x32_t<CO_EPI_LINEAR>(const device uchar *, device float *, constant CK &, uint3, uint, uint);
template [[host_name("co_linear_q8_swiglu_hx_8x32")]] kernel void co_linear_q8_hx_8x32_t<CO_EPI_SWIGLU>(const device uchar *, device float *, constant CK &, uint3, uint, uint);
template [[host_name("co_linear_q8_glu_hx_8x32")]] kernel void co_linear_q8_hx_8x32_t<CO_EPI_GLU>(const device uchar *, device float *, constant CK &, uint3, uint, uint);

// Dense F32-weight, native-half-activation 32x64 linear (simdgroup_half8x8, 7,680 B <= 16 KB, Apple7+ safe).
kernel void co_linear_f32_half(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LD = 40;
    threadgroup half xs[32 * LD]; // 2,560 B
    threadgroup half ws[64 * LD]; // 5,120 B -> 7,680 B total
    const uint rtiles = (p.rows + 31u) / 32u;
    const uint r0 = (group.x % rtiles) * 32u;
    const uint c0 = (group.x / rtiles) * 64u;

    const bool vec_x = (((p.x & 3u) | (p.xs & 7u)) == 0u);
    const bool vec4_w = (((p.w & 15u) == 0u) && ((p.n & 3u) == 0u));
    const uint wr = tid >> 1u;
    const uint wk = (tid & 1u) << 4u;
    const device float *w_base = reinterpret_cast<const device float *>(wbuf + p.w) + ulong(c0 + wr) * p.n + wk;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 4; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_r = (simd >> 1u) * 16u;
    const uint sg_c = (simd & 1u) * 32u;

    for (uint k = 0; k < p.n; k += 32u) {
        co_stage_hx_tile<32, LD, 32>(arena, p, r0, k, xs, tid, vec_x);
        const device float *wf = w_base + k;
        threadgroup half4 *wdst = reinterpret_cast<threadgroup half4 *>(ws + wr * LD + wk);
        if (vec4_w) {
            const device float4 *fw4 = reinterpret_cast<const device float4 *>(wf);
            wdst[0] = half4(fw4[0]);
            wdst[1] = half4(fw4[1]);
            wdst[2] = half4(fw4[2]);
            wdst[3] = half4(fw4[3]);
        } else {
            wdst[0] = half4(wf[0], wf[1], wf[2], wf[3]);
            wdst[1] = half4(wf[4], wf[5], wf[6], wf[7]);
            wdst[2] = half4(wf[8], wf[9], wf[10], wf[11]);
            wdst[3] = half4(wf[12], wf[13], wf[14], wf[15]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 xf[2], wf4[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(xf[i], xs + (sg_r + i * 8u) * LD + kk, LD);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(wf4[j], ws + (sg_c + j * 8u) * LD + kk, LD, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], xf[i], wf4[j], acc[i][j]);
        }
        if (k + 32u < p.n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint row = r0 + sg_r + i * 8u + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint col = c0 + sg_c + j * 8u + fc;
            float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            if (p.flags & CO_BIAS) v += *(reinterpret_cast<const device float2 *>(bias + col));
            if (p.flags & CO_SILU) v = float2(co_silu(v.x), co_silu(v.y));
            if (p.flags & CO_SCALE) v *= p.scale;
            *(reinterpret_cast<device half2 *>(hy + ulong(row) * p.ys + col)) = half2(v);
        }
    }
}

// ---- GPU Mel Spectrogram (512-pt real FFT + Slaney mel + per-bin stats) -----
// Mirrors src/cohere/mel.zig: 0.97 preemphasis, 400-pt Hann centered in 512,
// power spectrum [0..256], sparse Slaney filterbank, log(m + 2^-24).
// TG SRAM: 880*4 + 4*256*8 = 11,712 B <= 16 KB (Apple7+ iOS safe).
constant uint CO_MEL_MF = 4;
constant int CO_MEL_HOP = 160;
constant int CO_MEL_SPAN = CO_MEL_HOP * int(CO_MEL_MF - 1) + 400;

inline float2 co_cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline void co_mel_frames_impl(const device uchar *tbuf, device float *arena, const device float *audio,
                                threadgroup float *xs, threadgroup float2 (*Z)[256],
                                constant CK &p, uint tg, uint tid, uint lane, uint sg) {
    constexpr int HOP = CO_MEL_HOP, NB = 257, SPAN = CO_MEL_SPAN;

    device float *mel = arena + p.y;
    const device float *win = reinterpret_cast<const device float *>(tbuf + p.w);
    const device float2 *tw = reinterpret_cast<const device float2 *>(tbuf + p.s);
    const device float *F = reinterpret_cast<const device float *>(tbuf + p.b);
    const device uint2 *binRange = reinterpret_cast<const device uint2 *>(tbuf + p.bias);

    const int f0 = int(tg) * int(CO_MEL_MF);
    const int n = int(p.n);
    const int T = int(p.rows);
    const int s0 = f0 * HOP - 200;
    for (int i = int(tid); i < SPAN; i += int(CO_MEL_MF) * 32) {
        const int t = s0 + i;
        float v = 0.0f;
        if (t == 0 && n > 0) v = audio[0];
        else if (t > 0 && t < n) v = audio[t] - p.scale * audio[t - 1];
        xs[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 a[8];
    const int xoff = int(sg) * HOP - 56;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = r * 32 + int(lane), i0 = 2 * m, i1 = i0 + 1;
        a[r] = float2((i0 >= 56 && i0 < 456) ? xs[xoff + i0] * win[i0 - 56] : 0.0f,
                      (i1 >= 56 && i1 < 456) ? xs[xoff + i1] * win[i1 - 56] : 0.0f);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = r * 32 + int(lane);
        const float2 u = a[r], v = a[r + 4];
        a[r] = u + v;
        a[r + 4] = co_cmul(u - v, tw[2 * j]);
    }
    #pragma unroll
    for (int b = 0; b < 8; b += 4) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = r * 32 + int(lane);
            const float2 u = a[b + r], v = a[b + r + 2];
            a[b + r] = u + v;
            a[b + r + 2] = co_cmul(u - v, tw[4 * j]);
        }
    }
    #pragma unroll
    for (int b = 0; b < 8; b += 2) {
        const float2 u = a[b], v = a[b + 1];
        a[b] = u + v;
        a[b + 1] = co_cmul(u - v, tw[8 * int(lane)]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 x = a[r];
        { const float2 o = simd_shuffle_xor(x, 16); x = (lane & 16) == 0 ? (x + o) : co_cmul(o - x, tw[16 * int(lane & 15)]); }
        { const float2 o = simd_shuffle_xor(x, 8);  x = (lane & 8) == 0  ? (x + o) : co_cmul(o - x, tw[32 * int(lane & 7)]); }
        { const float2 o = simd_shuffle_xor(x, 4);  x = (lane & 4) == 0  ? (x + o) : co_cmul(o - x, tw[64 * int(lane & 3)]); }
        { const float2 o = simd_shuffle_xor(x, 2);  x = (lane & 2) == 0  ? (x + o) : co_cmul(o - x, tw[128 * int(lane & 1)]); }
        { const float2 o = simd_shuffle_xor(x, 1);  x = (lane & 1) == 0  ? (x + o) : (o - x); }
        Z[sg][reverse_bits(uint(r * 32 + int(lane))) >> 24] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float plo[4], phi[4];
    float p128 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + int(lane);
        if (k == 0) {
            const float2 z0 = Z[sg][0];
            const float dc = z0.x + z0.y, nyq = z0.x - z0.y;
            plo[r] = dc * dc;
            phi[r] = nyq * nyq;
            p128 = dot(Z[sg][128], Z[sg][128]);
        } else {
            const float2 za = Z[sg][k], zb = Z[sg][256 - k];
            const float2 E = 0.5f * float2(za.x + zb.x, za.y - zb.y);
            const float2 O = 0.5f * float2(za.y + zb.y, zb.x - za.x);
            const float2 WO = co_cmul(tw[k], O);
            const float2 Xk = E + WO, Xmk = E - WO;
            plo[r] = dot(Xk, Xk);
            phi[r] = dot(Xmk, Xmk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *pw = reinterpret_cast<threadgroup float *>(Z[sg]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + int(lane);
        pw[k] = plo[r];
        pw[256 - k] = phi[r];
    }
    if (lane == 0) pw[128] = p128;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int f = f0 + int(sg);
    if (f >= T) return;

    for (uint b = lane; b < p.m; b += 32) {
        const uint2 rng = binRange[b];
        float m = 0.0f;
        for (uint k = rng.x; k < rng.y; ++k) m += pw[k] * F[b * NB + k];
        mel[ulong(f) * p.m + b] = log(m + p.eps);
    }
}

kernel void co_mel_frames(const device uchar *tbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[CO_MEL_SPAN];
    threadgroup float2 Z[CO_MEL_MF][256];
    co_mel_frames_impl(tbuf, arena, arena + p.x, xs, Z, p, tg, tid, lane, sg);
}

kernel void co_mel_frames_ext(const device uchar *tbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                              const device float *audio [[buffer(2)]], constant CK &p [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[CO_MEL_SPAN];
    threadgroup float2 Z[CO_MEL_MF][256];
    co_mel_frames_impl(tbuf, arena, audio, xs, Z, p, tg, tid, lane, sg);
}

// Zeroes `p.n` 32-bit words in `arena` starting at word offset `p.x` (0 B TG SRAM, Apple7+ safe).
kernel void co_zero_words(device uint *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                          uint id [[thread_position_in_grid]]) {
    if (id < p.n) arena[p.x + id] = 0u;
}

// Per-bin mean and 1 / (unbiased std + eps): 4 TGs of 256 threads (1,024 B TG SRAM).
kernel void co_mel_stats(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                         uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][32];
    const device float *mel = arena + p.x;
    device float2 *stats = reinterpret_cast<device float2 *>(arena + p.y);
    const uint b = tg * 32 + lane;
    const uint T = p.rows;
    const uint mels = p.n;
    float s = 0.0f;
    if (b < mels) {
        for (uint t = sg; t < T; t += 8) s += mel[ulong(t) * mels + b];
    }
    part[sg][lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) total += part[g][lane];
        part[0][lane] = total / float(T);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part[0][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    if (b < mels) {
        for (uint t = sg; t < T; t += 8) {
            const float d = mel[ulong(t) * mels + b] - mean;
            v += d * d;
        }
    }
    part[sg][lane] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && b < mels) {
        float var = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) var += part[g][lane];
        const float denom = float(max(int(T) - 1, 1));
        stats[b] = float2(mean, 1.0f / (sqrt(var / denom) + p.eps));
    }
}

// Native-half coalesced conv0 + SiLU (with optional inline mel normalization via CO_MEL_NORM).
// Reads transposed conv0 weights [9][C] from buffer(0), bias [C] from buffer(1),
// mel [T0][F0] + optional stats [F0] -> half out [T1][F1][C] in arena (buffer(2)).
kernel void co_sub_conv0_half(const device uchar *conv_w [[buffer(0)]], const device uchar *wbuf [[buffer(1)]],
                              device float *arena [[buffer(2)]], constant CK &p [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float patch[3][9];
    const uint f_tiles = (p.n + 3u) / 4u;
    const uint t = tg / f_tiles;
    const uint f0 = (tg % f_tiles) * 4u;
    const int T0 = int(p.zs), F0 = int(p.vs);
    const device float2 *stats = reinterpret_cast<const device float2 *>(arena + p.z);
    if (t < p.rows && tid < 27u) {
        const uint dt = tid / 9u, df = tid % 9u;
        const int ti = 2 * int(t) + int(dt) - 1;
        const int fi = 2 * int(f0) + int(df) - 1;
        float val = 0.0f;
        if (ti >= 0 && ti < T0 && fi >= 0 && fi < F0) {
            val = arena[p.x + ulong(ti) * uint(F0) + uint(fi)];
            if (p.flags & CO_MEL_NORM) {
                const float2 st = stats[fi];
                val = (val - st.x) * st.y;
            }
        }
        patch[dt][df] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= p.rows) return;

    const device float *w = reinterpret_cast<const device float *>(conv_w + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    for (uint c = tid; c < p.m; c += 256u) {
        const float bc = bias[c];
        float wk[9];
        #pragma unroll
        for (uint k = 0; k < 9u; ++k) wk[k] = w[ulong(k) * p.m + c];

        #pragma unroll
        for (uint u = 0; u < 4u; ++u) {
            const uint f = f0 + u;
            if (f >= p.n) break;
            float acc = bc;
            #pragma unroll
            for (uint dt = 0; dt < 3u; ++dt) {
                #pragma unroll
                for (uint df = 0; df < 3u; ++df) acc += wk[dt * 3u + df] * patch[dt][2u * u + df];
            }
            hy[(ulong(t) * p.n + f) * p.m + c] = half(co_silu(acc));
        }
    }
}

// Native-half coalesced depthwise 3x3 stride-2 conv: half x [Ti][Fi][C] -> half y [To][Fo][C].
kernel void co_sub_dw_half(const device uchar *conv_w [[buffer(0)]], const device uchar *wbuf [[buffer(1)]],
                           device float *arena [[buffer(2)]], constant CK &p [[buffer(8)]],
                           uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint f_tiles = (p.n + 3u) / 4u;
    const uint t = tg / f_tiles;
    const uint f0 = (tg % f_tiles) * 4u;
    if (t >= p.rows) return;
    const int Ti = int(p.zs), Fi = int(p.vs);
    const device float *w = reinterpret_cast<const device float *>(conv_w + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    for (uint c = tid; c < p.m; c += 256u) {
        const float bc = bias[c];
        float wk[9];
        #pragma unroll
        for (uint k = 0; k < 9u; ++k) wk[k] = w[ulong(k) * p.m + c];
        float acc[4] = { bc, bc, bc, bc };
        #pragma unroll
        for (uint dt = 0; dt < 3u; ++dt) {
            const int ti = 2 * int(t) + int(dt) - 1;
            if (ti < 0 || ti >= Ti) continue;
            float row[9];
            #pragma unroll
            for (uint df = 0; df < 9u; ++df) {
                const int fi = 2 * int(f0) + int(df) - 1;
                row[df] = (fi >= 0 && fi < Fi) ? float(hx[(ulong(ti) * uint(Fi) + uint(fi)) * p.m + c]) : 0.0f;
            }
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) {
                acc[u] += wk[dt * 3u + 0u] * row[2u * u + 0u]
                        + wk[dt * 3u + 1u] * row[2u * u + 1u]
                        + wk[dt * 3u + 2u] * row[2u * u + 2u];
            }
        }
        #pragma unroll
        for (uint u = 0; u < 4u; ++u) {
            const uint f = f0 + u;
            if (f >= p.n) break;
            hy[(ulong(t) * p.n + f) * p.m + c] = half(acc[u]);
        }
    }
}

// Fast coalesced conv0 + SiLU (with optional inline mel normalization via CO_MEL_NORM).
// Reads transposed conv0 weights [9][C] from buffer(0), bias [C] from buffer(1),
// mel [T0][F0] + optional stats [F0] -> out [T1][F1][C] in arena (buffer(2)).
// Grid: t1 * ceil(f1/4) TGs of 256 threads (108 B TG SRAM, Apple7+ safe).
kernel void co_sub_conv0(const device uchar *conv_w [[buffer(0)]], const device uchar *wbuf [[buffer(1)]],
                         device float *arena [[buffer(2)]], constant CK &p [[buffer(8)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float patch[3][9];
    const uint f_tiles = (p.n + 3) / 4;
    const uint t = tg / f_tiles;
    const uint f0 = (tg % f_tiles) * 4;
    const int T0 = int(p.zs), F0 = int(p.vs);
    const device float2 *stats = reinterpret_cast<const device float2 *>(arena + p.z);
    if (t < p.rows && tid < 27) {
        const uint dt = tid / 9, df = tid % 9;
        const int ti = 2 * int(t) + int(dt) - 1;
        const int fi = 2 * int(f0) + int(df) - 1;
        float val = 0.0f;
        if (ti >= 0 && ti < T0 && fi >= 0 && fi < F0) {
            val = arena[p.x + ulong(ti) * uint(F0) + uint(fi)];
            if (p.flags & CO_MEL_NORM) {
                const float2 st = stats[fi];
                val = (val - st.x) * st.y;
            }
        }
        patch[dt][df] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= p.rows) return;

    const device float *w = reinterpret_cast<const device float *>(conv_w + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    for (uint c = tid; c < p.m; c += 256) {
        const float bc = bias[c];
        float wk[9];
        #pragma unroll
        for (uint k = 0; k < 9; ++k) wk[k] = w[ulong(k) * p.m + c];

        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            const uint f = f0 + u;
            if (f >= p.n) break;
            float acc = bc;
            #pragma unroll
            for (uint dt = 0; dt < 3; ++dt) {
                #pragma unroll
                for (uint df = 0; df < 3; ++df) acc += wk[dt * 3 + df] * patch[dt][2 * u + df];
            }
            arena[p.y + (ulong(t) * p.n + f) * p.m + c] = co_silu(acc);
        }
    }
}

// Fast coalesced depthwise 3x3 stride-2 conv: reads transposed [9][C] from buffer(0),
// bias [C] from buffer(1), x [Ti][Fi][C] -> y [To][Fo][C] in arena (buffer(2)).
// Grid: To * ceil(Fo / 4) TGs of 256 threads (0 B TG SRAM, Apple7+ safe).
kernel void co_sub_dw(const device uchar *conv_w [[buffer(0)]], const device uchar *wbuf [[buffer(1)]],
                      device float *arena [[buffer(2)]], constant CK &p [[buffer(8)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint f_tiles = (p.n + 3) / 4;
    const uint t = tg / f_tiles;
    const uint f0 = (tg % f_tiles) * 4;
    if (t >= p.rows) return;
    const int Ti = int(p.zs), Fi = int(p.vs);
    const device float *w = reinterpret_cast<const device float *>(conv_w + p.w);
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    for (uint c = tid; c < p.m; c += 256) {
        const float bc = bias[c];
        float wk[9];
        #pragma unroll
        for (uint k = 0; k < 9; ++k) wk[k] = w[ulong(k) * p.m + c];
        float acc[4] = { bc, bc, bc, bc };
        #pragma unroll
        for (uint dt = 0; dt < 3; ++dt) {
            const int ti = 2 * int(t) + int(dt) - 1;
            if (ti < 0 || ti >= Ti) continue;
            float row[9];
            #pragma unroll
            for (uint df = 0; df < 9; ++df) {
                const int fi = 2 * int(f0) + int(df) - 1;
                row[df] = (fi >= 0 && fi < Fi) ? arena[p.x + (ulong(ti) * uint(Fi) + uint(fi)) * p.m + c] : 0.0f;
            }
            #pragma unroll
            for (uint u = 0; u < 4; ++u) {
                acc[u] += wk[dt * 3 + 0] * row[2 * u + 0]
                        + wk[dt * 3 + 1] * row[2 * u + 1]
                        + wk[dt * 3 + 2] * row[2 * u + 2];
            }
        }
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            const uint f = f0 + u;
            if (f >= p.n) break;
            arena[p.y + (ulong(t) * p.n + f) * p.m + c] = acc[u];
        }
    }
}

// ---- Subsampling: conv0 (SiLU) separated from dw2 so conv0 runs once/pixel -
kernel void co_conv0_silu(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint C = p.m;
    const uint ch = id % C, pix = id / C;
    const uint f = pix % p.n, t = pix / p.n;
    if (t >= p.rows) return;
    const int T0 = int(p.zs), F0 = int(p.vs);
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.w) + ch * 9;
    float sum = reinterpret_cast<const device float *>(wbuf + p.bias)[ch];
    for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
        const int t0 = 2 * int(t) + kh - 1, f0 = 2 * int(f) + kw - 1;
        if (t0 < 0 || t0 >= T0 || f0 < 0 || f0 >= F0) continue;
        sum += w[kh * 3 + kw] * arena[p.x + ulong(t0) * F0 + f0];
    }
    arena[p.y + ulong(pix) * C + ch] = co_silu(sum);
}

// ---- Subsampling: conv0 (SiLU) + dw2 (stride 2), dw5, flatten --------------
kernel void co_subsample_in(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                            constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint C = p.m;
    const uint ch = id % C, pix = id / C;
    const uint f = pix % p.n, t = pix / p.n;
    if (t >= p.rows) return;
    const int T0 = int(p.zs), F0 = int(p.vs);
    const int T1 = (T0 - 1) / 2 + 1, F1 = (F0 - 1) / 2 + 1;
    const device float *w0 = reinterpret_cast<const device float *>(wbuf + p.w) + ch * 9;
    const device float *w1 = reinterpret_cast<const device float *>(wbuf + p.s) + ch * 9;
    const float b0 = reinterpret_cast<const device float *>(wbuf + p.bias)[ch];
    float sum = reinterpret_cast<const device float *>(wbuf + p.b)[ch];
    for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
        const int t1 = 2 * int(t) + kh - 1, f1 = 2 * int(f) + kw - 1;
        if (t1 < 0 || t1 >= T1 || f1 < 0 || f1 >= F1) continue;
        float a = b0;
        for (int ih = 0; ih < 3; ++ih) for (int iw = 0; iw < 3; ++iw) {
            const int t0 = 2 * t1 + ih - 1, f0 = 2 * f1 + iw - 1;
            if (t0 < 0 || t0 >= T0 || f0 < 0 || f0 >= F0) continue;
            a += w0[ih * 3 + iw] * arena[p.x + ulong(t0) * F0 + f0];
        }
        sum += w1[kh * 3 + kw] * co_silu(a);
    }
    arena[p.y + ulong(pix) * C + ch] = sum;
}

kernel void co_dwconv2d(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                        constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint C = p.m;
    const uint ch = id % C, pix = id / C;
    const uint f = pix % p.n, t = pix / p.n;
    if (t >= p.rows) return;
    const int Ti = int(p.zs), Fi = int(p.vs);
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.w) + ch * 9;
    float sum = reinterpret_cast<const device float *>(wbuf + p.bias)[ch];
    for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
        const int ti = 2 * int(t) + kh - 1, fi = 2 * int(f) + kw - 1;
        if (ti < 0 || ti >= Ti || fi < 0 || fi >= Fi) continue;
        sum += w[kh * 3 + kw] * arena[p.x + (ulong(ti) * Fi + fi) * C + ch];
    }
    arena[p.y + ulong(pix) * C + ch] = sum;
}

kernel void co_flatten(device float *arena [[buffer(1)]], constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint width = p.n * p.m;
    const uint t = id / width, at = id % width;
    if (t >= p.rows) return;
    const uint ch = at / p.n, f = at % p.n;
    arena[p.y + ulong(t) * p.ys + at] = arena[p.x + (ulong(t) * p.n + f) * p.m + ch];
}

// Native-half [T, F3, C] -> [T, C, F3] transpose with coalesced uint4 writes for F3=16, C=256.
kernel void co_flatten_half(device float *arena [[buffer(1)]], constant CK &p [[buffer(8)]],
                            uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    if (p.n == 16u && p.m == 256u && (((p.x | p.y) & 3u) == 0u) && (p.ys & 7u) == 0u) {
        if (tg >= p.rows) return;
        const device half *src = hx + ulong(tg) * 4096u + tid;
        half v[16];
        #pragma unroll
        for (uint f = 0; f < 16u; ++f) v[f] = src[f * 256u];
        device half4 *dst4 = reinterpret_cast<device half4 *>(hy + ulong(tg) * p.ys + tid * 16u);
        dst4[0] = half4(v[0], v[1], v[2], v[3]);
        dst4[1] = half4(v[4], v[5], v[6], v[7]);
        dst4[2] = half4(v[8], v[9], v[10], v[11]);
        dst4[3] = half4(v[12], v[13], v[14], v[15]);
        return;
    }
    const uint id = tg * 256u + tid;
    const uint width = p.n * p.m;
    const uint t = id / width, at = id % width;
    if (t >= p.rows) return;
    const uint ch = at / p.n, f = at % p.n;
    hy[ulong(t) * p.ys + at] = hx[(ulong(t) * p.n + f) * p.m + ch];
}

// ---- RMSNorm (1 simdgroup per row, float4 register-cached; + 1-row 256-thread)
kernel void co_rmsnorm(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                       constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.rows) return;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.bias);
    device float *y = arena + p.y + ulong(row) * p.ys;
    if ((p.n & 3u) == 0u && p.n <= 1024u && (p.x & 3u) == 0u && (p.xs & 3u) == 0u && (p.y & 3u) == 0u && (p.ys & 3u) == 0u) {
        float4 xv[8];
        float ss = 0.0f;
        uint cnt = 0;
        for (uint i = lane * 4; i < p.n; i += 128) {
            const float4 v = *(reinterpret_cast<const device float4 *>(x + i));
            xv[cnt++] = v;
            ss += dot(v, v);
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
        uint idx = 0;
        for (uint i = lane * 4; i < p.n; i += 128) {
            const float4 wv(w[i], w[i + 1], w[i + 2], w[i + 3]);
            *(reinterpret_cast<device float4 *>(y + i)) = (xv[idx++] * inv) * wv;
        }
        return;
    }
    float ss = 0;
    for (uint i = lane; i < p.n; i += 32) {
        const float v = x[i];
        ss += v * v;
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    for (uint i = lane; i < p.n; i += 32) y[i] = (x[i] * inv) * w[i];
}

// RMSNorm reading float X and writing half Y (used by native-half encoder pipeline).
kernel void co_rmsnorm_half(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                            constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.rows) return;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.bias);
    device half *y = reinterpret_cast<device half *>(arena + p.y) + ulong(row) * p.ys;
    if ((p.n & 3u) == 0u && p.n <= 1024u && (p.x & 3u) == 0u && (p.xs & 3u) == 0u && (p.ys & 3u) == 0u) {
        float4 xv[8];
        float ss = 0.0f;
        uint cnt = 0;
        for (uint i = lane * 4; i < p.n; i += 128) {
            const float4 v = *(reinterpret_cast<const device float4 *>(x + i));
            xv[cnt++] = v;
            ss += dot(v, v);
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
        uint idx = 0;
        for (uint i = lane * 4; i < p.n; i += 128) {
            const float4 wv(w[i], w[i + 1], w[i + 2], w[i + 3]);
            *(reinterpret_cast<device half4 *>(y + i)) = half4((xv[idx++] * inv) * wv);
        }
        return;
    }
    float ss = 0;
    for (uint i = lane; i < p.n; i += 32) {
        const float v = x[i];
        ss += v * v;
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    for (uint i = lane; i < p.n; i += 32) y[i] = half((x[i] * inv) * w[i]);
}

// Fast 2-simdgroup (64 threads/row) RMSNorm reading float X and writing half Y (8 B TG SRAM, Apple7+ safe).
kernel void co_rmsnorm_half_64(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= p.rows) return;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(tg) * p.xs);
    const device float4 *w4 = reinterpret_cast<const device float4 *>(wbuf + p.bias);
    device half4 *y4 = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(arena + p.y) + ulong(tg) * p.ys);
    threadgroup float part[2];
    if (p.n == 768u && (((p.x | p.xs | p.y | p.ys) & 3u) == 0u) && ((p.bias & 15u) == 0u)) {
        float4 xv[3];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 3u; ++i) {
            xv[i] = x4[tid + 64u * i];
            ss += dot(xv[i], xv[i]);
        }
        ss = simd_sum(ss);
        if (lane == 0u) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((part[0] + part[1]) / 768.0f + p.eps);
        #pragma unroll
        for (uint i = 0; i < 3u; ++i) {
            const uint idx = tid + 64u * i;
            y4[idx] = half4(xv[i] * (inv * w4[idx]));
        }
        return;
    }
    const uint n4 = p.n >> 2u;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 64u) {
        const float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((part[0] + part[1]) / float(p.n) + p.eps);
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.bias);
    for (uint i = tid; i < n4; i += 64u) {
        const uint idx = i * 4u;
        const float4 wv(w[idx], w[idx + 1], w[idx + 2], w[idx + 3]);
        y4[i] = half4(x4[i] * (inv * wv));
    }
}

// Fast 1-row RMSNorm (n <= 1024, n % 4 == 0, x/y 4-float aligned): 1 TG of 256 threads (32B TG SRAM).
kernel void co_rmsnorm_1d(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint tid [[thread_index_in_threadgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    const device float *x = arena + p.x;
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.bias);
    device float *y = arena + p.y;
    const uint vec_n = p.n / 4;
    float4 xv = float4(0.0f);
    float ss = 0.0f;
    if (tid < vec_n) {
        xv = *(reinterpret_cast<const device float4 *>(x) + tid);
        ss = dot(xv, xv);
    }
    const float s = simd_sum(ss);
    if (lane == 0) sg_sum[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) total += sg_sum[k];
    const float inv = rsqrt(total / float(p.n) + p.eps);
    if (tid < vec_n) {
        const uint idx = tid * 4;
        const float4 wv(w[idx], w[idx + 1], w[idx + 2], w[idx + 3]);
        *(reinterpret_cast<device float4 *>(y) + tid) = (xv * inv) * wv;
    }
}

// ---- Per-head RMSNorm + optional Half-Split RoPE in-place ------------------
// Dispatch `rows * heads` (or `2 * rows * heads` when `p.w != 0` to do Q and K together)
// threadgroups of 32 lanes (dim <= 128).
// Q at p.x with q_norm weight p.bias; optional K at p.z with k_norm weight p.w.
kernel void co_qknorm_rope(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                           constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint per = p.rows * p.heads;
    const bool is_k = (p.w != 0) && (group.x >= per);
    const uint sg_idx = is_k ? (group.x - per) : group.x;
    const uint row = sg_idx / p.heads;
    const uint h = sg_idx % p.heads;
    if (row >= p.rows) return;
    const uint half_d = p.dim / 2;
    const uint base_off = is_k ? p.z : p.x;
    const uint stride = is_k ? p.zs : p.xs;
    const ulong weight_off = is_k ? p.w : p.bias;
    device float *vec = arena + base_off + ulong(row) * stride + h * p.dim;
    float ss = 0;
    for (uint i = lane; i < half_d; i += 32) {
        const float a = vec[i];
        const float b = vec[i + half_d];
        ss += a * a + b * b;
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    const device float *w = reinterpret_cast<const device float *>(wbuf + weight_off);
    const float fpos = float(p.pos + row);
    const bool do_rope = (p.flags & CO_NO_ROPE) == 0;
    for (uint i = lane; i < half_d; i += 32) {
        const float a = (vec[i] * inv) * w[i];
        const float b = (vec[i + half_d] * inv) * w[i + half_d];
        if (do_rope) {
            const float inv_freq = powr(p.theta, -float(2 * i) / float(p.dim));
            const float angle = fpos * inv_freq;
            float cs;
            const float sn = sincos(angle, cs);
            vec[i] = a * cs - b * sn;
            vec[i + half_d] = b * cs + a * sn;
        } else {
            vec[i] = a;
            vec[i + half_d] = b;
        }
    }
}

// Native-half in-place per-head RMSNorm + Half-Split RoPE.
kernel void co_qknorm_rope_half(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint per = p.rows * p.heads;
    const bool is_k = (p.w != 0) && (group.x >= per);
    const uint sg_idx = is_k ? (group.x - per) : group.x;
    const uint row = sg_idx / p.heads;
    const uint h = sg_idx % p.heads;
    if (row >= p.rows) return;
    const uint half_d = p.dim / 2;
    const uint base_off = is_k ? p.z : p.x;
    const uint stride = is_k ? p.zs : p.xs;
    const ulong weight_off = is_k ? p.w : p.bias;
    device half *vec = reinterpret_cast<device half *>(arena + base_off) + ulong(row) * stride + h * p.dim;
    float ss = 0;
    for (uint i = lane; i < half_d; i += 32) {
        const float a = float(vec[i]);
        const float b = float(vec[i + half_d]);
        ss += a * a + b * b;
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    const device float *w = reinterpret_cast<const device float *>(wbuf + weight_off);
    const float fpos = float(p.pos + row);
    const bool do_rope = (p.flags & CO_NO_ROPE) == 0;
    for (uint i = lane; i < half_d; i += 32) {
        const float a = (float(vec[i]) * inv) * w[i];
        const float b = (float(vec[i + half_d]) * inv) * w[i + half_d];
        if (do_rope) {
            const float inv_freq = powr(p.theta, -float(2 * i) / float(p.dim));
            const float angle = fpos * inv_freq;
            float cs;
            const float sn = sincos(angle, cs);
            vec[i] = half(a * cs - b * sn);
            vec[i + half_d] = half(b * cs + a * sn);
        } else {
            vec[i] = half(a);
            vec[i + half_d] = half(b);
        }
    }
}

// Zero-TG-SRAM per-head RMSNorm + precomputed-table RoPE (D=96, 4 simdgroups/TG = 128 threads, Apple7+ safe).
kernel void co_qknorm_rope96_half(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                  const device float2 *cos_sin [[buffer(2)]], constant CK &p [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HD = 96u, PER = 3u, HALF = 48u;
    const uint h_tiles = (2u * p.heads + 3u) / 4u;
    const uint row = group.x / h_tiles;
    const uint h_tot = (group.x % h_tiles) * 4u + sg;
    if (row >= p.rows || h_tot >= 2u * p.heads) return;

    const bool is_k = (h_tot >= p.heads);
    const uint h = is_k ? (h_tot - p.heads) : h_tot;
    const uint base_off = is_k ? p.z : p.x;
    const uint stride = is_k ? p.zs : p.xs;
    const ulong weight_off = is_k ? p.w : p.bias;
    device half *vec = reinterpret_cast<device half *>(arena + base_off) + ulong(row) * stride + h * HD;
    const device float *w = reinterpret_cast<const device float *>(wbuf + weight_off);

    float x[PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0; i < PER; ++i) {
        x[i] = float(vec[lane + 32u * i]);
        ss += x[i] * x[i];
    }
    const float inv = rsqrt(simd_sum(ss) / float(HD) + p.eps);
    #pragma unroll
    for (uint i = 0; i < PER; ++i) x[i] *= inv * w[lane + 32u * i];

    if ((p.flags & CO_NO_ROPE) == 0u) {
        const float p0 = simd_shuffle_xor(x[0], 16);
        const float p1 = simd_shuffle_xor(x[1], 16);
        const float p2 = simd_shuffle_xor(x[2], 16);
        const device float2 *cs = cos_sin + ulong(p.pos + row) * HALF;
        const float2 cs0 = cs[lane];
        const float2 cs1 = cs[lane < 16u ? (lane + 32u) : (lane - 16u)];
        const float2 cs2 = cs[lane + 16u];
        if (lane < 16u) {
            x[0] = x[0] * cs0.x - p1 * cs0.y;
            x[1] = x[1] * cs1.x - p2 * cs1.y;
            x[2] = x[2] * cs2.x + p0 * cs2.y;
        } else {
            x[0] = x[0] * cs0.x - p2 * cs0.y;
            x[1] = x[1] * cs1.x + p0 * cs1.y;
            x[2] = x[2] * cs2.x + p1 * cs2.y;
        }
    }
    #pragma unroll
    for (uint i = 0; i < PER; ++i) vec[lane + 32u * i] = half(x[i]);
}

// ---- Bidirectional FlashAttention for Encoder (D=96, 128 threads, 14,464 B <= 16 KB) --
// One threadgroup computes Br=32 query rows of one head across 0..T keys in Bc=32 steps
// using half staging + simdgroup_half8x8 MMAs with FP32 accumulators and parallel 4-thr/row exp2 softmax.
// Grid: heads * ((T + 31) / 32) threadgroups of 128 threads (4 simdgroups).
constant uint FA_BR = 32;
constant uint FA_BC = 32;
constant uint FA_D = 96;
constant uint FA_KV_STRIDE = 104; // >= FA_D, multiple of 8 (16-byte aligned in half)
constant uint FA_S_STRIDE = 40;   // >= FA_BC, multiple of 8 (16-byte aligned in float & half)

kernel void co_flash_attn(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint row_tiles = (p.rows + FA_BR - 1) / FA_BR;
    const uint h = group.x / row_tiles;
    const uint rtile = group.x % row_tiles;
    if (h >= p.heads) return;
    const uint r0 = rtile * FA_BR;

    // 11,904 B <= 16 KB (overlaid s_s / p_s in half after per-row softmax read).
    threadgroup half kv_s[FA_BC * FA_KV_STRIDE];
    threadgroup float s_s[FA_BR * FA_S_STRIDE];
    threadgroup half *p_s = reinterpret_cast<threadgroup half *>(s_s);
    const uint FA_P_STRIDE = FA_S_STRIDE * 2;
    threadgroup float row_alpha[FA_BR];

    const uint FA_D4 = FA_D / 4; // 24 float4s per row
    const device float *q_base = arena + p.x + h * FA_D;
    const float scale_log2 = p.scale * M_LOG2E_F;
    const bool vec_ok = (((p.xs | p.zs | p.vs) & 3u) == 0u);

    // Preload Q[r0..r0+32, 0..96] * scale_log2 into kv_s (half) -> simdgroup_half8x8 q_frag[12].
    const uint q_end = min(FA_BR, p.rows - r0);
    if (vec_ok) {
        for (uint idx4 = tid; idx4 < FA_BR * FA_D4; idx4 += 128) {
            const uint qr = idx4 / FA_D4;
            const uint qc4 = (idx4 % FA_D4) * 4;
            const half4 qh = (qr < q_end)
                ? half4(*(reinterpret_cast<const device float4 *>(q_base + ulong(r0 + qr) * p.xs + qc4)) * scale_log2)
                : half4(0);
            *(reinterpret_cast<threadgroup half4 *>(kv_s + qr * FA_KV_STRIDE + qc4)) = qh;
        }
    } else {
        for (uint idx = tid; idx < FA_BR * FA_D; idx += 128) {
            const uint qr = idx / FA_D;
            const uint qc = idx % FA_D;
            kv_s[qr * FA_KV_STRIDE + qc] = (qr < q_end)
                ? half(q_base[ulong(r0 + qr) * p.xs + qc] * scale_log2)
                : half(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[12];
    simdgroup_float8x8 o_frag[12];
    #pragma unroll
    for (uint d = 0; d < 12; ++d) {
        simdgroup_load(q_frag[d], kv_s + (simd * 8) * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
        o_frag[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 4-thread-per-row softmax state (`sm_r` = 0..31, `sm_sub` = 0..3 -> 8 cols/thread).
    const uint sm_r = tid >> 2;
    const uint sm_sub = tid & 3u;
    const uint sm_c = sm_sub * 8;
    float m_val = -1e30f;
    float l_val = 0.0f;

    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint my_row = simd * 8 + fr;
    const device float *k_base = arena + p.z + h * FA_D;
    const device float *v_base = arena + p.v + h * FA_D;
    const uint total_keys = p.rows;

    for (uint c0 = 0; c0 < total_keys; c0 += FA_BC) {
        const uint k_end = min(FA_BC, total_keys - c0);

        // Cooperatively stage K[c0..c0+k_end, 0..96] -> kv_s (half).
        if (vec_ok) {
            for (uint idx4 = tid; idx4 < FA_BC * FA_D4; idx4 += 128) {
                const uint kr = idx4 / FA_D4;
                const uint kc4 = (idx4 % FA_D4) * 4;
                const half4 kh = (kr < k_end)
                    ? half4(*(reinterpret_cast<const device float4 *>(k_base + ulong(c0 + kr) * p.zs + kc4)))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(kv_s + kr * FA_KV_STRIDE + kc4)) = kh;
            }
        } else {
            for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
                const uint kr = idx / FA_D;
                const uint kc = idx % FA_D;
                kv_s[kr * FA_KV_STRIDE + kc] = (kr < k_end) ? half(k_base[ulong(c0 + kr) * p.zs + kc]) : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q[8x96] @ K^T[96x32] -> s_s[simd*8..][0..32] using simdgroup_half8x8 -> FP32 accumulators.
        simdgroup_float8x8 s_acc[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_half8x8 kf0, kf1, kf2, kf3;
            simdgroup_load(kf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf2, kv_s + 16 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf3, kv_s + 24 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(s_acc[0], q_frag[d], kf0, s_acc[0]);
            simdgroup_multiply_accumulate(s_acc[1], q_frag[d], kf1, s_acc[1]);
            simdgroup_multiply_accumulate(s_acc[2], q_frag[d], kf2, s_acc[2]);
            simdgroup_multiply_accumulate(s_acc[3], q_frag[d], kf3, s_acc[3]);
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(s_acc[j], s_s + (simd * 8) * FA_S_STRIDE + j * 8, FA_S_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 4-thread-per-row online softmax (all 128 threads active, base-2 exp2) -> half p_s + row_alpha.
        {
            const float4 a0 = *(reinterpret_cast<const threadgroup float4 *>(s_s + sm_r * FA_S_STRIDE + sm_c + 0));
            const float4 a1 = *(reinterpret_cast<const threadgroup float4 *>(s_s + sm_r * FA_S_STRIDE + sm_c + 4));
            const float4 msk0 = select(float4(-1e30f), a0, uint4(sm_c + 0, sm_c + 1, sm_c + 2, sm_c + 3) < k_end);
            const float4 msk1 = select(float4(-1e30f), a1, uint4(sm_c + 4, sm_c + 5, sm_c + 6, sm_c + 7) < k_end);
            float bmax = max(max(max(msk0.x, msk0.y), max(msk0.z, msk0.w)),
                             max(max(msk1.x, msk1.y), max(msk1.z, msk1.w)));
            bmax = max(bmax, simd_shuffle_xor(bmax, 1));
            bmax = max(bmax, simd_shuffle_xor(bmax, 2));

            const float m_new = max(m_val, bmax);
            const float alpha = (l_val == 0.0f) ? 0.0f : exp2(m_val - m_new);
            if (sm_sub == 0) row_alpha[sm_r] = alpha;

            const float4 e0 = select(float4(0.0f), exp2(msk0 - m_new), uint4(sm_c + 0, sm_c + 1, sm_c + 2, sm_c + 3) < k_end);
            const float4 e1 = select(float4(0.0f), exp2(msk1 - m_new), uint4(sm_c + 4, sm_c + 5, sm_c + 6, sm_c + 7) < k_end);
            *(reinterpret_cast<threadgroup half4 *>(p_s + sm_r * FA_P_STRIDE + sm_c + 0)) = half4(e0);
            *(reinterpret_cast<threadgroup half4 *>(p_s + sm_r * FA_P_STRIDE + sm_c + 4)) = half4(e1);

            const float4 es = e0 + e1;
            float bsum = es.x + es.y + es.z + es.w;
            bsum += simd_shuffle_xor(bsum, 1);
            bsum += simd_shuffle_xor(bsum, 2);
            m_val = m_new;
            l_val = l_val * alpha + bsum;
        }

        // Overlap staging V[c0..c0+k_end, 0..96] -> kv_s (half) before the single P@V barrier.
        if (vec_ok) {
            for (uint idx4 = tid; idx4 < FA_BC * FA_D4; idx4 += 128) {
                const uint vr = idx4 / FA_D4;
                const uint vc4 = (idx4 % FA_D4) * 4;
                const half4 vh = (vr < k_end)
                    ? half4(*(reinterpret_cast<const device float4 *>(v_base + ulong(c0 + vr) * p.vs + vc4)))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(kv_s + vr * FA_KV_STRIDE + vc4)) = vh;
            }
        } else {
            for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
                const uint vr = idx / FA_D;
                const uint vc = idx % FA_D;
                kv_s[vr * FA_KV_STRIDE + vc] = (vr < k_end) ? half(v_base[ulong(c0 + vr) * p.vs + vc]) : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_frag by row_alpha[my_row] then accumulate P[8x32] @ V[32x96] (half -> FP32).
        const float alpha = row_alpha[my_row];
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            o_frag[d].thread_elements()[0] *= alpha;
            o_frag[d].thread_elements()[1] *= alpha;
        }
        simdgroup_half8x8 pf[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(pf[j], p_s + (simd * 8) * FA_P_STRIDE + j * 8, FA_P_STRIDE);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_half8x8 vf0, vf1, vf2, vf3;
            simdgroup_load(vf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf2, kv_s + 16 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf3, kv_s + 24 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_multiply_accumulate(o_frag[d], pf[0], vf0, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[1], vf1, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[2], vf2, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[3], vf3, o_frag[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm_sub == 0) row_alpha[sm_r] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_l = row_alpha[my_row];
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint global_row = r0 + my_row;
    if (global_row < p.rows) {
        device float *out = arena + p.y + ulong(global_row) * p.ys + h * FA_D;
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            *(reinterpret_cast<device float2 *>(out + d * 8 + fc)) =
                float2(o_frag[d].thread_elements()[0], o_frag[d].thread_elements()[1]) * inv_l;
        }
    }
}

// Native-half Bidirectional FlashAttention (FA_BR=32, FA_BC=32, 128 threads, 11,904 B <= 16 KB).
kernel void co_flash_attn_half(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row_tiles = (p.rows + FA_BR - 1) / FA_BR;
    const uint h = group.x / row_tiles;
    const uint rtile = group.x % row_tiles;
    if (h >= p.heads) return;
    const uint r0 = rtile * FA_BR;

    // 32 * 104 * 2 (6,656 B) + 32 * 40 * 4 (5,120 B, overlaid half p_s) + 32 * 4 (128 B) = 11,904 B total.
    threadgroup half kv_s[FA_BC * FA_KV_STRIDE];
    threadgroup float s_s[FA_BR * FA_S_STRIDE];
    threadgroup half *p_s = reinterpret_cast<threadgroup half *>(s_s);
    const uint FA_P_STRIDE = FA_S_STRIDE * 2;
    threadgroup float row_alpha[FA_BR];

    const device half *q_base = reinterpret_cast<const device half *>(arena + p.x) + ulong(r0 + simd * 8) * p.xs + h * FA_D;
    const half scale_log2_h = half(p.scale * M_LOG2E_F);
    simdgroup_half8x8 q_frag[12];
    simdgroup_float8x8 o_frag[12];
    #pragma unroll
    for (uint d = 0; d < 12; ++d) {
        simdgroup_load(q_frag[d], q_base + d * 8, p.xs);
        q_frag[d].thread_elements()[0] *= scale_log2_h;
        q_frag[d].thread_elements()[1] *= scale_log2_h;
        o_frag[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sm_r = tid >> 2;
    const uint sm_sub = tid & 3u;
    const uint sm_c = sm_sub * 8;
    float m_val = -1e30f;
    float l_val = 0.0f;

    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint my_row = simd * 8 + fr;
    const device half *k_base = reinterpret_cast<const device half *>(arena + p.z) + h * FA_D;
    const device half *v_base = reinterpret_cast<const device half *>(arena + p.v) + h * FA_D;
    const uint total_keys = p.rows;
    const uint FA_D8 = FA_D / 8; // 12 half8s (uint4s) per row
    const uint FA_D4 = FA_D / 4;
    const bool vec8_ok = (((p.zs | p.vs) & 7u) == 0u);
    const bool vec4_ok = (((p.zs | p.vs) & 3u) == 0u);
    // Precompute thread-constant 3-slot K/V tile indices outside the hot loop (32 * 12 / 128 = 3).
    const uint kr0 = tid / 12u, kc0 = (tid % 12u) * 8u;
    const uint kr1 = (tid + 128u) / 12u, kc1 = ((tid + 128u) % 12u) * 8u;
    const uint kr2 = (tid + 256u) / 12u, kc2 = ((tid + 256u) % 12u) * 8u;

    for (uint c0 = 0; c0 < total_keys; c0 += FA_BC) {
        const uint k_end = min(FA_BC, total_keys - c0);
        const bool full_tile = (k_end == FA_BC);

        if (vec8_ok && full_tile) {
            const uint4 kh0 = *(reinterpret_cast<const device uint4 *>(k_base + ulong(c0 + kr0) * p.zs + kc0));
            const uint4 kh1 = *(reinterpret_cast<const device uint4 *>(k_base + ulong(c0 + kr1) * p.zs + kc1));
            const uint4 kh2 = *(reinterpret_cast<const device uint4 *>(k_base + ulong(c0 + kr2) * p.zs + kc2));
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr0 * FA_KV_STRIDE + kc0)) = kh0;
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr1 * FA_KV_STRIDE + kc1)) = kh1;
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr2 * FA_KV_STRIDE + kc2)) = kh2;
        } else if (vec8_ok) {
            for (uint idx8 = tid; idx8 < FA_BC * FA_D8; idx8 += 128) {
                const uint kr = idx8 / FA_D8;
                const uint kc8 = (idx8 % FA_D8) * 8;
                const uint4 kh = (kr < k_end)
                    ? *(reinterpret_cast<const device uint4 *>(k_base + ulong(c0 + kr) * p.zs + kc8))
                    : uint4(0);
                *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr * FA_KV_STRIDE + kc8)) = kh;
            }
        } else if (vec4_ok) {
            for (uint idx4 = tid; idx4 < FA_BC * FA_D4; idx4 += 128) {
                const uint kr = idx4 / FA_D4;
                const uint kc4 = (idx4 % FA_D4) * 4;
                const half4 kh = (kr < k_end)
                    ? *(reinterpret_cast<const device half4 *>(k_base + ulong(c0 + kr) * p.zs + kc4))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(kv_s + kr * FA_KV_STRIDE + kc4)) = kh;
            }
        } else {
            for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
                const uint kr = idx / FA_D;
                const uint kc = idx % FA_D;
                kv_s[kr * FA_KV_STRIDE + kc] = (kr < k_end) ? k_base[ulong(c0 + kr) * p.zs + kc] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_half8x8 kf0, kf1, kf2, kf3;
            simdgroup_load(kf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf2, kv_s + 16 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf3, kv_s + 24 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(s_acc[0], q_frag[d], kf0, s_acc[0]);
            simdgroup_multiply_accumulate(s_acc[1], q_frag[d], kf1, s_acc[1]);
            simdgroup_multiply_accumulate(s_acc[2], q_frag[d], kf2, s_acc[2]);
            simdgroup_multiply_accumulate(s_acc[3], q_frag[d], kf3, s_acc[3]);
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(s_acc[j], s_s + (simd * 8) * FA_S_STRIDE + j * 8, FA_S_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float4 a0 = *(reinterpret_cast<const threadgroup float4 *>(s_s + sm_r * FA_S_STRIDE + sm_c + 0));
            const float4 a1 = *(reinterpret_cast<const threadgroup float4 *>(s_s + sm_r * FA_S_STRIDE + sm_c + 4));
            const float4 msk0 = full_tile ? a0 : select(float4(-1e30f), a0, uint4(sm_c + 0, sm_c + 1, sm_c + 2, sm_c + 3) < k_end);
            const float4 msk1 = full_tile ? a1 : select(float4(-1e30f), a1, uint4(sm_c + 4, sm_c + 5, sm_c + 6, sm_c + 7) < k_end);
            float bmax = max(max(max(msk0.x, msk0.y), max(msk0.z, msk0.w)),
                             max(max(msk1.x, msk1.y), max(msk1.z, msk1.w)));
            bmax = max(bmax, simd_shuffle_xor(bmax, 1));
            bmax = max(bmax, simd_shuffle_xor(bmax, 2));

            const float m_new = max(m_val, bmax);
            const float alpha = (l_val == 0.0f) ? 0.0f : exp2(m_val - m_new);
            if (sm_sub == 0) row_alpha[sm_r] = alpha;

            const float4 e0 = full_tile ? exp2(msk0 - m_new) : select(float4(0.0f), exp2(msk0 - m_new), uint4(sm_c + 0, sm_c + 1, sm_c + 2, sm_c + 3) < k_end);
            const float4 e1 = full_tile ? exp2(msk1 - m_new) : select(float4(0.0f), exp2(msk1 - m_new), uint4(sm_c + 4, sm_c + 5, sm_c + 6, sm_c + 7) < k_end);
            *(reinterpret_cast<threadgroup half4 *>(p_s + sm_r * FA_P_STRIDE + sm_c + 0)) = half4(e0);
            *(reinterpret_cast<threadgroup half4 *>(p_s + sm_r * FA_P_STRIDE + sm_c + 4)) = half4(e1);

            const float4 es = e0 + e1;
            float bsum = es.x + es.y + es.z + es.w;
            bsum += simd_shuffle_xor(bsum, 1);
            bsum += simd_shuffle_xor(bsum, 2);
            m_val = m_new;
            l_val = l_val * alpha + bsum;
        }

        if (vec8_ok && full_tile) {
            const uint4 vh0 = *(reinterpret_cast<const device uint4 *>(v_base + ulong(c0 + kr0) * p.vs + kc0));
            const uint4 vh1 = *(reinterpret_cast<const device uint4 *>(v_base + ulong(c0 + kr1) * p.vs + kc1));
            const uint4 vh2 = *(reinterpret_cast<const device uint4 *>(v_base + ulong(c0 + kr2) * p.vs + kc2));
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr0 * FA_KV_STRIDE + kc0)) = vh0;
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr1 * FA_KV_STRIDE + kc1)) = vh1;
            *(reinterpret_cast<threadgroup uint4 *>(kv_s + kr2 * FA_KV_STRIDE + kc2)) = vh2;
        } else if (vec8_ok) {
            for (uint idx8 = tid; idx8 < FA_BC * FA_D8; idx8 += 128) {
                const uint vr = idx8 / FA_D8;
                const uint vc8 = (idx8 % FA_D8) * 8;
                const uint4 vh = (vr < k_end)
                    ? *(reinterpret_cast<const device uint4 *>(v_base + ulong(c0 + vr) * p.vs + vc8))
                    : uint4(0);
                *(reinterpret_cast<threadgroup uint4 *>(kv_s + vr * FA_KV_STRIDE + vc8)) = vh;
            }
        } else if (vec4_ok) {
            for (uint idx4 = tid; idx4 < FA_BC * FA_D4; idx4 += 128) {
                const uint vr = idx4 / FA_D4;
                const uint vc4 = (idx4 % FA_D4) * 4;
                const half4 vh = (vr < k_end)
                    ? *(reinterpret_cast<const device half4 *>(v_base + ulong(c0 + vr) * p.vs + vc4))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(kv_s + vr * FA_KV_STRIDE + vc4)) = vh;
            }
        } else {
            for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
                const uint vr = idx / FA_D;
                const uint vc = idx % FA_D;
                kv_s[vr * FA_KV_STRIDE + vc] = (vr < k_end) ? v_base[ulong(c0 + vr) * p.vs + vc] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float alpha = row_alpha[my_row];
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            o_frag[d].thread_elements()[0] *= alpha;
            o_frag[d].thread_elements()[1] *= alpha;
        }
        simdgroup_half8x8 pf[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(pf[j], p_s + (simd * 8) * FA_P_STRIDE + j * 8, FA_P_STRIDE);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_half8x8 vf0, vf1, vf2, vf3;
            simdgroup_load(vf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf2, kv_s + 16 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf3, kv_s + 24 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_multiply_accumulate(o_frag[d], pf[0], vf0, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[1], vf1, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[2], vf2, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], pf[3], vf3, o_frag[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm_sub == 0) row_alpha[sm_r] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_l = row_alpha[my_row];
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint global_row = r0 + my_row;
    if (global_row < p.rows) {
        device half *out = reinterpret_cast<device half *>(arena + p.y) + ulong(global_row) * p.ys + h * FA_D;
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            *(reinterpret_cast<device half2 *>(out + d * 8 + fc)) =
                half2(float2(o_frag[d].thread_elements()[0], o_frag[d].thread_elements()[1]) * inv_l);
        }
    }
}

// 2-barrier 8 KiB BK=16 Native-half Bidirectional FlashAttention (Apple7+ safe, 8,192 B TG SRAM).
kernel void co_flash_attn_half_8k(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BR = 32u, BK = 16u, HD = 96u, DT = 12u, PER = 4u;
    const uint row_tiles = (p.rows + BR - 1u) / BR;
    const uint h = group.x / row_tiles;
    const uint rtile = group.x % row_tiles;
    if (h >= p.heads) return;
    const uint r0 = rtile * BR;

    threadgroup half kv[32u * HD];       // 6,144 B (Ks[16*96] + Vs[16*96])
    threadgroup float sp[4][8u * BK];    // 2,048 B -> 8,192 B total
    threadgroup half *Ks = kv;
    threadgroup half *Vs = kv + BK * HD;

    const device half *q_base = reinterpret_cast<const device half *>(arena + p.x) + ulong(r0 + simd * 8u) * p.xs + h * HD;
    simdgroup_half8x8 Q[DT];
    simdgroup_float8x8 O[DT];
    #pragma unroll
    for (uint d = 0; d < DT; ++d) {
        simdgroup_load(Q[d], q_base + d * 8u, p.xs);
        O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float scale_log2 = p.scale * M_LOG2E_F;
    const uint r = lane / 4u;
    const uint c0 = (lane % 4u) * PER;
    const uint mat_row = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);
    float m = -1e30f;
    float l = 0.0f;

    const device half *k_base = reinterpret_cast<const device half *>(arena + p.z) + h * HD;
    const device half *v_base = reinterpret_cast<const device half *>(arena + p.v) + h * HD;
    const uint total_keys = p.rows;
    const bool vec8_ok = (((p.zs | p.vs) & 7u) == 0u);
    const bool vec4_ok = (((p.zs | p.vs) & 3u) == 0u);

    const uint kr0 = tid / 12u, kc0 = (tid % 12u) * 8u;
    const uint idx1_k = tid + 128u;
    const uint idx1_v = tid - 64u;
    const uint kr1_k = idx1_k / 12u, kc1_k = (idx1_k % 12u) * 8u;
    const uint vr1_v = idx1_v / 12u, vc1_v = (idx1_v % 12u) * 8u;
    const uint vr2 = (tid + 64u) / 12u, vc2 = ((tid + 64u) % 12u) * 8u;

    for (uint k0 = 0; k0 < total_keys; k0 += BK) {
        const uint k_end = min(BK, total_keys - k0);
        const bool full_tile = (k_end == BK);

        if (vec8_ok && full_tile) {
            *(reinterpret_cast<threadgroup uint4 *>(Ks + kr0 * HD + kc0)) =
                *(reinterpret_cast<const device uint4 *>(k_base + ulong(k0 + kr0) * p.zs + kc0));
            if (tid < 64u) {
                *(reinterpret_cast<threadgroup uint4 *>(Ks + kr1_k * HD + kc1_k)) =
                    *(reinterpret_cast<const device uint4 *>(k_base + ulong(k0 + kr1_k) * p.zs + kc1_k));
            } else {
                *(reinterpret_cast<threadgroup uint4 *>(Vs + vr1_v * HD + vc1_v)) =
                    *(reinterpret_cast<const device uint4 *>(v_base + ulong(k0 + vr1_v) * p.vs + vc1_v));
            }
            *(reinterpret_cast<threadgroup uint4 *>(Vs + vr2 * HD + vc2)) =
                *(reinterpret_cast<const device uint4 *>(v_base + ulong(k0 + vr2) * p.vs + vc2));
        } else if (vec8_ok) {
            for (uint i = tid; i < 192u; i += 128u) {
                const uint row = i / 12u, col = (i % 12u) * 8u;
                const bool valid = (row < k_end);
                *(reinterpret_cast<threadgroup uint4 *>(Ks + row * HD + col)) = valid
                    ? *(reinterpret_cast<const device uint4 *>(k_base + ulong(k0 + row) * p.zs + col))
                    : uint4(0);
                *(reinterpret_cast<threadgroup uint4 *>(Vs + row * HD + col)) = valid
                    ? *(reinterpret_cast<const device uint4 *>(v_base + ulong(k0 + row) * p.vs + col))
                    : uint4(0);
            }
        } else if (vec4_ok) {
            for (uint i = tid; i < 384u; i += 128u) {
                const uint row = i / 24u, col = (i % 24u) * 4u;
                const bool valid = (row < k_end);
                *(reinterpret_cast<threadgroup half4 *>(Ks + row * HD + col)) = valid
                    ? *(reinterpret_cast<const device half4 *>(k_base + ulong(k0 + row) * p.zs + col))
                    : half4(0);
                *(reinterpret_cast<threadgroup half4 *>(Vs + row * HD + col)) = valid
                    ? *(reinterpret_cast<const device half4 *>(v_base + ulong(k0 + row) * p.vs + col))
                    : half4(0);
            }
        } else {
            for (uint i = tid; i < BK * HD; i += 128u) {
                const uint row = i / HD, col = i % HD;
                const bool valid = (row < k_end);
                Ks[row * HD + col] = valid ? k_base[ulong(k0 + row) * p.zs + col] : half(0);
                Vs[row * HD + col] = valid ? v_base[ulong(k0 + row) * p.vs + col] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint jt = 0; jt < 2u; ++jt) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0; d < DT; ++d) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, Ks + jt * 8u * HD + d * 8u, HD, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, Q[d], kt, acc);
            }
            simdgroup_store(acc, sp[simd] + jt * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float4 s4 = *(reinterpret_cast<const threadgroup float4 *>(sp[simd] + r * BK + c0)) * scale_log2;
        const float4 sv = full_tile ? s4 : select(float4(-1e30f), s4, uint4(c0 + 0u, c0 + 1u, c0 + 2u, c0 + 3u) < k_end);
        float mx = max(max(sv.x, sv.y), max(sv.z, sv.w));
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);
        const float corr = (l == 0.0f) ? 0.0f : exp2(m - mn);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *pr = reinterpret_cast<threadgroup half *>(sp[simd]);
        const float4 pk = full_tile ? exp2(sv - mn) : select(float4(0.0f), exp2(sv - mn), uint4(c0 + 0u, c0 + 1u, c0 + 2u, c0 + 3u) < k_end);
        *(reinterpret_cast<threadgroup half4 *>(pr + r * BK + c0)) = half4(pk);
        float sum = pk.x + pk.y + pk.z + pk.w;
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * corr + sum;
        m = mn;
        const float o_corr = simd_shuffle(corr, mat_row * 4u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 P0, P1;
        simdgroup_load(P0, pr + 0u, BK);
        simdgroup_load(P1, pr + 8u, BK);
        #pragma unroll
        for (uint d = 0; d < DT; ++d) {
            O[d].thread_elements()[0] *= o_corr;
            O[d].thread_elements()[1] *= o_corr;
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, Vs + 0u * HD + d * 8u, HD);
            simdgroup_load(v1, Vs + 8u * HD + d * 8u, HD);
            simdgroup_multiply_accumulate(O[d], P0, v0, O[d]);
            simdgroup_multiply_accumulate(O[d], P1, v1, O[d]);
        }
        if (k0 + BK < total_keys) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float o_inv_l = simd_shuffle(inv_l, mat_row * 4u);
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint global_row = r0 + simd * 8u + mat_row;
    if (global_row < p.rows) {
        device half *out = reinterpret_cast<device half *>(arena + p.y) + ulong(global_row) * p.ys + h * HD;
        #pragma unroll
        for (uint d = 0; d < DT; ++d) {
            *(reinterpret_cast<device half2 *>(out + d * 8u + fc)) =
                half2(float2(O[d].thread_elements()[0], O[d].thread_elements()[1]) * o_inv_l);
        }
    }
}

// ---- Conformer conv module: depthwise kernel=9 (folded BN in wbuf) + SiLU -
kernel void co_dwconv_silu(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                           constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint row = id / p.n, col = id % p.n;
    if (row >= p.rows) return;
    const device float *taps = reinterpret_cast<const device float *>(wbuf + p.w) + ulong(col) * p.m;
    float sum = reinterpret_cast<const device float *>(wbuf + p.bias)[col];
    for (uint k = 0; k < p.m; ++k) {
        const int src = int(row) + int(k) - int(p.m / 2);
        if (src < 0 || src >= int(p.rows)) continue;
        sum += taps[k] * arena[p.x + ulong(src) * p.xs + col];
    }
    arena[p.y + ulong(row) * p.ys + col] = co_silu(sum);
}

// Native-half Conformer depthwise conv1d + SiLU (half X -> half Y).
kernel void co_dwconv_silu_half(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint row = id / p.n, col = id % p.n;
    if (row >= p.rows) return;
    const device float *taps = reinterpret_cast<const device float *>(wbuf + p.w) + ulong(col) * p.m;
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    float sum = reinterpret_cast<const device float *>(wbuf + p.bias)[col];
    for (uint k = 0; k < p.m; ++k) {
        const int src = int(row) + int(k) - int(p.m / 2);
        if (src < 0 || src >= int(p.rows)) continue;
        sum += taps[k] * float(hx[ulong(src) * p.xs + col]);
    }
    reinterpret_cast<device half *>(arena + p.y)[ulong(row) * p.ys + col] = half(co_silu(sum));
}

// Transposed [9][C] TW=4 sliding-window Conformer depthwise conv1d + SiLU (half X -> half Y, 0 B TG SRAM).
kernel void co_dwconv_silu_half_t(const device uchar *enc_conv_w [[buffer(0)]], const device uchar *wbuf [[buffer(1)]],
                                  device float *arena [[buffer(2)]], constant CK &p [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int KS = 9, PAD = 4, TW = 4;
    const uint c_tiles = (p.n + 255u) / 256u;
    const uint t0 = (group.x / c_tiles) * uint(TW);
    const uint c = (group.x % c_tiles) * 256u + tid;
    const int T = int(p.rows);
    if (c >= p.n || int(t0) >= T) return;

    const device float *w = reinterpret_cast<const device float *>(enc_conv_w + p.w);
    const float bc = reinterpret_cast<const device float *>(wbuf + p.bias)[c];
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    device half *hy = reinterpret_cast<device half *>(arena + p.y);

    float wk[KS];
    #pragma unroll
    for (int k = 0; k < KS; ++k) wk[k] = w[ulong(k) * p.n + c];

    float win[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int s = int(t0) - PAD + i;
        win[i] = (s >= 0 && s < T) ? float(hx[ulong(s) * p.xs + c]) : 0.0f;
    }

    for (int u = 0; u < TW; ++u) {
        const int t = int(t0) + u;
        if (t >= T) break;
        const int s_in = t + PAD;
        const float newest = (s_in < T) ? float(hx[ulong(s_in) * p.xs + c]) : 0.0f;
        const float acc = bc
            + wk[0] * win[0] + wk[1] * win[1] + wk[2] * win[2] + wk[3] * win[3]
            + wk[4] * win[4] + wk[5] * win[5] + wk[6] * win[6] + wk[7] * win[7]
            + wk[8] * newest;
        hy[ulong(t) * p.ys + c] = half(co_silu(acc));
        #pragma unroll
        for (int i = 0; i < 7; ++i) win[i] = win[i + 1];
        win[7] = newest;
    }
}

// ---- Decoder M=1 kernels ---------------------------------------------------

// Token embedding lookup from affine Q8 table (supports 1 or p.rows batched tokens).
// When CO_INDIRECT_TOK is set, reads token IDs from ctrl[p.z + row] (buffer(2)).
kernel void co_embed_lookup_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               const device uint *ctrl [[buffer(2)]], constant CK &p [[buffer(8)]],
                               uint id [[thread_position_in_grid]]) {
    const uint nrows = max(p.rows, 1u);
    const uint row = id / p.n;
    const uint col = id % p.n;
    if (row >= nrows) return;
    const uint tok_id = (p.flags & CO_INDIRECT_TOK)
        ? ctrl[p.z + row]
        : p.pos;
    const uint grp = col / p.group_size;
    const uint groups_per_row = p.n / p.group_size;
    const device uchar *codes = wbuf + p.w + ulong(tok_id) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(tok_id) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(tok_id) * groups_per_row;
    arena[p.y + ulong(row) * p.n + col] = float(scales[grp]) * float(codes[col]) + float(biases[grp]);
}

// M=1 Q8 GEMV: 1 simdgroup (32 lanes) per output row (`rows` in grid = m * 32 threads).
// Vectorized uchar4 reads across groups of 32/64; optional residual add (`CO_ADD`).
kernel void co_gemv_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                       constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.m) return;
    const device uchar *codes = wbuf + p.w + ulong(row) * p.n;
    const uint groups_per_row = p.n / p.group_size;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device float *x = arena + p.x;

    float sum = 0.0f;
    // Step 128 elements per iter (4 elements per lane).
    for (uint k = 0; k < p.n; k += 128) {
        const uint idx = k + lane * 4;
        if (idx < p.n) {
            const uint g = idx / p.group_size;
            const float sc = float(scales[g]);
            const float bi = float(biases[g]);
            const float4 xv = *(reinterpret_cast<const device float4 *>(x + idx));
            const uchar4 cv = *(reinterpret_cast<const device uchar4 *>(codes + idx));
            const float4 wv = float4(cv) * sc + bi;
            sum += dot(xv, wv);
        }
    }
    const float val = simd_sum(sum);
    if (lane == 0) {
        if (p.flags & CO_ADD) arena[p.y + row] += val;
        else arena[p.y + row] = val;
    }
}

inline float co_q8_dot16_tg(const device uchar *c, const device half *s, const device half *b,
                               const threadgroup float *tg_x, uint idx, uint g) {
    const float4 xv0 = *(reinterpret_cast<const threadgroup float4 *>(tg_x + idx + 0));
    const float4 xv1 = *(reinterpret_cast<const threadgroup float4 *>(tg_x + idx + 4));
    const float4 xv2 = *(reinterpret_cast<const threadgroup float4 *>(tg_x + idx + 8));
    const float4 xv3 = *(reinterpret_cast<const threadgroup float4 *>(tg_x + idx + 12));
    const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 0)));
    const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 4)));
    const float4 w2 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 8)));
    const float4 w3 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 12)));
    const float4 xs = xv0 + xv1 + xv2 + xv3;
    const float xsum = xs.x + xs.y + xs.z + xs.w;
    return float(s[g]) * (dot(xv0, w0) + dot(xv1, w1) + dot(xv2, w2) + dot(xv3, w3)) + float(b[g]) * xsum;
}

// 2-row and 4-row-per-simdgroup M=1 Q8 GEMVs (16 elems/lane, shift group idx, x-reuse).
kernel void co_gemv_q8_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 2;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const bool has_r1 = (base_row + 1 < p.m);

    const device uchar *c0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(has_r1 ? (base_row + 1) : base_row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 xv0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 xv1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 xv2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 xv3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            a0 += float(s0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 0)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 8)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 12))))) +
                  float(b0[g]) * xsum;
            a1 += float(s1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 0)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 4)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 8)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 12))))) +
                  float(b1[g]) * xsum;
        }
    }
    const float r0 = simd_sum(a0), r1 = simd_sum(a1);
    if (lane == 0) {
        if (p.flags & CO_ADD) {
            arena[p.y + base_row + 0] += r0;
            if (has_r1) arena[p.y + base_row + 1] += r1;
        } else {
            arena[p.y + base_row + 0] = r0;
            if (has_r1) arena[p.y + base_row + 1] = r1;
        }
    }
}

kernel void co_gemv_q8_4r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 4;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;

    const device uchar *c0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(base_row + 1) * p.n;
    const device uchar *c2 = wbuf + p.w + ulong(base_row + 2) * p.n;
    const device uchar *c3 = wbuf + p.w + ulong(base_row + 3) * p.n;

    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 1) * groups_per_row;
    const device half *s2 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 2) * groups_per_row;
    const device half *s3 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 3) * groups_per_row;

    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 1) * groups_per_row;
    const device half *b2 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 2) * groups_per_row;
    const device half *b3 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 3) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 xv0 = *(reinterpret_cast<const device float4 *>(x + idx));
            const float4 xv1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            a0 += float(s0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c0 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c0 + idx + 4))))) +
                  float(b0[g]) * xsum;
            a1 += float(s1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c1 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c1 + idx + 4))))) +
                  float(b1[g]) * xsum;
            a2 += float(s2[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c2 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c2 + idx + 4))))) +
                  float(b2[g]) * xsum;
            a3 += float(s3[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c3 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c3 + idx + 4))))) +
                  float(b3[g]) * xsum;
        }
    }
    const float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    if (lane == 0) {
        if (p.flags & CO_ADD) {
            arena[p.y + base_row + 0] += r0;
            arena[p.y + base_row + 1] += r1;
            arena[p.y + base_row + 2] += r2;
            arena[p.y + base_row + 3] += r3;
        } else {
            arena[p.y + base_row + 0] = r0;
            arena[p.y + base_row + 1] = r1;
            arena[p.y + base_row + 2] = r2;
            arena[p.y + base_row + 3] = r3;
        }
    }
}

// Fused M=1 decoder Q/K/V projection (2 rows/simdgroup): computes Q (p.m -> p.y),
// K (p.m2 -> p.y2), V (p.m3 -> p.y3) from shared x in ONE dispatch.
kernel void co_dec_qkv_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_id = id / 32;
    const uint sg_q = p.m / 2;
    const uint sg_k = p.m2 / 2;
    const uint sg_v = p.m3 / 2;
    if (sg_id >= sg_q + sg_k + sg_v) return;

    ulong w_off, s_off, b_off;
    uint y_off, row;
    if (sg_id < sg_q) {
        row = sg_id * 2;
        w_off = p.w; s_off = p.s; b_off = p.b; y_off = p.y + row;
    } else if (sg_id < sg_q + sg_k) {
        row = (sg_id - sg_q) * 2;
        w_off = p.w2; s_off = p.s2; b_off = p.b2; y_off = p.y2 + row;
    } else {
        row = (sg_id - sg_q - sg_k) * 2;
        w_off = p.w3; s_off = p.s3; b_off = p.b3; y_off = p.y3 + row;
    }

    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device uchar *c0 = wbuf + w_off + ulong(row + 0) * p.n;
    const device uchar *c1 = wbuf + w_off + ulong(row + 1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 1) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 xv0 = *(reinterpret_cast<const device float4 *>(x + idx));
            const float4 xv1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            a0 += float(s0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c0 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c0 + idx + 4))))) +
                  float(b0[g]) * xsum;
            a1 += float(s1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(c1 + idx)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(c1 + idx + 4))))) +
                  float(b1[g]) * xsum;
        }
    }
    const float r0 = simd_sum(a0), r1 = simd_sum(a1);
    if (lane == 0) {
        arena[y_off + 0] = r0;
        arena[y_off + 1] = r1;
    }
}

// 2-row-per-simdgroup fused M=1 SwiGLU GEMV: 8 elems/lane, bitshift group idx.
kernel void co_gemv_q8_swiglu_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                 constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 2;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;

    const device uchar *gc0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *gc1 = wbuf + p.w + ulong(base_row + 1) * p.n;
    const device half *gs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *gs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 1) * groups_per_row;
    const device half *gb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *gb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 1) * groups_per_row;

    const device uchar *uc0 = wbuf + p.w2 + ulong(base_row + 0) * p.n;
    const device uchar *uc1 = wbuf + p.w2 + ulong(base_row + 1) * p.n;
    const device half *us0 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(base_row + 0) * groups_per_row;
    const device half *us1 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(base_row + 1) * groups_per_row;
    const device half *ub0 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(base_row + 0) * groups_per_row;
    const device half *ub1 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(base_row + 1) * groups_per_row;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 xv0 = *(reinterpret_cast<const device float4 *>(x + idx));
            const float4 xv1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
            g0 += float(gs0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(gc0 + idx)))) +
                                    dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(gc0 + idx + 4))))) +
                  float(gb0[g]) * xsum;
            g1 += float(gs1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(gc1 + idx)))) +
                                    dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(gc1 + idx + 4))))) +
                  float(gb1[g]) * xsum;
            u0 += float(us0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(uc0 + idx)))) +
                                    dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(uc0 + idx + 4))))) +
                  float(ub0[g]) * xsum;
            u1 += float(us1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device uchar4 *>(uc1 + idx)))) +
                                    dot(xv1, float4(*(reinterpret_cast<const device uchar4 *>(uc1 + idx + 4))))) +
                  float(ub1[g]) * xsum;
        }
    }
    const float fg0 = simd_sum(g0), fg1 = simd_sum(g1);
    const float fu0 = simd_sum(u0), fu1 = simd_sum(u1);
    if (lane == 0) {
        arena[p.y + base_row + 0] = co_silu(fg0) * fu0;
        arena[p.y + base_row + 1] = co_silu(fg1) * fu1;
    }
}

// Fused M=1 decoder SwiGLU Q8 GEMV: loads x once in registers across 128-element chunks for both gate and up!
kernel void co_gemv_q8_swiglu(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.m) return;
    const uint groups_per_row = p.n / p.group_size;
    const device uchar *gc = wbuf + p.w + ulong(row) * p.n;
    const device half *gs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *gb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device uchar *uc = wbuf + p.w2 + ulong(row) * p.n;
    const device half *us = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(row) * groups_per_row;
    const device half *ub = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(row) * groups_per_row;
    const device float *x = arena + p.x;

    float sg = 0.0f, su = 0.0f;
    for (uint k = 0; k < p.n; k += 128) {
        const uint idx = k + lane * 4;
        if (idx < p.n) {
            const uint g = idx / p.group_size;
            const float4 xv = *(reinterpret_cast<const device float4 *>(x + idx));
            const float4 gw = float4(*(reinterpret_cast<const device uchar4 *>(gc + idx))) * float(gs[g]) + float(gb[g]);
            const float4 uw = float4(*(reinterpret_cast<const device uchar4 *>(uc + idx))) * float(us[g]) + float(ub[g]);
            sg += dot(xv, gw);
            su += dot(xv, uw);
        }
    }
    const float fg = simd_sum(sg);
    const float fu = simd_sum(su);
    if (lane == 0) arena[p.y + row] = co_silu(fg) * fu;
}

// Decoder causal GQA self-attention (L=1 step at position `pos`, D=128):
//   - Q at arena + p.x [heads * 128]
//   - K at arena + p.z [kv_heads * 128]
//   - V at arena + p.v [kv_heads * 128]
//   - K_cache at p.w2 (word offset in arena!), V_cache at p.s2 (word offset in arena!)
//   - Q_norm at wbuf + p.bias, K_norm at wbuf + p.w
//   - Output at arena + p.y [heads * 128]
// Dispatch: p.heads * 32 threads (1 simdgroup per Q head; first kv_heads simdgroups also store normed+rotated K/V to cache!).
// Stage 1: normalize + rotate Q & K and write K/V into cache -> dispatch separately OR two lightweight kernels so cache is visible to all Q heads sharing KV head!
// Keeping cache write in `co_dec_kv_prep` (1 launch for Q/K norm+RoPE + K/V store) + `co_dec_self_attn` guarantees clean visibility across simdgroups sharing KV heads.
kernel void co_dec_kv_prep(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                           constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // group.x in 0 .. (p.heads + p.kv_heads - 1)
    const uint sg = group.x;
    const uint half_d = p.dim / 2; // 64
    const uint pos = (p.flags & CO_INDIRECT_TOK)
        ? reinterpret_cast<const device uint *>(arena + p.zs)[0]
        : p.pos;
    const float fpos = float(pos);

    if (sg < p.heads) {
        const uint h = sg;
        device float *qv = arena + p.x + h * p.dim;
        float ss = 0;
        for (uint i = lane; i < half_d; i += 32) {
            const float a = qv[i], b = qv[i + half_d];
            ss += a * a + b * b;
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        for (uint i = lane; i < half_d; i += 32) {
            const float a = (qv[i] * inv) * qw[i];
            const float b = (qv[i + half_d] * inv) * qw[i + half_d];
            const float inv_freq = powr(p.theta, -float(2 * i) / float(p.dim));
            float cs; const float sn = sincos(fpos * inv_freq, cs);
            qv[i] = a * cs - b * sn;
            qv[i + half_d] = b * cs + a * sn;
        }
    } else if (sg < p.heads + p.kv_heads) {
        const uint kvh = sg - p.heads;
        const uint kv_stride = p.kv_heads * p.dim;
        const device float *kin = arena + p.z + kvh * p.dim;
        const device float *vin = arena + p.v + kvh * p.dim;
        device float *kout = arena + uint(p.w2) + ulong(pos) * kv_stride + kvh * p.dim;
        device float *vout = arena + uint(p.s2) + ulong(pos) * kv_stride + kvh * p.dim;
        float ss = 0;
        for (uint i = lane; i < half_d; i += 32) {
            const float a = kin[i], b = kin[i + half_d];
            ss += a * a + b * b;
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        for (uint i = lane; i < half_d; i += 32) {
            const float a = (kin[i] * inv) * kw[i];
            const float b = (kin[i + half_d] * inv) * kw[i + half_d];
            const float inv_freq = powr(p.theta, -float(2 * i) / float(p.dim));
            float cs; const float sn = sincos(fpos * inv_freq, cs);
            kout[i] = a * cs - b * sn;
            kout[i + half_d] = b * cs + a * sn;
            vout[i] = vin[i];
            vout[i + half_d] = vin[i + half_d];
        }
    }
}

// Decoder single-query flash attention (works for BOTH causal GQA self-attn AND bidirectional cross-attn!):
//   - Q at arena + p.x [heads * dim]
//   - K cache at arena + p.z [keys, kv_heads * dim] (stride p.zs)
//   - V cache at arena + p.v [keys, kv_heads * dim] (stride p.vs)
//   - Output at arena + p.y [heads * dim]
//   - Number of keys = p.rows (or `pos_buf[0] + 1` if CO_INDIRECT_TOK!)
//   - Optional q_norm before attention if CO_BIAS is set (wbuf + p.bias)!
// Dispatch: `p.heads` simdgroups (1 simdgroup per Q head; 4 elems per lane for D=128).
kernel void co_dec_attn(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                        constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint h = id / 32;
    if (h >= p.heads) return;
    const uint gqa = p.heads / p.kv_heads;
    const uint kvh = h / gqa;
    const uint nkeys = (p.flags & CO_INDIRECT_TOK)
        ? (reinterpret_cast<const device uint *>(arena + p.pos)[0] + 1)
        : p.rows;

    // 4 elements per lane cover D=128 (`lane * 4 .. lane * 4 + 3`, e = 0..3).
    const device float *qp = arena + p.x + h * p.dim;
    float q_r[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint base_d = lane * 4;
    if (p.flags & CO_BIAS) {
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float ss = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            q_r[e] = (base_d + e < p.dim) ? qp[base_d + e] : 0.0f;
            ss += q_r[e] * q_r[e];
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
        #pragma unroll
        for (uint e = 0; e < 4; ++e) if (base_d + e < p.dim) q_r[e] = (q_r[e] * inv) * qw[base_d + e];
    } else {
        #pragma unroll
        for (uint e = 0; e < 4; ++e) q_r[e] = (base_d + e < p.dim) ? qp[base_d + e] : 0.0f;
    }

    const device float *kc_base = arena + p.z + kvh * p.dim;
    const device float *vc_base = arena + p.v + kvh * p.dim;
    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint s = 0; s < nkeys; ++s) {
        const device float *ks = kc_base + ulong(s) * p.zs;
        float partial = 0.0f;
        if (base_d + 3 < p.dim) {
            const float4 kv = *(reinterpret_cast<const device float4 *>(ks + base_d));
            partial = q_r[0] * kv.x + q_r[1] * kv.y + q_r[2] * kv.z + q_r[3] * kv.w;
        }
        const float score = simd_sum(partial) * p.scale;
        const float m_new = max(m_val, score);
        const float alpha = (l_val == 0.0f) ? 0.0f : exp(m_val - m_new);
        const float prob = exp(score - m_new);
        l_val = l_val * alpha + prob;
        m_val = m_new;

        const device float *vs = vc_base + ulong(s) * p.vs;
        if (base_d + 3 < p.dim) {
            const float4 vv = *(reinterpret_cast<const device float4 *>(vs + base_d));
            acc[0] = acc[0] * alpha + prob * vv.x;
            acc[1] = acc[1] * alpha + prob * vv.y;
            acc[2] = acc[2] * alpha + prob * vv.z;
            acc[3] = acc[3] * alpha + prob * vv.w;
        }
    }
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device float *out = arena + p.y + h * p.dim;
    if (base_d + 3 < p.dim) {
        *(reinterpret_cast<device float4 *>(out + base_d)) = float4(acc[0], acc[1], acc[2], acc[3]) * inv_l;
    }
}

// Helper for 4-simdgroup online-softmax pass over key range [k0, k1) in decoder attention.
// Requires p.dim <= 128, TG size 128 (4 simdgroups), 2,080 B TG SRAM (iOS Apple7+ safe).
inline void co_dec_attn_sg_pass(const device uchar *wbuf, device float *arena, constant CK &p,
                                uint h, uint kvh, uint k0, uint k1, uint sg, uint lane,
                                threadgroup float *tg_m, threadgroup float *tg_l,
                                threadgroup float (&tg_acc)[4][128]) {
    const device float *qp = arena + p.x + h * p.dim;
    float q_r[4];
    const uint base_d = lane * 4;
    if (p.flags & CO_BIAS) {
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float ss = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            q_r[e] = (base_d + e < p.dim) ? qp[base_d + e] : 0.0f;
            ss += q_r[e] * q_r[e];
        }
        const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
        #pragma unroll
        for (uint e = 0; e < 4; ++e) if (base_d + e < p.dim) q_r[e] = (q_r[e] * inv) * qw[base_d + e];
    } else {
        #pragma unroll
        for (uint e = 0; e < 4; ++e) q_r[e] = (base_d + e < p.dim) ? qp[base_d + e] : 0.0f;
    }

    const device float *kc_base = arena + p.z + kvh * p.dim;
    const device float *vc_base = arena + p.v + kvh * p.dim;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint s = k0 + sg; s < k1; s += 4) {
        const device float *ks = kc_base + ulong(s) * p.zs;
        float partial = 0.0f;
        if (base_d + 3 < p.dim) {
            const float4 kv = *(reinterpret_cast<const device float4 *>(ks + base_d));
            partial = q_r[0] * kv.x + q_r[1] * kv.y + q_r[2] * kv.z + q_r[3] * kv.w;
        }
        const float score = simd_sum(partial) * p.scale;
        const float m_new = max(m_val, score);
        const float alpha = (l_val == 0.0f) ? 0.0f : exp(m_val - m_new);
        const float prob = exp(score - m_new);
        l_val = l_val * alpha + prob;
        m_val = m_new;

        const device float *vs = vc_base + ulong(s) * p.vs;
        if (base_d + 3 < p.dim) {
            const float4 vv = *(reinterpret_cast<const device float4 *>(vs + base_d));
            acc[0] = acc[0] * alpha + prob * vv.x;
            acc[1] = acc[1] * alpha + prob * vv.y;
            acc[2] = acc[2] * alpha + prob * vv.z;
            acc[3] = acc[3] * alpha + prob * vv.w;
        }
    }
    if (lane == 0) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
    if (base_d + 3 < 128u) {
        *(reinterpret_cast<threadgroup float4 *>(tg_acc[sg] + base_d)) = float4(acc[0], acc[1], acc[2], acc[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 4-simdgroup decoder attention (`p.heads` TGs of 128 threads, 2,080 B TG SRAM): 4x key parallelism for short sequences.
kernel void co_dec_attn_4sg(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                            constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][128];
    const uint h = group.x;
    const uint kvh = h / (p.heads / p.kv_heads);
    co_dec_attn_sg_pass(wbuf, arena, p, h, kvh, 0, p.rows, sg, lane, tg_m, tg_l, tg_acc);

    if (tid < p.dim) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) if (tg_l[k] > 0.0f) m_tot = max(m_tot, tg_m[k]);
        float l_tot = 0.0f;
        float out_val = 0.0f;
        if (m_tot > -INFINITY) {
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (tg_l[k] > 0.0f) {
                    const float w = exp(tg_m[k] - m_tot);
                    l_tot += tg_l[k] * w;
                    out_val += tg_acc[k][tid] * w;
                }
            }
        }
        arena[p.y + h * p.dim + tid] = (l_tot > 0.0f) ? (out_val / l_tot) : 0.0f;
    }
}

// Split-K FlashDecoding stage 1 (`p.heads * p.pos` TGs of 128 threads, `p.pos` = S splits):
// writes partial (acc[128], m, l) into `arena + p.y + (h * S + sp) * 130`.
kernel void co_dec_attn_split(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][128];
    const uint splits = p.pos;
    const uint h = group.x / splits;
    const uint sp = group.x % splits;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint chunk = (p.rows + splits - 1) / splits;
    const uint k0 = min(p.rows, sp * chunk);
    const uint k1 = min(p.rows, k0 + chunk);
    co_dec_attn_sg_pass(wbuf, arena, p, h, kvh, k0, k1, sg, lane, tg_m, tg_l, tg_acc);

    if (tid < p.dim || tid == 0) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) if (tg_l[k] > 0.0f) m_tot = max(m_tot, tg_m[k]);
        float l_tot = 0.0f;
        float out_val = 0.0f;
        if (m_tot > -INFINITY) {
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (tg_l[k] > 0.0f) {
                    const float w = exp(tg_m[k] - m_tot);
                    l_tot += tg_l[k] * w;
                    if (tid < p.dim) out_val += tg_acc[k][tid] * w;
                }
            }
        }
        device float *part = arena + p.y + ulong(h * splits + sp) * 130;
        if (tid < p.dim) part[tid] = out_val;
        if (tid == 0) { part[128] = m_tot; part[129] = l_tot; }
    }
}

// Split-K FlashDecoding stage 2 (`p.heads` TGs of 128 threads): merges `p.pos` splits -> `arena + p.y`.
kernel void co_dec_attn_reduce(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint h = group.x;
    if (tid >= p.dim) return;
    const uint splits = p.pos;
    const device float *part = arena + p.x + ulong(h * splits) * 130;
    float m_tot = -INFINITY;
    for (uint sp = 0; sp < splits; ++sp) {
        const float l_s = part[sp * 130 + 129];
        if (l_s > 0.0f) m_tot = max(m_tot, part[sp * 130 + 128]);
    }
    float l_tot = 0.0f;
    float out_val = 0.0f;
    if (m_tot > -INFINITY) {
        for (uint sp = 0; sp < splits; ++sp) {
            const float l_s = part[sp * 130 + 129];
            if (l_s > 0.0f) {
                const float w = exp(part[sp * 130 + 128] - m_tot);
                l_tot += l_s * w;
                out_val += part[sp * 130 + tid] * w;
            }
        }
    }
    arena[p.y + h * p.dim + tid] = (l_tot > 0.0f) ? (out_val / l_tot) : 0.0f;
}

// Single-threadgroup argmax over p.n floats at arena + p.x, writes u32 token ID to arena_u32[p.y].
// 256 threads (8 simdgroups), TG memory <= 128 B! Also increments pos at p.z if CO_INDIRECT_TOK.
kernel void co_argmax(device float *arena [[buffer(0)]], constant CK &p [[buffer(8)]],
                      uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    const device float *logits = arena + p.x;
    float best_v = -INFINITY;
    uint best_i = 0;
    for (uint i = tid; i < p.n; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    const float s_max = simd_max(best_v);
    // Tie-break smallest index via ballot
    const uint candidate = (best_v == s_max) ? best_i : 0xFFFFFFFFu;
    const uint s_min_i = simd_min(candidate);
    if (lane == 0) {
        sg_val[simd] = s_max;
        sg_idx[simd] = s_min_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float final_v = sg_val[0];
        uint final_i = sg_idx[0];
        for (uint k = 1; k < 8; ++k) {
            if (sg_val[k] > final_v || (sg_val[k] == final_v && sg_idx[k] < final_i)) {
                final_v = sg_val[k];
                final_i = sg_idx[k];
            }
        }
        reinterpret_cast<device uint *>(arena + p.y)[0] = final_i;
        if (p.flags & CO_INDIRECT_TOK) {
            reinterpret_cast<device uint *>(arena + p.z)[0] += 1;
        }
    }
}

// ---- Stage 2: Fused RMSNorm GEMVs, half KV cache, single-pass attention, prompt batch & indirect EOS ----

struct COArgmaxPair {
    float val;
    uint idx;
};

inline float co_q8_dot8(const device uchar *c, const device half *s, const device half *b,
                        uint idx, uint g, float4 xv0, float4 xv1, float xsum) {
    const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx)));
    const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 4)));
    return float(s[g]) * (dot(xv0, w0) + dot(xv1, w1)) + float(b[g]) * xsum;
}

inline float co_q8_dot16(const device uchar *c, const device half *s, const device half *b,
                         uint idx, uint g, float4 xv0, float4 xv1, float4 xv2, float4 xv3, float xsum) {
    const float d = dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 0))))
                  + dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 4))))
                  + dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 8))))
                  + dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c + idx + 12))));
    return float(s[g]) * d + float(b[g]) * xsum;
}

inline void co_norm_rope_head(const device float *src, const device float *nw, const device float2 *cs,
                              uint dim, float eps, uint lane, thread float (&lo)[2], thread float (&hi)[2]) {
    const uint half_d = dim / 2;
    float ss = 0.0f;
    for (uint i = lane; i < half_d; i += 32) {
        const float a = src[i], b = src[i + half_d];
        ss += a * a + b * b;
    }
    const float inv = rsqrt(simd_sum(ss) / float(dim) + eps);
    for (uint j = 0, i = lane; i < half_d; i += 32, ++j) {
        const float a = (src[i] * inv) * nw[i];
        const float b = (src[i + half_d] * inv) * nw[i + half_d];
        const float2 c = cs[i];
        lo[j] = a * c.x - b * c.y;
        hi[j] = b * c.x + a * c.y;
    }
}

// Cross-KV: per-head RMSNorm on K + pack K and V from [T, dh] float -> half [H][T_stride][D].
// Grid: p.rows TGs of p.heads * 32 threads (0 B TG SRAM, Apple7+ safe).
kernel void co_cross_kv_norm_transpose(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint h = sg;
    if (t >= p.rows || h >= p.heads) return;
    const device float *kin = arena + p.x + ulong(t) * p.xs + h * p.dim;
    const device float *vin = arena + p.z + ulong(t) * p.zs + h * p.dim;
    const device float *kw = reinterpret_cast<const device float *>(wbuf + p.bias);
    float ss = 0.0f;
    for (uint d = lane * 4; d < p.dim; d += 128) {
        const float4 kv = *(reinterpret_cast<const device float4 *>(kin + d));
        ss += dot(kv, kv);
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    device half *kout = reinterpret_cast<device half *>(arena + p.y) + (ulong(h) * p.ys + t) * p.dim;
    device half *vout = reinterpret_cast<device half *>(arena + p.v) + (ulong(h) * p.ys + t) * p.dim;
    for (uint d = lane * 4; d < p.dim; d += 128) {
        const float4 kv = *(reinterpret_cast<const device float4 *>(kin + d));
        const float4 vv = *(reinterpret_cast<const device float4 *>(vin + d));
        const float4 wv(kw[d], kw[d + 1], kw[d + 2], kw[d + 3]);
        *(reinterpret_cast<device half4 *>(kout + d)) = half4(kv * inv * wv);
        *(reinterpret_cast<device half4 *>(vout + d)) = half4(vv);
    }
}

// 2-row/simdgroup M=1 Q8 GEMV with fused RMSNorm (16 elems/lane, norm weight at wbuf + p.bias).
kernel void co_gemv_q8_norm_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 2;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const bool has_r1 = (base_row + 1 < p.m);

    const device uchar *c0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(has_r1 ? (base_row + 1) : base_row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f, ss = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 rx0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 rx1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 rx2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 rx3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            ss += dot(rx0, rx0) + dot(rx1, rx1) + dot(rx2, rx2) + dot(rx3, rx3);
            const float4 xv0 = rx0 * float4(nw[idx + 0], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 xv1 = rx1 * float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            const float4 xv2 = rx2 * float4(nw[idx + 8], nw[idx + 9], nw[idx + 10], nw[idx + 11]);
            const float4 xv3 = rx3 * float4(nw[idx + 12], nw[idx + 13], nw[idx + 14], nw[idx + 15]);
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            a0 += co_q8_dot16(c0, s0, b0, idx, g, xv0, xv1, xv2, xv3, xsum);
            a1 += co_q8_dot16(c1, s1, b1, idx, g, xv0, xv1, xv2, xv3, xsum);
        }
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    const float r0 = simd_sum(a0) * inv;
    const float r1 = simd_sum(a1) * inv;
    if (lane == 0) {
        arena[p.y + base_row + 0] = r0;
        if (has_r1) arena[p.y + base_row + 1] = r1;
    }
}

// Fused M=1 decoder Q/K/V projection + RMSNorm (16 elems/lane, norm weight at wbuf + p.bias, 2 rows/simdgroup).
kernel void co_dec_qkv_norm_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_id = id / 32;
    const uint sg_q = p.m / 2;
    const uint sg_k = p.m2 / 2;
    const uint sg_v = p.m3 / 2;
    if (sg_id >= sg_q + sg_k + sg_v) return;

    ulong w_off, s_off, b_off;
    uint y_off, row;
    if (sg_id < sg_q) {
        row = sg_id * 2;
        w_off = p.w; s_off = p.s; b_off = p.b; y_off = p.y + row;
    } else if (sg_id < sg_q + sg_k) {
        row = (sg_id - sg_q) * 2;
        w_off = p.w2; s_off = p.s2; b_off = p.b2; y_off = p.y2 + row;
    } else {
        row = (sg_id - sg_q - sg_k) * 2;
        w_off = p.w3; s_off = p.s3; b_off = p.b3; y_off = p.y3 + row;
    }

    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device uchar *c0 = wbuf + w_off + ulong(row + 0) * p.n;
    const device uchar *c1 = wbuf + w_off + ulong(row + 1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 1) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f, ss = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 rx0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 rx1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 rx2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 rx3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            ss += dot(rx0, rx0) + dot(rx1, rx1) + dot(rx2, rx2) + dot(rx3, rx3);
            const float4 xv0 = rx0 * float4(nw[idx + 0], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 xv1 = rx1 * float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            const float4 xv2 = rx2 * float4(nw[idx + 8], nw[idx + 9], nw[idx + 10], nw[idx + 11]);
            const float4 xv3 = rx3 * float4(nw[idx + 12], nw[idx + 13], nw[idx + 14], nw[idx + 15]);
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            a0 += co_q8_dot16(c0, s0, b0, idx, g, xv0, xv1, xv2, xv3, xsum);
            a1 += co_q8_dot16(c1, s1, b1, idx, g, xv0, xv1, xv2, xv3, xsum);
        }
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    const float r0 = simd_sum(a0) * inv;
    const float r1 = simd_sum(a1) * inv;
    if (lane == 0) {
        arena[y_off + 0] = r0;
        arena[y_off + 1] = r1;
    }
}

// 1-row/simdgroup fused M=1 SwiGLU Q8 GEMV with fused RMSNorm (16 elems/lane, 0 B TG SRAM, Apple7+ safe).
kernel void co_gemv_q8_swiglu_norm_1r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device uchar *gc = wbuf + p.w + ulong(row) * p.n;
    const device half *gs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *gb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device uchar *uc = wbuf + p.w2 + ulong(row) * p.n;
    const device half *us = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(row) * groups_per_row;
    const device half *ub = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(row) * groups_per_row;

    float g0 = 0.0f, u0 = 0.0f, ss = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 rx0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 rx1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 rx2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 rx3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            ss += dot(rx0, rx0) + dot(rx1, rx1) + dot(rx2, rx2) + dot(rx3, rx3);
            const float4 xv0 = rx0 * float4(nw[idx + 0], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 xv1 = rx1 * float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            const float4 xv2 = rx2 * float4(nw[idx + 8], nw[idx + 9], nw[idx + 10], nw[idx + 11]);
            const float4 xv3 = rx3 * float4(nw[idx + 12], nw[idx + 13], nw[idx + 14], nw[idx + 15]);
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            g0 += co_q8_dot16(gc, gs, gb, idx, g, xv0, xv1, xv2, xv3, xsum);
            u0 += co_q8_dot16(uc, us, ub, idx, g, xv0, xv1, xv2, xv3, xsum);
        }
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    const float fg = simd_sum(g0) * inv;
    const float fu = simd_sum(u0) * inv;
    if (lane == 0) arena[p.y + row] = co_silu(fg) * fu;
}

// 2-row/simdgroup fused M=1 SwiGLU Q8 GEMV with fused RMSNorm (16 elems/lane, norm weight at wbuf + p.bias).
kernel void co_gemv_q8_swiglu_norm_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 2;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const bool has_r1 = (base_row + 1 < p.m);

    const device uchar *gc0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *gc1 = wbuf + p.w + ulong(has_r1 ? (base_row + 1) : base_row) * p.n;
    const device half *gs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *gs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;
    const device half *gb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *gb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;

    const device uchar *uc0 = wbuf + p.w2 + ulong(base_row + 0) * p.n;
    const device uchar *uc1 = wbuf + p.w2 + ulong(has_r1 ? (base_row + 1) : base_row) * p.n;
    const device half *us0 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(base_row + 0) * groups_per_row;
    const device half *us1 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;
    const device half *ub0 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(base_row + 0) * groups_per_row;
    const device half *ub1 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(has_r1 ? (base_row + 1) : base_row) * groups_per_row;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f, ss = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 rx0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 rx1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 rx2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 rx3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            ss += dot(rx0, rx0) + dot(rx1, rx1) + dot(rx2, rx2) + dot(rx3, rx3);
            const float4 xv0 = rx0 * float4(nw[idx + 0], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 xv1 = rx1 * float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            const float4 xv2 = rx2 * float4(nw[idx + 8], nw[idx + 9], nw[idx + 10], nw[idx + 11]);
            const float4 xv3 = rx3 * float4(nw[idx + 12], nw[idx + 13], nw[idx + 14], nw[idx + 15]);
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            g0 += co_q8_dot16(gc0, gs0, gb0, idx, g, xv0, xv1, xv2, xv3, xsum);
            u0 += co_q8_dot16(uc0, us0, ub0, idx, g, xv0, xv1, xv2, xv3, xsum);
            g1 += co_q8_dot16(gc1, gs1, gb1, idx, g, xv0, xv1, xv2, xv3, xsum);
            u1 += co_q8_dot16(uc1, us1, ub1, idx, g, xv0, xv1, xv2, xv3, xsum);
        }
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.n) + p.eps);
    const float fg0 = simd_sum(g0) * inv, fg1 = simd_sum(g1) * inv;
    const float fu0 = simd_sum(u0) * inv, fu1 = simd_sum(u1) * inv;
    if (lane == 0) {
        arena[p.y + base_row + 0] = co_silu(fg0) * fu0;
        if (has_r1) arena[p.y + base_row + 1] = co_silu(fg1) * fu1;
    }
}

// Fused LM head Q8 GEMV + final RMSNorm + TG argmax reduction:
// 8 simdgroups/TG (256 threads), 4 rows/sg = 32 rows/TG, 64 B TG SRAM (Apple7+ safe).
// Writes COArgmaxPair[tg] to arena + p.y.
kernel void co_dec_lm_head_argmax_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];

    const uint base_row = (tg * 8 + sg) * 4;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);

    const device uchar *c[4];
    const device half *s[4], *b[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const uint row = min(base_row + r, p.m - 1u);
        c[r] = wbuf + p.w + ulong(row) * p.n;
        s[r] = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
        b[r] = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = 0; k < p.n; k += 512) {
        const uint idx = k + lane * 16;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float4 rx0 = *(reinterpret_cast<const device float4 *>(x + idx + 0));
            const float4 rx1 = *(reinterpret_cast<const device float4 *>(x + idx + 4));
            const float4 rx2 = *(reinterpret_cast<const device float4 *>(x + idx + 8));
            const float4 rx3 = *(reinterpret_cast<const device float4 *>(x + idx + 12));
            const float4 xv0 = rx0 * float4(nw[idx + 0], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 xv1 = rx1 * float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            const float4 xv2 = rx2 * float4(nw[idx + 8], nw[idx + 9], nw[idx + 10], nw[idx + 11]);
            const float4 xv3 = rx3 * float4(nw[idx + 12], nw[idx + 13], nw[idx + 14], nw[idx + 15]);
            const float4 xs = xv0 + xv1 + xv2 + xv3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;
            a0 += co_q8_dot16(c[0], s[0], b[0], idx, g, xv0, xv1, xv2, xv3, xsum);
            a1 += co_q8_dot16(c[1], s[1], b[1], idx, g, xv0, xv1, xv2, xv3, xsum);
            a2 += co_q8_dot16(c[2], s[2], b[2], idx, g, xv0, xv1, xv2, xv3, xsum);
            a3 += co_q8_dot16(c[3], s[3], b[3], idx, g, xv0, xv1, xv2, xv3, xsum);
        }
    }
    const float v0 = (base_row + 0 < p.m) ? simd_sum(a0) : -INFINITY;
    const float v1 = (base_row + 1 < p.m) ? simd_sum(a1) : -INFINITY;
    const float v2 = (base_row + 2 < p.m) ? simd_sum(a2) : -INFINITY;
    const float v3 = (base_row + 3 < p.m) ? simd_sum(a3) : -INFINITY;

    if (lane == 0) {
        float bv = v0;
        uint bi = base_row + 0;
        if (v1 > bv) { bv = v1; bi = base_row + 1; }
        if (v2 > bv) { bv = v2; bi = base_row + 2; }
        if (v3 > bv) { bv = v3; bi = base_row + 3; }
        tg_val[sg] = bv;
        tg_idx[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fb = tg_val[0];
        uint fi = tg_idx[0];
        #pragma unroll
        for (uint g = 1; g < 8; ++g) {
            if (tg_val[g] > fb || (tg_val[g] == fb && tg_idx[g] < fi)) {
                fb = tg_val[g];
                fi = tg_idx[g];
            }
        }
        reinterpret_cast<device COArgmaxPair *>(arena + p.y)[tg] = { fb, fi };
    }
}

// Single-TG final argmax + EOS/max_len check + indirect-arg zeroing + next embedding lookup.
// buffer(0)=wbuf, buffer(1)=arena, buffer(2)=ctrl (holds indirect_args at 0, st at p.z, tokens at p.y).
// 256 threads (72 B TG SRAM, Apple7+ safe).
// p.x=LOGITS_PARTIALS (arena), p.y=TOKENS_OUT (ctrl), p.z=DEC_STATE (ctrl), p.v=X (arena), p.n=dh, p.m=num_pairs, p.rows=num_indirect, p.dim=vocab_size.
kernel void co_dec_next(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                        device uint *ctrl [[buffer(2)]], constant CK &p [[buffer(8)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup uint bi[8];
    threadgroup uint s_next, s_finished;

    const device COArgmaxPair *pairs = reinterpret_cast<const device COArgmaxPair *>(arena + p.x);
    device uint *tokens = ctrl + p.y;
    device uint *st = ctrl + p.z;
    device uint *indirect_args = ctrl;

    float best = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint i = tid; i < p.m; i += 256) {
        const COArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) {
            best = ap.val;
            idx = ap.idx;
        }
    }
    const float smax = simd_max(best);
    const uint cand = (best == smax) ? idx : 0xFFFFFFFFu;
    const uint smin = simd_min(cand);
    if (lane == 0) { bv[sg] = smax; bi[sg] = smin; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fb = bv[0];
        uint fi = bi[0];
        #pragma unroll
        for (uint g = 1; g < 8; ++g) {
            if (bv[g] > fb || (bv[g] == fb && bi[g] < fi)) {
                fb = bv[g];
                fi = bi[g];
            }
        }
        const uint pos = st[0];
        const uint max_len = st[2];
        const uint eos = st[3];
        tokens[pos + 1] = fi;
        st[5] = pos + 2;
        s_next = fi;
        s_finished = (fi == eos || pos + 2 >= max_len || fi >= p.dim) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_finished != 0u) {
        if (tid == 0) st[1] = 1u;
        if (tid < p.rows) {
            indirect_args[tid * 3 + 0] = 0u;
            indirect_args[tid * 3 + 1] = 0u;
            indirect_args[tid * 3 + 2] = 0u;
        }
        return;
    }

    const uint next_tok = s_next;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *codes = wbuf + p.w + ulong(next_tok) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(next_tok) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(next_tok) * groups_per_row;
    device float *xout = arena + p.v;
    if (((p.n & 3u) | (p.v & 3u) | (p.w & 3u)) == 0u) {
        const device uchar4 *c4 = reinterpret_cast<const device uchar4 *>(codes);
        device float4 *x4 = reinterpret_cast<device float4 *>(xout);
        const uint n4 = p.n >> 2u;
        for (uint i = tid; i < n4; i += 256u) {
            const uint grp = (i << 2u) >> gshift;
            x4[i] = float(scales[grp]) * float4(c4[i]) + float(biases[grp]);
        }
    } else {
        for (uint i = tid; i < p.n; i += 256) {
            const uint grp = i / p.group_size;
            xout[i] = float(scales[grp]) * float(codes[i]) + float(biases[grp]);
        }
    }
    if (tid == 0) {
        st[0] = st[0] + 1u;
        st[4] = next_tok;
    }
}

// ---- Batched prompt (M <= 8) Q8 GEMVs & prep -------------------------------

kernel void co_gemv_q8_batch(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                             constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.m) return;
    const uint nrows = min(p.rows, 8u);
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *c0 = wbuf + p.w + ulong(row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const bool do_norm = (p.flags & CO_NORM) != 0u;

    float acc[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float sc = float(s0[g]), bi = float(b0[g]);
            const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx)));
            const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4)));
            float4 nw0 = float4(1.0f), nw1 = float4(1.0f);
            if (do_norm) {
                nw0 = float4(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
                nw1 = float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            }
            for (uint r = 0; r < nrows; ++r) {
                const device float *xr = arena + p.x + ulong(r) * p.n;
                float4 xv0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                float4 xv1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4));
                if (do_norm) {
                    ss[r] += dot(xv0, xv0) + dot(xv1, xv1);
                    xv0 *= nw0;
                    xv1 *= nw1;
                }
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                acc[r] += sc * (dot(xv0, w0) + dot(xv1, w1)) + bi * xsum;
            }
        }
    }
    for (uint r = 0; r < nrows; ++r) {
        float val = simd_sum(acc[r]);
        if (do_norm) val *= rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        if (lane == 0) {
            if (p.flags & CO_ADD) arena[p.y + ulong(r) * p.m + row] += val;
            else arena[p.y + ulong(r) * p.m + row] = val;
        }
    }
}

kernel void co_dec_qkv_norm_batch_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_id = id / 32;
    if (sg_id >= p.m + p.m2 + p.m3) return;
    const uint nrows = min(p.rows, 8u);

    ulong w_off, s_off, b_off;
    uint y_base, y_stride, row;
    if (sg_id < p.m) {
        row = sg_id; w_off = p.w; s_off = p.s; b_off = p.b; y_base = p.y; y_stride = p.m;
    } else if (sg_id < p.m + p.m2) {
        row = sg_id - p.m; w_off = p.w2; s_off = p.s2; b_off = p.b2; y_base = p.y2; y_stride = p.m2;
    } else {
        row = sg_id - p.m - p.m2; w_off = p.w3; s_off = p.s3; b_off = p.b3; y_base = p.y3; y_stride = p.m3;
    }

    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *c0 = wbuf + w_off + ulong(row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);

    float acc[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float sc = float(s0[g]), bi = float(b0[g]);
            const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx)));
            const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4)));
            const float4 nw0(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 nw1(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            for (uint r = 0; r < nrows; ++r) {
                const device float *xr = arena + p.x + ulong(r) * p.n;
                const float4 rx0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                const float4 rx1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4));
                ss[r] += dot(rx0, rx0) + dot(rx1, rx1);
                const float4 xv0 = rx0 * nw0;
                const float4 xv1 = rx1 * nw1;
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                acc[r] += sc * (dot(xv0, w0) + dot(xv1, w1)) + bi * xsum;
            }
        }
    }
    for (uint r = 0; r < nrows; ++r) {
        const float val = simd_sum(acc[r]) * rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        if (lane == 0) arena[y_base + ulong(r) * y_stride + row] = val;
    }
}

kernel void co_gemv_q8_swiglu_norm_batch(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.m) return;
    const uint nrows = min(p.rows, 8u);
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *gc = wbuf + p.w + ulong(row) * p.n;
    const device half *gs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *gb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device uchar *uc = wbuf + p.w2 + ulong(row) * p.n;
    const device half *us = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(row) * groups_per_row;
    const device half *ub = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);

    float ag[8] = {0}, au[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256) {
        const uint idx = k + lane * 8;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float gsc = float(gs[g]), gbi = float(gb[g]);
            const float usc = float(us[g]), ubi = float(ub[g]);
            const float4 gw0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(gc + idx)));
            const float4 gw1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(gc + idx + 4)));
            const float4 uw0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(uc + idx)));
            const float4 uw1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(uc + idx + 4)));
            const float4 nw0(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 nw1(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            for (uint r = 0; r < nrows; ++r) {
                const device float *xr = arena + p.x + ulong(r) * p.n;
                const float4 rx0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                const float4 rx1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4));
                ss[r] += dot(rx0, rx0) + dot(rx1, rx1);
                const float4 xv0 = rx0 * nw0;
                const float4 xv1 = rx1 * nw1;
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                ag[r] += gsc * (dot(xv0, gw0) + dot(xv1, gw1)) + gbi * xsum;
                au[r] += usc * (dot(xv0, uw0) + dot(xv1, uw1)) + ubi * xsum;
            }
        }
    }
    for (uint r = 0; r < nrows; ++r) {
        const float inv = rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        const float fg = simd_sum(ag[r]) * inv;
        const float fu = simd_sum(au[r]) * inv;
        if (lane == 0) arena[p.y + ulong(r) * p.m + row] = co_silu(fg) * fu;
    }
}

// Batched KV prep (prompt): Q/K norm + RoPE (from buffer(2) rope_cs), stores half K/V into [Hkv][max_steps][D].
// Grid: rows * (heads + kv_heads) simdgroups (32 lanes/sg).
kernel void co_dec_kv_prep_batch(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                 const device float2 *rope_cs [[buffer(2)]], constant CK &p [[buffer(8)]],
                                 uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_idx = id / 32;
    const uint per_row = p.heads + p.kv_heads;
    const uint row = sg_idx / per_row;
    const uint h_idx = sg_idx % per_row;
    if (row >= p.rows) return;
    const uint pos = p.pos + row;
    const uint half_d = p.dim / 2;
    const device float2 *cs = rope_cs + ulong(pos) * half_d;

    if (h_idx < p.heads) {
        device float *qv = arena + p.x + ulong(row) * p.xs + h_idx * p.dim;
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float lo[2], hi[2];
        co_norm_rope_head(qv, qw, cs, p.dim, p.eps, lane, lo, hi);
        for (uint j = 0, i = lane; i < half_d; i += 32, ++j) {
            qv[i] = lo[j];
            qv[i + half_d] = hi[j];
        }
    } else {
        const uint kvh = h_idx - p.heads;
        const device float *kin = arena + p.z + ulong(row) * p.zs + kvh * p.dim;
        const device float *vin = arena + p.v + ulong(row) * p.vs + kvh * p.dim;
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        float lo[2], hi[2];
        co_norm_rope_head(kin, kw, cs, p.dim, p.eps, lane, lo, hi);
        device half *kout = reinterpret_cast<device half *>(arena + uint(p.w2)) + (ulong(kvh) * p.ys + pos) * p.dim;
        device half *vout = reinterpret_cast<device half *>(arena + uint(p.s2)) + (ulong(kvh) * p.ys + pos) * p.dim;
        for (uint j = 0, i = lane; i < half_d; i += 32, ++j) {
            kout[i] = half(lo[j]);
            kout[i + half_d] = half(hi[j]);
            vout[i] = half(vin[i]);
            vout[i + half_d] = half(vin[i + half_d]);
        }
    }
}

// Shared online-softmax accumulation + local SG reduction helper over half head-first K/V [nkeys][dim] (`dim <= 128`).
template <uint NSG>
inline void co_attend_half_kv_reduce(threadgroup const float *q, const device half *K, const device half *V,
                                       uint nkeys, uint dim, float init_m, float init_l, float4 init_o,
                                       uint lane, uint sg, threadgroup float *red,
                                       thread float &out_m, thread float &out_l) {
    const uint base_d = lane * 4;
    const bool valid_d = (base_d + 3 < dim);
    const float4 qv = valid_d ? *(threadgroup const float4 *)(q + base_d) : float4(0.0f);
    float m = init_m;
    float l = init_l;
    float4 o = init_o;

    uint j0 = sg * 4;
    if (dim == 128u) {
        for (; j0 + 3 < nkeys; j0 += NSG * 4) {
            const float4 k0 = float4(*(reinterpret_cast<const device half4 *>(K + ulong(j0 + 0) * 128u + base_d)));
            const float4 k1 = float4(*(reinterpret_cast<const device half4 *>(K + ulong(j0 + 1) * 128u + base_d)));
            const float4 k2 = float4(*(reinterpret_cast<const device half4 *>(K + ulong(j0 + 2) * 128u + base_d)));
            const float4 k3 = float4(*(reinterpret_cast<const device half4 *>(K + ulong(j0 + 3) * 128u + base_d)));
            const half4 v0 = *(reinterpret_cast<const device half4 *>(V + ulong(j0 + 0) * 128u + base_d));
            const half4 v1 = *(reinterpret_cast<const device half4 *>(V + ulong(j0 + 1) * 128u + base_d));
            const half4 v2 = *(reinterpret_cast<const device half4 *>(V + ulong(j0 + 2) * 128u + base_d));
            const half4 v3 = *(reinterpret_cast<const device half4 *>(V + ulong(j0 + 3) * 128u + base_d));
            const float ss0 = simd_sum(dot(k0, qv));
            const float ss1 = simd_sum(dot(k1, qv));
            const float ss2 = simd_sum(dot(k2, qv));
            const float ss3 = simd_sum(dot(k3, qv));
            const float mn = max(m, max(max(ss0, ss1), max(ss2, ss3)));
            const float corr = (l > 0.0f) ? exp2(m - mn) : 0.0f;
            const float p0 = exp2(ss0 - mn), p1 = exp2(ss1 - mn), p2 = exp2(ss2 - mn), p3 = exp2(ss3 - mn);
            o = o * corr + p0 * float4(v0) + p1 * float4(v1) + p2 * float4(v2) + p3 * float4(v3);
            l = l * corr + p0 + p1 + p2 + p3;
            m = mn;
        }
    }
    for (; j0 < nkeys; j0 += NSG * 4) {
        float s[4];
        half4 v[4];
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            const uint j = j0 + u;
            if (j < nkeys && valid_d) {
                const float4 kv = float4(*(reinterpret_cast<const device half4 *>(K + ulong(j) * dim + base_d)));
                s[u] = dot(kv, qv);
                v[u] = *(reinterpret_cast<const device half4 *>(V + ulong(j) * dim + base_d));
            } else {
                s[u] = 0.0f;
                v[u] = half4(0);
            }
        }
        const float ss0 = simd_sum(s[0]), ss1 = simd_sum(s[1]), ss2 = simd_sum(s[2]), ss3 = simd_sum(s[3]);
        s[0] = (j0 + 0 < nkeys) ? ss0 : -1e30f;
        s[1] = (j0 + 1 < nkeys) ? ss1 : -1e30f;
        s[2] = (j0 + 2 < nkeys) ? ss2 : -1e30f;
        s[3] = (j0 + 3 < nkeys) ? ss3 : -1e30f;
        const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
        const float corr = (l > 0.0f) ? exp2(m - mn) : 0.0f;
        l *= corr;
        o *= corr;
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            const float pk = (j0 + u < nkeys) ? exp2(s[u] - mn) : 0.0f;
            l += pk;
            o += pk * float4(v[u]);
        }
        m = mn;
    }

    threadgroup float *rm = red + NSG * 128;
    threadgroup float *rl = rm + NSG;
    if (valid_d) {
        *(reinterpret_cast<threadgroup float4 *>(red + sg * 128 + base_d)) = o;
    }
    if (lane == 0) { rm[sg] = m; rl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float my_m = (lane < NSG) ? rm[lane] : -1e30f;
        const float my_l = (lane < NSG) ? rl[lane] : 0.0f;
        const float M = simd_max(my_m);
        const float w = (lane < NSG && my_l > 0.0f) ? exp2(my_m - M) : 0.0f;
        const float L = simd_sum(w * my_l);
        if (lane < NSG) rm[lane] = (L > 0.0f) ? (w / L) : 0.0f;
        if (lane == 0) { rl[0] = M; rl[1] = L; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_m = rl[0];
    out_l = rl[1];
}

template <uint NSG>
inline float co_attend_half_kv(threadgroup const float *q, const device half *K, const device half *V,
                               uint nkeys, uint dim, float init_m, float init_l, float4 init_o,
                               uint tid, uint lane, uint sg, threadgroup float *red) {
    float dummy_m, dummy_l;
    co_attend_half_kv_reduce<NSG>(q, K, V, nkeys, dim, init_m, init_l, init_o, lane, sg, red, dummy_m, dummy_l);
    if (tid >= dim) return 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (uint g = 0; g < NSG; ++g) acc += red[NSG * 128 + g] * red[g * 128 + tid];
    return acc;
}

template <uint NSG>
inline void co_attend_half_kv_split(threadgroup const float *q, const device half *K, const device half *V,
                                    uint nkeys, uint dim, float init_m, float init_l, float4 init_o,
                                    uint tid, uint lane, uint sg, threadgroup float *red,
                                    device half *out_o, device float2 *out_ml) {
    float M_sp, L_sp;
    co_attend_half_kv_reduce<NSG>(q, K, V, nkeys, dim, init_m, init_l, init_o, lane, sg, red, M_sp, L_sp);
    if (tid == 0u) *out_ml = float2(M_sp, L_sp);
    for (uint d = tid; d < dim; d += NSG * 32u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NSG; ++g) acc += red[NSG * 128u + g] * red[g * 128u + d];
        out_o[d] = half(acc);
    }
}

// Batched prompt self-attention (4 simdgroups, 128 threads/TG, 2,592 B TG SRAM, Apple7+ safe).
// Grid: p.rows * p.heads TGs.
kernel void co_dec_self_attn_batch(device float *arena [[buffer(1)]], constant CK &p [[buffer(8)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float red[4 * 130];
    const uint row = group.x / p.heads;
    const uint h = group.x % p.heads;
    if (row >= p.rows) return;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint nkeys = p.pos + row + 1;
    const float scale_log2 = p.scale * M_LOG2E_F;
    if (tid < p.dim) tg_q[tid] = arena[p.x + ulong(row) * p.xs + h * p.dim + tid] * scale_log2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half *kc = reinterpret_cast<const device half *>(arena + p.z) + ulong(kvh) * p.zs * p.dim;
    const device half *vc = reinterpret_cast<const device half *>(arena + p.v) + ulong(kvh) * p.vs * p.dim;
    const float o = co_attend_half_kv<4>(tg_q, kc, vc, nkeys, p.dim, -1e30f, 0.0f, float4(0.0f), tid, lane, sg, red);
    if (tid < p.dim) arena[p.y + ulong(row) * p.ys + h * p.dim + tid] = o;
}

// Single-step GQA self-attention (8 simdgroups, 256 threads/TG, 5,184 B TG SRAM, Apple7+ safe).
// Fuses Q-norm + RoPE, K-norm + RoPE, half head-first KV store (only by first head in GQA group),
// and single-pass attention over [0..pos-1] in cache + current key in TG SRAM.
kernel void co_dec_self_attn_one(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                 const device float2 *rope_cs [[buffer(2)]], const device uint *ctrl [[buffer(3)]],
                                 constant CK &p [[buffer(8)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup half tg_k[128];
    threadgroup half tg_v[128];
    threadgroup float red[8 * 130];

    const uint h = group.x;
    if (h >= p.heads) return;
    const uint gqa = p.heads / p.kv_heads;
    const uint kvh = h / gqa;
    const bool write_cache = (h % gqa) == 0u;
    const uint pos = (p.flags & CO_INDIRECT_TOK)
        ? ctrl[p.pos]
        : p.pos;
    const uint half_d = p.dim / 2;
    const float scale_log2 = p.scale * M_LOG2E_F;
    const device float2 *cs = rope_cs + ulong(pos) * half_d;

    device half *k_cache = reinterpret_cast<device half *>(arena + uint(p.w2)) + ulong(kvh) * p.ys * p.dim;
    device half *v_cache = reinterpret_cast<device half *>(arena + uint(p.s2)) + ulong(kvh) * p.ys * p.dim;

    if (sg == 0) {
        const device float *qin = arena + p.x + h * p.dim;
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float lo[2], hi[2];
        co_norm_rope_head(qin, qw, cs, p.dim, p.eps, lane, lo, hi);
        for (uint j = 0, i = lane; i < half_d; i += 32, ++j) {
            tg_q[i] = lo[j] * scale_log2;
            tg_q[i + half_d] = hi[j] * scale_log2;
        }
    } else if (sg == 1) {
        const device float *kin = arena + p.z + kvh * p.dim;
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        float lo[2], hi[2];
        co_norm_rope_head(kin, kw, cs, p.dim, p.eps, lane, lo, hi);
        device half *kdst = k_cache + ulong(pos) * p.dim;
        for (uint j = 0, i = lane; i < half_d; i += 32, ++j) {
            const half h0 = half(lo[j]), h1 = half(hi[j]);
            tg_k[i] = h0;
            tg_k[i + half_d] = h1;
            if (write_cache) {
                kdst[i] = h0;
                kdst[i + half_d] = h1;
            }
        }
    } else if (sg == 2) {
        const device float *vin = arena + p.v + kvh * p.dim;
        device half *vdst = v_cache + ulong(pos) * p.dim;
        for (uint i = lane; i < p.dim; i += 32) {
            const half hv = half(vin[i]);
            tg_v[i] = hv;
            if (write_cache) vdst[i] = hv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float init_m = -1e30f, init_l = 0.0f;
    float4 init_o = float4(0.0f);
    if (sg == 0) {
        const uint base_d = lane * 4;
        const bool valid_d = (base_d + 3 < p.dim);
        const float4 qv_cur = valid_d ? *(threadgroup const float4 *)(tg_q + base_d) : float4(0.0f);
        const float4 kv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_k + base_d)) : float4(0.0f);
        const float4 vv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_v + base_d)) : float4(0.0f);
        init_m = simd_sum(dot(kv_cur, qv_cur));
        init_l = 1.0f;
        init_o = vv_cur;
    }

    const float o = co_attend_half_kv<8>(tg_q, k_cache, v_cache, pos, p.dim, init_m, init_l, init_o, tid, lane, sg, red);
    if (tid < p.dim) arena[p.y + h * p.dim + tid] = o;
}

// Single-pass 16-simdgroup cross-attention over half head-first cross_K/V (8,832 B TG SRAM, Apple7+ safe).
// Fuses Q-norm (optional CO_BIAS). Grid: (M * heads) TGs of 512 threads.
kernel void co_dec_cross_attn(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float red[16 * 130];

    const uint h = group.x % p.heads;
    const uint row = group.x / p.heads;
    const float scale_log2 = p.scale * M_LOG2E_F;
    if (sg == 0) {
        const device float *qp = arena + p.x + ulong(row) * p.xs + h * p.dim;
        const uint base_d = lane * 4;
        const bool valid_d = (base_d + 3 < p.dim);
        float4 qv = valid_d ? *(reinterpret_cast<const device float4 *>(qp + base_d)) : float4(0.0f);
        if (p.flags & CO_BIAS) {
            const float ss = simd_sum(dot(qv, qv));
            const float inv = rsqrt(ss / float(p.dim) + p.eps) * scale_log2;
            const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
            if (valid_d) {
                const float4 wv(qw[base_d], qw[base_d + 1], qw[base_d + 2], qw[base_d + 3]);
                qv *= inv * wv;
            }
        } else {
            qv *= scale_log2;
        }
        if (valid_d) *(reinterpret_cast<threadgroup float4 *>(tg_q + base_d)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half *kc = reinterpret_cast<const device half *>(arena + p.z) + ulong(h) * p.zs * p.dim;
    const device half *vc = reinterpret_cast<const device half *>(arena + p.v) + ulong(h) * p.vs * p.dim;
    const float o = co_attend_half_kv<16>(tg_q, kc, vc, p.rows, p.dim, -1e30f, 0.0f, float4(0.0f), tid, lane, sg, red);
    if (tid < p.dim) arena[p.y + ulong(row) * p.ys + h * p.dim + tid] = o;
}

// ---- Stage 4C: Half-intermediate branchless decoder kernels (<= 8,832 B <= 16 KB, Apple7+ safe) ----

template <uint NSG>
inline float co_dec_load_tg_norm(const device float *x, const device float *nw, threadgroup float *tx,
                                 threadgroup float *tg_ss, uint n, float eps, uint tid, uint sg, uint lane) {
    float ss_part = 0.0f;
    for (uint i = tid * 8u; i < n; i += NSG * 32u * 8u) {
        const device float4 *px = reinterpret_cast<const device float4 *>(x + i);
        const device float4 *pn = reinterpret_cast<const device float4 *>(nw + i);
        const float4 r0 = px[0], r1 = px[1];
        ss_part += dot(r0, r0) + dot(r1, r1);
        *reinterpret_cast<threadgroup float4 *>(tx + i + 0u) = r0 * pn[0];
        *reinterpret_cast<threadgroup float4 *>(tx + i + 4u) = r1 * pn[1];
    }
    const float s_sg = simd_sum(ss_part);
    if (lane == 0u) tg_ss[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < NSG; ++i) tot += tg_ss[i];
    return rsqrt(tot / float(n) + eps);
}

// 1) Half-X -> Float-Y (+CO_ADD) branchless 2-row/sg M=1 Q8 GEMV (`self.o`, `cross.o`, `down`).
kernel void co_gemv_q8_h2f_add_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32u) * 2u;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device half *hx = reinterpret_cast<const device half *>(arena + p.x);
    const bool has_r1 = (base_row + 1u < p.m);
    const uint r1 = has_r1 ? (base_row + 1u) : base_row;

    const device uchar *c0 = wbuf + p.w + ulong(base_row) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(r1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(r1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(r1) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const device half4 *h4 = reinterpret_cast<const device half4 *>(hx + idx);
            const float4 fx0 = float4(h4[0]), fx1 = float4(h4[1]), fx2 = float4(h4[2]), fx3 = float4(h4[3]);
            const float4 fs = (fx0 + fx1) + (fx2 + fx3);
            const float xsum = (fs.x + fs.y) + (fs.z + fs.w);
            const uint4 q0 = *(reinterpret_cast<const device uint4 *>(c0 + idx));
            const uint4 q1 = *(reinterpret_cast<const device uint4 *>(c1 + idx));
            a0 += fma(float(s0[g]), dot(fx0, float4(as_type<uchar4>(q0.x))) + dot(fx1, float4(as_type<uchar4>(q0.y)))
                                  + dot(fx2, float4(as_type<uchar4>(q0.z))) + dot(fx3, float4(as_type<uchar4>(q0.w))), float(b0[g]) * xsum);
            a1 += fma(float(s1[g]), dot(fx0, float4(as_type<uchar4>(q1.x))) + dot(fx1, float4(as_type<uchar4>(q1.y)))
                                  + dot(fx2, float4(as_type<uchar4>(q1.z))) + dot(fx3, float4(as_type<uchar4>(q1.w))), float(b1[g]) * xsum);
        }
    }
    const float res0 = simd_sum(a0), res1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.flags & CO_ADD) {
            arena[p.y + base_row + 0u] += res0;
            if (has_r1) arena[p.y + base_row + 1u] += res1;
        } else {
            arena[p.y + base_row + 0u] = res0;
            if (has_r1) arena[p.y + base_row + 1u] = res1;
        }
    }
}

// 2) Float-X + Norm -> Half-Y (`cross.q`): 4 SG/TG (128 thr), 2 rows/sg = 8 rows/TG, TG-cached x*nw (4,112 B).
kernel void co_gemv_q8_norm_h_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                 constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tx[1024];
    threadgroup float tg_ss[4];
    const float inv = co_dec_load_tg_norm<4>(arena + p.x, reinterpret_cast<const device float *>(wbuf + p.bias),
                                             tx, tg_ss, p.n, p.eps, tid, sg, lane);
    const uint base_row = (tg * 4u + sg) * 2u;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const bool has_r1 = (base_row + 1u < p.m);
    const uint r1 = has_r1 ? (base_row + 1u) : base_row;

    const device uchar *c0 = wbuf + p.w + ulong(base_row) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(r1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(r1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(r1) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const threadgroup float4 *px = reinterpret_cast<const threadgroup float4 *>(tx + idx);
            const float4 xv0 = px[0], xv1 = px[1], xv2 = px[2], xv3 = px[3];
            const float4 xs = (xv0 + xv1) + (xv2 + xv3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            a0 += float(s0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 0u)))) +
                                  dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4u)))) +
                                  dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 8u)))) +
                                  dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 12u))))) + float(b0[g]) * xsum;
            a1 += float(s1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 0u)))) +
                                  dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 4u)))) +
                                  dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 8u)))) +
                                  dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 12u))))) + float(b1[g]) * xsum;
        }
    }
    const float res0 = simd_sum(a0) * inv, res1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        hy[base_row + 0u] = half(res0);
        if (has_r1) hy[base_row + 1u] = half(res1);
    }
}

// 3) Float-X + Norm -> Half Q/K/V (`qkv`): 4 SG/TG (128 thr), 2 rows/sg = 8 rows/TG, TG-cached x*nw (4,112 B).
kernel void co_dec_qkv_norm_h_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                 constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tx[1024];
    threadgroup float tg_ss[4];
    const float inv = co_dec_load_tg_norm<4>(arena + p.x, reinterpret_cast<const device float *>(wbuf + p.bias),
                                             tx, tg_ss, p.n, p.eps, tid, sg, lane);
    const uint sg_id = tg * 4u + sg;
    const uint sg_q = p.m / 2u, sg_k = p.m2 / 2u, sg_v = p.m3 / 2u;
    if (sg_id >= sg_q + sg_k + sg_v) return;

    ulong w_off, s_off, b_off;
    uint y_word, row;
    if (sg_id < sg_q) {
        row = sg_id * 2u; w_off = p.w; s_off = p.s; b_off = p.b; y_word = p.y;
    } else if (sg_id < sg_q + sg_k) {
        row = (sg_id - sg_q) * 2u; w_off = p.w2; s_off = p.s2; b_off = p.b2; y_word = p.y2;
    } else {
        row = (sg_id - sg_q - sg_k) * 2u; w_off = p.w3; s_off = p.s3; b_off = p.b3; y_word = p.y3;
    }

    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *c0 = wbuf + w_off + ulong(row + 0u) * p.n;
    const device uchar *c1 = wbuf + w_off + ulong(row + 1u) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 0u) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row + 1u) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 0u) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row + 1u) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const threadgroup float4 *px = reinterpret_cast<const threadgroup float4 *>(tx + idx);
            const float4 xv0 = px[0], xv1 = px[1], xv2 = px[2], xv3 = px[3];
            const float4 xs = (xv0 + xv1) + (xv2 + xv3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            a0 += float(s0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 0u)))) +
                                  dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4u)))) +
                                  dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 8u)))) +
                                  dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 12u))))) + float(b0[g]) * xsum;
            a1 += float(s1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 0u)))) +
                                  dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 4u)))) +
                                  dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 8u)))) +
                                  dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c1 + idx + 12u))))) + float(b1[g]) * xsum;
        }
    }
    const float r0 = simd_sum(a0) * inv, r1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        device half *hy = reinterpret_cast<device half *>(arena + y_word) + row;
        hy[0] = half(r0);
        hy[1] = half(r1);
    }
}

// 4) Float-X + Norm + SwiGLU -> Half MID (`gate_up`): 2 SG/TG (64 thr), 2 rows/sg = 4 rows/TG, TG-cached x*nw (4,104 B).
kernel void co_gemv_q8_swiglu_norm_h_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tx[1024];
    threadgroup float tg_ss[2];
    const float inv = co_dec_load_tg_norm<2>(arena + p.x, reinterpret_cast<const device float *>(wbuf + p.bias),
                                             tx, tg_ss, p.n, p.eps, tid, sg, lane);
    const uint base_row = (tg * 2u + sg) * 2u;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const bool has_r1 = (base_row + 1u < p.m);
    const uint r1 = has_r1 ? (base_row + 1u) : base_row;

    const device uchar *gc0 = wbuf + p.w + ulong(base_row) * p.n, *gc1 = wbuf + p.w + ulong(r1) * p.n;
    const device half *gs0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row) * groups_per_row;
    const device half *gs1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(r1) * groups_per_row;
    const device half *gb0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row) * groups_per_row;
    const device half *gb1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(r1) * groups_per_row;

    const device uchar *uc0 = wbuf + p.w2 + ulong(base_row) * p.n, *uc1 = wbuf + p.w2 + ulong(r1) * p.n;
    const device half *us0 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(base_row) * groups_per_row;
    const device half *us1 = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(r1) * groups_per_row;
    const device half *ub0 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(base_row) * groups_per_row;
    const device half *ub1 = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(r1) * groups_per_row;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const threadgroup float4 *px = reinterpret_cast<const threadgroup float4 *>(tx + idx);
            const float4 xv0 = px[0], xv1 = px[1], xv2 = px[2], xv3 = px[3];
            const float4 xs = (xv0 + xv1) + (xv2 + xv3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            g0 += float(gs0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc0 + idx + 0u)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc0 + idx + 4u)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc0 + idx + 8u)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc0 + idx + 12u))))) + float(gb0[g]) * xsum;
            u0 += float(us0[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc0 + idx + 0u)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc0 + idx + 4u)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc0 + idx + 8u)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc0 + idx + 12u))))) + float(ub0[g]) * xsum;
            g1 += float(gs1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc1 + idx + 0u)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc1 + idx + 4u)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc1 + idx + 8u)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(gc1 + idx + 12u))))) + float(gb1[g]) * xsum;
            u1 += float(us1[g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc1 + idx + 0u)))) +
                                   dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc1 + idx + 4u)))) +
                                   dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc1 + idx + 8u)))) +
                                   dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(uc1 + idx + 12u))))) + float(ub1[g]) * xsum;
        }
    }
    const float fg0 = simd_sum(g0) * inv, fg1 = simd_sum(g1) * inv;
    const float fu0 = simd_sum(u0) * inv, fu1 = simd_sum(u1) * inv;
    if (lane == 0u) {
        device half *hy = reinterpret_cast<device half *>(arena + p.y);
        hy[base_row + 0u] = half(co_silu(fg0) * fu0);
        if (has_r1) hy[base_row + 1u] = half(co_silu(fg1) * fu1);
    }
}

// 5) Fast LM head argmax: 8 SG/TG (256 thr), 4 rows/sg = 32 rows/TG, LANES=32, packed_uchar4, float4 nw, skip inv_rms (64 B).
kernel void co_dec_lm_head_argmax_fast_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                          constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];

    const uint base_row = (tg * 8u + sg) * 4u;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);

    const device uchar *c[4];
    const device half *s[4], *b[4];
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = min(base_row + r, p.m - 1u);
        c[r] = wbuf + p.w + ulong(row) * p.n;
        s[r] = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
        b[r] = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    }

    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const device float4 *px = reinterpret_cast<const device float4 *>(x + idx);
            const device float4 *pn = reinterpret_cast<const device float4 *>(nw + idx);
            const float4 xv0 = px[0] * pn[0], xv1 = px[1] * pn[1], xv2 = px[2] * pn[2], xv3 = px[3] * pn[3];
            const float4 xs = (xv0 + xv1) + (xv2 + xv3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                a[r] += float(s[r][g]) * (dot(xv0, float4(*(reinterpret_cast<const device packed_uchar4 *>(c[r] + idx + 0u)))) +
                                          dot(xv1, float4(*(reinterpret_cast<const device packed_uchar4 *>(c[r] + idx + 4u)))) +
                                          dot(xv2, float4(*(reinterpret_cast<const device packed_uchar4 *>(c[r] + idx + 8u)))) +
                                          dot(xv3, float4(*(reinterpret_cast<const device packed_uchar4 *>(c[r] + idx + 12u))))) + float(b[r][g]) * xsum;
            }
        }
    }
    const float v0 = (base_row + 0u < p.m) ? simd_sum(a[0]) : -INFINITY;
    const float v1 = (base_row + 1u < p.m) ? simd_sum(a[1]) : -INFINITY;
    const float v2 = (base_row + 2u < p.m) ? simd_sum(a[2]) : -INFINITY;
    const float v3 = (base_row + 3u < p.m) ? simd_sum(a[3]) : -INFINITY;
    if (lane == 0u) {
        float bv = v0;
        uint bi = base_row + 0u;
        if (v1 > bv) { bv = v1; bi = base_row + 1u; }
        if (v2 > bv) { bv = v2; bi = base_row + 2u; }
        if (v3 > bv) { bv = v3; bi = base_row + 3u; }
        tg_val[sg] = bv;
        tg_idx[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fb = tg_val[0];
        uint fi = tg_idx[0];
        #pragma unroll
        for (uint g = 1u; g < 8u; ++g) {
            if (tg_val[g] > fb || (tg_val[g] == fb && tg_idx[g] < fi)) { fb = tg_val[g]; fi = tg_idx[g]; }
        }
        reinterpret_cast<device COArgmaxPair *>(arena + p.y)[tg] = { fb, fi };
    }
}

// 6) Half-IO Q/K norm+RoPE & Decoder Self/Cross Attention + Batch Prompt Kernels
inline void co_norm_rope_head_h(const device half *src, const device float *nw, const device float2 *cs,
                                uint dim, float eps, uint lane, thread float (&lo)[2], thread float (&hi)[2]) {
    if (dim == 128u) {
        const float a0 = float(src[lane + 0u]), b0 = float(src[lane + 64u]);
        const float a1 = float(src[lane + 32u]), b1 = float(src[lane + 96u]);
        const float inv = rsqrt(simd_sum(fma(a0, a0, b0 * b0) + fma(a1, a1, b1 * b1)) / 128.0f + eps);
        const float na0 = (a0 * inv) * nw[lane + 0u], nb0 = (b0 * inv) * nw[lane + 64u];
        const float na1 = (a1 * inv) * nw[lane + 32u], nb1 = (b1 * inv) * nw[lane + 96u];
        const float2 c0 = cs[lane], c1 = cs[lane + 32u];
        lo[0] = na0 * c0.x - nb0 * c0.y;
        hi[0] = nb0 * c0.x + na0 * c0.y;
        lo[1] = na1 * c1.x - nb1 * c1.y;
        hi[1] = nb1 * c1.x + na1 * c1.y;
        return;
    }
    const uint half_d = dim / 2u;
    float ss = 0.0f;
    for (uint i = lane; i < half_d; i += 32u) {
        const float a = float(src[i]), b = float(src[i + half_d]);
        ss += a * a + b * b;
    }
    const float inv = rsqrt(simd_sum(ss) / float(dim) + eps);
    for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
        const float a = (float(src[i]) * inv) * nw[i];
        const float b = (float(src[i + half_d]) * inv) * nw[i + half_d];
        const float2 c = cs[i];
        lo[j] = a * c.x - b * c.y;
        hi[j] = b * c.x + a * c.y;
    }
}

kernel void co_dec_self_attn_one_h(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                   const device float2 *rope_cs [[buffer(2)]], const device uint *ctrl [[buffer(3)]],
                                   constant CK &p [[buffer(8)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup half tg_k[128];
    threadgroup half tg_v[128];
    threadgroup float red[8 * 130];

    const uint h = group.x;
    if (h >= p.heads) return;
    const uint gqa = p.heads / p.kv_heads;
    const uint kvh = h / gqa;
    const bool write_cache = (h % gqa) == 0u;
    const uint pos = (p.flags & CO_INDIRECT_TOK) ? ctrl[p.pos] : p.pos;
    const uint half_d = p.dim / 2u;
    const float scale_log2 = p.scale * M_LOG2E_F;
    const device float2 *cs = rope_cs + ulong(pos) * half_d;

    device half *k_cache = reinterpret_cast<device half *>(arena + uint(p.w2)) + ulong(kvh) * p.ys * p.dim;
    device half *v_cache = reinterpret_cast<device half *>(arena + uint(p.s2)) + ulong(kvh) * p.ys * p.dim;

    if (sg == 0u) {
        const device half *qin = reinterpret_cast<const device half *>(arena + p.x) + h * p.dim;
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float lo[2], hi[2];
        co_norm_rope_head_h(qin, qw, cs, p.dim, p.eps, lane, lo, hi);
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            tg_q[i] = lo[j] * scale_log2;
            tg_q[i + half_d] = hi[j] * scale_log2;
        }
    } else if (sg == 1u) {
        const device half *kin = reinterpret_cast<const device half *>(arena + p.z) + kvh * p.dim;
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        float lo[2], hi[2];
        co_norm_rope_head_h(kin, kw, cs, p.dim, p.eps, lane, lo, hi);
        device half *kdst = k_cache + ulong(pos) * p.dim;
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            const half h0 = half(lo[j]), h1 = half(hi[j]);
            tg_k[i] = h0; tg_k[i + half_d] = h1;
            if (write_cache) { kdst[i] = h0; kdst[i + half_d] = h1; }
        }
    } else if (sg == 2u) {
        const device half *vin = reinterpret_cast<const device half *>(arena + p.v) + kvh * p.dim;
        device half *vdst = v_cache + ulong(pos) * p.dim;
        for (uint i = lane; i < p.dim; i += 32u) {
            const half hv = vin[i];
            tg_v[i] = hv;
            if (write_cache) vdst[i] = hv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float init_m = -1e30f, init_l = 0.0f;
    float4 init_o = float4(0.0f);
    if (sg == 0u) {
        const uint base_d = lane * 4u;
        const bool valid_d = (base_d + 3u < p.dim);
        const float4 qv_cur = valid_d ? *(threadgroup const float4 *)(tg_q + base_d) : float4(0.0f);
        const float4 kv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_k + base_d)) : float4(0.0f);
        const float4 vv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_v + base_d)) : float4(0.0f);
        init_m = simd_sum(dot(kv_cur, qv_cur));
        init_l = 1.0f;
        init_o = vv_cur;
    }

    const float o = co_attend_half_kv<8>(tg_q, k_cache, v_cache, pos, p.dim, init_m, init_l, init_o, tid, lane, sg, red);
    if (tid < p.dim) reinterpret_cast<device half *>(arena + p.y)[h * p.dim + tid] = half(o);
}

kernel void co_dec_cross_attn_h(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float red[16 * 130];

    const uint h = group.x % p.heads;
    const uint row = group.x / p.heads;
    const float scale_log2 = p.scale * M_LOG2E_F;
    if (sg == 0u) {
        const device half *qp = reinterpret_cast<const device half *>(arena + p.x) + ulong(row) * p.xs + h * p.dim;
        const uint base_d = lane * 4u;
        const bool valid_d = (base_d + 3u < p.dim);
        float4 qv = valid_d ? float4(*(reinterpret_cast<const device half4 *>(qp + base_d))) : float4(0.0f);
        if (p.flags & CO_BIAS) {
            const float ss = simd_sum(dot(qv, qv));
            const float inv = rsqrt(ss / float(p.dim) + p.eps) * scale_log2;
            const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
            if (valid_d) {
                const float4 wv = ((p.bias & 15u) == 0u)
                    ? *(reinterpret_cast<const device float4 *>(qw + base_d))
                    : float4(qw[base_d], qw[base_d + 1], qw[base_d + 2], qw[base_d + 3]);
                qv *= inv * wv;
            }
        } else {
            qv *= scale_log2;
        }
        if (valid_d) *(reinterpret_cast<threadgroup float4 *>(tg_q + base_d)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half *kc = reinterpret_cast<const device half *>(arena + p.z) + ulong(h) * p.zs * p.dim;
    const device half *vc = reinterpret_cast<const device half *>(arena + p.v) + ulong(h) * p.vs * p.dim;
    const float o = co_attend_half_kv<16>(tg_q, kc, vc, p.rows, p.dim, -1e30f, 0.0f, float4(0.0f), tid, lane, sg, red);
    if (tid < p.dim) reinterpret_cast<device half *>(arena + p.y)[ulong(row) * p.ys + h * p.dim + tid] = half(o);
}

// 6b) Stage 5D Split-K Cross/Self Attention + Fused Reduce-Into-Proj Output GEMV (Apple7+ safe, <= 4,352 B TG SRAM)
template <uint SPLITS, uint NSG>
kernel void co_dec_cross_attn_split_h_t(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float red[NSG * 130];

    const uint h = group.x / SPLITS;
    const uint sp = group.x % SPLITS;
    if (h >= p.heads) return;
    const float scale_log2 = p.scale * M_LOG2E_F;
    if (sg == 0u) {
        const device half *qp = reinterpret_cast<const device half *>(arena + p.x) + h * p.dim;
        const uint base_d = lane * 4u;
        const bool valid_d = (base_d + 3u < p.dim);
        float4 qv = valid_d ? float4(*(reinterpret_cast<const device half4 *>(qp + base_d))) : float4(0.0f);
        if (p.flags & CO_BIAS) {
            const float ss = simd_sum(dot(qv, qv));
            const float inv = rsqrt(ss / float(p.dim) + p.eps) * scale_log2;
            const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
            if (valid_d) {
                const float4 wv = ((p.bias & 15u) == 0u)
                    ? *(reinterpret_cast<const device float4 *>(qw + base_d))
                    : float4(qw[base_d], qw[base_d + 1], qw[base_d + 2], qw[base_d + 3]);
                qv *= inv * wv;
            }
        } else {
            qv *= scale_log2;
        }
        if (valid_d) *(reinterpret_cast<threadgroup float4 *>(tg_q + base_d)) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_begin = (p.rows * sp) / SPLITS;
    const uint k_end = (p.rows * (sp + 1u)) / SPLITS;
    const uint k_len = k_end - k_begin;
    const device half *kc = reinterpret_cast<const device half *>(arena + p.z) + ulong(h) * p.zs * p.dim + ulong(k_begin) * p.dim;
    const device half *vc = reinterpret_cast<const device half *>(arena + p.v) + ulong(h) * p.vs * p.dim + ulong(k_begin) * p.dim;
    device half *out_o = reinterpret_cast<device half *>(arena + p.y) + ulong(h * SPLITS + sp) * p.dim;
    device float2 *out_ml = reinterpret_cast<device float2 *>(arena + p.y2) + (h * SPLITS + sp);
    co_attend_half_kv_split<NSG>(tg_q, kc, vc, k_len, p.dim, -1e30f, 0.0f, float4(0.0f), tid, lane, sg, red, out_o, out_ml);
}

template [[host_name("co_dec_cross_attn_split4_h")]]
kernel void co_dec_cross_attn_split_h_t<4, 4>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint);
template [[host_name("co_dec_cross_attn_split8_h")]]
kernel void co_dec_cross_attn_split_h_t<8, 4>(const device uchar *, device float *, constant CK &, uint3, uint, uint, uint);

template <uint SPLITS, uint NSG>
kernel void co_dec_self_attn_split_h_t(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                       const device float2 *rope_cs [[buffer(2)]], const device uint *ctrl [[buffer(3)]],
                                       constant CK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup half tg_k[128];
    threadgroup half tg_v[128];
    threadgroup float red[NSG * 130];

    const uint h = group.x / SPLITS;
    const uint sp = group.x % SPLITS;
    if (h >= p.heads) return;
    const uint gqa = p.heads / p.kv_heads;
    const uint kvh = h / gqa;
    const bool write_cache = (sp == 0u) && ((h % gqa) == 0u);
    const uint pos = (p.flags & CO_INDIRECT_TOK) ? ctrl[p.pos] : p.pos;
    const uint half_d = p.dim / 2u;
    const float scale_log2 = p.scale * M_LOG2E_F;
    const device float2 *cs = rope_cs + ulong(pos) * half_d;

    device half *k_cache = reinterpret_cast<device half *>(arena + uint(p.w2)) + ulong(kvh) * p.ys * p.dim;
    device half *v_cache = reinterpret_cast<device half *>(arena + uint(p.s2)) + ulong(kvh) * p.ys * p.dim;

    if (sg == 0u) {
        const device half *qin = reinterpret_cast<const device half *>(arena + p.x) + h * p.dim;
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float lo[2], hi[2];
        co_norm_rope_head_h(qin, qw, cs, p.dim, p.eps, lane, lo, hi);
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            tg_q[i] = lo[j] * scale_log2;
            tg_q[i + half_d] = hi[j] * scale_log2;
        }
    } else if (sg == 1u && sp == 0u) {
        const device half *kin = reinterpret_cast<const device half *>(arena + p.z) + kvh * p.dim;
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        float lo[2], hi[2];
        co_norm_rope_head_h(kin, kw, cs, p.dim, p.eps, lane, lo, hi);
        device half *kdst = k_cache + ulong(pos) * p.dim;
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            const half h0 = half(lo[j]), h1 = half(hi[j]);
            tg_k[i] = h0; tg_k[i + half_d] = h1;
            if (write_cache) { kdst[i] = h0; kdst[i + half_d] = h1; }
        }
        const device half *vin = reinterpret_cast<const device half *>(arena + p.v) + kvh * p.dim;
        device half *vdst = v_cache + ulong(pos) * p.dim;
        for (uint i = lane; i < p.dim; i += 32u) {
            const half hv = vin[i];
            tg_v[i] = hv;
            if (write_cache) vdst[i] = hv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float init_m = -1e30f, init_l = 0.0f;
    float4 init_o = float4(0.0f);
    if (sp == 0u && sg == 0u) {
        const uint base_d = lane * 4u;
        const bool valid_d = (base_d + 3u < p.dim);
        const float4 qv_cur = valid_d ? *(threadgroup const float4 *)(tg_q + base_d) : float4(0.0f);
        const float4 kv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_k + base_d)) : float4(0.0f);
        const float4 vv_cur = valid_d ? float4(*(threadgroup const half4 *)(tg_v + base_d)) : float4(0.0f);
        init_m = simd_sum(dot(kv_cur, qv_cur));
        init_l = 1.0f;
        init_o = vv_cur;
    }

    const uint k_begin = (pos * sp) / SPLITS;
    const uint k_end = (pos * (sp + 1u)) / SPLITS;
    const uint k_len = k_end - k_begin;
    const device half *kc = k_cache + ulong(k_begin) * p.dim;
    const device half *vc = v_cache + ulong(k_begin) * p.dim;
    device half *out_o = reinterpret_cast<device half *>(arena + p.y) + ulong(h * SPLITS + sp) * p.dim;
    device float2 *out_ml = reinterpret_cast<device float2 *>(arena + p.y2) + (h * SPLITS + sp);
    co_attend_half_kv_split<NSG>(tg_q, kc, vc, k_len, p.dim, init_m, init_l, init_o, tid, lane, sg, red, out_o, out_ml);
}

template [[host_name("co_dec_self_attn_split4_h")]]
kernel void co_dec_self_attn_split_h_t<4, 2>(const device uchar *, device float *, const device float2 *, const device uint *, constant CK &, uint3, uint, uint, uint);

// Fused split-K softmax reduction + Q8 M=1 GEMV (8 SG/TG = 256 thr, 2 rows/sg = 16 rows/TG -> 64 TGs @ 1024).
// p.x = partial half O [H * SPLITS][D], p.z = float2 ml [H * SPLITS], p.y = out float [m].
template <uint SPLITS>
kernel void co_gemv_q8_reduce_h2f_add_t(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tx[1024];
    threadgroup float alpha[8 * SPLITS];

    const device float2 *ml = reinterpret_cast<const device float2 *>(arena + p.z);
    if (SPLITS == 4u) {
        if (sg == 0u) {
            const uint h = lane / 4u;
            const uint sp = lane % 4u;
            const float2 mlv = ml[h * 4u + sp];
            float m_max = (mlv.y > 0.0f) ? mlv.x : -1e30f;
            m_max = max(m_max, simd_shuffle_xor(m_max, 1));
            m_max = max(m_max, simd_shuffle_xor(m_max, 2));
            const float w = (mlv.y > 0.0f) ? exp2(mlv.x - m_max) * mlv.y : 0.0f;
            float l_tot = w;
            l_tot += simd_shuffle_xor(l_tot, 1);
            l_tot += simd_shuffle_xor(l_tot, 2);
            alpha[lane] = (l_tot > 0.0f) ? (w / l_tot) : 0.0f;
        }
    } else {
        if (sg < 2u) {
            const uint h = sg * 4u + (lane / 8u);
            const uint sp = lane % 8u;
            const float2 mlv = ml[h * 8u + sp];
            float m_max = (mlv.y > 0.0f) ? mlv.x : -1e30f;
            m_max = max(m_max, simd_shuffle_xor(m_max, 1));
            m_max = max(m_max, simd_shuffle_xor(m_max, 2));
            m_max = max(m_max, simd_shuffle_xor(m_max, 4));
            const float w = (mlv.y > 0.0f) ? exp2(mlv.x - m_max) * mlv.y : 0.0f;
            float l_tot = w;
            l_tot += simd_shuffle_xor(l_tot, 1);
            l_tot += simd_shuffle_xor(l_tot, 2);
            l_tot += simd_shuffle_xor(l_tot, 4);
            alpha[h * 8u + sp] = (l_tot > 0.0f) ? (w / l_tot) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half *op = reinterpret_cast<const device half *>(arena + p.x);
    const uint d = tid & 127u;
    const uint h0 = (tid >> 7u) * 4u;
    for (uint h = h0; h < h0 + 4u; ++h) {
        float acc = 0.0f;
        #pragma unroll
        for (uint sp = 0u; sp < SPLITS; ++sp) {
            acc = fma(alpha[h * SPLITS + sp], float(op[ulong(h * SPLITS + sp) * 128u + d]), acc);
        }
        tx[h * 128u + d] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_row = (tg * 8u + sg) * 2u;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const bool has_r1 = (base_row + 1u < p.m);
    const uint r1 = has_r1 ? (base_row + 1u) : base_row;

    const device uchar *c0 = wbuf + p.w + ulong(base_row) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(r1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(r1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(r1) * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0u; k < p.n; k += 512u) {
        const uint idx = k + lane * 16u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const threadgroup float4 *px = reinterpret_cast<const threadgroup float4 *>(tx + idx);
            const float4 fx0 = px[0], fx1 = px[1], fx2 = px[2], fx3 = px[3];
            const float4 fs = (fx0 + fx1) + (fx2 + fx3);
            const float xsum = (fs.x + fs.y) + (fs.z + fs.w);
            const uint4 q0 = *(reinterpret_cast<const device uint4 *>(c0 + idx));
            const uint4 q1 = *(reinterpret_cast<const device uint4 *>(c1 + idx));
            a0 += fma(float(s0[g]), dot(fx0, float4(as_type<uchar4>(q0.x))) + dot(fx1, float4(as_type<uchar4>(q0.y)))
                                  + dot(fx2, float4(as_type<uchar4>(q0.z))) + dot(fx3, float4(as_type<uchar4>(q0.w))), float(b0[g]) * xsum);
            a1 += fma(float(s1[g]), dot(fx0, float4(as_type<uchar4>(q1.x))) + dot(fx1, float4(as_type<uchar4>(q1.y)))
                                  + dot(fx2, float4(as_type<uchar4>(q1.z))) + dot(fx3, float4(as_type<uchar4>(q1.w))), float(b1[g]) * xsum);
        }
    }
    const float res0 = simd_sum(a0), res1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.flags & CO_ADD) {
            arena[p.y + base_row + 0u] += res0;
            if (has_r1) arena[p.y + base_row + 1u] += res1;
        } else {
            arena[p.y + base_row + 0u] = res0;
            if (has_r1) arena[p.y + base_row + 1u] = res1;
        }
    }
}

template [[host_name("co_gemv_q8_reduce4_h2f_add")]]
kernel void co_gemv_q8_reduce_h2f_add_t<4>(const device uchar *, device float *, constant CK &, uint, uint, uint, uint);
template [[host_name("co_gemv_q8_reduce8_h2f_add")]]
kernel void co_gemv_q8_reduce_h2f_add_t<8>(const device uchar *, device float *, constant CK &, uint, uint, uint, uint);

// Batched prompt (M <= 8) half-intermediate kernels
kernel void co_gemv_q8_batch_h(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32u;
    if (row >= p.m) return;
    const uint nrows = min(p.rows, 8u);
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *c0 = wbuf + p.w + ulong(row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    const bool do_norm = (p.flags & CO_NORM) != 0u;
    const bool half_out = (p.flags & CO_HALF_OUT) != 0u;
    const bool half_in = !do_norm;

    float acc[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256u) {
        const uint idx = k + lane * 8u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float sc = float(s0[g]), bi = float(b0[g]);
            const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx)));
            const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4u)));
            float4 nw0 = float4(1.0f), nw1 = float4(1.0f);
            if (do_norm) {
                nw0 = float4(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
                nw1 = float4(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            }
            for (uint r = 0; r < nrows; ++r) {
                float4 xv0, xv1;
                if (half_in) {
                    const device half *hr = reinterpret_cast<const device half *>(arena + p.x) + ulong(r) * p.n;
                    xv0 = float4(*(reinterpret_cast<const device half4 *>(hr + idx)));
                    xv1 = float4(*(reinterpret_cast<const device half4 *>(hr + idx + 4u)));
                } else {
                    const device float *xr = arena + p.x + ulong(r) * p.n;
                    xv0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                    xv1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4u));
                    if (do_norm) {
                        ss[r] += dot(xv0, xv0) + dot(xv1, xv1);
                        xv0 *= nw0; xv1 *= nw1;
                    }
                }
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                acc[r] += sc * (dot(xv0, w0) + dot(xv1, w1)) + bi * xsum;
            }
        }
    }
    for (uint r = 0; r < nrows; ++r) {
        float val = simd_sum(acc[r]);
        if (do_norm) val *= rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        if (lane == 0u) {
            if (half_out) reinterpret_cast<device half *>(arena + p.y)[ulong(r) * p.m + row] = half(val);
            else if (p.flags & CO_ADD) arena[p.y + ulong(r) * p.m + row] += val;
            else arena[p.y + ulong(r) * p.m + row] = val;
        }
    }
}

kernel void co_dec_qkv_norm_batch_h_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_id = id / 32u;
    if (sg_id >= p.m + p.m2 + p.m3) return;
    const uint nrows = min(p.rows, 8u);
    ulong w_off, s_off, b_off;
    uint y_base, y_stride, row;
    if (sg_id < p.m) {
        row = sg_id; w_off = p.w; s_off = p.s; b_off = p.b; y_base = p.y; y_stride = p.m;
    } else if (sg_id < p.m + p.m2) {
        row = sg_id - p.m; w_off = p.w2; s_off = p.s2; b_off = p.b2; y_base = p.y2; y_stride = p.m2;
    } else {
        row = sg_id - p.m - p.m2; w_off = p.w3; s_off = p.s3; b_off = p.b3; y_base = p.y3; y_stride = p.m3;
    }
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *c0 = wbuf + w_off + ulong(row) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + s_off) + ulong(row) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + b_off) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    float acc[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256u) {
        const uint idx = k + lane * 8u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float sc = float(s0[g]), bi = float(b0[g]);
            const float4 w0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx)));
            const float4 w1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(c0 + idx + 4u)));
            const float4 nw0(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 nw1(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            for (uint r = 0; r < nrows; ++r) {
                const device float *xr = arena + p.x + ulong(r) * p.n;
                const float4 rx0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                const float4 rx1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4u));
                ss[r] += dot(rx0, rx0) + dot(rx1, rx1);
                const float4 xv0 = rx0 * nw0, xv1 = rx1 * nw1;
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                acc[r] += sc * (dot(xv0, w0) + dot(xv1, w1)) + bi * xsum;
            }
        }
    }
    device half *hy = reinterpret_cast<device half *>(arena + y_base);
    for (uint r = 0; r < nrows; ++r) {
        const float val = simd_sum(acc[r]) * rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        if (lane == 0u) hy[ulong(r) * y_stride + row] = half(val);
    }
}

kernel void co_gemv_q8_swiglu_norm_batch_h(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32u;
    if (row >= p.m) return;
    const uint nrows = min(p.rows, 8u);
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device uchar *gc = wbuf + p.w + ulong(row) * p.n;
    const device half *gs = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(row) * groups_per_row;
    const device half *gb = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(row) * groups_per_row;
    const device uchar *uc = wbuf + p.w2 + ulong(row) * p.n;
    const device half *us = reinterpret_cast<const device half *>(wbuf + p.s2) + ulong(row) * groups_per_row;
    const device half *ub = reinterpret_cast<const device half *>(wbuf + p.b2) + ulong(row) * groups_per_row;
    const device float *nw = reinterpret_cast<const device float *>(wbuf + p.bias);
    float ag[8] = {0}, au[8] = {0}, ss[8] = {0};
    for (uint k = 0; k < p.n; k += 256u) {
        const uint idx = k + lane * 8u;
        if (idx < p.n) {
            const uint g = idx >> gshift;
            const float gsc = float(gs[g]), gbi = float(gb[g]);
            const float usc = float(us[g]), ubi = float(ub[g]);
            const float4 gw0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(gc + idx)));
            const float4 gw1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(gc + idx + 4u)));
            const float4 uw0 = float4(*(reinterpret_cast<const device packed_uchar4 *>(uc + idx)));
            const float4 uw1 = float4(*(reinterpret_cast<const device packed_uchar4 *>(uc + idx + 4u)));
            const float4 nw0(nw[idx], nw[idx + 1], nw[idx + 2], nw[idx + 3]);
            const float4 nw1(nw[idx + 4], nw[idx + 5], nw[idx + 6], nw[idx + 7]);
            for (uint r = 0; r < nrows; ++r) {
                const device float *xr = arena + p.x + ulong(r) * p.n;
                const float4 rx0 = *(reinterpret_cast<const device float4 *>(xr + idx));
                const float4 rx1 = *(reinterpret_cast<const device float4 *>(xr + idx + 4u));
                ss[r] += dot(rx0, rx0) + dot(rx1, rx1);
                const float4 xv0 = rx0 * nw0, xv1 = rx1 * nw1;
                const float xsum = xv0.x + xv0.y + xv0.z + xv0.w + xv1.x + xv1.y + xv1.z + xv1.w;
                ag[r] += gsc * (dot(xv0, gw0) + dot(xv1, gw1)) + gbi * xsum;
                au[r] += usc * (dot(xv0, uw0) + dot(xv1, uw1)) + ubi * xsum;
            }
        }
    }
    device half *hy = reinterpret_cast<device half *>(arena + p.y);
    for (uint r = 0; r < nrows; ++r) {
        const float inv = rsqrt(simd_sum(ss[r]) / float(p.n) + p.eps);
        const float fg = simd_sum(ag[r]) * inv, fu = simd_sum(au[r]) * inv;
        if (lane == 0u) hy[ulong(r) * p.m + row] = half(co_silu(fg) * fu);
    }
}

kernel void co_dec_kv_prep_batch_h(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                   const device float2 *rope_cs [[buffer(2)]], constant CK &p [[buffer(8)]],
                                   uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_idx = id / 32u;
    const uint per_row = p.heads + p.kv_heads;
    const uint row = sg_idx / per_row;
    const uint h_idx = sg_idx % per_row;
    if (row >= p.rows) return;
    const uint pos = p.pos + row;
    const uint half_d = p.dim / 2u;
    const device float2 *cs = rope_cs + ulong(pos) * half_d;
    if (h_idx < p.heads) {
        device half *qv = reinterpret_cast<device half *>(arena + p.x) + ulong(row) * p.xs + h_idx * p.dim;
        const device float *qw = reinterpret_cast<const device float *>(wbuf + p.bias);
        float lo[2], hi[2];
        co_norm_rope_head_h(qv, qw, cs, p.dim, p.eps, lane, lo, hi);
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            qv[i] = half(lo[j]); qv[i + half_d] = half(hi[j]);
        }
    } else {
        const uint kvh = h_idx - p.heads;
        const device half *kin = reinterpret_cast<const device half *>(arena + p.z) + ulong(row) * p.zs + kvh * p.dim;
        const device half *vin = reinterpret_cast<const device half *>(arena + p.v) + ulong(row) * p.vs + kvh * p.dim;
        const device float *kw = reinterpret_cast<const device float *>(wbuf + p.w);
        float lo[2], hi[2];
        co_norm_rope_head_h(kin, kw, cs, p.dim, p.eps, lane, lo, hi);
        device half *kout = reinterpret_cast<device half *>(arena + uint(p.w2)) + (ulong(kvh) * p.ys + pos) * p.dim;
        device half *vout = reinterpret_cast<device half *>(arena + uint(p.s2)) + (ulong(kvh) * p.ys + pos) * p.dim;
        for (uint j = 0u, i = lane; i < half_d; i += 32u, ++j) {
            kout[i] = half(lo[j]); kout[i + half_d] = half(hi[j]);
            vout[i] = vin[i]; vout[i + half_d] = vin[i + half_d];
        }
    }
}

kernel void co_dec_self_attn_batch_h(device float *arena [[buffer(1)]], constant CK &p [[buffer(8)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_q[128];
    threadgroup float red[4 * 130];
    const uint row = group.x / p.heads;
    const uint h = group.x % p.heads;
    if (row >= p.rows) return;
    const uint kvh = h / (p.heads / p.kv_heads);
    const uint nkeys = p.pos + row + 1u;
    const float scale_log2 = p.scale * M_LOG2E_F;
    const device half *hq = reinterpret_cast<const device half *>(arena + p.x) + ulong(row) * p.xs + h * p.dim;
    if (tid < p.dim) tg_q[tid] = float(hq[tid]) * scale_log2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device half *kc = reinterpret_cast<const device half *>(arena + p.z) + ulong(kvh) * p.zs * p.dim;
    const device half *vc = reinterpret_cast<const device half *>(arena + p.v) + ulong(kvh) * p.vs * p.dim;
    const float o = co_attend_half_kv<4>(tg_q, kc, vc, nkeys, p.dim, -1e30f, 0.0f, float4(0.0f), tid, lane, sg, red);
    if (tid < p.dim) reinterpret_cast<device half *>(arena + p.y)[ulong(row) * p.ys + h * p.dim + tid] = half(o);
}
