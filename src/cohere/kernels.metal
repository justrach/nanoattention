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
    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 16;
    const uint tile_col = (group.x % tiles) * 32 + simd * 8;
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
    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 16;
    const uint tile_col = (group.x % tiles) * 32 + simd * 8;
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
    const uint tiles = p.m / 32;
    const uint tile_row = (group.x / tiles) * 16;
    const uint tile_col = (group.x % tiles) * 32 + simd * 8;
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

// ---- GPU Mel Spectrogram (512-pt real FFT + Slaney mel + per-bin stats) -----
// Mirrors src/cohere/mel.zig: 0.97 preemphasis, 400-pt Hann centered in 512,
// power spectrum [0..256], sparse Slaney filterbank, log(m + 2^-24).
// TG SRAM: 880*4 + 4*256*8 = 11,712 B <= 16 KB (Apple7+ iOS safe).
constant uint CO_MEL_MF = 4;

inline float2 co_cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

kernel void co_mel_frames(const device uchar *tbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int HOP = 160, NB = 257, SPAN = HOP * int(CO_MEL_MF - 1) + 400;
    threadgroup float xs[SPAN];
    threadgroup float2 Z[CO_MEL_MF][256];

    const device float *audio = arena + p.x;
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

// ---- Bidirectional FlashAttention for Encoder (D=96, 128 threads, <= 10KB) --
// One threadgroup computes Br=32 query rows of one head across 0..T keys in Bc=16 steps.
// arena buffers: Q at p.x, K at p.z, V at p.v, output at p.y; T = p.rows; D = 96; H = p.heads.
// Grid: heads * ((T + 31) / 32) threadgroups of 128 threads (4 simdgroups).
constant uint FA_BR = 32;
constant uint FA_BC = 16;
constant uint FA_D = 96;
constant uint FA_KV_STRIDE = 104; // >= FA_D, padded for bank conflicts
constant uint FA_S_STRIDE = 20;   // >= FA_BC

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

    // 16 * 104 * 4 = 6,656 B + 32 * 20 * 4 = 2,560 B + 32 * 4 = 128 B -> 9,344 B total!
    threadgroup float kv_s[FA_BC * FA_KV_STRIDE];
    threadgroup float s_s[FA_BR * FA_S_STRIDE];
    threadgroup float row_alpha[FA_BR];

    // Preload this simdgroup's 8 query rows x 96 dims into matrix fragments (12 tiles).
    const device float *q_base = arena + p.x + ulong(r0 + simd * 8) * p.xs + h * FA_D;
    simdgroup_float8x8 q_frag[12];
    simdgroup_float8x8 o_frag[12];
    #pragma unroll
    for (uint d = 0; d < 12; ++d) {
        simdgroup_load(q_frag[d], q_base + d * 8, p.xs);
        o_frag[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Track online softmax state m, l per row in registers of threads with (tid % 4 == 0).
    // Each thread tid owns one row scalar `m_row` / `l_row` when updating s_s[tid], which only uses tids 0..31.
    float m_val = -INFINITY;
    float l_val = 0.0f;
    // Also each lane in `o_frag` belongs to row `fr = ((lane / 4) & 4) + (lane / 2) % 4` inside `simd * 8`.
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint my_row = simd * 8 + fr;

    const device float *k_base = arena + p.z + h * FA_D;
    const device float *v_base = arena + p.v + h * FA_D;
    const uint total_keys = p.rows;

    for (uint c0 = 0; c0 < total_keys; c0 += FA_BC) {
        const uint k_end = min(FA_BC, total_keys - c0);

        // Cooperatively stage K[c0..c0+k_end, 0..96] -> kv_s (128 threads, 1536 floats = 12 each).
        for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
            const uint kr = idx / FA_D;
            const uint kc = idx % FA_D;
            kv_s[kr * FA_KV_STRIDE + kc] = (kr < k_end) ? k_base[ulong(c0 + kr) * p.zs + kc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q[8x96] @ K^T[96x16] -> s_s[simd*8..][0..16]
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_float8x8 kf0, kf1;
            simdgroup_load(kf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_load(kf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(s_acc[0], q_frag[d], kf0, s_acc[0]);
            simdgroup_multiply_accumulate(s_acc[1], q_frag[d], kf1, s_acc[1]);
        }
        simdgroup_store(s_acc[0], s_s + (simd * 8) * FA_S_STRIDE + 0, FA_S_STRIDE);
        simdgroup_store(s_acc[1], s_s + (simd * 8) * FA_S_STRIDE + 8, FA_S_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 0..k_end for rows 0..31 (one thread per row: tid < 32), while preparing V load after barrier.
        if (tid < FA_BR) {
            threadgroup float *sr = s_s + tid * FA_S_STRIDE;
            float block_max = -INFINITY;
            for (uint j = 0; j < k_end; ++j) {
                const float v = sr[j] * p.scale;
                sr[j] = v;
                block_max = max(block_max, v);
            }
            const float m_new = max(m_val, block_max);
            const float alpha = (l_val == 0.0f) ? 0.0f : exp(m_val - m_new);
            row_alpha[tid] = alpha;
            float block_sum = 0.0f;
            for (uint j = 0; j < k_end; ++j) {
                const float e = exp(sr[j] - m_new);
                sr[j] = e;
                block_sum += e;
            }
            for (uint j = k_end; j < FA_BC; ++j) sr[j] = 0.0f;
            m_val = m_new;
            l_val = l_val * alpha + block_sum;
        }

        // Load V[c0..c0+k_end, 0..96] into kv_s while synchronizing before P @ V.
        // Safe because K is no longer needed and V writes to kv_s while softmax writes to s_s & row_alpha!
        for (uint idx = tid; idx < FA_BC * FA_D; idx += 128) {
            const uint vr = idx / FA_D;
            const uint vc = idx % FA_D;
            kv_s[vr * FA_KV_STRIDE + vc] = (vr < k_end) ? v_base[ulong(c0 + vr) * p.vs + vc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_frag by alpha[my_row] then accumulate P[8x16] @ V[16x96]
        const float alpha = row_alpha[my_row];
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            o_frag[d].thread_elements()[0] *= alpha;
            o_frag[d].thread_elements()[1] *= alpha;
        }
        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, s_s + (simd * 8) * FA_S_STRIDE + 0, FA_S_STRIDE);
        simdgroup_load(p1, s_s + (simd * 8) * FA_S_STRIDE + 8, FA_S_STRIDE);
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            simdgroup_float8x8 vf0, vf1;
            simdgroup_load(vf0, kv_s + 0 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_load(vf1, kv_s + 8 * FA_KV_STRIDE + d * 8, FA_KV_STRIDE);
            simdgroup_multiply_accumulate(o_frag[d], p0, vf0, o_frag[d]);
            simdgroup_multiply_accumulate(o_frag[d], p1, vf1, o_frag[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store o_frag temporarily into kv_s to divide by l_val cleanly? Wait: we only need 32 floats for inv_l!
    if (tid < FA_BR) row_alpha[tid] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_l = row_alpha[my_row];
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint global_row = r0 + my_row;
    if (global_row < p.rows) {
        device float *out = arena + p.y + ulong(global_row) * p.ys + h * FA_D;
        #pragma unroll
        for (uint d = 0; d < 12; ++d) {
            out[d * 8 + fc + 0] = o_frag[d].thread_elements()[0] * inv_l;
            out[d * 8 + fc + 1] = o_frag[d].thread_elements()[1] * inv_l;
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

// ---- Decoder M=1 kernels ---------------------------------------------------

// Token embedding lookup from affine Q8 table (reads token_id from p.pos OR arena_u32[p.z] when CO_INDIRECT_TOK).
kernel void co_embed_lookup_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                               constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.n) return;
    const uint tok_id = (p.flags & CO_INDIRECT_TOK)
        ? reinterpret_cast<const device uint *>(arena + p.z)[0]
        : p.pos;
    const uint grp = id / p.group_size;
    const uint groups_per_row = p.n / p.group_size;
    const device uchar *codes = wbuf + p.w + ulong(tok_id) * p.n;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(tok_id) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(tok_id) * groups_per_row;
    arena[p.y + id] = float(scales[grp]) * float(codes[id]) + float(biases[grp]);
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

// 2-row and 4-row-per-simdgroup M=1 Q8 GEMVs (8 elems/lane, shift group idx, x-reuse).
kernel void co_gemv_q8_2r(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                          constant CK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint base_row = (id / 32) * 2;
    if (base_row >= p.m) return;
    const uint gshift = (p.group_size == 32u) ? 5u : 6u;
    const uint groups_per_row = p.n >> gshift;
    const device float *x = arena + p.x;

    const device uchar *c0 = wbuf + p.w + ulong(base_row + 0) * p.n;
    const device uchar *c1 = wbuf + p.w + ulong(base_row + 1) * p.n;
    const device half *s0 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 0) * groups_per_row;
    const device half *s1 = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(base_row + 1) * groups_per_row;
    const device half *b0 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 0) * groups_per_row;
    const device half *b1 = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(base_row + 1) * groups_per_row;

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
        if (p.flags & CO_ADD) {
            arena[p.y + base_row + 0] += r0;
            arena[p.y + base_row + 1] += r1;
        } else {
            arena[p.y + base_row + 0] = r0;
            arena[p.y + base_row + 1] = r1;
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
