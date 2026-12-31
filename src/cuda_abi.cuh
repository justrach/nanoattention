#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define FULL_MASK 0xffffffffu

// Mirror of Params in src/mega/gpu.zig (160 bytes)
struct MK {
    uint64_t w, s, b;
    uint32_t rows, row0, pos, pad_r;
    uint32_t x, xs, y, ys, z, zs;
    uint32_t n, m, dtype, bits, group, sdtype, bdtype, flags;
    uint32_t heads, kv_heads, dim, window, capacity, taps, rot, every;
    uint32_t kind, act_a, act_b, pad_k;
    float eps, scale, pad_f0, pad_f1;
};
static_assert(sizeof(MK) == 160, "MK must be 160 bytes");

// Mirror of ExpertParams in src/mega/gpu.zig (96 bytes)
struct MKExpert {
    uint64_t w, s, amax, denominator;
    uint32_t rows, row0, x, xs, routes, rs, y, ys;
    uint32_t k, n, experts, top_k, nvfp4, round_bf16;
    float gate_cap, up_cap;
};
static_assert(sizeof(MKExpert) == 96, "MKExpert must be 96 bytes");

// Mirror of Mat in src/mega/gpu.zig (48 bytes)
struct MKMat {
    uint64_t w, s, b;
    uint32_t m, y, ys, sdtype, bdtype, pad;
};
static_assert(sizeof(MKMat) == 48, "MKMat must be 48 bytes");

// Mirror of ParamsX in src/mega/gpu.zig (464 bytes)
struct MKX {
    MK p;
    MKMat mat[6];
    uint32_t count, act_a, act_b, kind;
};
static_assert(sizeof(MKX) == 160 + 6 * 48 + 16, "MKX must be 464 bytes");

// Mirror of LSAParams in src/mega/gpu.zig (240 bytes)
struct MKLSA {
    uint64_t off_head_scores, off_tg_stats, off_head_lse, off_scores, off_hist;
    uint64_t off_cand_count, off_cand_m, off_cand_u, off_fine_cand, off_fine_count;
    uint64_t rel_w_off;
    uint32_t units, rows, row0, pos0, row_step, unit_offset;
    uint32_t dim, heads, kv_heads, capacity;
    uint32_t q_off, q_stride, sink_off, sink_stride, bias_off, bias_stride, out_off, out_stride;
    uint32_t m, budget_blocks, window_blocks, coarse_cap;
    uint32_t pooled_meta_bytes, pooled_row_bytes, start_blk, num_blks;
    uint32_t list_stride, score_stride, head_score_stride, cand_cap, score_tiles_x;
    uint32_t stage_mode, bq_tile, taps, flags, has_sink;
    float scale;
    uint32_t tile_items;
};
static_assert(sizeof(MKLSA) == 240, "MKLSA must be 240 bytes");

enum : uint32_t {
    MK_ROUND_BF16 = 1u,
    MK_HAS_WEIGHT = 2u,
    MK_FAST_TRIG  = 4u,
    MK_DEC_GATED  = 8u,
    MK_ROUND_OUT  = 16u,
    MK_BIAS16     = 32u,
    MK_FIXED_TAPS = 128u,
    MK_ADD_ONE    = 256u,
    MK_FULL_WEIGHT = 512u,
};

enum : uint8_t {
    MK_QFMT_BF16  = 0,
    MK_QFMT_Q8    = 1,
    MK_QFMT_NVFP4 = 2,
};

struct QuantEntry {
    uint64_t w_off;
    uint32_t m;
    uint32_t n;
    uint8_t fmt;
    uint8_t used;
    uint16_t pad;
    uint8_t* d_q;
    void* d_s;
    float* d_r;
};

struct QuantCache {
    QuantEntry* entries;
    uint32_t cap;
    uint32_t count;
};

struct CudaBuf {
    void* dev;
    void* host;
    size_t len;
    int wrapped;
    QuantCache* qcache;
};

static constexpr int CUDA_GRAPH_CACHE_CAP = 64;
static constexpr int CUDA_GRAPH_SEEN_CAP = 128;
static constexpr int CUDA_SWA_SKIP_RING = 4;
static constexpr int CUDA_STAGE_SLAB_RING = 2;
static constexpr size_t CUDA_STAGE_SLAB_MAX_BYTES = 64ull * 1024ull * 1024ull;

struct FcUploadSpan {
    void* dst_buf;
    size_t dst_off;
    const void* src_host;
    size_t bytes;
};

struct CudaGraphEntry {
    uint64_t key;
    cudaGraphExec_t exec;
    uint64_t last_used;
    uint64_t dispatches;
};

struct CudaCtx {
    cudaStream_t stream;
    cublasHandle_t cublas;
    cublasLtHandle_t cublas_lt;
    void* d_cublas_ws;
    size_t cublas_ws_bytes;
    uint16_t* d_bf16_act;
    size_t bf16_act_cap;
    float* d_tmp;
    size_t tmp_cap;
    void* d_moe_scratch;
    size_t moe_scratch_cap;
    void* d_gdn_ws;
    size_t gdn_ws_cap;
    void* d_qsa_ws;
    size_t qsa_ws_cap;
    float* d_attn_part;
    size_t attn_part_cap;
    float* d_moe_part;
    size_t moe_part_cap;
    bool moe_cache_valid;
    const void* moe_routes_buf;
    uint32_t moe_routes_off, moe_rs, moe_row0, moe_rows, moe_experts, moe_top_k;
    uint32_t* d_step_pos;
    uint32_t* d_slot_pos;
    uint32_t slot_pos_cap;
    uint32_t active_slots;
    uint32_t slot_max_pos;
    uint32_t* d_swa_skip_pos;
    uint32_t swa_skip_cap;
    uint32_t* h_swa_skip_ring[CUDA_SWA_SKIP_RING];
    cudaEvent_t ev_swa_skip[CUDA_SWA_SKIP_RING];
    bool swa_skip_ring_used[CUDA_SWA_SKIP_RING];
    uint32_t swa_skip_ring_idx;
    uint8_t* h_stage_slab[CUDA_STAGE_SLAB_RING];
    size_t h_stage_cap[CUDA_STAGE_SLAB_RING];
    cudaEvent_t ev_stage[CUDA_STAGE_SLAB_RING];
    bool stage_ring_used[CUDA_STAGE_SLAB_RING];
    uint32_t stage_ring_idx;
    uint32_t kv_dtype;
    uint32_t gdn_dtype;
    cudaEvent_t ev_start;
    cudaEvent_t ev_mid;
    cudaEvent_t ev_stop;
    bool has_work;
    bool has_mid;
    bool stream_dirty;
    bool capturing;
    bool pdl_enabled;
    uint32_t target_quant;
    uint64_t capture_key;
    uint64_t capture_dispatches_start;
    uint64_t graph_clock;
    uint64_t graph_launches;
    uint64_t graph_captures;
    uint64_t graph_seen_keys[CUDA_GRAPH_SEEN_CAP];
    uint32_t graph_seen_hits[CUDA_GRAPH_SEEN_CAP];
    uint64_t graph_seen_last[CUDA_GRAPH_SEEN_CAP];
    int graph_min_hits_override;
    CudaGraphEntry graphs[CUDA_GRAPH_CACHE_CAP];
    uint64_t submissions;
    uint64_t dispatches;
    uint64_t barriers;
    double gpu_seconds;
    char device_name[256];
};

void cuda_set_error(const char* fmt, ...);

#define CUDA_OK(expr)                                                          \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            cuda_set_error("%s:%d: CUDA error: %s", __FILE__, __LINE__,        \
                           cudaGetErrorString(_err));                          \
            return 0;                                                          \
        }                                                                      \
    } while (0)

#define CUBLAS_OK(expr)                                                        \
    do {                                                                       \
        cublasStatus_t _st = (expr);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            cuda_set_error("%s:%d: cuBLAS error %d", __FILE__, __LINE__,       \
                           (int)_st);                                          \
            return 0;                                                          \
        }                                                                      \
    } while (0)

int cuda_ensure_bf16_act(CudaCtx* ctx, size_t elems);
int cuda_ensure_moe_scratch(CudaCtx* ctx, size_t bytes);
int cuda_ensure_gdn_ws(CudaCtx* ctx, size_t bytes);
int cuda_ensure_qsa_ws(CudaCtx* ctx, size_t bytes);
int cuda_ensure_attn_part(CudaCtx* ctx, size_t floats);
int cuda_ensure_moe_part(CudaCtx* ctx, size_t floats);
int cuda_ensure_tmp(CudaCtx* ctx, size_t floats);
int cuda_prealloc_decode(CudaCtx* ctx);
int cuda_prealloc_batch(CudaCtx* ctx, uint32_t max_rows);
int cuda_warmup_attention_kernels(CudaCtx* ctx);

int cuda_bf16_linear(
    CudaCtx* ctx,
    const float* x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* w_base, uint64_t w_byte_off,
    float* y_base, uint32_t y_off, uint32_t ys,
    uint32_t rows, uint32_t row0, uint32_t m, uint32_t n, uint32_t flags);

int dispatch_inkling_kernel(
    CudaCtx* ctx, const char* name, CudaBuf** bufs, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group);

int dispatch_dflash2_kernel(
    CudaCtx* ctx, const char* name, CudaBuf** bufs, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group);

// ---- Device math and decode helpers matching kernels.metal & inkling_ops.metal ----

__device__ __forceinline__ float mk_bits_to_f32(uint32_t u) {
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t mk_f32_to_bits(float v) {
    return __float_as_uint(v);
}

__device__ __forceinline__ uint16_t mk_f32_to_bf16_rne(float v) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) return (uint16_t)((bits >> 16) | 0x0040u);
        return (uint16_t)(bits >> 16);
    }
    bits = bits + 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

__device__ __forceinline__ float mk_bf16(float v) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) return v;
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mk_bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float mk_f16_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float mk_load(const uint8_t* base, uint64_t offset, uint32_t dtype, uint64_t i) {
    if (dtype == 0u) {
        if ((offset & 3u) == 0u) return ((const float*)(base + offset))[i];
        const uint8_t* q = base + offset + i * 4ull;
        uint32_t u = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
        return __uint_as_float(u);
    }
    uint16_t h;
    if ((offset & 1u) == 0u) {
        h = ((const uint16_t*)(base + offset))[i];
    } else {
        const uint8_t* q = base + offset + i * 2ull;
        h = (uint16_t)((uint32_t)q[0] | ((uint32_t)q[1] << 8));
    }
    return dtype == 1u ? mk_f16_u16_to_f32(h) : mk_bf16_u16_to_f32(h);
}

__device__ __forceinline__ float4 mk_load_bf16_4(const uint8_t* base, uint64_t offset, uint64_t i4) {
    uint64_t addr_off = offset + i4 * 8ull;
    if ((addr_off & 7ull) == 0ull) {
        uint2 raw = *reinterpret_cast<const uint2*>(base + addr_off);
        return make_float4(
            mk_bf16_u16_to_f32((uint16_t)(raw.x & 0xffffu)),
            mk_bf16_u16_to_f32((uint16_t)(raw.x >> 16)),
            mk_bf16_u16_to_f32((uint16_t)(raw.y & 0xffffu)),
            mk_bf16_u16_to_f32((uint16_t)(raw.y >> 16)));
    }
    uint64_t base_idx = i4 * 4ull;
    return make_float4(
        mk_load(base, offset, 2u, base_idx + 0ull),
        mk_load(base, offset, 2u, base_idx + 1ull),
        mk_load(base, offset, 2u, base_idx + 2ull),
        mk_load(base, offset, 2u, base_idx + 3ull));
}

__device__ __forceinline__ float mk_code(const uint8_t* w, uint64_t offset, uint32_t bits, uint64_t i) {
    uint64_t bit = i * bits;
    uint32_t lo = w[offset + bit / 8ull];
    uint32_t value = lo >> (bit % 8ull);
    if (bit % 8ull + bits > 8ull) value |= (uint32_t)w[offset + bit / 8ull + 1ull] << (8u - (uint32_t)(bit % 8ull));
    return (float)(value & ((1u << bits) - 1u));
}

__device__ __forceinline__ float mk_sigmoid(float x) {
    float y = 1.0f / (1.0f + expf(fabsf(x)));
    return x < 0.0f ? y : (1.0f - y);
}

__device__ __forceinline__ float mk_act(float x, uint32_t act) {
    if (act == 1u) return x * mk_sigmoid(x);
    if (act == 2u) return mk_sigmoid(x);
    if (act == 3u) return tanhf(x);
    return x;
}

__device__ __forceinline__ float mk_fp8_e4m3(uint8_t code) {
    int exponent = (code >> 3) & 15;
    uint32_t mantissa = code & 7u;
    if (exponent == 15 && mantissa == 7u) return __uint_as_float(0x7fc00000u);
    float value = (exponent == 0) ? ldexpf((float)mantissa, -9) : ldexpf(1.0f + (float)mantissa * 0.125f, exponent - 7);
    return (code & 128u) ? -value : value;
}

__device__ __forceinline__ float mk_fp4_e2m1(uint32_t code) {
    constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, off));
    return v;
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(FULL_MASK, v, off));
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(FULL_MASK, v, off));
    return v;
}

