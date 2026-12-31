#include "cuda_abi.cuh"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static thread_local char g_err[1024] = {0};

void cuda_set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
}

__global__ void k_set_u32(uint32_t* dst, uint32_t val) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) *dst = val;
}

struct TokPack8 {
    uint32_t v[8];
};

__global__ void k_set_tokens8(
    uint32_t* arena, uint32_t off, uint32_t stride, uint32_t count, TokPack8 pack) {
    uint32_t i = threadIdx.x;
    if (i < count) arena[(uint64_t)off + (uint64_t)i * stride] = pack.v[i];
}

__global__ void k_fill_u4(uint4* dst, uint64_t n4, uint4 pattern) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = pattern;
}

__global__ void k_fill_u8_tail(uint8_t* dst, uint64_t start, uint64_t end, uint8_t v) {
    uint64_t i = start + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < end) dst[i] = v;
}

__global__ void k_fill_f32_tail(float* dst, uint64_t n, float v) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = v;
}

int cuda_ensure_bf16_act(CudaCtx* ctx, size_t elems) {
    if (elems <= ctx->bf16_act_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_bf16_act(%zu) inside CUDA graph capture", elems);
        return 0;
    }
    if (ctx->d_bf16_act) {
        CUDA_OK(cudaFree(ctx->d_bf16_act));
        ctx->d_bf16_act = nullptr;
        ctx->bf16_act_cap = 0;
    }
    size_t cap = elems < 4096 ? 4096 : elems;
    CUDA_OK(cudaMalloc(&ctx->d_bf16_act, cap * sizeof(uint16_t)));
    ctx->bf16_act_cap = cap;
    return 1;
}

int cuda_ensure_moe_scratch(CudaCtx* ctx, size_t bytes) {
    if (bytes <= ctx->moe_scratch_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_moe_scratch(%zu) inside CUDA graph capture", bytes);
        return 0;
    }
    if (ctx->d_moe_scratch) {
        CUDA_OK(cudaFree(ctx->d_moe_scratch));
        ctx->d_moe_scratch = nullptr;
        ctx->moe_scratch_cap = 0;
    }
    size_t cap = bytes < 65536 ? 65536 : bytes;
    CUDA_OK(cudaMalloc(&ctx->d_moe_scratch, cap));
    ctx->moe_scratch_cap = cap;
    return 1;
}

int cuda_ensure_gdn_ws(CudaCtx* ctx, size_t bytes) {
    if (bytes <= ctx->gdn_ws_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_gdn_ws(%zu) inside CUDA graph capture", bytes);
        return 0;
    }
    if (ctx->d_gdn_ws) {
        CUDA_OK(cudaFree(ctx->d_gdn_ws));
        ctx->d_gdn_ws = nullptr;
        ctx->gdn_ws_cap = 0;
    }
    size_t cap = bytes < 65536 ? 65536 : bytes;
    CUDA_OK(cudaMalloc(&ctx->d_gdn_ws, cap));
    ctx->gdn_ws_cap = cap;
    return 1;
}

int cuda_ensure_qsa_ws(CudaCtx* ctx, size_t bytes) {
    if (bytes <= ctx->qsa_ws_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_qsa_ws(%zu) inside CUDA graph capture", bytes);
        return 0;
    }
    if (ctx->d_qsa_ws) {
        CUDA_OK(cudaFree(ctx->d_qsa_ws));
        ctx->d_qsa_ws = nullptr;
        ctx->qsa_ws_cap = 0;
    }
    size_t cap = bytes < 65536 ? 65536 : bytes;
    CUDA_OK(cudaMalloc(&ctx->d_qsa_ws, cap));
    ctx->qsa_ws_cap = cap;
    return 1;
}

int cuda_ensure_attn_part(CudaCtx* ctx, size_t floats) {
    if (floats <= ctx->attn_part_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_attn_part(%zu) inside CUDA graph capture", floats);
        return 0;
    }
    if (ctx->d_attn_part) {
        CUDA_OK(cudaFree(ctx->d_attn_part));
        ctx->d_attn_part = nullptr;
        ctx->attn_part_cap = 0;
    }
    size_t cap = floats < 65536 ? 65536 : floats;
    CUDA_OK(cudaMalloc(&ctx->d_attn_part, cap * sizeof(float)));
    ctx->attn_part_cap = cap;
    return 1;
}

int cuda_ensure_moe_part(CudaCtx* ctx, size_t floats) {
    if (floats <= ctx->moe_part_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_moe_part(%zu) inside CUDA graph capture", floats);
        return 0;
    }
    if (ctx->d_moe_part) {
        CUDA_OK(cudaFree(ctx->d_moe_part));
        ctx->d_moe_part = nullptr;
        ctx->moe_part_cap = 0;
    }
    size_t cap = floats < 65536 ? 65536 : floats;
    CUDA_OK(cudaMalloc(&ctx->d_moe_part, cap * sizeof(float)));
    ctx->moe_part_cap = cap;
    return 1;
}

int cuda_ensure_tmp(CudaCtx* ctx, size_t floats) {
    if (floats <= ctx->tmp_cap) return 1;
    if (ctx->capturing) {
        cuda_set_error("cuda_ensure_tmp(%zu) inside CUDA graph capture", floats);
        return 0;
    }
    if (ctx->d_tmp) {
        CUDA_OK(cudaFree(ctx->d_tmp));
        ctx->d_tmp = nullptr;
        ctx->tmp_cap = 0;
    }
    size_t cap = floats < 65536 ? 65536 : floats;
    CUDA_OK(cudaMalloc(&ctx->d_tmp, cap * sizeof(float)));
    ctx->tmp_cap = cap;
    return 1;
}

int cuda_prealloc_batch(CudaCtx* ctx, uint32_t max_rows) {
    size_t rows = (max_rows > 8u) ? (size_t)max_rows : 8ull;
    if (!cuda_ensure_bf16_act(ctx, rows * 16384ull)) return 0;
    if (!cuda_ensure_moe_scratch(ctx, 262144ull)) return 0;
    size_t moe_part_floats = rows * 8ull * 2048ull;
    if (moe_part_floats < 8ull * 8ull * 8192ull) moe_part_floats = 8ull * 8ull * 8192ull;
    if (!cuda_ensure_moe_part(ctx, moe_part_floats)) return 0;
    size_t attn_part_floats = rows * 64ull * 260ull;
    if (attn_part_floats < 4259840ull) attn_part_floats = 4259840ull;
    if (!cuda_ensure_attn_part(ctx, attn_part_floats)) return 0;
    if (!cuda_ensure_tmp(ctx, 8ull * 262144ull)) return 0;
    return 1;
}

int cuda_prealloc_decode(CudaCtx* ctx) {
    return cuda_prealloc_batch(ctx, 8u);
}

struct StatsC {
    uint64_t submissions;
    uint64_t dispatches;
    uint64_t barriers;
    double gpu_seconds;
};

extern "C" {

void* fm_open(const char* source) {
    (void)source;
    g_err[0] = 0;
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        cuda_set_error("cudaSetDevice(0): %s", cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaFree(nullptr);
    if (err != cudaSuccess) {
        cuda_set_error("cudaFree(0): %s", cudaGetErrorString(err));
        return nullptr;
    }
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        cuda_set_error("cudaGetDeviceProperties: %s", cudaGetErrorString(err));
        return nullptr;
    }
    CudaCtx* ctx = (CudaCtx*)calloc(1, sizeof(CudaCtx));
    if (!ctx) {
        cuda_set_error("OOM CudaCtx");
        return nullptr;
    }
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", prop.name);
    ctx->pdl_enabled = (prop.major >= 9);
    if (const char* pdl = getenv("NANO_CUDA_PDL")) {
        if (strcmp(pdl, "0") == 0 || strcmp(pdl, "false") == 0) ctx->pdl_enabled = false;
        else if (strcmp(pdl, "1") == 0 || strcmp(pdl, "true") == 0) ctx->pdl_enabled = true;
    }
    ctx->graph_min_hits_override = -1;
    if (const char* mh = getenv("NANO_CUDA_GRAPH_MIN_HITS")) {
        char* end = nullptr;
        long v = strtol(mh, &end, 10);
        if (end != mh && v >= 0 && v <= 1000000) ctx->graph_min_hits_override = (int)v;
    }
    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        cuda_set_error("cudaStreamCreateWithFlags failed");
        free(ctx);
        return nullptr;
    }
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        cuda_set_error("cublas init failed");
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    if (cublasSetAtomicsMode(ctx->cublas, CUBLAS_ATOMICS_NOT_ALLOWED) != CUBLAS_STATUS_SUCCESS) {
        cuda_set_error("cublasSetAtomicsMode failed");
        cublasDestroy(ctx->cublas);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    ctx->cublas_ws_bytes = 32ull * 1024ull * 1024ull;
    err = cudaMalloc(&ctx->d_cublas_ws, ctx->cublas_ws_bytes);
    if (err != cudaSuccess ||
        cublasSetWorkspace(ctx->cublas, ctx->d_cublas_ws, ctx->cublas_ws_bytes) != CUBLAS_STATUS_SUCCESS) {
        cuda_set_error("cublas workspace alloc/set failed: %s", cudaGetErrorString(err));
        cublasDestroy(ctx->cublas);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    if (cublasLtCreate(&ctx->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        cuda_set_error("cublasLtCreate failed");
        cublasDestroy(ctx->cublas);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    err = cudaMalloc(&ctx->d_step_pos, sizeof(uint32_t));
    if (err != cudaSuccess || cudaMemset(ctx->d_step_pos, 0, sizeof(uint32_t)) != cudaSuccess) {
        cuda_set_error("d_step_pos alloc failed: %s", cudaGetErrorString(err));
        if (ctx->d_step_pos) cudaFree(ctx->d_step_pos);
        if (ctx->d_slot_pos) cudaFree(ctx->d_slot_pos);
        cublasLtDestroy(ctx->cublas_lt);
        cublasDestroy(ctx->cublas);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    ctx->swa_skip_cap = 512u;
    err = cudaMalloc(&ctx->d_swa_skip_pos, (size_t)ctx->swa_skip_cap * sizeof(uint32_t));
    if (err != cudaSuccess || cudaMemset(ctx->d_swa_skip_pos, 0, (size_t)ctx->swa_skip_cap * sizeof(uint32_t)) != cudaSuccess) {
        cuda_set_error("d_swa_skip_pos alloc failed: %s", cudaGetErrorString(err));
        if (ctx->d_swa_skip_pos) cudaFree(ctx->d_swa_skip_pos);
        cudaFree(ctx->d_step_pos);
        cublasLtDestroy(ctx->cublas_lt);
        cublasDestroy(ctx->cublas);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        cudaStreamDestroy(ctx->stream);
        free(ctx);
        return nullptr;
    }
    for (int i = 0; i < CUDA_SWA_SKIP_RING; ++i) {
        err = cudaHostAlloc(&ctx->h_swa_skip_ring[i], (size_t)ctx->swa_skip_cap * sizeof(uint32_t), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            cuda_set_error("h_swa_skip_ring alloc failed: %s", cudaGetErrorString(err));
            for (int j = 0; j < i; ++j) {
                cudaFreeHost(ctx->h_swa_skip_ring[j]);
                cudaEventDestroy(ctx->ev_swa_skip[j]);
            }
            cudaFree(ctx->d_swa_skip_pos);
            cudaFree(ctx->d_step_pos);
            cublasLtDestroy(ctx->cublas_lt);
            cublasDestroy(ctx->cublas);
            if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
            cudaStreamDestroy(ctx->stream);
            free(ctx);
            return nullptr;
        }
        memset(ctx->h_swa_skip_ring[i], 0, (size_t)ctx->swa_skip_cap * sizeof(uint32_t));
        cudaEventCreateWithFlags(&ctx->ev_swa_skip[i], cudaEventDisableTiming);
        ctx->swa_skip_ring_used[i] = false;
    }
    for (int i = 0; i < CUDA_STAGE_SLAB_RING; ++i) {
        ctx->h_stage_slab[i] = nullptr;
        ctx->h_stage_cap[i] = 0;
        cudaEventCreateWithFlags(&ctx->ev_stage[i], cudaEventDisableTiming);
        ctx->stage_ring_used[i] = false;
    }
    cudaEventCreate(&ctx->ev_start);
    cudaEventCreate(&ctx->ev_mid);
    cudaEventCreate(&ctx->ev_stop);
    return ctx;
}

static void destroy_graphs(CudaCtx* ctx) {
    for (int i = 0; i < CUDA_GRAPH_CACHE_CAP; ++i) {
        if (ctx->graphs[i].exec) {
            cudaGraphExecDestroy(ctx->graphs[i].exec);
            ctx->graphs[i] = CudaGraphEntry{};
        }
    }
    memset(ctx->graph_seen_keys, 0, sizeof(ctx->graph_seen_keys));
    memset(ctx->graph_seen_hits, 0, sizeof(ctx->graph_seen_hits));
    memset(ctx->graph_seen_last, 0, sizeof(ctx->graph_seen_last));
}

void fm_close(void* handle) {
    if (!handle) return;
    CudaCtx* ctx = (CudaCtx*)handle;
    cudaStreamSynchronize(ctx->stream);
    destroy_graphs(ctx);
    if (ctx->d_step_pos) cudaFree(ctx->d_step_pos);
    if (ctx->d_slot_pos) cudaFree(ctx->d_slot_pos);
    if (ctx->d_swa_skip_pos) cudaFree(ctx->d_swa_skip_pos);
    for (int i = 0; i < CUDA_SWA_SKIP_RING; ++i) {
        if (ctx->h_swa_skip_ring[i]) cudaFreeHost(ctx->h_swa_skip_ring[i]);
        if (ctx->ev_swa_skip[i]) cudaEventDestroy(ctx->ev_swa_skip[i]);
    }
    for (int i = 0; i < CUDA_STAGE_SLAB_RING; ++i) {
        if (ctx->h_stage_slab[i]) cudaFreeHost(ctx->h_stage_slab[i]);
        if (ctx->ev_stage[i]) cudaEventDestroy(ctx->ev_stage[i]);
    }
    if (ctx->d_bf16_act) cudaFree(ctx->d_bf16_act);
    if (ctx->d_tmp) cudaFree(ctx->d_tmp);
    if (ctx->d_moe_scratch) cudaFree(ctx->d_moe_scratch);
    if (ctx->d_gdn_ws) cudaFree(ctx->d_gdn_ws);
    if (ctx->d_qsa_ws) cudaFree(ctx->d_qsa_ws);
    if (ctx->d_attn_part) cudaFree(ctx->d_attn_part);
    if (ctx->d_moe_part) cudaFree(ctx->d_moe_part);
    cudaEventDestroy(ctx->ev_start);
    cudaEventDestroy(ctx->ev_mid);
    cudaEventDestroy(ctx->ev_stop);
    cublasLtDestroy(ctx->cublas_lt);
    cublasDestroy(ctx->cublas);
    if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}

int fm_is_m3_ultra(void* handle) {
    (void)handle;
    return 0;
}

const char* fm_device_name(void* handle) {
    if (!handle) return "CUDA";
    return ((CudaCtx*)handle)->device_name;
}

const char* fm_error(void) {
    return g_err[0] ? g_err : "unknown error";
}

int fm_finish(void* handle) {
    CudaCtx* ctx = (CudaCtx*)handle;
    if (!ctx) return 0;
    if (ctx->capturing) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(ctx->stream, &g);
        if (g) cudaGraphDestroy(g);
        ctx->capturing = false;
        ctx->moe_cache_valid = false;
    }
    if (ctx->has_work) {
        CUDA_OK(cudaEventRecord(ctx->ev_stop, ctx->stream));
    }
    if (ctx->has_work || ctx->stream_dirty) {
        CUDA_OK(cudaStreamSynchronize(ctx->stream));
    }
    if (ctx->has_work) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop);
        ctx->gpu_seconds += (double)ms * 1e-3;
        ctx->has_work = false;
        ctx->submissions += 1;
    }
    ctx->has_mid = false;
    ctx->stream_dirty = false;
    return 1;
}

int fm_profile_begin(void* handle) {
    (void)handle;
    return 1;
}

void* fm_alloc(void* handle, size_t len) {
    (void)handle;
    size_t sz = len ? len : 4;
    void* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, sz);
    if (err != cudaSuccess) {
        cuda_set_error("cudaMalloc(%zu): %s", sz, cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaMemset(dev, 0, sz);
    if (err != cudaSuccess) {
        cuda_set_error("cudaMemset(%zu): %s", sz, cudaGetErrorString(err));
        cudaFree(dev);
        return nullptr;
    }
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof(CudaBuf));
    if (!buf) {
        cudaFree(dev);
        cuda_set_error("OOM CudaBuf");
        return nullptr;
    }
    buf->dev = dev;
    buf->host = nullptr;
    buf->len = len;
    buf->wrapped = 0;
    return buf;
}

void* fm_wrap(void* handle, void* host_ptr, size_t len) {
    (void)handle;
    size_t sz = len ? len : 4;
    void* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, sz);
    if (err != cudaSuccess) {
        cuda_set_error("cudaMalloc wrap(%zu): %s", sz, cudaGetErrorString(err));
        return nullptr;
    }
    if (len > 0) {
        err = cudaMemcpy(dev, host_ptr, len, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cuda_set_error("cudaMemcpy H2D(%zu): %s", len, cudaGetErrorString(err));
            cudaFree(dev);
            return nullptr;
        }
    }
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof(CudaBuf));
    if (!buf) {
        cudaFree(dev);
        cuda_set_error("OOM CudaBuf");
        return nullptr;
    }
    buf->dev = dev;
    buf->host = host_ptr;
    buf->len = len;
    buf->wrapped = 1;
    return buf;
}

void* fc_wrap_aligned(
    void* handle, const void* host_ptr,
    const uint64_t* src_offs, const uint64_t* dst_offs, const uint64_t* lens,
    size_t count, size_t total_gpu_bytes) {
    (void)handle;
    size_t sz = total_gpu_bytes ? total_gpu_bytes : 4;
    void* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, sz);
    if (err != cudaSuccess) {
        cuda_set_error("cudaMalloc wrapAligned(%zu): %s", sz, cudaGetErrorString(err));
        return nullptr;
    }
    constexpr size_t STAGE_CAP = 64ull * 1024ull * 1024ull;
    uint8_t* stage = (uint8_t*)malloc(STAGE_CAP);
    if (!stage) {
        cudaFree(dev);
        cuda_set_error("OOM wrapAligned stage");
        return nullptr;
    }
    size_t batch_dst = 0;
    size_t batch_len = 0;
    auto flush_stage = [&]() -> bool {
        if (batch_len == 0) return true;
        err = cudaMemcpy((uint8_t*)dev + batch_dst, stage, batch_len, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cuda_set_error("cudaMemcpy H2D wrapAligned(%zu): %s", batch_len, cudaGetErrorString(err));
            return false;
        }
        batch_len = 0;
        return true;
    };
    for (size_t i = 0; i < count; ++i) {
        uint64_t s = src_offs[i];
        uint64_t d = dst_offs[i];
        uint64_t l = lens[i];
        if (l == 0ull) continue;
        if (l >= STAGE_CAP) {
            if (!flush_stage()) { free(stage); cudaFree(dev); return nullptr; }
            err = cudaMemcpy((uint8_t*)dev + d, (const uint8_t*)host_ptr + s, (size_t)l, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                cuda_set_error("cudaMemcpy H2D wrapAligned large(%zu): %s", (size_t)l, cudaGetErrorString(err));
                free(stage);
                cudaFree(dev);
                return nullptr;
            }
            continue;
        }
        if (batch_len > 0 && ((size_t)d + (size_t)l - batch_dst) > STAGE_CAP) {
            if (!flush_stage()) { free(stage); cudaFree(dev); return nullptr; }
        }
        if (batch_len == 0) batch_dst = (size_t)d;
        size_t rel = (size_t)d - batch_dst;
        if (rel > batch_len) memset(stage + batch_len, 0, rel - batch_len);
        memcpy(stage + rel, (const uint8_t*)host_ptr + s, (size_t)l);
        batch_len = rel + (size_t)l;
    }
    if (!flush_stage()) { free(stage); cudaFree(dev); return nullptr; }
    free(stage);
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof(CudaBuf));
    if (!buf) {
        cudaFree(dev);
        cuda_set_error("OOM CudaBuf");
        return nullptr;
    }
    buf->dev = dev;
    buf->host = (void*)host_ptr;
    buf->len = total_gpu_bytes;
    buf->wrapped = 1;
    return buf;
}

void* fm_contents(void* buf_handle) {
    if (!buf_handle) return nullptr;
    return ((CudaBuf*)buf_handle)->host;
}

static void free_quant_cache(QuantCache* qc) {
    if (!qc) return;
    if (qc->entries) {
        for (uint32_t i = 0u; i < qc->cap; ++i) {
            if (qc->entries[i].used) {
                if (qc->entries[i].d_q) cudaFree(qc->entries[i].d_q);
                if (qc->entries[i].d_s) cudaFree(qc->entries[i].d_s);
                if (qc->entries[i].d_r) cudaFree(qc->entries[i].d_r);
            }
        }
        free(qc->entries);
    }
    free(qc);
}

void fm_release(void* buf_handle) {
    if (!buf_handle) return;
    CudaBuf* buf = (CudaBuf*)buf_handle;
    if (buf->qcache) {
        free_quant_cache(buf->qcache);
        buf->qcache = nullptr;
    }
    if (buf->dev) cudaFree(buf->dev);
    free(buf);
}

uint64_t fm_address(void* buf_handle) {
    if (!buf_handle) return 0;
    return (uint64_t)(uintptr_t)((CudaBuf*)buf_handle)->dev;
}

int fm_resident(void* ctx_handle, void* buf_handle) {
    (void)ctx_handle; (void)buf_handle;
    return 1;
}

int fm_resident_write(void* ctx_handle, void* buf_handle) {
    (void)ctx_handle; (void)buf_handle;
    return 1;
}

void fm_stats(void* ctx_handle, StatsC* out) {
    if (!out) return;
    if (!ctx_handle) {
        memset(out, 0, sizeof(*out));
        return;
    }
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    out->submissions = ctx->submissions;
    out->dispatches = ctx->dispatches;
    out->barriers = ctx->barriers;
    out->gpu_seconds = ctx->gpu_seconds;
}

int fm_replay_prepare(void* handle) { (void)handle; return 1; }
int fm_replay_enable(void* handle, int enable) { (void)handle; (void)enable; return 1; }
int fm_replay_clear(void* handle) {
    if (!handle) return 1;
    destroy_graphs((CudaCtx*)handle);
    return 1;
}

void* fm_map(const char* path, size_t* out_len, size_t* out_mapped) {
    if (!path || !out_len || !out_mapped) return nullptr;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        cuda_set_error("open(%s) failed", path);
        return nullptr;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        cuda_set_error("fstat(%s) failed", path);
        close(fd);
        return nullptr;
    }
    size_t len = (size_t)st.st_size;
    long pg = sysconf(_SC_PAGESIZE);
    size_t page = pg > 0 ? (size_t)pg : 4096;
    size_t mapped = len == 0 ? page : ((len + page - 1) & ~(page - 1));
    void* ptr = mmap(nullptr, mapped, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        cuda_set_error("mmap(%s, %zu) failed", path, mapped);
        return nullptr;
    }
    *out_len = len;
    *out_mapped = mapped;
    return ptr;
}

void fm_unmap(void* ptr, size_t mapped) {
    if (ptr && mapped > 0) munmap(ptr, mapped);
}

int fc_zero(void* ctx_handle, void* buf_handle, size_t off, size_t bytes) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    CudaBuf* buf = (CudaBuf*)buf_handle;
    if (!ctx || !buf) return 0;
    if (bytes == 0) return 1;
    CUDA_OK(cudaMemsetAsync((uint8_t*)buf->dev + off, 0, bytes, ctx->stream));
    ctx->stream_dirty = true;
    return 1;
}

int fc_upload(void* ctx_handle, void* buf_handle, size_t off, const void* src, size_t bytes) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    CudaBuf* buf = (CudaBuf*)buf_handle;
    if (!ctx || !buf) return 0;
    if (bytes == 0) return 1;
    if (ctx->has_work) {
        if (!fm_finish(ctx_handle)) return 0;
    } else if (ctx->stream_dirty) {
        CUDA_OK(cudaStreamSynchronize(ctx->stream));
        ctx->stream_dirty = false;
    }
    CUDA_OK(cudaMemcpy((uint8_t*)buf->dev + off, src, bytes, cudaMemcpyHostToDevice));
    return 1;
}

int fc_upload_tokens(
    void* ctx_handle, void* buf_handle, uint32_t word_off, uint32_t stride,
    const uint32_t* toks, uint32_t count) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    CudaBuf* buf = (CudaBuf*)buf_handle;
    if (!ctx || !buf) return 0;
    if (count == 0u) return 1;
    if (count <= 8u) {
        TokPack8 pack{};
        for (uint32_t i = 0u; i < count; ++i) pack.v[i] = toks[i];
        k_set_tokens8<<<1, 8, 0, ctx->stream>>>((uint32_t*)buf->dev, word_off, stride, count, pack);
        CUDA_OK(cudaGetLastError());
        ctx->stream_dirty = true;
        return 1;
    }
    if (stride == 1u) {
        CUDA_OK(cudaMemcpyAsync((uint32_t*)buf->dev + word_off, toks, (size_t)count * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    } else {
        for (uint32_t i = 0u; i < count; ++i) {
            CUDA_OK(cudaMemcpyAsync((uint32_t*)buf->dev + word_off + (size_t)i * stride, &toks[i], sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
        }
    }
    ctx->stream_dirty = true;
    return 1;
}

int fc_download(void* ctx_handle, void* buf_handle, size_t off, void* dst, size_t bytes) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    CudaBuf* buf = (CudaBuf*)buf_handle;
    if (!ctx || !buf) return 0;
    if (bytes == 0) return 1;
    if (ctx->has_work) {
        if (!fm_finish(ctx_handle)) return 0;
    } else if (ctx->stream_dirty) {
        CUDA_OK(cudaStreamSynchronize(ctx->stream));
        ctx->stream_dirty = false;
    }
    CUDA_OK(cudaMemcpy(dst, (const uint8_t*)buf->dev + off, bytes, cudaMemcpyDeviceToHost));
    return 1;
}

int fc_copy(void* ctx_handle, void* dst_handle, size_t dst_off, void* src_handle, size_t src_off, size_t bytes) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    CudaBuf* dst = (CudaBuf*)dst_handle;
    CudaBuf* src = (CudaBuf*)src_handle;
    if (!ctx || !dst || !src) return 0;
    if (bytes == 0) return 1;
    if (dst_off + bytes > dst->len || src_off + bytes > src->len) {
        cuda_set_error("fc_copy out of range");
        return 0;
    }
    CUDA_OK(cudaMemcpyAsync((uint8_t*)dst->dev + dst_off, (const uint8_t*)src->dev + src_off, bytes, cudaMemcpyDeviceToDevice, ctx->stream));
    ctx->stream_dirty = true;
    return 1;
}

int fc_pdl_enabled(void* ctx_handle) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    return (ctx && ctx->pdl_enabled) ? 1 : 0;
}

void fc_set_target_quant(void* ctx_handle, uint32_t mode) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (ctx) ctx->target_quant = (mode <= 3u) ? mode : 0u;
}

void fc_set_kv_dtype(void* ctx_handle, uint32_t mode) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (ctx) ctx->kv_dtype = (mode <= 2u) ? mode : 0u;
}

void fc_set_gdn_dtype(void* ctx_handle, uint32_t mode) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (ctx) ctx->gdn_dtype = (mode <= 1u) ? mode : 0u;
}

int fc_set_slot_mode(void* ctx_handle, uint32_t slots, const uint32_t* host_pos, uint32_t max_pos) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    if (slots == 0u) {
        ctx->active_slots = 0u;
        ctx->slot_max_pos = 0u;
        return 1;
    }
    if (slots > ctx->slot_pos_cap) {
        if (ctx->capturing) {
            cuda_set_error("fc_set_slot_mode(%u) inside CUDA graph capture", slots);
            return 0;
        }
        if (ctx->d_slot_pos) {
            CUDA_OK(cudaFree(ctx->d_slot_pos));
            ctx->d_slot_pos = nullptr;
            ctx->slot_pos_cap = 0u;
        }
        uint32_t cap = (slots < 512u) ? 512u : slots;
        CUDA_OK(cudaMalloc(&ctx->d_slot_pos, (size_t)cap * sizeof(uint32_t)));
        ctx->slot_pos_cap = cap;
    }
    if (host_pos) {
        CUDA_OK(cudaMemcpyAsync(ctx->d_slot_pos, host_pos, (size_t)slots * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    }
    ctx->active_slots = slots;
    ctx->slot_max_pos = max_pos;
    ctx->stream_dirty = true;
    return 1;
}

static int ensure_stage_slab(CudaCtx* ctx, uint32_t slot, size_t need_bytes) {
    if (need_bytes > CUDA_STAGE_SLAB_MAX_BYTES) need_bytes = CUDA_STAGE_SLAB_MAX_BYTES;
    if (ctx->h_stage_cap[slot] >= need_bytes) return 1;
    if (ctx->stage_ring_used[slot]) {
        CUDA_OK(cudaEventSynchronize(ctx->ev_stage[slot]));
        ctx->stage_ring_used[slot] = false;
    }
    if (ctx->h_stage_slab[slot]) {
        CUDA_OK(cudaFreeHost(ctx->h_stage_slab[slot]));
        ctx->h_stage_slab[slot] = nullptr;
        ctx->h_stage_cap[slot] = 0;
    }
    size_t cap = 4ull * 1024ull * 1024ull;
    while (cap < need_bytes && cap < CUDA_STAGE_SLAB_MAX_BYTES) cap <<= 1;
    if (cap > CUDA_STAGE_SLAB_MAX_BYTES) cap = CUDA_STAGE_SLAB_MAX_BYTES;
    CUDA_OK(cudaHostAlloc(&ctx->h_stage_slab[slot], cap, cudaHostAllocDefault));
    ctx->h_stage_cap[slot] = cap;
    return 1;
}

int fc_upload_batch_async(void* ctx_handle, const FcUploadSpan* spans, size_t count) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    if (count == 0) return 1;
    if (!spans) {
        cuda_set_error("fc_upload_batch_async: null spans");
        return 0;
    }
    if (ctx->capturing) {
        cuda_set_error("fc_upload_batch_async inside CUDA graph capture");
        return 0;
    }

    size_t total_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        const FcUploadSpan& sp = spans[i];
        if (sp.bytes == 0) continue;
        CudaBuf* dst = (CudaBuf*)sp.dst_buf;
        if (!dst || !dst->dev || !sp.src_host) {
            cuda_set_error("fc_upload_batch_async: null dst/src at span %zu", i);
            return 0;
        }
        if (sp.dst_off > dst->len || sp.bytes > dst->len - sp.dst_off) {
            cuda_set_error("fc_upload_batch_async: bounds exceeded at span %zu", i);
            return 0;
        }
        if (total_bytes < CUDA_STAGE_SLAB_MAX_BYTES) {
            size_t rem = CUDA_STAGE_SLAB_MAX_BYTES - total_bytes;
            total_bytes += (sp.bytes < rem) ? sp.bytes : rem;
        }
    }
    if (total_bytes == 0) return 1;

    uint32_t slot = ctx->stage_ring_idx & (CUDA_STAGE_SLAB_RING - 1u);
    if (!ensure_stage_slab(ctx, slot, total_bytes)) return 0;
    if (ctx->stage_ring_used[slot]) {
        CUDA_OK(cudaEventSynchronize(ctx->ev_stage[slot]));
        ctx->stage_ring_used[slot] = false;
    }
    size_t slab_off = 0;
    size_t slab_cap = ctx->h_stage_cap[slot];
    bool slot_dirty = false;

    auto rotate_slab = [&](size_t next_need) -> int {
        if (slot_dirty) {
            CUDA_OK(cudaEventRecord(ctx->ev_stage[slot], ctx->stream));
            ctx->stage_ring_used[slot] = true;
            slot_dirty = false;
        }
        ctx->stage_ring_idx += 1u;
        slot = ctx->stage_ring_idx & (CUDA_STAGE_SLAB_RING - 1u);
        if (!ensure_stage_slab(ctx, slot, next_need)) return 0;
        if (ctx->stage_ring_used[slot]) {
            CUDA_OK(cudaEventSynchronize(ctx->ev_stage[slot]));
            ctx->stage_ring_used[slot] = false;
        }
        slab_off = 0;
        slab_cap = ctx->h_stage_cap[slot];
        return 1;
    };

    for (size_t i = 0; i < count; ++i) {
        const FcUploadSpan& sp = spans[i];
        if (sp.bytes == 0) continue;
        CudaBuf* dst = (CudaBuf*)sp.dst_buf;
        size_t done = 0;
        while (done < sp.bytes) {
            size_t rem = sp.bytes - done;
            size_t aligned_off = (slab_off + 15ull) & ~15ull;
            if (aligned_off >= slab_cap || (rem <= slab_cap && aligned_off + rem > slab_cap)) {
                size_t next_need = (rem > CUDA_STAGE_SLAB_MAX_BYTES) ? CUDA_STAGE_SLAB_MAX_BYTES : rem;
                if (!rotate_slab(next_need)) return 0;
                aligned_off = 0;
            }
            size_t avail = slab_cap - aligned_off;
            size_t chunk = (rem < avail) ? rem : avail;
            uint8_t* h_ptr = ctx->h_stage_slab[slot] + aligned_off;
            memcpy(h_ptr, (const uint8_t*)sp.src_host + done, chunk);
            CUDA_OK(cudaMemcpyAsync(
                (uint8_t*)dst->dev + sp.dst_off + done,
                h_ptr,
                chunk,
                cudaMemcpyHostToDevice,
                ctx->stream));
            slab_off = aligned_off + chunk;
            slot_dirty = true;
            done += chunk;
        }
    }
    if (slot_dirty) {
        CUDA_OK(cudaEventRecord(ctx->ev_stage[slot], ctx->stream));
        ctx->stage_ring_used[slot] = true;
        ctx->stage_ring_idx += 1u;
    }
    ctx->stream_dirty = true;
    return 1;
}

int fc_set_swa_skip_pos(void* ctx_handle, const uint32_t* host_skip, uint32_t count) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx || !ctx->d_swa_skip_pos) return 0;
    if (count == 0u) return 1;
    if (!host_skip || count > 65536u) {
        cuda_set_error("fc_set_swa_skip_pos: invalid args (count=%u)", count);
        return 0;
    }
    if (count > ctx->swa_skip_cap) {
        if (ctx->capturing) {
            cuda_set_error("fc_set_swa_skip_pos(%u) inside CUDA graph capture", count);
            return 0;
        }
        CUDA_OK(cudaStreamSynchronize(ctx->stream));
        uint32_t new_cap = ctx->swa_skip_cap ? ctx->swa_skip_cap : 512u;
        while (new_cap < count) new_cap *= 2u;
        uint32_t* new_dev = nullptr;
        CUDA_OK(cudaMalloc(&new_dev, (size_t)new_cap * sizeof(uint32_t)));
        if (cudaMemset(new_dev, 0, (size_t)new_cap * sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(new_dev);
            cuda_set_error("fc_set_swa_skip_pos: memset failed");
            return 0;
        }
        uint32_t* new_ring[CUDA_SWA_SKIP_RING] = {nullptr};
        for (int i = 0; i < CUDA_SWA_SKIP_RING; ++i) {
            if (cudaHostAlloc(&new_ring[i], (size_t)new_cap * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
                for (int j = 0; j < i; ++j) cudaFreeHost(new_ring[j]);
                cudaFree(new_dev);
                cuda_set_error("fc_set_swa_skip_pos: host ring alloc failed");
                return 0;
            }
            memset(new_ring[i], 0, (size_t)new_cap * sizeof(uint32_t));
        }
        cudaFree(ctx->d_swa_skip_pos);
        ctx->d_swa_skip_pos = new_dev;
        for (int i = 0; i < CUDA_SWA_SKIP_RING; ++i) {
            if (ctx->h_swa_skip_ring[i]) cudaFreeHost(ctx->h_swa_skip_ring[i]);
            ctx->h_swa_skip_ring[i] = new_ring[i];
            ctx->swa_skip_ring_used[i] = false;
        }
        ctx->swa_skip_cap = new_cap;
    }
    uint32_t slot = ctx->swa_skip_ring_idx & (CUDA_SWA_SKIP_RING - 1u);
    ctx->swa_skip_ring_idx += 1u;
    if (ctx->swa_skip_ring_used[slot]) {
        CUDA_OK(cudaEventSynchronize(ctx->ev_swa_skip[slot]));
        ctx->swa_skip_ring_used[slot] = false;
    }
    memcpy(ctx->h_swa_skip_ring[slot], host_skip, (size_t)count * sizeof(uint32_t));
    ctx->h_swa_skip_ring[slot][0] = 0u;
    CUDA_OK(cudaMemcpyAsync(
        ctx->d_swa_skip_pos,
        ctx->h_swa_skip_ring[slot],
        (size_t)count * sizeof(uint32_t),
        cudaMemcpyHostToDevice,
        ctx->stream));
    CUDA_OK(cudaEventRecord(ctx->ev_swa_skip[slot], ctx->stream));
    ctx->swa_skip_ring_used[slot] = true;
    ctx->stream_dirty = true;
    return 1;
}

int fc_warmup_mongrelkv(void* ctx_handle) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    if (!cuda_warmup_attention_kernels(ctx)) return 0;
    if (!ctx->capturing && ctx->h_stage_cap[0] == 0) {
        if (!ensure_stage_slab(ctx, 0, 4ull * 1024ull * 1024ull)) return 0;
    }
    return 1;
}

int fm_warmup_pipeline(void* ctx_handle, const char* name) {
    (void)ctx_handle;
    (void)name;
    return 1;
}

void fc_graph_stats(void* ctx_handle, uint64_t* out_launches, uint64_t* out_captures) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (out_launches) *out_launches = ctx ? ctx->graph_launches : 0ull;
    if (out_captures) *out_captures = ctx ? ctx->graph_captures : 0ull;
}

int fc_fill_kv_seed(
    void* buf_handle, void* ctx_handle, uint32_t kv_dtype,
    uint64_t total_rows, uint32_t kv_heads, uint32_t head_dim) {
    CudaBuf* buf = (CudaBuf*)buf_handle;
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!buf || !ctx) return 0;
    if (total_rows == 0ull || kv_heads == 0u || head_dim == 0u) return 1;
    uint64_t elems = total_rows * (uint64_t)kv_heads * (uint64_t)head_dim;
    if (kv_dtype == 0u) {
        uint64_t n4 = elems >> 2;
        uint32_t p0 = 0x3c23d70au; // +0.01f
        uint32_t p1 = 0xbc23d70au; // -0.01f
        uint4 pat = make_uint4(p0, p1, p0, p1);
        if (n4 > 0ull) {
            uint32_t grid = (uint32_t)((n4 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)buf->dev, n4, pat);
            CUDA_OK(cudaGetLastError());
        }
        ctx->stream_dirty = true;
        return 1;
    }
    if (kv_dtype == 1u) {
        uint64_t n8 = elems >> 3;
        uint32_t p = 0xbc243c24u; // {-0.01f, +0.01f} as bf16 pair
        uint4 pat = make_uint4(p, p, p, p);
        if (n8 > 0ull) {
            uint32_t grid = (uint32_t)((n8 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)buf->dev, n8, pat);
            CUDA_OK(cudaGetLastError());
        }
        ctx->stream_dirty = true;
        return 1;
    }
    if (kv_dtype == 2u) {
        uint64_t n16 = elems >> 4;
        uint32_t p = 0xb838b838u; // {-1.0, +1.0, -1.0, +1.0} in E4M3
        uint4 pat = make_uint4(p, p, p, p);
        if (n16 > 0ull) {
            uint32_t grid = (uint32_t)((n16 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)buf->dev, n16, pat);
            CUDA_OK(cudaGetLastError());
        }
        if ((n16 << 4) < elems) {
            uint64_t rem = elems - (n16 << 4);
            uint32_t grid = (uint32_t)((rem + 255ull) >> 8);
            k_fill_u8_tail<<<grid, 256, 0, ctx->stream>>>((uint8_t*)buf->dev, n16 << 4, elems, 0x38u);
            CUDA_OK(cudaGetLastError());
        }
        uint64_t s_floats = total_rows * (uint64_t)kv_heads;
        float* s_ptr = reinterpret_cast<float*>((uint8_t*)buf->dev + elems);
        uint32_t sgrid = (uint32_t)((s_floats + 255ull) >> 8);
        if (sgrid > 0u) {
            k_fill_f32_tail<<<sgrid, 256, 0, ctx->stream>>>(s_ptr, s_floats, 0.01f);
            CUDA_OK(cudaGetLastError());
        }
        ctx->stream_dirty = true;
        return 1;
    }
    if (kv_dtype == 3u) {
        uint64_t q_bytes = elems >> 1;
        uint64_t q_n4 = q_bytes >> 4;
        uint32_t pq = 0xA2A2A2A2u; // {+1.0, -1.0} E2M1 nibbles
        uint4 qpat = make_uint4(pq, pq, pq, pq);
        if (q_n4 > 0ull) {
            uint32_t grid = (uint32_t)((q_n4 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)buf->dev, q_n4, qpat);
            CUDA_OK(cudaGetLastError());
        }
        if ((q_n4 << 4) < q_bytes) {
            uint64_t rem = q_bytes - (q_n4 << 4);
            uint32_t grid = (uint32_t)((rem + 255ull) >> 8);
            k_fill_u8_tail<<<grid, 256, 0, ctx->stream>>>((uint8_t*)buf->dev, q_n4 << 4, q_bytes, 0xA2u);
            CUDA_OK(cudaGetLastError());
        }
        uint64_t s_bytes = elems >> 4;
        uint8_t* s_ptr = (uint8_t*)buf->dev + q_bytes;
        uint64_t s_n4 = s_bytes >> 4;
        uint32_t ps = 0x18181818u; // ~0.015625 in E4M3
        uint4 spat = make_uint4(ps, ps, ps, ps);
        if (s_n4 > 0ull) {
            uint32_t grid = (uint32_t)((s_n4 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)s_ptr, s_n4, spat);
            CUDA_OK(cudaGetLastError());
        }
        if ((s_n4 << 4) < s_bytes) {
            uint64_t rem = s_bytes - (s_n4 << 4);
            uint32_t grid = (uint32_t)((rem + 255ull) >> 8);
            k_fill_u8_tail<<<grid, 256, 0, ctx->stream>>>(s_ptr, s_n4 << 4, s_bytes, 0x18u);
            CUDA_OK(cudaGetLastError());
        }
        ctx->stream_dirty = true;
        return 1;
    }
    if (kv_dtype == 4u) {
        uint64_t n8 = elems >> 3;
        uint32_t pf16 = 0xa11f211fu; // {+0.01, -0.01} FP16 pair
        uint4 pat = make_uint4(pf16, pf16, pf16, pf16);
        if (n8 > 0ull) {
            uint32_t grid = (uint32_t)((n8 + 255ull) >> 8);
            k_fill_u4<<<grid, 256, 0, ctx->stream>>>((uint4*)buf->dev, n8, pat);
            CUDA_OK(cudaGetLastError());
        }
        ctx->stream_dirty = true;
        return 1;
    }
    return 0;
}

int fc_graph_set_pos(void* ctx_handle, uint32_t pos) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx || !ctx->d_step_pos) return 0;
    k_set_u32<<<1, 1, 0, ctx->stream>>>(ctx->d_step_pos, pos);
    CUDA_OK(cudaGetLastError());
    ctx->stream_dirty = true;
    return 1;
}

int fc_graph_try_launch(void* ctx_handle, uint64_t key, uint32_t min_hits) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) {
        cuda_set_error("null CudaCtx");
        return -1;
    }
    for (int i = 0; i < CUDA_GRAPH_CACHE_CAP; ++i) {
        if (ctx->graphs[i].exec && ctx->graphs[i].key == key) {
            if (!ctx->has_work) {
                cudaError_t e = cudaEventRecord(ctx->ev_start, ctx->stream);
                if (e != cudaSuccess) {
                    cuda_set_error("cudaEventRecord start: %s", cudaGetErrorString(e));
                    return -1;
                }
                ctx->has_work = true;
            }
            cudaError_t e = cudaGraphLaunch(ctx->graphs[i].exec, ctx->stream);
            if (e != cudaSuccess) {
                cuda_set_error("cudaGraphLaunch: %s", cudaGetErrorString(e));
                return -1;
            }
            ctx->stream_dirty = true;
            ctx->dispatches += ctx->graphs[i].dispatches;
            ctx->graphs[i].last_used = ++ctx->graph_clock;
            ctx->graph_launches += 1;
            return 1;
        }
    }
    int seen_slot = -1;
    uint64_t oldest_seen = ~0ull;
    int evict_slot = 0;
    for (int i = 0; i < CUDA_GRAPH_SEEN_CAP; ++i) {
        if (ctx->graph_seen_hits[i] == 0u) {
            seen_slot = i;
            break;
        }
        if (ctx->graph_seen_keys[i] == key) {
            seen_slot = i;
            break;
        }
        if (ctx->graph_seen_last[i] < oldest_seen) {
            oldest_seen = ctx->graph_seen_last[i];
            evict_slot = i;
        }
    }
    if (seen_slot < 0) {
        seen_slot = evict_slot;
        ctx->graph_seen_hits[seen_slot] = 0u;
    }
    ctx->graph_seen_keys[seen_slot] = key;
    ctx->graph_seen_last[seen_slot] = ++ctx->graph_clock;
    uint32_t hits = ++ctx->graph_seen_hits[seen_slot];
    uint32_t thresh = (ctx->graph_min_hits_override >= 0) ? (uint32_t)ctx->graph_min_hits_override : min_hits;
    return (hits >= thresh) ? 2 : 0;
}

int fc_graph_begin_capture(void* ctx_handle, uint64_t key) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    uint32_t cap_rows = (ctx->active_slots > 8u) ? ctx->active_slots : 8u;
    if (!cuda_prealloc_batch(ctx, cap_rows)) return 0;
    ctx->moe_cache_valid = false;
    ctx->capturing = true;
    ctx->capture_key = key;
    ctx->capture_dispatches_start = ctx->dispatches;
    CUDA_OK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
    return 1;
}

int fc_graph_end_and_launch(void* ctx_handle) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(ctx->stream, &graph);
    ctx->capturing = false;
    ctx->moe_cache_valid = false;
    if (err != cudaSuccess || !graph) {
        cuda_set_error("cudaStreamEndCapture: %s", cudaGetErrorString(err));
        if (graph) cudaGraphDestroy(graph);
        return 0;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess || !exec) {
        cuda_set_error("cudaGraphInstantiate: %s", cudaGetErrorString(err));
        return 0;
    }
    int slot = -1;
    uint64_t oldest = ~0ull;
    for (int i = 0; i < CUDA_GRAPH_CACHE_CAP; ++i) {
        if (!ctx->graphs[i].exec) {
            slot = i;
            break;
        }
        if (ctx->graphs[i].key == ctx->capture_key) {
            slot = i;
            break;
        }
        if (ctx->graphs[i].last_used < oldest) {
            oldest = ctx->graphs[i].last_used;
            slot = i;
        }
    }
    if (ctx->graphs[slot].exec) {
        cudaGraphExecDestroy(ctx->graphs[slot].exec);
    }
    ctx->graphs[slot].key = ctx->capture_key;
    ctx->graphs[slot].exec = exec;
    ctx->graphs[slot].dispatches = ctx->dispatches - ctx->capture_dispatches_start;
    ctx->graphs[slot].last_used = ++ctx->graph_clock;

    if (!ctx->has_work) {
        CUDA_OK(cudaEventRecord(ctx->ev_start, ctx->stream));
        ctx->has_work = true;
    }
    CUDA_OK(cudaGraphLaunch(exec, ctx->stream));
    ctx->graph_captures += 1;
    ctx->graph_launches += 1;
    ctx->stream_dirty = true;
    return 1;
}

void fc_graph_abort_capture(void* ctx_handle) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (ctx && ctx->capturing) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(ctx->stream, &g);
        if (g) cudaGraphDestroy(g);
        ctx->capturing = false;
        ctx->moe_cache_valid = false;
    }
}

int fm_dispatch(
    void* ctx_handle, const char* name, void** buf_handles, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx || !name || nbufs > 8) {
        cuda_set_error("invalid dispatch args");
        return 0;
    }
    CudaBuf* bufs[8] = {nullptr};
    for (size_t i = 0; i < nbufs; ++i) bufs[i] = (CudaBuf*)buf_handles[i];

    if (!ctx->capturing && !ctx->has_work) {
        CUDA_OK(cudaEventRecord(ctx->ev_start, ctx->stream));
        ctx->has_work = true;
    }
    if (!ctx->capturing) ctx->stream_dirty = true;
    ctx->dispatches += 1;

    int rc = dispatch_inkling_kernel(ctx, name, bufs, nbufs, params, psize, threads, group);
    if (rc != -1) return rc;
    rc = dispatch_dflash2_kernel(ctx, name, bufs, nbufs, params, psize, threads, group);
    if (rc != -1) return rc;

    cuda_set_error("unknown CUDA kernel: %s", name);
    return 0;
}

int fm_d2_dispatch(
    void* ctx_handle, const char* name, void** buf_handles, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group, int flags) {
    (void)flags;
    return fm_dispatch(ctx_handle, name, buf_handles, nbufs, params, psize, threads, group);
}

int fm_d2_commit(void* ctx_handle) { (void)ctx_handle; return 1; }
int fm_d2_flush_async(void* ctx_handle) {
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (ctx && ctx->has_work && !ctx->capturing) {
        CUDA_OK(cudaEventRecord(ctx->ev_mid, ctx->stream));
        ctx->has_mid = true;
    }
    return 1;
}
int fm_d2_drain(void* ctx_handle, size_t keep) {
    (void)keep;
    return fm_finish(ctx_handle);
}
size_t fm_d2_pending_count(void* ctx_handle) { (void)ctx_handle; return 0; }
int fm_d2_finish(void* ctx_handle, int spin_wait, double* times) {
    (void)spin_wait;
    if (!fm_finish(ctx_handle)) return 0;
    if (times) { times[0] = times[1] = times[2] = times[3] = 0.0; }
    return 1;
}
int fm_d2_finish_split(void* ctx_handle, int spin_wait, size_t split_count, double* a, double* b) {
    (void)spin_wait; (void)split_count;
    CudaCtx* ctx = (CudaCtx*)ctx_handle;
    if (!ctx) return 0;
    if (ctx->has_work) {
        CUDA_OK(cudaEventRecord(ctx->ev_stop, ctx->stream));
    }
    if (ctx->has_work || ctx->stream_dirty) {
        CUDA_OK(cudaStreamSynchronize(ctx->stream));
    }
    if (ctx->has_work) {
        if (ctx->has_mid) {
            float ms_v = 0.0f, ms_d = 0.0f;
            cudaEventElapsedTime(&ms_v, ctx->ev_start, ctx->ev_mid);
            cudaEventElapsedTime(&ms_d, ctx->ev_mid, ctx->ev_stop);
            double dv = (double)ms_v * 1e-3;
            double dd = (double)ms_d * 1e-3;
            if (a) *a += dv;
            if (b) *b += dd;
            ctx->gpu_seconds += dv + dd;
        } else {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop);
            double d = (double)ms * 1e-3;
            if (a) *a += d;
            ctx->gpu_seconds += d;
        }
        ctx->has_work = false;
        ctx->has_mid = false;
        ctx->stream_dirty = false;
        ctx->submissions += 1;
    } else {
        ctx->has_mid = false;
        ctx->stream_dirty = false;
    }
    return 1;
}
int fm_d2_gate(void* ctx_handle, uint64_t val) { (void)ctx_handle; (void)val; return 1; }
int fm_d2_signal(void* ctx_handle, uint64_t val) { (void)ctx_handle; (void)val; return 1; }
int fm_d2_wait_oldest(void* ctx_handle, int spin_wait, double* times) {
    return fm_d2_finish(ctx_handle, spin_wait, times);
}
int fm_d2_spin(void* ctx_handle, size_t idx, const volatile uint32_t* watch, uint32_t sentinel) {
    (void)ctx_handle; (void)idx; (void)watch; (void)sentinel;
    return fm_finish(ctx_handle);
}
int fm_d2_reap(void* ctx_handle) { (void)ctx_handle; return 1; }

void* fm_alloc_private(void* ctx_handle, size_t bytes) {
    return fm_alloc(ctx_handle, bytes);
}

int fm_blit_copy(void* ctx_handle, void* src_handle, size_t src_off, void* dst_handle, size_t dst_off, size_t bytes) {
    return fc_copy(ctx_handle, dst_handle, dst_off, src_handle, src_off, bytes);
}

uint64_t fm_recommended_working_set_size(void* ctx_handle) {
    (void)ctx_handle;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return (uint64_t)total_b;
}

uint64_t fm_available_memory_bytes(void* ctx_handle) {
    (void)ctx_handle;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return (uint64_t)free_b;
}

int fm_d2_can_spin_async(void* ctx_handle) {
    (void)ctx_handle;
    return 0;
}

int fm_d2_commit_and_spin(void* ctx_handle, const volatile uint32_t* watch, uint32_t target_val, size_t* out_count, double* out_wake_s) {
    (void)watch;
    (void)target_val;
    if (out_count) *out_count = 0;
    if (out_wake_s) *out_wake_s = 0.0;
    return fm_finish(ctx_handle);
}

int fm_d2_retire_prefix(void* ctx_handle, size_t count, size_t split_count, double wake_s, double* first_gpu_s, double* second_gpu_s) {
    (void)ctx_handle;
    (void)count;
    (void)split_count;
    (void)wake_s;
    if (first_gpu_s) *first_gpu_s = 0.0;
    if (second_gpu_s) *second_gpu_s = 0.0;
    return 1;
}

int fm_dispatch_indirect(
    void* ctx_handle,
    const char* name,
    void** buffers,
    size_t nbufs,
    const void* params,
    size_t params_len,
    void* indirect_buf,
    size_t indirect_off,
    size_t group_size) {
    (void)ctx_handle;
    (void)name;
    (void)buffers;
    (void)nbufs;
    (void)params;
    (void)params_len;
    (void)indirect_buf;
    (void)indirect_off;
    (void)group_size;
    cuda_set_error("indirect dispatch not supported on CUDA");
    return 0;
}

int fm_d2_dispatch_indirect(
    void* ctx_handle,
    const char* name,
    void** buffers,
    size_t nbufs,
    const void* params,
    size_t params_len,
    void* indirect_buf,
    size_t indirect_off,
    size_t group_size,
    int flags) {
    (void)flags;
    return fm_dispatch_indirect(ctx_handle, name, buffers, nbufs, params, params_len, indirect_buf, indirect_off, group_size);
}

} // extern "C"
