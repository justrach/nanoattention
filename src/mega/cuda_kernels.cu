#include "cuda_abi.cuh"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <string.h>

// ---- Wave C5 Hardware FP8 / FP4 Decoders & ALU Fallbacks ----

__device__ __forceinline__ float decode_fp8_e4m3_alu(uint8_t c) {
    uint32_t s = ((uint32_t)c & 0x80u) << 24;
    uint32_t e = (c >> 3) & 15u;
    uint32_t m = c & 7u;
    if (e == 0u) return __uint_as_float(s | __float_as_uint((float)m * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float decode_fp8_fast(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __nv_fp8_storage_t sb = (__nv_fp8_storage_t)b;
    __half_raw hraw = __nv_cvt_fp8_to_halfraw(sb, __NV_E4M3);
    __half h;
    memcpy(&h, &hraw, sizeof(h));
    return __half2float(h);
#else
    return decode_fp8_e4m3_alu(b);
#endif
}

__device__ __forceinline__ float2 decode_fp8x2_fast(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __nv_fp8x2_storage_t s2 = (__nv_fp8x2_storage_t)packed;
    __half2_raw h2raw = __nv_cvt_fp8x2_to_halfraw2(s2, __NV_E4M3);
    __half2 h2;
    memcpy(&h2, &h2raw, sizeof(h2));
    return __half22float2(h2);
#else
    return make_float2(
        decode_fp8_e4m3_alu((uint8_t)(packed & 0xffu)),
        decode_fp8_e4m3_alu((uint8_t)(packed >> 8)));
#endif
}

__device__ __forceinline__ float decode_fp4_alu(uint32_t q) {
    uint32_t mag = q & 7u;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3f000000u
                  : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(bits | ((q & 8u) << 28));
}

__device__ __forceinline__ float2 decode_fp4x2_fast(uint8_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __nv_fp4x2_storage_t s2 = (__nv_fp4x2_storage_t)pair;
    __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(s2, __NV_E2M1);
    __half2 h2;
    memcpy(&h2, &h2raw, sizeof(h2));
    return __half22float2(h2);
#else
    return make_float2(decode_fp4_alu((uint32_t)(pair & 0xfu)), decode_fp4_alu((uint32_t)(pair >> 4)));
#endif
}

__device__ __forceinline__ float decode_e8m0_alu(uint8_t s) {
    if (s == 0u) return __uint_as_float(0x00400000u);
    if (s == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(((uint32_t)s) << 23);
}

// ---- Wave C6 Blackwell PDL Primitives & Packed-u64 Helpers ----

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline cudaError_t pdl_launch(
    CudaCtx* ctx, dim3 grid, dim3 block, size_t smem, KernelT kernel, Args... args) {
    if (!ctx->pdl_enabled || ctx->capturing) {
        kernel<<<grid, block, smem, ctx->stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = ctx->stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) return 0x80000000u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = (uint32_t)(v & 0xffffffffull);
        uint32_t hi = (uint32_t)(v >> 32);
        uint32_t rlo = __shfl_xor_sync(FULL_MASK, lo, off);
        uint32_t rhi = __shfl_xor_sync(FULL_MASK, hi, off);
        uint64_t rv = ((uint64_t)rhi << 32) | (uint64_t)rlo;
        if (rv > v) v = rv;
    }
    return v;
}

template <bool V>
struct MkBoolTag {
    static constexpr bool value = V;
};

template <int V>
struct MkIntTag {
    static constexpr int value = V;
};

__device__ __forceinline__ float lut_fp8(uint8_t c) {
    return decode_fp8_e4m3_alu(c);
}

__device__ __forceinline__ float lut_e8m0(uint8_t s) {
    return decode_e8m0_alu(s);
}

template <int LANES>
__device__ __forceinline__ float subwarp_sum(float v) {
    #pragma unroll
    for (int off = LANES >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(FULL_MASK, v, off);
    }
    return v;
}

// ---- Shared BF16 Linear (Unified Small-M rows=1..8 + Split-K + cuBLAS GEMM for rows>8) ----

__global__ void k_f32_to_bf16_strided(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t rows, uint32_t xs, uint32_t n) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)rows * n;
    if (idx >= total) return;
    uint32_t r = (uint32_t)(idx / n);
    uint32_t c = (uint32_t)(idx % n);
    dst[idx] = mk_f32_to_bf16_rne(src[(uint64_t)r * xs + c]);
}

__global__ void k_round_bf16_rows(
    float* __restrict__ y,
    uint32_t rows, uint32_t ys, uint32_t m) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)rows * m;
    if (idx >= total) return;
    uint32_t r = (uint32_t)(idx / m);
    uint32_t c = (uint32_t)(idx % m);
    y[(uint64_t)r * ys + c] = mk_bf16(y[(uint64_t)r * ys + c]);
}


#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

__device__ __forceinline__ uint32_t resolve_pos(uint32_t p_pos, const uint32_t* d_pos) {
    return d_pos ? *d_pos : p_pos;
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t pack_f16x2_rn(float a, float b) {
    __half2 v = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t quant_fp4_e2m1(float x) {
    uint32_t s = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint32_t m = (ax < 0.25f) ? 0u : (ax < 0.75f) ? 1u : (ax < 1.25f) ? 2u :
                 (ax < 1.75f) ? 3u : (ax < 2.5f) ? 4u : (ax < 3.5f) ? 5u :
                 (ax < 5.0f) ? 6u : 7u;
    return s | m;
}

__device__ __forceinline__ float4 ld_f4_safe(const float* p) {
    if ((((uintptr_t)p) & 15ull) == 0ull) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void st_f4_safe(float* p, float4 v) {
    if ((((uintptr_t)p) & 15ull) == 0ull) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

__global__ void k_f32_to_bf16_pad8(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t rows, uint32_t xs, uint32_t n) {
    pdl_wait();
    uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n4 = n >> 2;
    uint64_t total4 = 8ull * n4;
    if (idx4 < total4) {
        uint32_t r = (uint32_t)(idx4 / n4);
        uint32_t c4 = (uint32_t)(idx4 - (uint64_t)r * n4);
        uint2 out = make_uint2(0u, 0u);
        if (r < rows) {
            const float* p = src + (uint64_t)r * xs + (uint64_t)c4 * 4u;
            float4 f = ((((uintptr_t)p) & 15ull) == 0ull)
                ? __ldg(reinterpret_cast<const float4*>(p))
                : make_float4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
            uint32_t lo = (uint32_t)mk_f32_to_bf16_rne(f.x) | ((uint32_t)mk_f32_to_bf16_rne(f.y) << 16);
            uint32_t hi = (uint32_t)mk_f32_to_bf16_rne(f.z) | ((uint32_t)mk_f32_to_bf16_rne(f.w) << 16);
            out = make_uint2(lo, hi);
        }
        reinterpret_cast<uint2*>(dst)[idx4] = out;
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

__global__ void k_copy_f32_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t rows, uint32_t ys, uint32_t m, bool round_out) {
    pdl_wait();
    uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m4 = m >> 2;
    uint64_t total4 = (uint64_t)rows * m4;
    if (idx4 < total4) {
        uint32_t r = (uint32_t)(idx4 / m4);
        uint32_t c4 = (uint32_t)(idx4 - (uint64_t)r * m4);
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        if (round_out) {
            v.x = mk_bf16(v.x); v.y = mk_bf16(v.y); v.z = mk_bf16(v.z); v.w = mk_bf16(v.w);
        }
        st_f4_safe(dst + (uint64_t)r * ys + (uint64_t)c4 * 4u, v);
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

__device__ __forceinline__ void warp_sum4_tree(
    float a0, float a1, float a2, float a3,
    float& s0, float& s1, float& s2, float& s3) {
    uint32_t lane = threadIdx.x & 31u;
    float v0 = __shfl_xor_sync(FULL_MASK, (lane < 16u) ? a2 : a0, 16);
    float v1 = __shfl_xor_sync(FULL_MASK, (lane < 16u) ? a3 : a1, 16);
    float p0 = (lane < 16u) ? (a0 + v0) : (a2 + v0);
    float p1 = (lane < 16u) ? (a1 + v1) : (a3 + v1);
    float w0 = __shfl_xor_sync(FULL_MASK, ((lane & 8u) == 0u) ? p1 : p0, 8);
    float q = (((lane & 8u) == 0u) ? p0 : p1) + w0;
    q += __shfl_xor_sync(FULL_MASK, q, 4);
    q += __shfl_xor_sync(FULL_MASK, q, 2);
    q += __shfl_xor_sync(FULL_MASK, q, 1);
    s0 = __shfl_sync(FULL_MASK, q, 0);
    s1 = __shfl_sync(FULL_MASK, q, 8);
    s2 = __shfl_sync(FULL_MASK, q, 16);
    s3 = __shfl_sync(FULL_MASK, q, 24);
}

__device__ __forceinline__ uint4 ld_bf16_u4_any(const uint8_t* p) {
    uintptr_t a = (uintptr_t)p;
    if ((a & 15ull) == 0ull) return __ldg(reinterpret_cast<const uint4*>(p));
    if ((a & 7ull) == 0ull) {
        const uint2* q = reinterpret_cast<const uint2*>(p);
        uint2 v0 = __ldg(q + 0);
        uint2 v1 = __ldg(q + 1);
        return make_uint4(v0.x, v0.y, v1.x, v1.y);
    }
    if ((a & 3ull) == 0ull) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(__ldg(q + 0), __ldg(q + 1), __ldg(q + 2), __ldg(q + 3));
    }
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return make_uint4(
        (uint32_t)__ldg(q + 0) | ((uint32_t)__ldg(q + 1) << 16),
        (uint32_t)__ldg(q + 2) | ((uint32_t)__ldg(q + 3) << 16),
        (uint32_t)__ldg(q + 4) | ((uint32_t)__ldg(q + 5) << 16),
        (uint32_t)__ldg(q + 6) | ((uint32_t)__ldg(q + 7) << 16));
}

template <int ALIGN>
__device__ __forceinline__ uint4 ld_bf16_u4_aligned(const uint8_t* p) {
    if constexpr (ALIGN == 16) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    } else if constexpr (ALIGN == 8) {
        const uint2* q = reinterpret_cast<const uint2*>(p);
        uint2 v0 = __ldg(q + 0);
        uint2 v1 = __ldg(q + 1);
        return make_uint4(v0.x, v0.y, v1.x, v1.y);
    } else if constexpr (ALIGN == 4) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(__ldg(q + 0), __ldg(q + 1), __ldg(q + 2), __ldg(q + 3));
    } else {
        const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
        return make_uint4(
            (uint32_t)__ldg(q + 0) | ((uint32_t)__ldg(q + 1) << 16),
            (uint32_t)__ldg(q + 2) | ((uint32_t)__ldg(q + 3) << 16),
            (uint32_t)__ldg(q + 4) | ((uint32_t)__ldg(q + 5) << 16),
            (uint32_t)__ldg(q + 6) | ((uint32_t)__ldg(q + 7) << 16));
    }
}

static inline int bf16_ptr_align(const void* p) {
    uintptr_t a = (uintptr_t)p;
    if ((a & 15ull) == 0ull) return 16;
    if ((a & 7ull) == 0ull) return 8;
    if ((a & 3ull) == 0ull) return 4;
    return 2;
}

__device__ __forceinline__ void transpose4x4_u4(uint4& v, uint32_t t) {
    uint32_t a1 = __shfl_xor_sync(FULL_MASK, (t & 1u) ? v.x : v.y, 1);
    uint32_t a3 = __shfl_xor_sync(FULL_MASK, (t & 1u) ? v.z : v.w, 1);
    if (t & 1u) { v.x = a1; v.z = a3; } else { v.y = a1; v.w = a3; }
    uint32_t b2 = __shfl_xor_sync(FULL_MASK, (t & 2u) ? v.x : v.z, 2);
    uint32_t b3 = __shfl_xor_sync(FULL_MASK, (t & 2u) ? v.y : v.w, 2);
    if (t & 2u) { v.x = b2; v.y = b3; } else { v.z = b2; v.w = b3; }
}

template <int ALIGN>
__device__ __forceinline__ void bf16_mma_m16n8_kloop(
    const float* __restrict__ xr_base, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    uint32_t out0, uint32_t m, uint32_t n, uint32_t rows,
    uint32_t k32_begin, uint32_t k32_end, uint32_t k32_step,
    float d[4]) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t r_lo = out0 + groupID;
    uint32_t r_hi = r_lo + 8u;
    bool ok_lo = (r_lo < m);
    bool ok_hi = (r_hi < m);
    bool ok_x = (groupID < rows);
    const uint8_t* wp_lo = ok_lo ? (w_base + w_off + (uint64_t)r_lo * n * 2ull) : nullptr;
    const uint8_t* wp_hi = ok_hi ? (w_base + w_off + (uint64_t)r_hi * n * 2ull) : nullptr;
    const float4* xv_r = ok_x ? reinterpret_cast<const float4*>(xr_base + (uint64_t)groupID * xs) : nullptr;

    d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f;
    for (uint32_t k32 = k32_begin; k32 < k32_end; k32 += k32_step) {
        uint64_t w_byte = (uint64_t)k32 * 64ull + (uint64_t)t * 16ull;
        uint4 wlo = ok_lo ? ld_bf16_u4_aligned<ALIGN>(wp_lo + w_byte) : make_uint4(0u, 0u, 0u, 0u);
        uint4 whi = ok_hi ? ld_bf16_u4_aligned<ALIGN>(wp_hi + w_byte) : make_uint4(0u, 0u, 0u, 0u);
        uint4 bx = make_uint4(0u, 0u, 0u, 0u);
        if (ok_x) {
            uint32_t xi = k32 * 8u + t * 2u;
            float4 f0 = __ldg(xv_r + xi);
            float4 f1 = __ldg(xv_r + xi + 1u);
            bx = make_uint4(
                pack_bf16x2_rn(f0.x, f0.y), pack_bf16x2_rn(f0.z, f0.w),
                pack_bf16x2_rn(f1.x, f1.y), pack_bf16x2_rn(f1.z, f1.w));
        }
        transpose4x4_u4(wlo, t);
        transpose4x4_u4(whi, t);
        transpose4x4_u4(bx, t);
        uint32_t a0[4] = { wlo.x, whi.x, wlo.y, whi.y };
        uint32_t b0[2] = { bx.x, bx.y };
        mma_m16n8k16_bf16(d, a0, b0, d);
        uint32_t a1[4] = { wlo.z, whi.z, wlo.w, whi.w };
        uint32_t b1[2] = { bx.z, bx.w };
        mma_m16n8k16_bf16(d, a1, b1, d);
    }
}

template <int ALIGN>
__global__ void k_bf16_mma_m16n8_splitk(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    float* __restrict__ part,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t rows, uint32_t flags) {
    __shared__ float sh[4][16][9];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t tile = blockIdx.x;
    uint32_t s = blockIdx.y;
    uint32_t splits = gridDim.y;
    uint32_t out0 = tile * 16u;
    uint32_t n32 = n >> 5;
    uint32_t k_start = (s * n32) / splits;
    uint32_t k_end = ((s + 1u) * n32) / splits;

    const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
    float d[4];
    bf16_mma_m16n8_kloop<ALIGN>(xr_base, xs, w_base, w_off, out0, m, n, rows, k_start + warp, k_end, 4u, d);

    sh[warp][groupID][t * 2u] = d[0];
    sh[warp][groupID][t * 2u + 1u] = d[1];
    sh[warp][groupID + 8u][t * 2u] = d[2];
    sh[warp][groupID + 8u][t * 2u + 1u] = d[3];
    __syncthreads();

    uint32_t lm = tid >> 3;
    uint32_t lr = tid & 7u;
    float tot = __fadd_rn(__fadd_rn(sh[0][lm][lr], sh[1][lm][lr]), __fadd_rn(sh[2][lm][lr], sh[3][lm][lr]));
    if (!part) {
        if (lr < rows && out0 + lm < m) {
            bool round_out = (flags & MK_ROUND_OUT) != 0u;
            y_base[y_off + (uint64_t)(row0 + lr) * ys + out0 + lm] = round_out ? mk_bf16(tot) : tot;
        }
    } else {
        part[((uint64_t)s * gridDim.x + tile) * 128ull + tid] = tot;
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

__global__ void k_bf16_mma_splitk_reduce(
    const float* __restrict__ part,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t rows, uint32_t splits, uint32_t flags) {
    pdl_wait();
    uint32_t tile = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lm = tid >> 3;
    uint32_t lr = tid & 7u;
    uint32_t out0 = tile * 16u;
    if (lr < rows && out0 + lm < m) {
        float tot = 0.0f;
        uint32_t total_tiles = gridDim.x;
        for (uint32_t s = 0u; s < splits; ++s) {
            tot = __fadd_rn(tot, part[((uint64_t)s * total_tiles + tile) * 128ull + tid]);
        }
        bool round_out = (flags & MK_ROUND_OUT) != 0u;
        y_base[y_off + (uint64_t)(row0 + lr) * ys + out0 + lm] = round_out ? mk_bf16(tot) : tot;
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

template <int ROWS, int WARPS, bool ROUND_IN>
__device__ __forceinline__ void bf16_inblock_splitk_loop(
    const uint8_t* __restrict__ w_row, const float* __restrict__ xr_base, uint32_t xs,
    uint32_t n8, uint32_t start, float (&acc)[ROWS]) {
    constexpr uint32_t STEP = (uint32_t)WARPS * 32u;
    auto step_u4 = [&](uint4 wu, uint32_t idx) {
        float w0 = mk_bf16_u16_to_f32((uint16_t)(wu.x & 0xffffu));
        float w1 = mk_bf16_u16_to_f32((uint16_t)(wu.x >> 16));
        float w2 = mk_bf16_u16_to_f32((uint16_t)(wu.y & 0xffffu));
        float w3 = mk_bf16_u16_to_f32((uint16_t)(wu.y >> 16));
        float w4 = mk_bf16_u16_to_f32((uint16_t)(wu.z & 0xffffu));
        float w5 = mk_bf16_u16_to_f32((uint16_t)(wu.z >> 16));
        float w6 = mk_bf16_u16_to_f32((uint16_t)(wu.w & 0xffffu));
        float w7 = mk_bf16_u16_to_f32((uint16_t)(wu.w >> 16));

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
            float4 x0 = __ldg(xvr + idx * 2u + 0u);
            float4 x1 = __ldg(xvr + idx * 2u + 1u);
            if constexpr (ROUND_IN) {
                x0.x = mk_bf16(x0.x); x0.y = mk_bf16(x0.y); x0.z = mk_bf16(x0.z); x0.w = mk_bf16(x0.w);
                x1.x = mk_bf16(x1.x); x1.y = mk_bf16(x1.y); x1.z = mk_bf16(x1.z); x1.w = mk_bf16(x1.w);
            }
            acc[r] = fmaf(x0.x, w0, acc[r]);
            acc[r] = fmaf(x0.y, w1, acc[r]);
            acc[r] = fmaf(x0.z, w2, acc[r]);
            acc[r] = fmaf(x0.w, w3, acc[r]);
            acc[r] = fmaf(x1.x, w4, acc[r]);
            acc[r] = fmaf(x1.y, w5, acc[r]);
            acc[r] = fmaf(x1.z, w6, acc[r]);
            acc[r] = fmaf(x1.w, w7, acc[r]);
        }
    };
    for (uint32_t idx = start; idx < n8; idx += STEP) {
        step_u4(ld_bf16_u4_any(w_row + (uint64_t)idx * 16ull), idx);
    }
}

template <int ROWS, int WARPS>
__global__ void k_bf16_linear_inblock_splitk(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    if (out >= m) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    bool round_in = (flags & MK_ROUND_BF16) != 0u;
    bool round_out = (flags & MK_ROUND_OUT) != 0u;

    const uint8_t* w_row = w_base + w_off + (uint64_t)out * n * 2ull;
    const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
    uint32_t n8 = n >> 3;

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    uint32_t start = warp * 32u + lane;
    if (round_in) bf16_inblock_splitk_loop<ROWS, WARPS, true>(w_row, xr_base, xs, n8, start, acc);
    else bf16_inblock_splitk_loop<ROWS, WARPS, false>(w_row, xr_base, xs, n8, start, acc);

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float ws = warp_sum(acc[r]);
        if (lane == 0u) sh[warp][r] = ws;
    }
    __syncthreads();

    if (tid < (uint32_t)ROWS) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
        y_base[y_off + (uint64_t)(row0 + tid) * ys + out] = round_out ? mk_bf16(tot) : tot;
    }
    if (tid == 0u) pdl_trigger();
}

template <int ROWS>
__global__ void k_bf16_linear_small_m(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);
        bool round_in = (flags & MK_ROUND_BF16) != 0u;
        bool round_out = (flags & MK_ROUND_OUT) != 0u;

        uint64_t w0_off = w_off + (uint64_t)out0 * n * 2ull;
        uint64_t w1_off = w0_off + (uint64_t)n * 2ull;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool aligned =
            ((((uintptr_t)(w_base + w_off)) & 1ull) == 0ull) &&
            ((n & 7u) == 0u) &&
            ((((uintptr_t)xr_base) & 15ull) == 0ull) &&
            ((xs & 3u) == 0u);

        float acc0[ROWS];
        float acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        if (aligned) {
            const uint8_t* wv0 = w_base + w0_off;
            const uint8_t* wv1 = has1 ? (w_base + w1_off) : nullptr;
            uint32_t n8 = n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                uint4 wu0 = ld_bf16_u4_any(wv0 + (uint64_t)idx * 16ull);
                float w0_0 = mk_bf16_u16_to_f32((uint16_t)(wu0.x & 0xffffu));
                float w0_1 = mk_bf16_u16_to_f32((uint16_t)(wu0.x >> 16));
                float w0_2 = mk_bf16_u16_to_f32((uint16_t)(wu0.y & 0xffffu));
                float w0_3 = mk_bf16_u16_to_f32((uint16_t)(wu0.y >> 16));
                float w0_4 = mk_bf16_u16_to_f32((uint16_t)(wu0.z & 0xffffu));
                float w0_5 = mk_bf16_u16_to_f32((uint16_t)(wu0.z >> 16));
                float w0_6 = mk_bf16_u16_to_f32((uint16_t)(wu0.w & 0xffffu));
                float w0_7 = mk_bf16_u16_to_f32((uint16_t)(wu0.w >> 16));

                uint4 wu1 = has1 ? ld_bf16_u4_any(wv1 + (uint64_t)idx * 16ull) : make_uint4(0u, 0u, 0u, 0u);
                float w1_0 = mk_bf16_u16_to_f32((uint16_t)(wu1.x & 0xffffu));
                float w1_1 = mk_bf16_u16_to_f32((uint16_t)(wu1.x >> 16));
                float w1_2 = mk_bf16_u16_to_f32((uint16_t)(wu1.y & 0xffffu));
                float w1_3 = mk_bf16_u16_to_f32((uint16_t)(wu1.y >> 16));
                float w1_4 = mk_bf16_u16_to_f32((uint16_t)(wu1.z & 0xffffu));
                float w1_5 = mk_bf16_u16_to_f32((uint16_t)(wu1.z >> 16));
                float w1_6 = mk_bf16_u16_to_f32((uint16_t)(wu1.w & 0xffffu));
                float w1_7 = mk_bf16_u16_to_f32((uint16_t)(wu1.w >> 16));

                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
                    float4 x0 = __ldg(xvr + idx * 2u + 0u);
                    float4 x1 = __ldg(xvr + idx * 2u + 1u);
                    if (round_in) {
                        x0.x = mk_bf16(x0.x); x0.y = mk_bf16(x0.y); x0.z = mk_bf16(x0.z); x0.w = mk_bf16(x0.w);
                        x1.x = mk_bf16(x1.x); x1.y = mk_bf16(x1.y); x1.z = mk_bf16(x1.z); x1.w = mk_bf16(x1.w);
                    }
                    acc0[r] = fmaf(x0.x, w0_0, acc0[r]);
                    acc0[r] = fmaf(x0.y, w0_1, acc0[r]);
                    acc0[r] = fmaf(x0.z, w0_2, acc0[r]);
                    acc0[r] = fmaf(x0.w, w0_3, acc0[r]);
                    acc0[r] = fmaf(x1.x, w0_4, acc0[r]);
                    acc0[r] = fmaf(x1.y, w0_5, acc0[r]);
                    acc0[r] = fmaf(x1.z, w0_6, acc0[r]);
                    acc0[r] = fmaf(x1.w, w0_7, acc0[r]);
                    if (has1) {
                        acc1[r] = fmaf(x0.x, w1_0, acc1[r]);
                        acc1[r] = fmaf(x0.y, w1_1, acc1[r]);
                        acc1[r] = fmaf(x0.z, w1_2, acc1[r]);
                        acc1[r] = fmaf(x0.w, w1_3, acc1[r]);
                        acc1[r] = fmaf(x1.x, w1_4, acc1[r]);
                        acc1[r] = fmaf(x1.y, w1_5, acc1[r]);
                        acc1[r] = fmaf(x1.z, w1_6, acc1[r]);
                        acc1[r] = fmaf(x1.w, w1_7, acc1[r]);
                    }
                }
            }
        } else {
            for (uint32_t col = lane; col < n; col += 32u) {
                float wv0 = mk_load(w_base, w_off, 2u, (uint64_t)out0 * n + col);
                float wv1 = has1 ? mk_load(w_base, w_off, 2u, (uint64_t)out1 * n + col) : 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float xv = xr_base[(uint64_t)r * xs + col];
                    if (round_in) xv = mk_bf16(xv);
                    acc0[r] = fmaf(xv, wv0, acc0[r]);
                    if (has1) acc1[r] = fmaf(xv, wv1, acc1[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) {
                y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = round_out ? mk_bf16(s0) : s0;
            }
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) {
                    y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = round_out ? mk_bf16(s1) : s1;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

__global__ void k_bf16_linear_fallback(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t rows, uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row_out = warp_id / rows;
    uint32_t r = warp_id % rows;
    if (row_out >= m) return;
    bool round_in = (flags & MK_ROUND_BF16) != 0u;
    bool round_out = (flags & MK_ROUND_OUT) != 0u;
    const float* x = x_base + x_off + (uint64_t)(row0 + r) * xs;
    float acc = 0.0f;
    for (uint32_t col = lane; col < n; col += 32u) {
        float xv = x[col];
        if (round_in) xv = mk_bf16(xv);
        float wv = mk_load(w_base, w_off, 2u, (uint64_t)row_out * n + col);
        acc = fmaf(xv, wv, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + row_out] = round_out ? mk_bf16(acc) : acc;
}

static inline int cuda_bf16_cublas_pad8_run(
    CudaCtx* ctx, const uint8_t* w_ptr, float* y_start,
    uint32_t rows, uint32_t ys, uint32_t m, uint32_t n, bool round_out) {
    float alpha = 1.0f, beta = 0.0f;
    bool direct_y = (rows == 8u) && (ys == m) && !round_out && ((((uintptr_t)y_start) & 15ull) == 0ull);
    float* c_ptr = direct_y ? y_start : ctx->d_tmp;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)m, 8, (int)n,
        &alpha,
        (const void*)w_ptr, CUDA_R_16BF, (int)n,
        (const void*)ctx->d_bf16_act, CUDA_R_16BF, (int)n,
        &beta,
        (void*)c_ptr, CUDA_R_32F, (int)m,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return 0;
    if (direct_y) return 1;
    uint32_t copy_blocks = (uint32_t)((((uint64_t)rows * (m >> 2)) + 255ull) >> 8);
    if (copy_blocks > 0u) {
        cudaError_t err = pdl_launch(ctx, dim3(copy_blocks), dim3(256), 0, k_copy_f32_rows,
            ctx->d_tmp, y_start, rows, ys, m, round_out);
        if (err != cudaSuccess) {
            cuda_set_error("%s:%d: CUDA error: %s", __FILE__, __LINE__, cudaGetErrorString(err));
            return -1;
        }
    }
    return 1;
}

int cuda_bf16_linear(
    CudaCtx* ctx,
    const float* x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* w_base, uint64_t w_byte_off,
    float* y_base, uint32_t y_off, uint32_t ys,
    uint32_t rows, uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    if (rows == 0 || m == 0 || n == 0) return 1;
    if (rows <= 8u) {
        if ((flags & MK_ROUND_BF16) != 0u && ((n & 3u) == 0u) && ((m & 3u) == 0u) &&
            m >= 2048u && m <= 262144u && n >= 256u &&
            (uint64_t)m * (uint64_t)n >= 4194304ull &&
            (((uintptr_t)(w_base + w_byte_off)) & 3ull) == 0ull) {
            size_t need_act = 8ull * n;
            size_t need_tmp = 8ull * m;
            if (!ctx->capturing && need_act > ctx->bf16_act_cap) {
                if (!cuda_ensure_bf16_act(ctx, need_act)) return 0;
            }
            if (!ctx->capturing && need_tmp > ctx->tmp_cap) {
                if (!cuda_ensure_tmp(ctx, need_tmp)) return 0;
            }
            if (ctx->d_bf16_act && need_act <= ctx->bf16_act_cap &&
                ctx->d_tmp && need_tmp <= ctx->tmp_cap) {
                const float* x_start = x_base + x_off + (size_t)row0 * xs;
                float* y_start = y_base + y_off + (size_t)row0 * ys;
                uint32_t pack_blocks = (uint32_t)(((8ull * (n >> 2)) + 255ull) >> 8);
                CUDA_OK(pdl_launch(ctx, dim3(pack_blocks), dim3(256), 0, k_f32_to_bf16_pad8,
                    x_start, ctx->d_bf16_act, rows, xs, n));
                int rc = cuda_bf16_cublas_pad8_run(
                    ctx, w_base + w_byte_off, y_start, rows, ys, m, n, (flags & MK_ROUND_OUT) != 0u);
                if (rc < 0) return 0;
                if (rc == 1) return 1;
            }
        }
        bool aligned =
            ((((uintptr_t)(w_base + w_byte_off)) & 1ull) == 0ull) &&
            ((n & 7u) == 0u) &&
            ((((uintptr_t)(x_base + x_off + (size_t)row0 * xs)) & 15ull) == 0ull) &&
            ((xs & 3u) == 0u);
        if ((flags & MK_ROUND_BF16) != 0u && aligned && ((n & 31u) == 0u) && n >= 256u && m >= 32u && m <= 16384u) {
            uint32_t total_tiles = (m + 15u) >> 4;
            uint32_t n32 = n >> 5;
            if (!ctx->capturing && ctx->tmp_cap < 524288ull) {
                if (!cuda_ensure_tmp(ctx, 524288ull)) return 0;
            }
            uint32_t splits = 1u;
            while (splits < 16u && total_tiles * splits < 384u &&
                   (n32 / (splits * 2u)) >= 4u &&
                   (size_t)(splits * 2u) * total_tiles * 128ull <= ctx->tmp_cap) {
                splits *= 2u;
            }
            float* part = (splits > 1u) ? ctx->d_tmp : nullptr;
            int al = bf16_ptr_align(w_base + w_byte_off);
            cudaError_t err = cudaSuccess;
            if (al == 16) err = pdl_launch(ctx, dim3(total_tiles, splits), dim3(128), 0, k_bf16_mma_m16n8_splitk<16>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, part, row0, m, n, rows, flags);
            else if (al == 8) err = pdl_launch(ctx, dim3(total_tiles, splits), dim3(128), 0, k_bf16_mma_m16n8_splitk<8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, part, row0, m, n, rows, flags);
            else if (al == 4) err = pdl_launch(ctx, dim3(total_tiles, splits), dim3(128), 0, k_bf16_mma_m16n8_splitk<4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, part, row0, m, n, rows, flags);
            else err = pdl_launch(ctx, dim3(total_tiles, splits), dim3(128), 0, k_bf16_mma_m16n8_splitk<2>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, part, row0, m, n, rows, flags);
            CUDA_OK(err);
            if (splits > 1u) {
                CUDA_OK(pdl_launch(ctx, dim3(total_tiles), dim3(128), 0, k_bf16_mma_splitk_reduce,
                    part, y_base, y_off, ys, row0, m, rows, splits, flags));
            }
            return 1;
        }
        if (m <= 8192u && n >= 512u && aligned) {
            cudaError_t err = cudaSuccess;
            uint32_t n8 = n >> 3;
            if (m <= 384u && (n8 % 288u) == 0u) {
                switch (rows) {
                    case 1: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<1, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 2: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<2, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 3: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<3, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 4: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<4, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 5: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<5, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 6: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<6, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 7: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<7, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 8: err = pdl_launch(ctx, dim3(m), dim3(288), 0, k_bf16_linear_inblock_splitk<8, 9>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                }
            } else if (m <= 1024u) {
                switch (rows) {
                    case 1: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<1, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 2: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<2, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 3: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<3, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 4: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<4, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 5: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<5, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 6: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<6, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 7: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<7, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 8: err = pdl_launch(ctx, dim3(m), dim3(256), 0, k_bf16_linear_inblock_splitk<8, 8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                }
            } else if ((n8 % 96u) == 0u) {
                switch (rows) {
                    case 1: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<1, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 2: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<2, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 3: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<3, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 4: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<4, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 5: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<5, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 6: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<6, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 7: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<7, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 8: err = pdl_launch(ctx, dim3(m), dim3(96), 0, k_bf16_linear_inblock_splitk<8, 3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                }
            } else {
                switch (rows) {
                    case 1: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<1, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 2: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<2, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 3: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<3, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 4: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<4, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 5: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<5, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 6: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<6, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 7: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<7, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                    case 8: err = pdl_launch(ctx, dim3(m), dim3(128), 0, k_bf16_linear_inblock_splitk<8, 4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
                }
            }
            CUDA_OK(err);
            return 1;
        }
        uint32_t warps = (m + 1u) >> 1;
        uint32_t grid = (warps + 7u) >> 3;
        if (grid == 0u) return 1;
        cudaError_t err = cudaSuccess;
        switch (rows) {
            case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<1>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<2>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<3>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<4>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<5>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<6>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<7>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
            case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_small_m<8>, x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, row0, m, n, flags); break;
        }
        CUDA_OK(err);
        return 1;
    }
    const uint8_t* w_ptr = w_base + w_byte_off;
    if (((uintptr_t)w_ptr & 3ull) == 0ull && (n & 1u) == 0u) {
        size_t act_elems = (size_t)rows * n;
        if (!cuda_ensure_bf16_act(ctx, act_elems)) return 0;
        const float* x_start = x_base + x_off + (size_t)row0 * xs;
        uint32_t pack_blocks = (uint32_t)((act_elems + 255ull) >> 8);
        k_f32_to_bf16_strided<<<pack_blocks, 256, 0, ctx->stream>>>(x_start, ctx->d_bf16_act, rows, xs, n);
        CUDA_OK(cudaGetLastError());
        float alpha = 1.0f, beta = 0.0f;
        float* y_start = y_base + y_off + (size_t)row0 * ys;
        cublasStatus_t st = cublasGemmEx(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)m, (int)rows, (int)n,
            &alpha,
            (const void*)w_ptr, CUDA_R_16BF, (int)n,
            (const void*)ctx->d_bf16_act, CUDA_R_16BF, (int)n,
            &beta,
            (void*)y_start, CUDA_R_32F, (int)ys,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (flags & MK_ROUND_OUT) {
                size_t out_elems = (size_t)rows * m;
                uint32_t rb = (uint32_t)((out_elems + 255ull) >> 8);
                k_round_bf16_rows<<<rb, 256, 0, ctx->stream>>>(y_start, rows, ys, m);
                CUDA_OK(cudaGetLastError());
            }
            return 1;
        }
    }
    uint64_t warps = (uint64_t)m * rows;
    uint32_t grid = (uint32_t)((warps + 3ull) >> 2);
    k_bf16_linear_fallback<<<grid, 128, 0, ctx->stream>>>(
        x_base, x_off, xs, w_base, w_byte_off, y_base, y_off, ys, rows, row0, m, n, flags);
    CUDA_OK(cudaGetLastError());
    return 1;
}


// ---- Wave C11 On-the-Fly Target BF16 Quantization (Q8_0 & NVFP4) + QuantCache ----

__device__ __forceinline__ float4 q_load_f4(const float* base, uint32_t idx4, bool aligned16) {
    if (aligned16) return __ldg(reinterpret_cast<const float4*>(base) + idx4);
    uint32_t off = idx4 << 2;
    return make_float4(
        __ldg(base + off + 0u), __ldg(base + off + 1u),
        __ldg(base + off + 2u), __ldg(base + off + 3u));
}

__device__ __forceinline__ float4 q_maybe_round_bf16(float4 v, bool round_in) {
    if (!round_in) return v;
    v.x = mk_bf16(v.x); v.y = mk_bf16(v.y); v.z = mk_bf16(v.z); v.w = mk_bf16(v.w);
    return v;
}

__device__ __forceinline__ float q8_dot4_u32(uint32_t a, float4 x, float acc) {
    acc = fmaf(x.x, (float)(int8_t)(a & 255u), acc);
    acc = fmaf(x.y, (float)(int8_t)((a >> 8) & 255u), acc);
    acc = fmaf(x.z, (float)(int8_t)((a >> 16) & 255u), acc);
    acc = fmaf(x.w, (float)(int8_t)(a >> 24), acc);
    return acc;
}

__device__ __forceinline__ float q8_dot8_u2(uint2 raw, float4 x0, float4 x1) {
    return q8_dot4_u32(raw.y, x1, q8_dot4_u32(raw.x, x0, 0.0f));
}

__device__ __forceinline__ float q8_dot16_u4(uint4 raw, float4 x0, float4 x1, float4 x2, float4 x3) {
    float acc = q8_dot4_u32(raw.x, x0, 0.0f);
    acc = q8_dot4_u32(raw.y, x1, acc);
    acc = q8_dot4_u32(raw.z, x2, acc);
    return q8_dot4_u32(raw.w, x3, acc);
}

__device__ __forceinline__ float nvfp4_dot8_u32(uint32_t q32, float4 x0, float4 x1) {
    float2 w01 = decode_fp4x2_fast((uint8_t)(q32 & 0xffu));
    float2 w23 = decode_fp4x2_fast((uint8_t)((q32 >> 8) & 0xffu));
    float2 w45 = decode_fp4x2_fast((uint8_t)((q32 >> 16) & 0xffu));
    float2 w67 = decode_fp4x2_fast((uint8_t)(q32 >> 24));
    float acc = 0.0f;
    acc = fmaf(x0.x, w01.x, acc);
    acc = fmaf(x0.y, w01.y, acc);
    acc = fmaf(x0.z, w23.x, acc);
    acc = fmaf(x0.w, w23.y, acc);
    acc = fmaf(x1.x, w45.x, acc);
    acc = fmaf(x1.y, w45.y, acc);
    acc = fmaf(x1.z, w67.x, acc);
    acc = fmaf(x1.w, w67.y, acc);
    return acc;
}

__device__ __forceinline__ float nvfp4_dot16_u2(uint2 q, float4 x0, float4 x1, float4 x2, float4 x3) {
    return __fadd_rn(nvfp4_dot8_u32(q.x, x0, x1), nvfp4_dot8_u32(q.y, x2, x3));
}

template <int ROWS>
__device__ __forceinline__ void q8_accum_rows(
    uint2 raw, float sc, const float4 (&x0)[ROWS], const float4 (&x1)[ROWS], float (&acc)[ROWS]) {
    float w0 = (float)(int8_t)(raw.x & 255u) * sc;
    float w1 = (float)(int8_t)((raw.x >> 8) & 255u) * sc;
    float w2 = (float)(int8_t)((raw.x >> 16) & 255u) * sc;
    float w3 = (float)(int8_t)(raw.x >> 24) * sc;
    float w4 = (float)(int8_t)(raw.y & 255u) * sc;
    float w5 = (float)(int8_t)((raw.y >> 8) & 255u) * sc;
    float w6 = (float)(int8_t)((raw.y >> 16) & 255u) * sc;
    float w7 = (float)(int8_t)(raw.y >> 24) * sc;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = fmaf(x0[r].x, w0, acc[r]);
        acc[r] = fmaf(x0[r].y, w1, acc[r]);
        acc[r] = fmaf(x0[r].z, w2, acc[r]);
        acc[r] = fmaf(x0[r].w, w3, acc[r]);
        acc[r] = fmaf(x1[r].x, w4, acc[r]);
        acc[r] = fmaf(x1[r].y, w5, acc[r]);
        acc[r] = fmaf(x1[r].z, w6, acc[r]);
        acc[r] = fmaf(x1[r].w, w7, acc[r]);
    }
}

template <int ROWS>
__device__ __forceinline__ void nvfp4_accum_rows(
    uint32_t q32, float blk_sc, const float4 (&x0)[ROWS], const float4 (&x1)[ROWS], float (&acc)[ROWS]) {
    float2 w01 = decode_fp4x2_fast((uint8_t)(q32 & 0xffu));
    float2 w23 = decode_fp4x2_fast((uint8_t)((q32 >> 8) & 0xffu));
    float2 w45 = decode_fp4x2_fast((uint8_t)((q32 >> 16) & 0xffu));
    float2 w67 = decode_fp4x2_fast((uint8_t)(q32 >> 24));
    float w0 = w01.x * blk_sc, w1 = w01.y * blk_sc;
    float w2 = w23.x * blk_sc, w3 = w23.y * blk_sc;
    float w4 = w45.x * blk_sc, w5 = w45.y * blk_sc;
    float w6 = w67.x * blk_sc, w7 = w67.y * blk_sc;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        acc[r] = fmaf(x0[r].x, w0, acc[r]);
        acc[r] = fmaf(x0[r].y, w1, acc[r]);
        acc[r] = fmaf(x0[r].z, w2, acc[r]);
        acc[r] = fmaf(x0[r].w, w3, acc[r]);
        acc[r] = fmaf(x1[r].x, w4, acc[r]);
        acc[r] = fmaf(x1[r].y, w5, acc[r]);
        acc[r] = fmaf(x1[r].z, w6, acc[r]);
        acc[r] = fmaf(x1[r].w, w7, acc[r]);
    }
}

__device__ __forceinline__ void q8_unpack8(uint2 raw, float sc, float (&w)[8]) {
    w[0] = (float)(int8_t)(raw.x & 255u) * sc;
    w[1] = (float)(int8_t)((raw.x >> 8) & 255u) * sc;
    w[2] = (float)(int8_t)((raw.x >> 16) & 255u) * sc;
    w[3] = (float)(int8_t)(raw.x >> 24) * sc;
    w[4] = (float)(int8_t)(raw.y & 255u) * sc;
    w[5] = (float)(int8_t)((raw.y >> 8) & 255u) * sc;
    w[6] = (float)(int8_t)((raw.y >> 16) & 255u) * sc;
    w[7] = (float)(int8_t)(raw.y >> 24) * sc;
}

__device__ __forceinline__ void nvfp4_unpack8(uint32_t q32, float blk_sc, float (&w)[8]) {
    float2 w01 = decode_fp4x2_fast((uint8_t)(q32 & 0xffu));
    float2 w23 = decode_fp4x2_fast((uint8_t)((q32 >> 8) & 0xffu));
    float2 w45 = decode_fp4x2_fast((uint8_t)((q32 >> 16) & 0xffu));
    float2 w67 = decode_fp4x2_fast((uint8_t)(q32 >> 24));
    w[0] = w01.x * blk_sc; w[1] = w01.y * blk_sc;
    w[2] = w23.x * blk_sc; w[3] = w23.y * blk_sc;
    w[4] = w45.x * blk_sc; w[5] = w45.y * blk_sc;
    w[6] = w67.x * blk_sc; w[7] = w67.y * blk_sc;
}

__device__ __forceinline__ void bf16_unpack8(uint4 wu, float (&w)[8]) {
    w[0] = mk_bf16_u16_to_f32((uint16_t)(wu.x & 0xffffu));
    w[1] = mk_bf16_u16_to_f32((uint16_t)(wu.x >> 16));
    w[2] = mk_bf16_u16_to_f32((uint16_t)(wu.y & 0xffffu));
    w[3] = mk_bf16_u16_to_f32((uint16_t)(wu.y >> 16));
    w[4] = mk_bf16_u16_to_f32((uint16_t)(wu.z & 0xffffu));
    w[5] = mk_bf16_u16_to_f32((uint16_t)(wu.z >> 16));
    w[6] = mk_bf16_u16_to_f32((uint16_t)(wu.w & 0xffffu));
    w[7] = mk_bf16_u16_to_f32((uint16_t)(wu.w >> 16));
}

__device__ __forceinline__ float dot8_f4x2(float4 x0, float4 x1, const float (&w)[8], float acc) {
    acc = fmaf(x0.x, w[0], acc);
    acc = fmaf(x0.y, w[1], acc);
    acc = fmaf(x0.z, w[2], acc);
    acc = fmaf(x0.w, w[3], acc);
    acc = fmaf(x1.x, w[4], acc);
    acc = fmaf(x1.y, w[5], acc);
    acc = fmaf(x1.z, w[6], acc);
    acc = fmaf(x1.w, w[7], acc);
    return acc;
}

__global__ void k_quantize_bf16_to_q8(
    const uint8_t* __restrict__ src, uint64_t w_off,
    int8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
    uint32_t m, uint32_t n) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t g_idx = gid >> 5;
    uint32_t groups_per_row = n >> 5;
    uint32_t row = (uint32_t)(g_idx / groups_per_row);
    if (row >= m) return;
    uint32_t g = (uint32_t)(g_idx % groups_per_row);
    uint64_t elem = (uint64_t)row * n + ((uint64_t)g << 5) + lane;
    float wv = ((w_off & 1ull) == 0ull)
        ? mk_bf16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(src + w_off) + elem))
        : mk_load(src, w_off, 2u, elem);
    float amax = warp_max(fabsf(wv));
    __half sc_h = (amax > 0.0f) ? __float2half(fminf(amax / 127.0f, 65504.0f)) : __float2half(0.0f);
    float sc_f = __half2float(sc_h);
    float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    int q = __float2int_rn(wv * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    dst_q[g_idx * 32ull + lane] = (int8_t)q;
    if (lane == 0u) dst_s[g_idx] = sc_h;
}

__device__ __forceinline__ uint32_t encode_fp4_e2m1(float v) {
    float a = fabsf(v);
    uint32_t s = (v < 0.0f) ? 8u : 0u;
    uint32_t c;
    if (a <= 0.25f) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.50f) c = 4u;
    else if (a < 3.50f) c = 5u;
    else if (a <= 5.00f) c = 6u;
    else c = 7u;
    return s | c;
}

__global__ void k_quantize_bf16_to_nvfp4(
    const uint8_t* __restrict__ src, uint64_t w_off,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_s, float* __restrict__ dst_r,
    uint32_t m, uint32_t n) {
    __shared__ float smax[8];
    uint32_t row = blockIdx.x;
    if (row >= m) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    bool aligned2 = ((w_off & 1ull) == 0ull);
    const uint16_t* w16 = aligned2 ? reinterpret_cast<const uint16_t*>(src + w_off) : nullptr;

    float rmax = 0.0f;
    uint64_t row_base = (uint64_t)row * n;
    for (uint32_t col = tid; col < n; col += 256u) {
        float wv = aligned2
            ? mk_bf16_u16_to_f32(__ldg(w16 + row_base + col))
            : mk_load(src, w_off, 2u, row_base + col);
        rmax = fmaxf(rmax, fabsf(wv));
    }
    float wmax = warp_max(rmax);
    if (lane == 0u) smax[warp] = wmax;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smax[lane] : 0.0f;
        float tot = warp_max(v);
        if (lane == 0u) {
            float rsc = (tot > 0.0f) ? (tot / (6.0f * 448.0f)) : 0.0f;
            smax[0] = rsc;
            dst_r[row] = rsc;
        }
    }
    __syncthreads();
    float row_scale = smax[0];

    uint32_t num_g = n >> 4;
    uint32_t num_g_round = (num_g + 15u) & ~15u;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint8_t* rq_dst = dst_q + (uint64_t)row * (n >> 1);
    uint8_t* rs_dst = dst_s + (uint64_t)row * num_g;

    for (uint32_t g = hw; g < num_g_round; g += 16u) {
        float wv = 0.0f;
        if (g < num_g) {
            uint64_t elem = row_base + ((uint64_t)g << 4) + lane16;
            wv = aligned2
                ? mk_bf16_u16_to_f32(__ldg(w16 + elem))
                : mk_load(src, w_off, 2u, elem);
        }
        float blk_amax = fabsf(wv);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            blk_amax = fmaxf(blk_amax, __shfl_xor_sync(FULL_MASK, blk_amax, off));
        }
        float blk_sc_ideal = (row_scale > 0.0f) ? fminf((blk_amax / 6.0f) / row_scale, 448.0f) : 0.0f;
        uint8_t sc_u8 = (uint8_t)__nv_cvt_float_to_fp8(blk_sc_ideal, __NV_SATFINITE, __NV_E4M3);
        float blk_sc_q = decode_fp8_fast(sc_u8);
        float eff = row_scale * blk_sc_q;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint32_t q = encode_fp4_e2m1(wv * inv);
        uint32_t q_hi = __shfl_down_sync(FULL_MASK, q, 1);
        if (g < num_g) {
            if ((lane16 & 1u) == 0u) {
                rq_dst[((uint64_t)g << 3) + (lane16 >> 1)] = (uint8_t)((q & 15u) | ((q_hi & 15u) << 4));
            }
            if (lane16 == 0u) {
                rs_dst[g] = sc_u8;
            }
        }
    }
}

static inline uint8_t resolve_target_fmt(uint32_t mode, uint32_t m, uint32_t n, bool is_head) {
    if (mode == 0u || m == 0u || (n & 31u) != 0u || n < 64u) return MK_QFMT_BF16;
    if (!is_head && (m < 256u || n < 512u)) return MK_QFMT_BF16;
    if (mode == 1u) return MK_QFMT_Q8;
    if (mode == 2u) return is_head ? MK_QFMT_NVFP4 : MK_QFMT_Q8;
    if (mode == 3u) return MK_QFMT_NVFP4;
    return MK_QFMT_BF16;
}

static inline uint64_t qcache_hash(uint64_t w_off, uint32_t m, uint32_t n, uint8_t fmt) {
    uint64_t h = w_off ^ ((uint64_t)m << 32) ^ ((uint64_t)n << 8) ^ (uint64_t)fmt;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

static bool bf16_qcache_get_or_quantize(
    CudaCtx* ctx, CudaBuf* w_buf, uint64_t w_off, uint32_t m, uint32_t n, uint8_t fmt, QuantEntry* out) {
    if (!ctx || !w_buf || !w_buf->dev || !out || fmt == MK_QFMT_BF16 || m == 0u || (n & 31u) != 0u || n < 64u) {
        return false;
    }
    QuantCache* qc = w_buf->qcache;
    if (qc && qc->entries && qc->cap > 0u) {
        uint32_t mask = qc->cap - 1u;
        uint32_t slot = (uint32_t)(qcache_hash(w_off, m, n, fmt) & mask);
        while (qc->entries[slot].used) {
            const QuantEntry& e = qc->entries[slot];
            if (e.w_off == w_off && e.m == m && e.n == n && e.fmt == fmt) {
                *out = e;
                return true;
            }
            slot = (slot + 1u) & mask;
        }
    }
    if (ctx->capturing) return false;

    if (!qc) {
        qc = (QuantCache*)calloc(1, sizeof(QuantCache));
        if (!qc) { cuda_set_error("OOM QuantCache"); return false; }
        qc->cap = 256u;
        qc->entries = (QuantEntry*)calloc(qc->cap, sizeof(QuantEntry));
        if (!qc->entries) { free(qc); cuda_set_error("OOM QuantCache entries"); return false; }
        w_buf->qcache = qc;
    } else if ((qc->count + 1u) * 2u >= qc->cap) {
        uint32_t new_cap = qc->cap * 2u;
        QuantEntry* ne = (QuantEntry*)calloc(new_cap, sizeof(QuantEntry));
        if (!ne) { cuda_set_error("OOM QuantCache grow"); return false; }
        uint32_t nmask = new_cap - 1u;
        for (uint32_t i = 0u; i < qc->cap; ++i) {
            if (qc->entries[i].used) {
                const QuantEntry& old = qc->entries[i];
                uint32_t s = (uint32_t)(qcache_hash(old.w_off, old.m, old.n, old.fmt) & nmask);
                while (ne[s].used) s = (s + 1u) & nmask;
                ne[s] = old;
            }
        }
        free(qc->entries);
        qc->entries = ne;
        qc->cap = new_cap;
    }

    uint8_t* d_q = nullptr;
    void* d_s = nullptr;
    float* d_r = nullptr;
    cudaError_t err = cudaSuccess;
    if (fmt == MK_QFMT_Q8) {
        size_t q_bytes = (size_t)m * n;
        size_t s_bytes = (size_t)m * (n >> 5) * sizeof(__half);
        if ((err = cudaMalloc(&d_q, q_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&d_s, s_bytes)) != cudaSuccess) {
            if (d_q) cudaFree(d_q);
            if (d_s) cudaFree(d_s);
            cuda_set_error("q8 cudaMalloc(%zu/%zu): %s", q_bytes, s_bytes, cudaGetErrorString(err));
            return false;
        }
        uint64_t total_groups = (uint64_t)m * (n >> 5);
        uint32_t grid = (uint32_t)((total_groups + 7ull) >> 3);
        if (grid > 0u) {
            k_quantize_bf16_to_q8<<<grid, 256, 0, ctx->stream>>>(
                (const uint8_t*)w_buf->dev, w_off, (int8_t*)d_q, (__half*)d_s, m, n);
            err = cudaGetLastError();
        }
    } else {
        size_t q_bytes = (size_t)m * (n >> 1);
        size_t s_bytes = (size_t)m * (n >> 4);
        size_t r_bytes = (size_t)m * sizeof(float);
        if ((err = cudaMalloc(&d_q, q_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&d_s, s_bytes)) != cudaSuccess ||
            (err = cudaMalloc(&d_r, r_bytes)) != cudaSuccess) {
            if (d_q) cudaFree(d_q);
            if (d_s) cudaFree(d_s);
            if (d_r) cudaFree(d_r);
            cuda_set_error("nvfp4 cudaMalloc(%zu/%zu/%zu): %s", q_bytes, s_bytes, r_bytes, cudaGetErrorString(err));
            return false;
        }
        k_quantize_bf16_to_nvfp4<<<m, 256, 0, ctx->stream>>>(
            (const uint8_t*)w_buf->dev, w_off, d_q, (uint8_t*)d_s, d_r, m, n);
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) {
        if (d_q) cudaFree(d_q);
        if (d_s) cudaFree(d_s);
        if (d_r) cudaFree(d_r);
        cuda_set_error("quantize kernel error: %s", cudaGetErrorString(err));
        return false;
    }
    ctx->stream_dirty = true;

    uint32_t mask = qc->cap - 1u;
    uint32_t slot = (uint32_t)(qcache_hash(w_off, m, n, fmt) & mask);
    while (qc->entries[slot].used) slot = (slot + 1u) & mask;
    qc->entries[slot].w_off = w_off;
    qc->entries[slot].m = m;
    qc->entries[slot].n = n;
    qc->entries[slot].fmt = fmt;
    qc->entries[slot].used = 1u;
    qc->entries[slot].pad = 0u;
    qc->entries[slot].d_q = d_q;
    qc->entries[slot].d_s = d_s;
    qc->entries[slot].d_r = d_r;
    qc->count += 1u;
    *out = qc->entries[slot];
    return true;
}

template <int ROWS, int WARPS, bool ROUND_IN>
__device__ __forceinline__ void q8_inblock_splitk_loop(
    const uint2* __restrict__ qv, const __half* __restrict__ sv,
    const float* __restrict__ xr_base, uint32_t xs, uint32_t n8, uint32_t start,
    float (&acc)[ROWS]) {
    constexpr uint32_t STEP = (uint32_t)WARPS * 32u;
    for (uint32_t idx = start; idx < n8; idx += STEP) {
        uint2 raw = __ldg(qv + idx);
        float sc = __half2float(__ldg(sv + (idx >> 2)));
        float w[8];
        q8_unpack8(raw, sc, w);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
            float4 x0 = q_maybe_round_bf16(__ldg(xvr + idx * 2u + 0u), ROUND_IN);
            float4 x1 = q_maybe_round_bf16(__ldg(xvr + idx * 2u + 1u), ROUND_IN);
            acc[r] = dot8_f4x2(x0, x1, w, acc[r]);
        }
    }
}

template <int ROWS, int WARPS>
__global__ void k_q8_linear_inblock_splitk(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const int8_t* __restrict__ q_base, const __half* __restrict__ s_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    if (out >= m) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    bool round_in = (flags & MK_ROUND_BF16) != 0u;
    bool round_out = (flags & MK_ROUND_OUT) != 0u;

    const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)out * n);
    const __half* sv = s_base + (uint64_t)out * (n >> 5);
    const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
    uint32_t n8 = n >> 3;

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    uint32_t start = warp * 32u + lane;
    if (round_in) q8_inblock_splitk_loop<ROWS, WARPS, true>(qv, sv, xr_base, xs, n8, start, acc);
    else q8_inblock_splitk_loop<ROWS, WARPS, false>(qv, sv, xr_base, xs, n8, start, acc);

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float ws = warp_sum(acc[r]);
        if (lane == 0u) sh[warp][r] = ws;
    }
    __syncthreads();

    if (tid < (uint32_t)ROWS) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
        y_base[y_off + (uint64_t)(row0 + tid) * ys + out] = round_out ? mk_bf16(tot) : tot;
    }
    if (warp == 0u) {
        __syncwarp();
        if (tid == 0u) pdl_trigger();
    }
}

template <int ROWS>
__global__ void k_q8_linear_small_m(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const int8_t* __restrict__ q_base, const __half* __restrict__ s_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);
        bool round_in = (flags & MK_ROUND_BF16) != 0u;
        bool round_out = (flags & MK_ROUND_OUT) != 0u;

        const uint2* qv0 = reinterpret_cast<const uint2*>(q_base + (uint64_t)out0 * n);
        const uint2* qv1 = has1 ? reinterpret_cast<const uint2*>(q_base + (uint64_t)out1 * n) : nullptr;
        uint32_t ng = n >> 5;
        const __half* sv0 = s_base + (uint64_t)out0 * ng;
        const __half* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        uint32_t n8 = n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w0[8], w1[8];
            q8_unpack8(__ldg(qv0 + idx), __half2float(__ldg(sv0 + (idx >> 2))), w0);
            if (has1) q8_unpack8(__ldg(qv1 + idx), __half2float(__ldg(sv1 + (idx >> 2))), w1);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float* xr = xr_base + (uint64_t)r * xs;
                float4 x0 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 0u, x_aligned), round_in);
                float4 x1 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 1u, x_aligned), round_in);
                acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = round_out ? mk_bf16(s0) : s0;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = round_out ? mk_bf16(s1) : s1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, int WARPS, bool ROUND_IN>
__device__ __forceinline__ void nvfp4_inblock_splitk_loop(
    const uint32_t* __restrict__ qv, const uint8_t* __restrict__ sv,
    const float* __restrict__ xr_base, uint32_t xs, uint32_t n8, uint32_t start,
    float (&acc)[ROWS]) {
    constexpr uint32_t STEP = (uint32_t)WARPS * 32u;
    for (uint32_t idx = start; idx < n8; idx += STEP) {
        uint32_t q32 = __ldg(qv + idx);
        float blk_sc = decode_fp8_fast(__ldg(sv + (idx >> 1)));
        float w[8];
        nvfp4_unpack8(q32, blk_sc, w);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
            float4 x0 = q_maybe_round_bf16(__ldg(xvr + idx * 2u + 0u), ROUND_IN);
            float4 x1 = q_maybe_round_bf16(__ldg(xvr + idx * 2u + 1u), ROUND_IN);
            acc[r] = dot8_f4x2(x0, x1, w, acc[r]);
        }
    }
}

template <int ROWS, int WARPS>
__global__ void k_nvfp4_linear_inblock_splitk(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ q_base, const uint8_t* __restrict__ s_base, const float* __restrict__ r_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    if (out >= m) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    bool round_in = (flags & MK_ROUND_BF16) != 0u;
    bool round_out = (flags & MK_ROUND_OUT) != 0u;

    const uint32_t* qv = reinterpret_cast<const uint32_t*>(q_base + (uint64_t)out * (n >> 1));
    const uint8_t* sv = s_base + (uint64_t)out * (n >> 4);
    const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
    uint32_t n8 = n >> 3;

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    uint32_t start = warp * 32u + lane;
    if (round_in) nvfp4_inblock_splitk_loop<ROWS, WARPS, true>(qv, sv, xr_base, xs, n8, start, acc);
    else nvfp4_inblock_splitk_loop<ROWS, WARPS, false>(qv, sv, xr_base, xs, n8, start, acc);

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float ws = warp_sum(acc[r]);
        if (lane == 0u) sh[warp][r] = ws;
    }
    __syncthreads();

    if (tid < (uint32_t)ROWS) {
        float row_sc = __ldg(r_base + out);
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
        tot *= row_sc;
        y_base[y_off + (uint64_t)(row0 + tid) * ys + out] = round_out ? mk_bf16(tot) : tot;
    }
    if (warp == 0u) {
        __syncwarp();
        if (tid == 0u) pdl_trigger();
    }
}

template <int ROWS>
__global__ void k_nvfp4_linear_small_m(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ q_base, const uint8_t* __restrict__ s_base, const float* __restrict__ r_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, uint32_t flags) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);
        bool round_in = (flags & MK_ROUND_BF16) != 0u;
        bool round_out = (flags & MK_ROUND_OUT) != 0u;

        const uint32_t* qv0 = reinterpret_cast<const uint32_t*>(q_base + (uint64_t)out0 * (n >> 1));
        const uint32_t* qv1 = has1 ? reinterpret_cast<const uint32_t*>(q_base + (uint64_t)out1 * (n >> 1)) : nullptr;
        uint32_t ng = n >> 4;
        const uint8_t* sv0 = s_base + (uint64_t)out0 * ng;
        const uint8_t* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        float row_sc0 = __ldg(r_base + out0);
        float row_sc1 = has1 ? __ldg(r_base + out1) : 0.0f;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        uint32_t n8 = n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w0[8], w1[8];
            nvfp4_unpack8(__ldg(qv0 + idx), decode_fp8_fast(__ldg(sv0 + (idx >> 1))), w0);
            if (has1) nvfp4_unpack8(__ldg(qv1 + idx), decode_fp8_fast(__ldg(sv1 + (idx >> 1))), w1);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float* xr = xr_base + (uint64_t)r * xs;
                float4 x0 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 0u, x_aligned), round_in);
                float4 x1 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 1u, x_aligned), round_in);
                acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]) * row_sc0;
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = round_out ? mk_bf16(s0) : s0;
            if (has1) {
                float s1 = warp_sum(acc1[r]) * row_sc1;
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = round_out ? mk_bf16(s1) : s1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

static int cuda_target_bf16_linear(
    CudaCtx* ctx,
    const float* x_base, uint32_t x_off, uint32_t xs,
    CudaBuf* w_buf, uint64_t w_byte_off,
    float* y_base, uint32_t y_off, uint32_t ys,
    uint32_t rows, uint32_t row0, uint32_t m, uint32_t n, uint32_t flags,
    bool is_head) {
    if (rows == 0u || m == 0u || n == 0u) return 1;
    uint8_t fmt = (rows <= 8u && w_buf) ? resolve_target_fmt(ctx->target_quant, m, n, is_head) : MK_QFMT_BF16;
    QuantEntry qe{};
    bool has_q = (fmt != MK_QFMT_BF16) && bf16_qcache_get_or_quantize(ctx, w_buf, w_byte_off, m, n, fmt, &qe);
    if (!has_q) {
        return cuda_bf16_linear(
            ctx, x_base, x_off, xs,
            (const uint8_t*)w_buf->dev, w_byte_off,
            y_base, y_off, ys, rows, row0, m, n, flags);
    }

    bool x_aligned =
        ((n & 7u) == 0u) &&
        ((((uintptr_t)(x_base + x_off + (size_t)row0 * xs)) & 15ull) == 0ull) &&
        ((xs & 3u) == 0u);
    if (m <= 4096u && n >= 512u && x_aligned) {
        cudaError_t err = cudaSuccess;
        uint32_t n8 = n >> 3;
        auto launch_q8_splitk = [&](auto warps_tag, uint32_t thr) {
            constexpr int W = decltype(warps_tag)::value;
            switch (rows) {
                case 1: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<1, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 2: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<2, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 3: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<3, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 4: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<4, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 5: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<5, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 6: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<6, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 7: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<7, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
                case 8: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_q8_linear_inblock_splitk<8, W>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags);
            }
            return cudaSuccess;
        };
        auto launch_fp4_splitk = [&](auto warps_tag, uint32_t thr) {
            constexpr int W = decltype(warps_tag)::value;
            switch (rows) {
                case 1: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<1, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 2: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<2, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 3: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<3, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 4: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<4, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 5: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<5, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 6: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<6, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 7: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<7, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
                case 8: return pdl_launch(ctx, dim3(m), dim3(thr), 0, k_nvfp4_linear_inblock_splitk<8, W>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags);
            }
            return cudaSuccess;
        };
        if (fmt == MK_QFMT_Q8) {
            if (m <= 384u && (n8 % 288u) == 0u) err = launch_q8_splitk(MkIntTag<9>{}, 288u);
            else if (m <= 256u) err = launch_q8_splitk(MkIntTag<8>{}, 256u);
            else if ((n8 % 96u) == 0u) err = launch_q8_splitk(MkIntTag<3>{}, 96u);
            else err = launch_q8_splitk(MkIntTag<4>{}, 128u);
        } else {
            if (m <= 384u && (n8 % 288u) == 0u) err = launch_fp4_splitk(MkIntTag<9>{}, 288u);
            else if (m <= 256u) err = launch_fp4_splitk(MkIntTag<8>{}, 256u);
            else if ((n8 % 96u) == 0u) err = launch_fp4_splitk(MkIntTag<3>{}, 96u);
            else err = launch_fp4_splitk(MkIntTag<4>{}, 128u);
        }
        CUDA_OK(err);
        return 1;
    }

    uint32_t warps = (m + 1u) >> 1;
    uint32_t grid = (warps + 7u) >> 3;
    if (grid == 0u) return 1;
    cudaError_t err = cudaSuccess;
    if (fmt == MK_QFMT_Q8) {
        switch (rows) {
            case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<1>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<2>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<3>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<4>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<5>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<6>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<7>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
            case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_small_m<8>, x_base, x_off, xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, y_base, y_off, ys, row0, m, n, flags); break;
        }
    } else {
        switch (rows) {
            case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<1>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<2>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<3>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<4>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<5>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<6>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<7>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
            case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_small_m<8>, x_base, x_off, xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, y_base, y_off, ys, row0, m, n, flags); break;
        }
    }
    CUDA_OK(err);
    return 1;
}

// ---- Wave C2 Fused BF16 Multi-Linear, Softcap, LoopCD Softcap & Controller Merge ----

template <int ROWS>
__global__ void k_bf16_multi_small_m(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, MKX x) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_warp = warp_id;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        uint32_t warps_m = (x.mat[which].m + 1u) >> 1;
        if (local_warp < warps_m) break;
        local_warp -= warps_m;
    }
    if (which < x.count) {
    const MK& p = x.p;
    const MKMat& mat = x.mat[which];
    uint32_t out0 = local_warp * 2u;
    uint32_t out1 = out0 + 1u;
    bool has1 = (out1 < mat.m);
    bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);

    uint64_t w0_off = mat.w + (uint64_t)out0 * p.n * 2ull;
    uint64_t w1_off = w0_off + (uint64_t)p.n * 2ull;
    const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
    bool aligned =
        ((((uintptr_t)(w_base + mat.w)) & 1ull) == 0ull) &&
        ((p.n & 7u) == 0u) &&
        ((((uintptr_t)xr_base) & 15ull) == 0ull) &&
        ((p.xs & 3u) == 0u);

    float acc0[ROWS], acc1[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    if (aligned) {
        const uint8_t* wv0 = w_base + w0_off;
        const uint8_t* wv1 = has1 ? (w_base + w1_off) : nullptr;
        uint32_t n8 = p.n >> 3;
        auto run_aligned = [&](auto round_tag) {
            constexpr bool R_IN = decltype(round_tag)::value;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                uint4 wu0 = ld_bf16_u4_any(wv0 + (uint64_t)idx * 16ull);
                float w0_0 = mk_bf16_u16_to_f32((uint16_t)(wu0.x & 0xffffu));
                float w0_1 = mk_bf16_u16_to_f32((uint16_t)(wu0.x >> 16));
                float w0_2 = mk_bf16_u16_to_f32((uint16_t)(wu0.y & 0xffffu));
                float w0_3 = mk_bf16_u16_to_f32((uint16_t)(wu0.y >> 16));
                float w0_4 = mk_bf16_u16_to_f32((uint16_t)(wu0.z & 0xffffu));
                float w0_5 = mk_bf16_u16_to_f32((uint16_t)(wu0.z >> 16));
                float w0_6 = mk_bf16_u16_to_f32((uint16_t)(wu0.w & 0xffffu));
                float w0_7 = mk_bf16_u16_to_f32((uint16_t)(wu0.w >> 16));

                uint4 wu1 = has1 ? ld_bf16_u4_any(wv1 + (uint64_t)idx * 16ull) : make_uint4(0u, 0u, 0u, 0u);
                float w1_0 = mk_bf16_u16_to_f32((uint16_t)(wu1.x & 0xffffu));
                float w1_1 = mk_bf16_u16_to_f32((uint16_t)(wu1.x >> 16));
                float w1_2 = mk_bf16_u16_to_f32((uint16_t)(wu1.y & 0xffffu));
                float w1_3 = mk_bf16_u16_to_f32((uint16_t)(wu1.y >> 16));
                float w1_4 = mk_bf16_u16_to_f32((uint16_t)(wu1.z & 0xffffu));
                float w1_5 = mk_bf16_u16_to_f32((uint16_t)(wu1.z >> 16));
                float w1_6 = mk_bf16_u16_to_f32((uint16_t)(wu1.w & 0xffffu));
                float w1_7 = mk_bf16_u16_to_f32((uint16_t)(wu1.w >> 16));

                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * p.xs);
                    float4 x0 = __ldg(xvr + idx * 2u + 0u);
                    float4 x1 = __ldg(xvr + idx * 2u + 1u);
                    if constexpr (R_IN) {
                        x0.x = mk_bf16(x0.x); x0.y = mk_bf16(x0.y); x0.z = mk_bf16(x0.z); x0.w = mk_bf16(x0.w);
                        x1.x = mk_bf16(x1.x); x1.y = mk_bf16(x1.y); x1.z = mk_bf16(x1.z); x1.w = mk_bf16(x1.w);
                    }
                    acc0[r] = fmaf(x0.x, w0_0, acc0[r]);
                    acc0[r] = fmaf(x0.y, w0_1, acc0[r]);
                    acc0[r] = fmaf(x0.z, w0_2, acc0[r]);
                    acc0[r] = fmaf(x0.w, w0_3, acc0[r]);
                    acc0[r] = fmaf(x1.x, w0_4, acc0[r]);
                    acc0[r] = fmaf(x1.y, w0_5, acc0[r]);
                    acc0[r] = fmaf(x1.z, w0_6, acc0[r]);
                    acc0[r] = fmaf(x1.w, w0_7, acc0[r]);
                    if (has1) {
                        acc1[r] = fmaf(x0.x, w1_0, acc1[r]);
                        acc1[r] = fmaf(x0.y, w1_1, acc1[r]);
                        acc1[r] = fmaf(x0.z, w1_2, acc1[r]);
                        acc1[r] = fmaf(x0.w, w1_3, acc1[r]);
                        acc1[r] = fmaf(x1.x, w1_4, acc1[r]);
                        acc1[r] = fmaf(x1.y, w1_5, acc1[r]);
                        acc1[r] = fmaf(x1.z, w1_6, acc1[r]);
                        acc1[r] = fmaf(x1.w, w1_7, acc1[r]);
                    }
                }
            }
        };
        if (round_in) run_aligned(MkBoolTag<true>{});
        else run_aligned(MkBoolTag<false>{});
    } else {
        for (uint32_t col = lane; col < p.n; col += 32u) {
            float wv0 = mk_load(w_base, mat.w, 2u, (uint64_t)out0 * p.n + col);
            float wv1 = has1 ? mk_load(w_base, mat.w, 2u, (uint64_t)out1 * p.n + col) : 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float xv = xr_base[(uint64_t)r * p.xs + col];
                if (round_in) xv = mk_bf16(xv);
                acc0[r] = fmaf(xv, wv0, acc0[r]);
                if (has1) acc1[r] = fmaf(xv, wv1, acc1[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float s0 = warp_sum(acc0[r]);
        if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out0] = round_out ? mk_bf16(s0) : s0;
        if (has1) {
            float s1 = warp_sum(acc1[r]);
            if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out1] = round_out ? mk_bf16(s1) : s1;
        }
    }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}


template <int ROWS, int WARPS>
__global__ void k_bf16_multi_inblock_splitk(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, MKX x) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        if (out < x.mat[which].m) break;
        out -= x.mat[which].m;
    }
    uint32_t tid = threadIdx.x;
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t warp = tid >> 5;
        uint32_t lane = tid & 31u;
        bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);

        const uint8_t* w_row = w_base + mat.w + (uint64_t)out * p.n * 2ull;
        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        uint32_t n8 = p.n >> 3;

        float acc[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

        uint32_t start = warp * 32u + lane;
        if (round_in) bf16_inblock_splitk_loop<ROWS, WARPS, true>(w_row, xr_base, p.xs, n8, start, acc);
        else bf16_inblock_splitk_loop<ROWS, WARPS, false>(w_row, xr_base, p.xs, n8, start, acc);

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ws = warp_sum(acc[r]);
            if (lane == 0u) sh[warp][r] = ws;
        }
        __syncthreads();

        if (tid < (uint32_t)ROWS) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
            y_base[mat.y + (uint64_t)(p.row0 + tid) * mat.ys + out] = round_out ? mk_bf16(tot) : tot;
        }
    }
    if (tid == 0u) pdl_trigger();
}

struct QMultiPtrs {
    const uint8_t* q[6];
    const void* s[6];
    const float* r[6];
};

template <int ROWS>
__device__ __forceinline__ void bf16_small_m_pair_accum(
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    uint32_t out0, bool has1, const float* __restrict__ xr_base, uint32_t xs, uint32_t n,
    bool round_in, bool x_aligned, float (&acc0)[ROWS], float (&acc1)[ROWS]) {
    uint32_t lane = threadIdx.x & 31u;
    uint64_t w0_off = w_off + (uint64_t)out0 * n * 2ull;
    uint64_t w1_off = w0_off + (uint64_t)n * 2ull;
    bool aligned = x_aligned && ((((uintptr_t)(w_base + w_off)) & 1ull) == 0ull) && ((n & 7u) == 0u);
    if (aligned) {
        const uint8_t* wv0 = w_base + w0_off;
        const uint8_t* wv1 = has1 ? (w_base + w1_off) : nullptr;
        uint32_t n8 = n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w0[8], w1[8];
            bf16_unpack8(ld_bf16_u4_any(wv0 + (uint64_t)idx * 16ull), w0);
            if (has1) bf16_unpack8(ld_bf16_u4_any(wv1 + (uint64_t)idx * 16ull), w1);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float* xr = xr_base + (uint64_t)r * xs;
                float4 x0 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 0u, true), round_in);
                float4 x1 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 1u, true), round_in);
                acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
            }
        }
    } else {
        for (uint32_t col = lane; col < n; col += 32u) {
            float wv0 = mk_load(w_base, w_off, 2u, (uint64_t)out0 * n + col);
            float wv1 = has1 ? mk_load(w_base, w_off, 2u, (uint64_t)(out0 + 1u) * n + col) : 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float xv = xr_base[(uint64_t)r * xs + col];
                if (round_in) xv = mk_bf16(xv);
                acc0[r] = fmaf(xv, wv0, acc0[r]);
                if (has1) acc1[r] = fmaf(xv, wv1, acc1[r]);
            }
        }
    }
}

template <int ROWS>
__global__ void k_q8_multi_small_m(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, QMultiPtrs qp, MKX x) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_warp = warp_id;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        uint32_t warps_m = (x.mat[which].m + 1u) >> 1;
        if (local_warp < warps_m) break;
        local_warp -= warps_m;
    }
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t out0 = local_warp * 2u;
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < mat.m);
        bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        if (!qp.q[which]) {
            bf16_small_m_pair_accum<ROWS>(w_base, mat.w, out0, has1, xr_base, p.xs, p.n, round_in, x_aligned, acc0, acc1);
        } else {
            const uint2* qv0 = reinterpret_cast<const uint2*>(qp.q[which] + (uint64_t)out0 * p.n);
            const uint2* qv1 = has1 ? reinterpret_cast<const uint2*>(qp.q[which] + (uint64_t)out1 * p.n) : nullptr;
            uint32_t ng = p.n >> 5;
            const __half* sv0 = reinterpret_cast<const __half*>(qp.s[which]) + (uint64_t)out0 * ng;
            const __half* sv1 = has1 ? (reinterpret_cast<const __half*>(qp.s[which]) + (uint64_t)out1 * ng) : nullptr;
            uint32_t n8 = p.n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                float w0[8], w1[8];
                q8_unpack8(__ldg(qv0 + idx), __half2float(__ldg(sv0 + (idx >> 2))), w0);
                if (has1) q8_unpack8(__ldg(qv1 + idx), __half2float(__ldg(sv1 + (idx >> 2))), w1);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * p.xs;
                    float4 x0 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 0u, x_aligned), round_in);
                    float4 x1 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 1u, x_aligned), round_in);
                    acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                    if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out0] = round_out ? mk_bf16(s0) : s0;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out1] = round_out ? mk_bf16(s1) : s1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, int WARPS>
__global__ void k_q8_multi_inblock_splitk(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, QMultiPtrs qp, MKX x) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        if (out < x.mat[which].m) break;
        out -= x.mat[which].m;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t lane = tid & 31u;
        bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        uint32_t n8 = p.n >> 3;

        float acc[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

        uint32_t start = warp * 32u + lane;
        if (!qp.q[which]) {
            const uint8_t* w_row = w_base + mat.w + (uint64_t)out * p.n * 2ull;
            if (round_in) bf16_inblock_splitk_loop<ROWS, WARPS, true>(w_row, xr_base, p.xs, n8, start, acc);
            else bf16_inblock_splitk_loop<ROWS, WARPS, false>(w_row, xr_base, p.xs, n8, start, acc);
        } else {
            const uint2* qv = reinterpret_cast<const uint2*>(qp.q[which] + (uint64_t)out * p.n);
            const __half* sv = reinterpret_cast<const __half*>(qp.s[which]) + (uint64_t)out * (p.n >> 5);
            if (round_in) q8_inblock_splitk_loop<ROWS, WARPS, true>(qv, sv, xr_base, p.xs, n8, start, acc);
            else q8_inblock_splitk_loop<ROWS, WARPS, false>(qv, sv, xr_base, p.xs, n8, start, acc);
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ws = warp_sum(acc[r]);
            if (lane == 0u) sh[warp][r] = ws;
        }
        __syncthreads();

        if (tid < (uint32_t)ROWS) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
            y_base[mat.y + (uint64_t)(p.row0 + tid) * mat.ys + out] = round_out ? mk_bf16(tot) : tot;
        }
    }
    if (warp == 0u) {
        __syncwarp();
        if (tid == 0u) pdl_trigger();
    }
}

template <int ROWS>
__global__ void k_nvfp4_multi_small_m(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, QMultiPtrs qp, MKX x) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_warp = warp_id;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        uint32_t warps_m = (x.mat[which].m + 1u) >> 1;
        if (local_warp < warps_m) break;
        local_warp -= warps_m;
    }
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t out0 = local_warp * 2u;
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < mat.m);
        bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);
        bool is_q = (qp.q[which] != nullptr);
        float rsc0 = is_q ? __ldg(qp.r[which] + out0) : 1.0f;
        float rsc1 = (has1 && is_q) ? __ldg(qp.r[which] + out1) : (has1 ? 1.0f : 0.0f);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        if (!is_q) {
            bf16_small_m_pair_accum<ROWS>(w_base, mat.w, out0, has1, xr_base, p.xs, p.n, round_in, x_aligned, acc0, acc1);
        } else {
            const uint32_t* qv0 = reinterpret_cast<const uint32_t*>(qp.q[which] + (uint64_t)out0 * (p.n >> 1));
            const uint32_t* qv1 = has1 ? reinterpret_cast<const uint32_t*>(qp.q[which] + (uint64_t)out1 * (p.n >> 1)) : nullptr;
            uint32_t ng = p.n >> 4;
            const uint8_t* sv0 = reinterpret_cast<const uint8_t*>(qp.s[which]) + (uint64_t)out0 * ng;
            const uint8_t* sv1 = has1 ? (reinterpret_cast<const uint8_t*>(qp.s[which]) + (uint64_t)out1 * ng) : nullptr;
            uint32_t n8 = p.n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                float w0[8], w1[8];
                nvfp4_unpack8(__ldg(qv0 + idx), decode_fp8_fast(__ldg(sv0 + (idx >> 1))), w0);
                if (has1) nvfp4_unpack8(__ldg(qv1 + idx), decode_fp8_fast(__ldg(sv1 + (idx >> 1))), w1);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * p.xs;
                    float4 x0 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 0u, x_aligned), round_in);
                    float4 x1 = q_maybe_round_bf16(q_load_f4(xr, idx * 2u + 1u, x_aligned), round_in);
                    acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                    if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]) * rsc0;
            if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out0] = round_out ? mk_bf16(s0) : s0;
            if (has1) {
                float s1 = warp_sum(acc1[r]) * rsc1;
                if (lane == 0u) y_base[mat.y + (uint64_t)(p.row0 + r) * mat.ys + out1] = round_out ? mk_bf16(s1) : s1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, int WARPS>
__global__ void k_nvfp4_multi_inblock_splitk(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, QMultiPtrs qp, MKX x) {
    __shared__ float sh[WARPS][ROWS];
    pdl_wait();
    uint32_t out = blockIdx.x;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        if (out < x.mat[which].m) break;
        out -= x.mat[which].m;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t lane = tid & 31u;
        bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        uint32_t n8 = p.n >> 3;
        bool is_q = (qp.q[which] != nullptr);

        float acc[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

        uint32_t start = warp * 32u + lane;
        if (!is_q) {
            const uint8_t* w_row = w_base + mat.w + (uint64_t)out * p.n * 2ull;
            if (round_in) bf16_inblock_splitk_loop<ROWS, WARPS, true>(w_row, xr_base, p.xs, n8, start, acc);
            else bf16_inblock_splitk_loop<ROWS, WARPS, false>(w_row, xr_base, p.xs, n8, start, acc);
        } else {
            const uint32_t* qv = reinterpret_cast<const uint32_t*>(qp.q[which] + (uint64_t)out * (p.n >> 1));
            const uint8_t* sv = reinterpret_cast<const uint8_t*>(qp.s[which]) + (uint64_t)out * (p.n >> 4);
            if (round_in) nvfp4_inblock_splitk_loop<ROWS, WARPS, true>(qv, sv, xr_base, p.xs, n8, start, acc);
            else nvfp4_inblock_splitk_loop<ROWS, WARPS, false>(qv, sv, xr_base, p.xs, n8, start, acc);
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ws = warp_sum(acc[r]);
            if (lane == 0u) sh[warp][r] = ws;
        }
        __syncthreads();

        if (tid < (uint32_t)ROWS) {
            float row_sc = is_q ? __ldg(qp.r[which] + out) : 1.0f;
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < WARPS; ++k) tot = __fadd_rn(tot, sh[k][tid]);
            tot *= row_sc;
            y_base[mat.y + (uint64_t)(p.row0 + tid) * mat.ys + out] = round_out ? mk_bf16(tot) : tot;
        }
    }
    if (warp == 0u) {
        __syncwarp();
        if (tid == 0u) pdl_trigger();
    }
}

__global__ void k_bf16_multi_mma_m16n8_splitk(
    const float* __restrict__ x_base, const uint8_t* __restrict__ w_base,
    float* __restrict__ y_base, float* __restrict__ part, MKX x) {
    __shared__ float sh[4][16][9];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t tile = blockIdx.x;
    uint32_t local_tile = tile;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        uint32_t tk = (x.mat[which].m + 15u) >> 4;
        if (local_tile < tk) break;
        local_tile -= tk;
    }
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t s = blockIdx.y;
        uint32_t splits = gridDim.y;
        uint32_t out0 = local_tile * 16u;
        uint32_t n32 = p.n >> 5;
        uint32_t k_start = (s * n32) / splits;
        uint32_t k_end = ((s + 1u) * n32) / splits;

        const float* xr_base = x_base + p.x + (uint64_t)p.row0 * p.xs;
        float d[4];
        uintptr_t wa = (uintptr_t)(w_base + mat.w);
        if ((wa & 15ull) == 0ull) {
            bf16_mma_m16n8_kloop<16>(xr_base, p.xs, w_base, mat.w, out0, mat.m, p.n, p.rows, k_start + warp, k_end, 4u, d);
        } else if ((wa & 7ull) == 0ull) {
            bf16_mma_m16n8_kloop<8>(xr_base, p.xs, w_base, mat.w, out0, mat.m, p.n, p.rows, k_start + warp, k_end, 4u, d);
        } else if ((wa & 3ull) == 0ull) {
            bf16_mma_m16n8_kloop<4>(xr_base, p.xs, w_base, mat.w, out0, mat.m, p.n, p.rows, k_start + warp, k_end, 4u, d);
        } else {
            bf16_mma_m16n8_kloop<2>(xr_base, p.xs, w_base, mat.w, out0, mat.m, p.n, p.rows, k_start + warp, k_end, 4u, d);
        }

        sh[warp][groupID][t * 2u] = d[0];
        sh[warp][groupID][t * 2u + 1u] = d[1];
        sh[warp][groupID + 8u][t * 2u] = d[2];
        sh[warp][groupID + 8u][t * 2u + 1u] = d[3];
        __syncthreads();

        uint32_t lm = tid >> 3;
        uint32_t lr = tid & 7u;
        float tot = __fadd_rn(__fadd_rn(sh[0][lm][lr], sh[1][lm][lr]), __fadd_rn(sh[2][lm][lr], sh[3][lm][lr]));
        if (!part) {
            if (lr < p.rows && out0 + lm < mat.m) {
                bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
                y_base[mat.y + (uint64_t)(p.row0 + lr) * mat.ys + out0 + lm] = round_out ? mk_bf16(tot) : tot;
            }
        } else {
            part[((uint64_t)s * gridDim.x + tile) * 128ull + tid] = tot;
        }
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

__global__ void k_bf16_multi_mma_splitk_reduce(
    const float* __restrict__ part, float* __restrict__ y_base, uint32_t splits, MKX x) {
    pdl_wait();
    uint32_t tile = blockIdx.x;
    uint32_t local_tile = tile;
    uint32_t which = 0u;
    for (; which < x.count; ++which) {
        uint32_t tk = (x.mat[which].m + 15u) >> 4;
        if (local_tile < tk) break;
        local_tile -= tk;
    }
    uint32_t tid = threadIdx.x;
    if (which < x.count) {
        const MK& p = x.p;
        const MKMat& mat = x.mat[which];
        uint32_t lm = tid >> 3;
        uint32_t lr = tid & 7u;
        uint32_t out0 = local_tile * 16u;
        if (lr < p.rows && out0 + lm < mat.m) {
            float tot = 0.0f;
            uint32_t total_tiles = gridDim.x;
            for (uint32_t s = 0u; s < splits; ++s) {
                tot = __fadd_rn(tot, part[((uint64_t)s * total_tiles + tile) * 128ull + tid]);
            }
            bool round_out = ((x.kind >> which) & 1u) != 0u || ((p.flags & MK_ROUND_OUT) != 0u);
            y_base[mat.y + (uint64_t)(p.row0 + lr) * mat.ys + out0 + lm] = round_out ? mk_bf16(tot) : tot;
        }
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

static int cuda_multi_bf16_linear(CudaCtx* ctx, CudaBuf* w_buf, const float* x_base, float* y_base, const MKX& x) {
    const uint8_t* w_base = (const uint8_t*)w_buf->dev;
    if (x.p.rows == 0u || x.count == 0u) return 1;
    if (x.p.rows <= 8u) {
        if (ctx->target_quant != 0u && x.count <= 6u && (x.p.n & 31u) == 0u && x.p.n >= 64u) {
            uint32_t total_m = 0u;
            for (uint32_t k = 0u; k < x.count; ++k) total_m += x.mat[k].m;
            uint8_t fmt = resolve_target_fmt(ctx->target_quant, total_m, x.p.n, false);
            if (fmt != MK_QFMT_BF16 && total_m > 0u) {
                QMultiPtrs qp{};
                bool all_ok = true;
                bool any_q = false;
                for (uint32_t k = 0u; k < x.count; ++k) {
                    if (resolve_target_fmt(ctx->target_quant, x.mat[k].m, x.p.n, false) == fmt) {
                        QuantEntry qe{};
                        if (!bf16_qcache_get_or_quantize(ctx, w_buf, x.mat[k].w, x.mat[k].m, x.p.n, fmt, &qe)) { all_ok = false; break; }
                        qp.q[k] = qe.d_q;
                        qp.s[k] = qe.d_s;
                        qp.r[k] = qe.d_r;
                        any_q = true;
                    }
                }
                if (all_ok && any_q) {
                    bool x_aligned = ((x.p.n & 7u) == 0u) && ((x.p.xs & 3u) == 0u) &&
                        ((((uintptr_t)(x_base + x.p.x + (size_t)x.p.row0 * x.p.xs)) & 15ull) == 0ull);
                    bool bf16_w_aligned = true;
                    for (uint32_t k = 0u; k < x.count; ++k) {
                        if (!qp.q[k] && ((((uintptr_t)(w_base + x.mat[k].w)) & 1ull) != 0ull)) {
                            bf16_w_aligned = false;
                            break;
                        }
                    }
                    if (total_m <= 16384u && x.p.n >= 512u && x_aligned && bf16_w_aligned) {
                        cudaError_t err = cudaSuccess;
                        uint32_t n8 = x.p.n >> 3;
                        auto launch_q8_msplit = [&](auto warps_tag, uint32_t thr) {
                            constexpr int W = decltype(warps_tag)::value;
                            switch (x.p.rows) {
                                case 1: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<1, W>, x_base, w_base, y_base, qp, x);
                                case 2: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<2, W>, x_base, w_base, y_base, qp, x);
                                case 3: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<3, W>, x_base, w_base, y_base, qp, x);
                                case 4: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<4, W>, x_base, w_base, y_base, qp, x);
                                case 5: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<5, W>, x_base, w_base, y_base, qp, x);
                                case 6: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<6, W>, x_base, w_base, y_base, qp, x);
                                case 7: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<7, W>, x_base, w_base, y_base, qp, x);
                                case 8: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_q8_multi_inblock_splitk<8, W>, x_base, w_base, y_base, qp, x);
                            }
                            return cudaSuccess;
                        };
                        auto launch_fp4_msplit = [&](auto warps_tag, uint32_t thr) {
                            constexpr int W = decltype(warps_tag)::value;
                            switch (x.p.rows) {
                                case 1: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<1, W>, x_base, w_base, y_base, qp, x);
                                case 2: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<2, W>, x_base, w_base, y_base, qp, x);
                                case 3: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<3, W>, x_base, w_base, y_base, qp, x);
                                case 4: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<4, W>, x_base, w_base, y_base, qp, x);
                                case 5: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<5, W>, x_base, w_base, y_base, qp, x);
                                case 6: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<6, W>, x_base, w_base, y_base, qp, x);
                                case 7: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<7, W>, x_base, w_base, y_base, qp, x);
                                case 8: return pdl_launch(ctx, dim3(total_m), dim3(thr), 0, k_nvfp4_multi_inblock_splitk<8, W>, x_base, w_base, y_base, qp, x);
                            }
                            return cudaSuccess;
                        };
                        if (fmt == MK_QFMT_Q8) {
                            if (total_m <= 384u && (n8 % 288u) == 0u) err = launch_q8_msplit(MkIntTag<9>{}, 288u);
                            else if (total_m <= 256u) err = launch_q8_msplit(MkIntTag<8>{}, 256u);
                            else if ((n8 % 96u) == 0u) err = launch_q8_msplit(MkIntTag<3>{}, 96u);
                            else err = launch_q8_msplit(MkIntTag<4>{}, 128u);
                        } else {
                            if (total_m <= 384u && (n8 % 288u) == 0u) err = launch_fp4_msplit(MkIntTag<9>{}, 288u);
                            else if (total_m <= 256u) err = launch_fp4_msplit(MkIntTag<8>{}, 256u);
                            else if ((n8 % 96u) == 0u) err = launch_fp4_msplit(MkIntTag<3>{}, 96u);
                            else err = launch_fp4_msplit(MkIntTag<4>{}, 128u);
                        }
                        CUDA_OK(err);
                        return 1;
                    }
                    uint32_t total_warps = 0u;
                    for (uint32_t k = 0u; k < x.count; ++k) total_warps += (x.mat[k].m + 1u) >> 1;
                    uint32_t grid = (total_warps + 7u) >> 3;
                    if (grid > 0u) {
                        cudaError_t err = cudaSuccess;
                        if (fmt == MK_QFMT_Q8) {
                            switch (x.p.rows) {
                                case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<1>, x_base, w_base, y_base, qp, x); break;
                                case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<2>, x_base, w_base, y_base, qp, x); break;
                                case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<3>, x_base, w_base, y_base, qp, x); break;
                                case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<4>, x_base, w_base, y_base, qp, x); break;
                                case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<5>, x_base, w_base, y_base, qp, x); break;
                                case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<6>, x_base, w_base, y_base, qp, x); break;
                                case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<7>, x_base, w_base, y_base, qp, x); break;
                                case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_multi_small_m<8>, x_base, w_base, y_base, qp, x); break;
                            }
                        } else {
                            switch (x.p.rows) {
                                case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<1>, x_base, w_base, y_base, qp, x); break;
                                case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<2>, x_base, w_base, y_base, qp, x); break;
                                case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<3>, x_base, w_base, y_base, qp, x); break;
                                case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<4>, x_base, w_base, y_base, qp, x); break;
                                case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<5>, x_base, w_base, y_base, qp, x); break;
                                case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<6>, x_base, w_base, y_base, qp, x); break;
                                case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<7>, x_base, w_base, y_base, qp, x); break;
                                case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_multi_small_m<8>, x_base, w_base, y_base, qp, x); break;
                            }
                        }
                        CUDA_OK(err);
                    }
                    return 1;
                }
            }
        }
        MKX cur = x;
        if ((cur.p.flags & MK_ROUND_BF16) != 0u && ((cur.p.n & 3u) == 0u) && cur.p.n >= 256u) {
            uint32_t qual_mask = 0u;
            uint32_t max_qual_m = 0u;
            for (uint32_t k = 0u; k < cur.count; ++k) {
                uint32_t mk_m = cur.mat[k].m;
                if (mk_m >= 2048u && mk_m <= 262144u && (mk_m & 3u) == 0u &&
                    (uint64_t)mk_m * (uint64_t)cur.p.n >= 4194304ull &&
                    (((uintptr_t)(w_base + cur.mat[k].w)) & 3ull) == 0ull) {
                    qual_mask |= (1u << k);
                    if (mk_m > max_qual_m) max_qual_m = mk_m;
                }
            }
            if (qual_mask != 0u) {
                size_t need_act = 8ull * cur.p.n;
                size_t need_tmp = 8ull * max_qual_m;
                if (!ctx->capturing && need_act > ctx->bf16_act_cap) {
                    if (!cuda_ensure_bf16_act(ctx, need_act)) return 0;
                }
                if (!ctx->capturing && need_tmp > ctx->tmp_cap) {
                    if (!cuda_ensure_tmp(ctx, need_tmp)) return 0;
                }
                if (ctx->d_bf16_act && need_act <= ctx->bf16_act_cap &&
                    ctx->d_tmp && need_tmp <= ctx->tmp_cap) {
                    const float* x_start = x_base + cur.p.x + (size_t)cur.p.row0 * cur.p.xs;
                    uint32_t pack_blocks = (uint32_t)(((8ull * (cur.p.n >> 2)) + 255ull) >> 8);
                    CUDA_OK(pdl_launch(ctx, dim3(pack_blocks), dim3(256), 0, k_f32_to_bf16_pad8,
                        x_start, ctx->d_bf16_act, cur.p.rows, cur.p.xs, cur.p.n));
                    MKX rem = cur;
                    rem.count = 0u;
                    rem.kind = 0u;
                    for (uint32_t k = 0u; k < cur.count; ++k) {
                        bool handled = false;
                        if ((qual_mask >> k) & 1u) {
                            bool round_out = ((cur.kind >> k) & 1u) != 0u || ((cur.p.flags & MK_ROUND_OUT) != 0u);
                            float* y_start = y_base + cur.mat[k].y + (size_t)cur.p.row0 * cur.mat[k].ys;
                            int rc = cuda_bf16_cublas_pad8_run(
                                ctx, w_base + cur.mat[k].w, y_start, cur.p.rows, cur.mat[k].ys,
                                cur.mat[k].m, cur.p.n, round_out);
                            if (rc < 0) return 0;
                            if (rc == 1) handled = true;
                        }
                        if (!handled) {
                            rem.mat[rem.count] = cur.mat[k];
                            if ((cur.kind >> k) & 1u) rem.kind |= (1u << rem.count);
                            rem.count++;
                        }
                    }
                    if (rem.count == 0u) return 1;
                    cur = rem;
                }
            }
        }
        uint32_t total_m = 0u;
        uint32_t total_tiles = 0u;
        bool all_aligned = ((cur.p.n & 7u) == 0u) && ((cur.p.xs & 3u) == 0u) &&
            ((((uintptr_t)(x_base + cur.p.x + (size_t)cur.p.row0 * cur.p.xs)) & 15ull) == 0ull);
        for (uint32_t k = 0u; k < cur.count; ++k) {
            total_m += cur.mat[k].m;
            total_tiles += (cur.mat[k].m + 15u) >> 4;
            if ((((uintptr_t)(w_base + cur.mat[k].w)) & 1ull) != 0ull) all_aligned = false;
        }
        if (total_tiles > 0u && total_m >= 64u && total_m <= 16384u && (cur.p.flags & MK_ROUND_BF16) != 0u && all_aligned && ((cur.p.n & 31u) == 0u) && cur.p.n >= 256u) {
            if (!ctx->capturing && ctx->tmp_cap < 524288ull) {
                if (!cuda_ensure_tmp(ctx, 524288ull)) return 0;
            }
            uint32_t n32 = cur.p.n >> 5;
            uint32_t splits = 1u;
            while (splits < 16u && total_tiles * splits < 384u &&
                   (n32 / (splits * 2u)) >= 4u &&
                   (size_t)(splits * 2u) * total_tiles * 128ull <= ctx->tmp_cap) {
                splits *= 2u;
            }
            float* part = (splits > 1u) ? ctx->d_tmp : nullptr;
            CUDA_OK(pdl_launch(ctx, dim3(total_tiles, splits), dim3(128), 0, k_bf16_multi_mma_m16n8_splitk,
                x_base, w_base, y_base, part, cur));
            if (splits > 1u) {
                CUDA_OK(pdl_launch(ctx, dim3(total_tiles), dim3(128), 0, k_bf16_multi_mma_splitk_reduce,
                    part, y_base, splits, cur));
            }
            return 1;
        }
        if (total_m > 0u && total_m <= 16384u && cur.p.n >= 512u && all_aligned) {
            cudaError_t err = cudaSuccess;
            uint32_t n8 = cur.p.n >> 3;
            if (total_m <= 384u && (n8 % 288u) == 0u) {
                switch (cur.p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<1, 9>, x_base, w_base, y_base, cur); break;
                    case 2: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<2, 9>, x_base, w_base, y_base, cur); break;
                    case 3: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<3, 9>, x_base, w_base, y_base, cur); break;
                    case 4: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<4, 9>, x_base, w_base, y_base, cur); break;
                    case 5: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<5, 9>, x_base, w_base, y_base, cur); break;
                    case 6: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<6, 9>, x_base, w_base, y_base, cur); break;
                    case 7: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<7, 9>, x_base, w_base, y_base, cur); break;
                    case 8: err = pdl_launch(ctx, dim3(total_m), dim3(288), 0, k_bf16_multi_inblock_splitk<8, 9>, x_base, w_base, y_base, cur); break;
                }
            } else if (total_m <= 1024u) {
                switch (cur.p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<1, 8>, x_base, w_base, y_base, cur); break;
                    case 2: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<2, 8>, x_base, w_base, y_base, cur); break;
                    case 3: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<3, 8>, x_base, w_base, y_base, cur); break;
                    case 4: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<4, 8>, x_base, w_base, y_base, cur); break;
                    case 5: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<5, 8>, x_base, w_base, y_base, cur); break;
                    case 6: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<6, 8>, x_base, w_base, y_base, cur); break;
                    case 7: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<7, 8>, x_base, w_base, y_base, cur); break;
                    case 8: err = pdl_launch(ctx, dim3(total_m), dim3(256), 0, k_bf16_multi_inblock_splitk<8, 8>, x_base, w_base, y_base, cur); break;
                }
            } else if ((n8 % 96u) == 0u) {
                switch (cur.p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<1, 3>, x_base, w_base, y_base, cur); break;
                    case 2: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<2, 3>, x_base, w_base, y_base, cur); break;
                    case 3: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<3, 3>, x_base, w_base, y_base, cur); break;
                    case 4: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<4, 3>, x_base, w_base, y_base, cur); break;
                    case 5: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<5, 3>, x_base, w_base, y_base, cur); break;
                    case 6: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<6, 3>, x_base, w_base, y_base, cur); break;
                    case 7: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<7, 3>, x_base, w_base, y_base, cur); break;
                    case 8: err = pdl_launch(ctx, dim3(total_m), dim3(96), 0, k_bf16_multi_inblock_splitk<8, 3>, x_base, w_base, y_base, cur); break;
                }
            } else {
                switch (cur.p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<1, 4>, x_base, w_base, y_base, cur); break;
                    case 2: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<2, 4>, x_base, w_base, y_base, cur); break;
                    case 3: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<3, 4>, x_base, w_base, y_base, cur); break;
                    case 4: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<4, 4>, x_base, w_base, y_base, cur); break;
                    case 5: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<5, 4>, x_base, w_base, y_base, cur); break;
                    case 6: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<6, 4>, x_base, w_base, y_base, cur); break;
                    case 7: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<7, 4>, x_base, w_base, y_base, cur); break;
                    case 8: err = pdl_launch(ctx, dim3(total_m), dim3(128), 0, k_bf16_multi_inblock_splitk<8, 4>, x_base, w_base, y_base, cur); break;
                }
            }
            CUDA_OK(err);
            return 1;
        }
        uint32_t total_warps = 0u;
        for (uint32_t k = 0u; k < cur.count; ++k) total_warps += (cur.mat[k].m + 1u) >> 1;
        uint32_t grid = (total_warps + 7u) >> 3;
        if (grid > 0u) {
            cudaError_t err = cudaSuccess;
            switch (cur.p.rows) {
                case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<1>, x_base, w_base, y_base, cur); break;
                case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<2>, x_base, w_base, y_base, cur); break;
                case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<3>, x_base, w_base, y_base, cur); break;
                case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<4>, x_base, w_base, y_base, cur); break;
                case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<5>, x_base, w_base, y_base, cur); break;
                case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<6>, x_base, w_base, y_base, cur); break;
                case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<7>, x_base, w_base, y_base, cur); break;
                case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_multi_small_m<8>, x_base, w_base, y_base, cur); break;
            }
            CUDA_OK(err);
        }
        return 1;
    }
    if ((x.p.n & 1u) == 0u && cuda_ensure_bf16_act(ctx, (size_t)x.p.rows * x.p.n)) {
        const float* x_start = x_base + x.p.x + (size_t)x.p.row0 * x.p.xs;
        size_t act_elems = (size_t)x.p.rows * x.p.n;
        uint32_t pack_blocks = (uint32_t)((act_elems + 255ull) >> 8);
        if (pack_blocks > 0u) {
            k_f32_to_bf16_strided<<<pack_blocks, 256, 0, ctx->stream>>>(x_start, ctx->d_bf16_act, x.p.rows, x.p.xs, x.p.n);
            CUDA_OK(cudaGetLastError());
        }
        float alpha = 1.0f, beta = 0.0f;
        for (uint32_t k = 0u; k < x.count; ++k) {
            uint32_t m = x.mat[k].m;
            if (m == 0u) continue;
            const uint8_t* w_ptr = w_base + x.mat[k].w;
            uint32_t flags = (x.p.flags & MK_ROUND_BF16) | (((x.kind >> k) & 1u) ? MK_ROUND_OUT : 0u);
            if ((((uintptr_t)w_ptr) & 3ull) == 0ull) {
                float* y_start = y_base + x.mat[k].y + (size_t)x.p.row0 * x.mat[k].ys;
                cublasStatus_t st = cublasGemmEx(
                    ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)m, (int)x.p.rows, (int)x.p.n,
                    &alpha,
                    (const void*)w_ptr, CUDA_R_16BF, (int)x.p.n,
                    (const void*)ctx->d_bf16_act, CUDA_R_16BF, (int)x.p.n,
                    &beta,
                    (void*)y_start, CUDA_R_32F, (int)x.mat[k].ys,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    if (flags & MK_ROUND_OUT) {
                        size_t out_elems = (size_t)x.p.rows * m;
                        uint32_t rb = (uint32_t)((out_elems + 255ull) >> 8);
                        k_round_bf16_rows<<<rb, 256, 0, ctx->stream>>>(y_start, x.p.rows, x.mat[k].ys, m);
                        CUDA_OK(cudaGetLastError());
                    }
                    continue;
                }
            }
            if (!cuda_bf16_linear(ctx, x_base, x.p.x, x.p.xs, w_base, x.mat[k].w, y_base, x.mat[k].y, x.mat[k].ys, x.p.rows, x.p.row0, m, x.p.n, flags)) return 0;
        }
        return 1;
    }
    for (uint32_t k = 0u; k < x.count; ++k) {
        uint32_t flags = (x.p.flags & MK_ROUND_BF16) | (((x.kind >> k) & 1u) ? MK_ROUND_OUT : 0u);
        if (!cuda_bf16_linear(ctx, x_base, x.p.x, x.p.xs, w_base, x.mat[k].w, y_base, x.mat[k].y, x.mat[k].ys, x.p.rows, x.p.row0, x.mat[k].m, x.p.n, flags)) return 0;
    }
    return 1;
}

template <int ROWS>
__global__ void k_bf16_linear_softcap_r4(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 4u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        uint32_t out2 = out0 + 2u;
        uint32_t out3 = out0 + 3u;
        bool has1 = (out1 < m);
        bool has2 = (out2 < m);
        bool has3 = (out3 < m);

        uint64_t row_bytes = (uint64_t)n * 2ull;
        uint64_t w0_off = w_off + (uint64_t)out0 * row_bytes;
        uint64_t w1_off = w0_off + row_bytes;
        uint64_t w2_off = w1_off + row_bytes;
        uint64_t w3_off = w2_off + row_bytes;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool aligned =
            ((((uintptr_t)(w_base + w_off)) & 15ull) == 0ull) &&
            ((n & 7u) == 0u) &&
            ((((uintptr_t)xr_base) & 15ull) == 0ull) &&
            ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS], acc2[ROWS], acc3[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            acc0[r] = 0.0f; acc1[r] = 0.0f; acc2[r] = 0.0f; acc3[r] = 0.0f;
        }

        if (aligned) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_base + w0_off);
            const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(w_base + w1_off) : nullptr;
            const uint4* wv2 = has2 ? reinterpret_cast<const uint4*>(w_base + w2_off) : nullptr;
            const uint4* wv3 = has3 ? reinterpret_cast<const uint4*>(w_base + w3_off) : nullptr;
            uint32_t n8 = n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                float4 x0[ROWS], x1[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
                    x0[r] = __ldg(xvr + idx * 2u + 0u);
                    x1[r] = __ldg(xvr + idx * 2u + 1u);
                }
                auto accum_out = [&](uint4 wu, float (&acc)[ROWS]) {
                    float w_0 = mk_bf16_u16_to_f32((uint16_t)(wu.x & 0xffffu));
                    float w_1 = mk_bf16_u16_to_f32((uint16_t)(wu.x >> 16));
                    float w_2 = mk_bf16_u16_to_f32((uint16_t)(wu.y & 0xffffu));
                    float w_3 = mk_bf16_u16_to_f32((uint16_t)(wu.y >> 16));
                    float w_4 = mk_bf16_u16_to_f32((uint16_t)(wu.z & 0xffffu));
                    float w_5 = mk_bf16_u16_to_f32((uint16_t)(wu.z >> 16));
                    float w_6 = mk_bf16_u16_to_f32((uint16_t)(wu.w & 0xffffu));
                    float w_7 = mk_bf16_u16_to_f32((uint16_t)(wu.w >> 16));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        acc[r] = fmaf(x0[r].x, w_0, acc[r]);
                        acc[r] = fmaf(x0[r].y, w_1, acc[r]);
                        acc[r] = fmaf(x0[r].z, w_2, acc[r]);
                        acc[r] = fmaf(x0[r].w, w_3, acc[r]);
                        acc[r] = fmaf(x1[r].x, w_4, acc[r]);
                        acc[r] = fmaf(x1[r].y, w_5, acc[r]);
                        acc[r] = fmaf(x1[r].z, w_6, acc[r]);
                        acc[r] = fmaf(x1[r].w, w_7, acc[r]);
                    }
                };
                uint4 wu0 = __ldg(wv0 + idx);
                uint4 wu1 = has1 ? __ldg(wv1 + idx) : make_uint4(0u, 0u, 0u, 0u);
                uint4 wu2 = has2 ? __ldg(wv2 + idx) : make_uint4(0u, 0u, 0u, 0u);
                uint4 wu3 = has3 ? __ldg(wv3 + idx) : make_uint4(0u, 0u, 0u, 0u);
                accum_out(wu0, acc0);
                if (has1) accum_out(wu1, acc1);
                if (has2) accum_out(wu2, acc2);
                if (has3) accum_out(wu3, acc3);
            }
        } else {
            for (uint32_t col = lane; col < n; col += 32u) {
                float wv0 = mk_load(w_base, w_off, 2u, (uint64_t)out0 * n + col);
                float wv1 = has1 ? mk_load(w_base, w_off, 2u, (uint64_t)out1 * n + col) : 0.0f;
                float wv2 = has2 ? mk_load(w_base, w_off, 2u, (uint64_t)out2 * n + col) : 0.0f;
                float wv3 = has3 ? mk_load(w_base, w_off, 2u, (uint64_t)out3 * n + col) : 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float xv = xr_base[(uint64_t)r * xs + col];
                    acc0[r] = fmaf(xv, wv0, acc0[r]);
                    if (has1) acc1[r] = fmaf(xv, wv1, acc1[r]);
                    if (has2) acc2[r] = fmaf(xv, wv2, acc2[r]);
                    if (has3) acc3[r] = fmaf(xv, wv3, acc3[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
            if (has2) {
                float s2 = warp_sum(acc2[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out2] = tanhf(mk_bf16(s2) / scale) * scale;
            }
            if (has3) {
                float s3 = warp_sum(acc3[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out3] = tanhf(mk_bf16(s3) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS>
__global__ void k_bf16_linear_softcap(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ w_base, uint64_t w_off,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);

        uint64_t w0_off = w_off + (uint64_t)out0 * n * 2ull;
        uint64_t w1_off = w0_off + (uint64_t)n * 2ull;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool aligned =
            ((((uintptr_t)(w_base + w_off)) & 15ull) == 0ull) &&
            ((n & 7u) == 0u) &&
            ((((uintptr_t)xr_base) & 15ull) == 0ull) &&
            ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        if (aligned) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_base + w0_off);
            const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(w_base + w1_off) : nullptr;
            uint32_t n8 = n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                uint4 wu0 = __ldg(wv0 + idx);
                float w0_0 = mk_bf16_u16_to_f32((uint16_t)(wu0.x & 0xffffu));
                float w0_1 = mk_bf16_u16_to_f32((uint16_t)(wu0.x >> 16));
                float w0_2 = mk_bf16_u16_to_f32((uint16_t)(wu0.y & 0xffffu));
                float w0_3 = mk_bf16_u16_to_f32((uint16_t)(wu0.y >> 16));
                float w0_4 = mk_bf16_u16_to_f32((uint16_t)(wu0.z & 0xffffu));
                float w0_5 = mk_bf16_u16_to_f32((uint16_t)(wu0.z >> 16));
                float w0_6 = mk_bf16_u16_to_f32((uint16_t)(wu0.w & 0xffffu));
                float w0_7 = mk_bf16_u16_to_f32((uint16_t)(wu0.w >> 16));

                uint4 wu1 = has1 ? __ldg(wv1 + idx) : make_uint4(0u, 0u, 0u, 0u);
                float w1_0 = mk_bf16_u16_to_f32((uint16_t)(wu1.x & 0xffffu));
                float w1_1 = mk_bf16_u16_to_f32((uint16_t)(wu1.x >> 16));
                float w1_2 = mk_bf16_u16_to_f32((uint16_t)(wu1.y & 0xffffu));
                float w1_3 = mk_bf16_u16_to_f32((uint16_t)(wu1.y >> 16));
                float w1_4 = mk_bf16_u16_to_f32((uint16_t)(wu1.z & 0xffffu));
                float w1_5 = mk_bf16_u16_to_f32((uint16_t)(wu1.z >> 16));
                float w1_6 = mk_bf16_u16_to_f32((uint16_t)(wu1.w & 0xffffu));
                float w1_7 = mk_bf16_u16_to_f32((uint16_t)(wu1.w >> 16));

                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float4* xvr = reinterpret_cast<const float4*>(xr_base + (uint64_t)r * xs);
                    float4 x0 = __ldg(xvr + idx * 2u + 0u);
                    float4 x1 = __ldg(xvr + idx * 2u + 1u);
                    acc0[r] = fmaf(x0.x, w0_0, acc0[r]);
                    acc0[r] = fmaf(x0.y, w0_1, acc0[r]);
                    acc0[r] = fmaf(x0.z, w0_2, acc0[r]);
                    acc0[r] = fmaf(x0.w, w0_3, acc0[r]);
                    acc0[r] = fmaf(x1.x, w0_4, acc0[r]);
                    acc0[r] = fmaf(x1.y, w0_5, acc0[r]);
                    acc0[r] = fmaf(x1.z, w0_6, acc0[r]);
                    acc0[r] = fmaf(x1.w, w0_7, acc0[r]);
                    if (has1) {
                        acc1[r] = fmaf(x0.x, w1_0, acc1[r]);
                        acc1[r] = fmaf(x0.y, w1_1, acc1[r]);
                        acc1[r] = fmaf(x0.z, w1_2, acc1[r]);
                        acc1[r] = fmaf(x0.w, w1_3, acc1[r]);
                        acc1[r] = fmaf(x1.x, w1_4, acc1[r]);
                        acc1[r] = fmaf(x1.y, w1_5, acc1[r]);
                        acc1[r] = fmaf(x1.z, w1_6, acc1[r]);
                        acc1[r] = fmaf(x1.w, w1_7, acc1[r]);
                    }
                }
            }
        } else {
            for (uint32_t col = lane; col < n; col += 32u) {
                float wv0 = mk_load(w_base, w_off, 2u, (uint64_t)out0 * n + col);
                float wv1 = has1 ? mk_load(w_base, w_off, 2u, (uint64_t)out1 * n + col) : 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float xv = xr_base[(uint64_t)r * xs + col];
                    acc0[r] = fmaf(xv, wv0, acc0[r]);
                    if (has1) acc1[r] = fmaf(xv, wv1, acc1[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, bool FIXED>
__global__ void __launch_bounds__(256, 2) k_bf16_linear_softcap_loopcd(
    float* __restrict__ arena, const uint8_t* __restrict__ w_base, MK p) {
    pdl_wait();
    uint32_t out = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (out < p.m) {
        uint64_t wo = p.w + (uint64_t)out * p.n * 2ull;
        const float* xs_base = arena + p.x + (uint64_t)p.row0 * p.xs;
        const float* xw_base = arena + p.z + (uint64_t)p.row0 * p.zs;
        bool aligned =
            ((((uintptr_t)(w_base + p.w)) & 15ull) == 0ull) &&
            ((p.n & 7u) == 0u) &&
            ((((uintptr_t)xs_base) & 15ull) == 0ull) &&
            ((p.xs & 3u) == 0u) &&
            ((((uintptr_t)xw_base) & 15ull) == 0ull) &&
            ((p.zs & 3u) == 0u);

        float acc_s[ROWS], acc_w[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc_s[r] = 0.0f; acc_w[r] = 0.0f; }

        if (aligned) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_base + wo);
            uint32_t n8 = p.n >> 3;
            for (uint32_t idx = lane; idx < n8; idx += 32u) {
                uint4 wu = __ldg(wv + idx);
                float w0 = mk_bf16_u16_to_f32((uint16_t)(wu.x & 0xffffu));
                float w1 = mk_bf16_u16_to_f32((uint16_t)(wu.x >> 16));
                float w2 = mk_bf16_u16_to_f32((uint16_t)(wu.y & 0xffffu));
                float w3 = mk_bf16_u16_to_f32((uint16_t)(wu.y >> 16));
                float w4 = mk_bf16_u16_to_f32((uint16_t)(wu.z & 0xffffu));
                float w5 = mk_bf16_u16_to_f32((uint16_t)(wu.z >> 16));
                float w6 = mk_bf16_u16_to_f32((uint16_t)(wu.w & 0xffffu));
                float w7 = mk_bf16_u16_to_f32((uint16_t)(wu.w >> 16));

                auto step_row = [&](int r) {
                    const float4* xsr = reinterpret_cast<const float4*>(xs_base + (uint64_t)r * p.xs);
                    const float4* xwr = reinterpret_cast<const float4*>(xw_base + (uint64_t)r * p.zs);
                    float4 s0 = __ldg(xsr + idx * 2u + 0u);
                    float4 s1 = __ldg(xsr + idx * 2u + 1u);
                    float4 b0 = __ldg(xwr + idx * 2u + 0u);
                    float4 b1 = __ldg(xwr + idx * 2u + 1u);
                    acc_s[r] = fmaf(s0.x, w0, acc_s[r]);
                    acc_s[r] = fmaf(s0.y, w1, acc_s[r]);
                    acc_s[r] = fmaf(s0.z, w2, acc_s[r]);
                    acc_s[r] = fmaf(s0.w, w3, acc_s[r]);
                    acc_s[r] = fmaf(s1.x, w4, acc_s[r]);
                    acc_s[r] = fmaf(s1.y, w5, acc_s[r]);
                    acc_s[r] = fmaf(s1.z, w6, acc_s[r]);
                    acc_s[r] = fmaf(s1.w, w7, acc_s[r]);
                    acc_w[r] = fmaf(b0.x, w0, acc_w[r]);
                    acc_w[r] = fmaf(b0.y, w1, acc_w[r]);
                    acc_w[r] = fmaf(b0.z, w2, acc_w[r]);
                    acc_w[r] = fmaf(b0.w, w3, acc_w[r]);
                    acc_w[r] = fmaf(b1.x, w4, acc_w[r]);
                    acc_w[r] = fmaf(b1.y, w5, acc_w[r]);
                    acc_w[r] = fmaf(b1.z, w6, acc_w[r]);
                    acc_w[r] = fmaf(b1.w, w7, acc_w[r]);
                };
                if constexpr (ROWS <= 4) {
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) step_row(r);
                } else {
                    #pragma unroll 1
                    for (int r = 0; r < ROWS; ++r) step_row(r);
                }
            }
        } else {
            for (uint32_t col = lane; col < p.n; col += 32u) {
                float wv = mk_load(w_base, p.w, 2u, (uint64_t)out * p.n + col);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    acc_s[r] = fmaf(xs_base[(uint64_t)r * p.xs + col], wv, acc_s[r]);
                    acc_w[r] = fmaf(xw_base[(uint64_t)r * p.zs + col], wv, acc_w[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ss_dot = warp_sum(acc_s[r]);
            float sw_dot = warp_sum(acc_w[r]);
            if (lane == 0u) {
                float ss = tanhf(mk_bf16(ss_dot) / p.scale) * p.scale;
                float sw = tanhf(mk_bf16(sw_dot) / p.scale) * p.scale;
                if (FIXED) {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = (p.eps == 0.0f) ? ss : (ss + p.eps * (ss - sw));
                } else {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = ss;
                    arena[p.every + (uint64_t)(p.row0 + r) * p.pad_k + out] = sw;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

__global__ void k_mk_bf16_controller_merge(
    const uint8_t* __restrict__ wf, const uint8_t* __restrict__ wg,
    float* __restrict__ arena, MK p) {
    pdl_wait();
    uint32_t simd_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tiles = (p.m + 3u) >> 2;
    uint32_t r = simd_id / tiles;
    uint32_t row = (simd_id % tiles) * 4u;
    if (r < p.rows && row < p.m) {
        uint32_t row_idx = p.row0 + r;
        const float* x = arena + p.x + (uint64_t)row_idx * p.xs;
        const uint16_t* f_w = reinterpret_cast<const uint16_t*>(wf + p.w) + (uint64_t)row * p.n;
        const uint16_t* g_w = reinterpret_cast<const uint16_t*>(wg + p.s) + (uint64_t)row * p.n;
        float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.n == 64u) {
            if (((((uintptr_t)x) & 7ull) == 0ull) && ((((uintptr_t)f_w) & 3ull) == 0ull) && ((((uintptr_t)g_w) & 3ull) == 0ull)) {
                float2 xv = __ldg(reinterpret_cast<const float2*>(x) + lane);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (row + j < p.m) {
                        uint32_t fw32 = __ldg(reinterpret_cast<const uint32_t*>(f_w + (uint64_t)j * 64u) + lane);
                        uint32_t gw32 = __ldg(reinterpret_cast<const uint32_t*>(g_w + (uint64_t)j * 64u) + lane);
                        float fw0 = mk_bf16_u16_to_f32((uint16_t)(fw32 & 0xffffu));
                        float fw1 = mk_bf16_u16_to_f32((uint16_t)(fw32 >> 16));
                        float gw0 = mk_bf16_u16_to_f32((uint16_t)(gw32 & 0xffffu));
                        float gw1 = mk_bf16_u16_to_f32((uint16_t)(gw32 >> 16));
                        acc_f[j] = fw0 * xv.x + fw1 * xv.y;
                        acc_g[j] = gw0 * xv.x + gw1 * xv.y;
                    }
                }
            } else {
                float x0 = __ldg(x + lane);
                float x1 = __ldg(x + lane + 32u);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (row + j < p.m) {
                        float fw0 = mk_bf16_u16_to_f32(__ldg(f_w + (uint64_t)j * 64u + lane));
                        float fw1 = mk_bf16_u16_to_f32(__ldg(f_w + (uint64_t)j * 64u + lane + 32u));
                        float gw0 = mk_bf16_u16_to_f32(__ldg(g_w + (uint64_t)j * 64u + lane));
                        float gw1 = mk_bf16_u16_to_f32(__ldg(g_w + (uint64_t)j * 64u + lane + 32u));
                        acc_f[j] = fw0 * x0 + fw1 * x1;
                        acc_g[j] = gw0 * x0 + gw1 * x1;
                    }
                }
            }
        } else {
            for (uint32_t k = lane; k < p.n; k += 32u) {
                float xv = __ldg(x + k);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (row + j < p.m) {
                        float fw = mk_bf16_u16_to_f32(__ldg(f_w + (uint64_t)j * p.n + k));
                        float gw = mk_bf16_u16_to_f32(__ldg(g_w + (uint64_t)j * p.n + k));
                        acc_f[j] += fw * xv;
                        acc_g[j] += gw * xv;
                    }
                }
            }
        }
        float sum_f[4], sum_g[4];
        warp_sum4_tree(acc_f[0], acc_f[1], acc_f[2], acc_f[3], sum_f[0], sum_f[1], sum_f[2], sum_f[3]);
        warp_sum4_tree(acc_g[0], acc_g[1], acc_g[2], acc_g[3], sum_g[0], sum_g[1], sum_g[2], sum_g[3]);
        if (lane < 4u && row + lane < p.m) {
            float forget = tanhf(sum_f[lane]);
            float gain = tanhf(sum_g[lane]);
            float hid = __ldg(arena + p.y + (uint64_t)row_idx * p.ys + row + lane);
            float msg = __ldg(arena + p.z + (uint64_t)row_idx * p.zs + row + lane);
            float out = (1.0f - forget) * hid + gain * msg;
            if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
            arena[p.every + (uint64_t)row_idx * p.pad_k + row + lane] = out;
        }
    }
    if (threadIdx.x == 0u) pdl_trigger();
}

// ---- Inkling & Megakernel Kernels ----

__global__ void k_mk_embed(
    const uint8_t* w, const uint8_t* s, const uint8_t* b, float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t token = __float_as_uint(arena[p.x + (uint64_t)row * p.xs]);
    uint64_t index = (uint64_t)token * p.n + c;
    float v;
    if (p.bits == 0u) {
        v = mk_load(w, p.w, p.dtype, index);
    } else {
        uint64_t group = index / p.group;
        float scale = mk_load(s, p.s, p.sdtype, group);
        float bias = mk_load(b, p.b, p.bdtype, group);
        float code = mk_code(w, p.w, p.bits, index);
        if (p.flags & MK_ROUND_BF16) v = mk_bf16(mk_bf16(scale * code) + bias);
        else v = scale * code + bias;
    }
    arena[p.y + (uint64_t)row * p.ys + c] = v;
}

__global__ void k_mk_rmsnorm(const uint8_t* w, float* arena, MK p) {
    __shared__ float partial[33];
    pdl_wait();
    uint32_t tgid = blockIdx.x;
    uint32_t r = tgid / p.heads;
    uint32_t g = tgid % p.heads;
    if (r >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t warp = lid >> 5;
    uint32_t nwarps = (tg + 31u) >> 5;
    uint32_t row = p.row0 + r;
    const float* x = arena + p.x + (uint64_t)row * p.xs + (uint64_t)g * p.n;
    float* y = arena + p.y + (uint64_t)row * p.ys + (uint64_t)g * p.n;

    bool x16 = ((p.n & 3u) == 0u) && ((((uintptr_t)x) & 15ull) == 0ull);
    bool y16 = ((p.n & 3u) == 0u) && ((((uintptr_t)y) & 15ull) == 0ull);

    float acc = 0.0f;
    float4 reg_v[3];
    bool cached = false;
    if (x16) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint32_t n4 = p.n >> 2;
        if (y16 && n4 <= tg * 3u) {
            cached = true;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t base4 = lid + k * tg;
                if (base4 < n4) {
                    float4 v = __ldg(x4 + base4);
                    reg_v[k] = v;
                    acc += v.x * v.x;
                    acc += v.y * v.y;
                    acc += v.z * v.z;
                    acc += v.w * v.w;
                }
            }
        } else {
            for (uint32_t base4 = lid; base4 < n4; base4 += tg) {
                float4 v = __ldg(x4 + base4);
                acc += v.x * v.x;
                acc += v.y * v.y;
                acc += v.z * v.z;
                acc += v.w * v.w;
            }
        }
    } else {
        for (uint32_t base = lid * 4u; base < p.n; base += tg * 4u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (base + j < p.n) {
                    float v = x[base + j];
                    acc += v * v;
                }
            }
        }
    }
    acc = warp_sum(acc);
    if (lane == 0u) partial[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float sum = warp_sum(lane < nwarps ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = rsqrtf(sum / (float)p.n + p.eps);
    }
    __syncthreads();
    float inv = partial[32];
    uint64_t w_group_off = (p.flags & MK_FULL_WEIGHT) ? ((uint64_t)g * p.n) : 0ull;
    bool add_one = (p.flags & MK_ADD_ONE) != 0u;
    if (x16 && y16) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        uint32_t n4 = p.n >> 2;
        bool has_w = (p.flags & MK_HAS_WEIGHT) != 0u;
        bool r_in = (p.flags & MK_ROUND_BF16) != 0u;
        bool r_out = (p.flags & MK_ROUND_OUT) != 0u;
        auto emit_rmsnorm4 = [&](float4 v, uint32_t base4) {
            uint64_t b = w_group_off + ((uint64_t)base4 << 2);
            float v0 = v.x * inv, v1 = v.y * inv, v2 = v.z * inv, v3 = v.w * inv;
            if (r_in) { v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3); }
            if (has_w) {
                float4 wv = (p.dtype == 2u && (w_group_off & 3ull) == 0ull)
                    ? mk_load_bf16_4(w, p.w, (w_group_off >> 2) + base4)
                    : make_float4(
                        mk_load(w, p.w, p.dtype, b + 0u), mk_load(w, p.w, p.dtype, b + 1u),
                        mk_load(w, p.w, p.dtype, b + 2u), mk_load(w, p.w, p.dtype, b + 3u));
                if (add_one) { wv.x += 1.0f; wv.y += 1.0f; wv.z += 1.0f; wv.w += 1.0f; }
                v0 *= wv.x; v1 *= wv.y; v2 *= wv.z; v3 *= wv.w;
            }
            if (r_out) { v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3); }
            y4[base4] = make_float4(v0, v1, v2, v3);
        };
        if (cached) {
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t base4 = lid + k * tg;
                if (base4 < n4) emit_rmsnorm4(reg_v[k], base4);
            }
        } else {
            for (uint32_t base4 = lid; base4 < n4; base4 += tg) {
                emit_rmsnorm4(__ldg(x4 + base4), base4);
            }
        }
    } else {
        for (uint32_t base = lid * 4u; base < p.n; base += tg * 4u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (base + j < p.n) {
                    float v = x[base + j] * inv;
                    if (p.flags & MK_ROUND_BF16) v = mk_bf16(v);
                    float res = v;
                    if (p.flags & MK_HAS_WEIGHT) {
                        float wv = mk_load(w, p.w, p.dtype, w_group_off + base + j);
                        if (add_one) wv += 1.0f;
                        res = wv * v;
                    }
                    y[base + j] = (p.flags & MK_ROUND_OUT) ? mk_bf16(res) : res;
                }
            }
        }
    }
    __syncthreads();
    if (lid == 0u) pdl_trigger();
}

__global__ void k_mk_linear_generic(
    const uint8_t* w, const uint8_t* s, const uint8_t* b, float* arena, MK p) {
    uint32_t simd = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = simd / p.rows;
    uint32_t t = simd % p.rows;
    if (row >= p.m) return;
    const float* x = arena + p.x + (uint64_t)(p.row0 + t) * p.xs;
    float acc = 0.0f;
    for (uint32_t col = lane; col < p.n; col += 32u) {
        uint64_t index = (uint64_t)row * p.n + col;
        float wv;
        if (p.bits == 0u) {
            wv = mk_load(w, p.w, p.dtype, index);
        } else {
            uint64_t group = index / p.group;
            wv = mk_code(w, p.w, p.bits, index) * mk_load(s, p.s, p.sdtype, group) + mk_load(b, p.b, p.bdtype, group);
        }
        acc += wv * x[col];
    }
    acc = warp_sum(acc);
    if (lane == 0u) arena[p.y + (uint64_t)(p.row0 + t) * p.ys + row] = (p.flags & MK_ROUND_OUT) ? mk_bf16(acc) : acc;
}

__global__ void k_mk_binary(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float a = mk_act(arena[p.x + (uint64_t)row * p.xs + c], p.act_a);
    float b = mk_act(arena[p.y + (uint64_t)row * p.ys + c / p.every], p.act_b);
    float res = (p.kind == 0u) ? (a + b) : ((p.kind == 1u) ? (a * b) : (a - b));
    arena[p.z + (uint64_t)row * p.zs + c] = (p.flags & MK_ROUND_OUT) ? mk_bf16(res) : res;
}

__global__ void k_mk_concat(float* arena, MK p) {
    uint32_t width = p.n + p.m;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * width;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / width);
    uint32_t c = (uint32_t)(i % width);
    uint32_t row = p.row0 + r;
    float val = (c < p.n)
        ? arena[p.x + (uint64_t)row * p.xs + c]
        : arena[p.y + (uint64_t)row * p.ys + (c - p.n)];
    arena[p.z + (uint64_t)row * p.zs + c] = val;
}

__global__ void k_mk_activate(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float sc = (p.scale != 0.0f) ? p.scale : 1.0f;
    arena[p.z + (uint64_t)row * p.zs + c] = mk_act(arena[p.x + (uint64_t)row * p.xs + c] * sc, p.act_a);
}

__global__ void k_mk_store(
    const float* arena, float* dst, MK p,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint64_t slot = (uint64_t)slot_id * p.capacity + (uint64_t)(pos_r % p.capacity);
    ((uint32_t*)dst)[slot * p.n + c] = ((const uint32_t*)arena)[p.x + (uint64_t)row * p.xs + c];
}

__global__ void k_mk_store_kv_bf16(
    const float* __restrict__ arena, uint16_t* __restrict__ dst, MK p,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint64_t slot = (uint64_t)slot_id * p.capacity + (uint64_t)(pos_r % p.capacity);
    float v = arena[p.x + (uint64_t)row * p.xs + c];
    dst[slot * p.n + c] = mk_f32_to_bf16_rne(v);
}

__global__ void k_mk_store_kv_fp8(
    const float* __restrict__ arena, uint8_t* __restrict__ dst, MK p, uint32_t num_slots,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    __shared__ float sh_max[8];
    uint32_t r = blockIdx.x / p.kv_heads;
    uint32_t kvh = blockIdx.x % p.kv_heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint64_t slot = (uint64_t)slot_id * p.capacity + (uint64_t)(pos_r % p.capacity);
    const float* src = arena + p.x + (uint64_t)row * p.xs + (uint64_t)kvh * p.dim;

    float lmax = 0.0f;
    for (uint32_t d = tid; d < p.dim; d += 256u) lmax = fmaxf(lmax, fabsf(src[d]));
    float wmax = warp_max(lmax);
    if ((tid & 31u) == 0u) sh_max[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) m = fmaxf(m, sh_max[w]);
        sh_max[0] = fmaxf(m / 448.0f, 1e-12f);
    }
    __syncthreads();
    float scale = sh_max[0];
    float inv = 1.0f / scale;

    uint64_t total_kv_rows = (uint64_t)num_slots * p.capacity;
    uint64_t head_idx = slot * p.kv_heads + kvh;
    uint8_t* dst_q = dst + head_idx * p.dim;
    float* dst_s = reinterpret_cast<float*>(dst + total_kv_rows * p.kv_heads * p.dim);
    for (uint32_t d = tid; d < p.dim; d += 256u) {
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(src[d] * inv, __NV_SATFINITE, __NV_E4M3);
        dst_q[d] = (uint8_t)q;
    }
    if (tid == 0u) dst_s[head_idx] = scale;
}

__global__ void k_mk_store_kv_nvfp4(
    const float* __restrict__ arena, uint8_t* __restrict__ dst, MK p, uint32_t num_slots,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    uint32_t r = blockIdx.x / p.kv_heads;
    uint32_t kvh = blockIdx.x % p.kv_heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t num_blks = p.dim >> 4;
    uint32_t blk = tid >> 4;
    if (blk >= num_blks) return;
    uint32_t l16 = tid & 15u;
    uint32_t half_w = (tid >> 4) & 1u;
    uint32_t sub_mask = 0xffffu << (half_w * 16u);

    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint64_t slot = (uint64_t)slot_id * p.capacity + (uint64_t)(pos_r % p.capacity);
    const float* src = arena + p.x + (uint64_t)row * p.xs + (uint64_t)kvh * p.dim;

    float v = src[tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, off, 16));
    }
    float scale = fmaxf(amax / 6.0f, 1.0f / 512.0f);
    uint8_t sc_u8 = (uint8_t)__nv_cvt_float_to_fp8(scale, __NV_SATFINITE, __NV_E4M3);
    float exact_sc = decode_fp8_fast(sc_u8);
    float inv = (exact_sc > 0.0f) ? (1.0f / exact_sc) : 0.0f;
    uint32_t q = quant_fp4_e2m1(v * inv);
    uint32_t q_odd = __shfl_down_sync(sub_mask, q, 1, 16);

    uint64_t total_kv_rows = (uint64_t)num_slots * p.capacity;
    uint64_t head_idx = slot * p.kv_heads + kvh;
    uint8_t* dst_q = dst + head_idx * (p.dim >> 1);
    uint8_t* dst_s = dst + total_kv_rows * p.kv_heads * (p.dim >> 1) + head_idx * num_blks;
    if ((l16 & 1u) == 0u) {
        dst_q[blk * 8u + (l16 >> 1)] = (uint8_t)((q & 0xfu) | ((q_odd & 0xfu) << 4));
    }
    if (l16 == 0u) {
        dst_s[blk] = sc_u8;
    }
}

__global__ void k_mk_conv(
    const float* ring, const uint8_t* w, float* arena, MK p,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    int64_t position = (d_slot_pos != nullptr) ? (int64_t)d_slot_pos[r] : ((int64_t)resolve_pos(p.pos, d_pos) + row);
    const float* rbase = ring + (uint64_t)slot_id * p.capacity * p.n;
    uint32_t dil = (p.every > 0u) ? p.every : 1u;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < p.taps; ++k) {
        int64_t q = position - (int64_t)((p.taps - 1u - k) * dil);
        float u = (q < 0) ? 0.0f : rbase[(uint64_t)(q % p.capacity) * p.n + c];
        acc += mk_load(w, p.w, p.dtype, (uint64_t)c * p.taps + k) * u;
    }
    arena[p.y + (uint64_t)row * p.ys + c] = acc;
}

__device__ __forceinline__ uint32_t mk_ring_back(uint32_t slot, uint32_t back, uint32_t cap) {
    return slot >= back ? slot - back : slot + cap - back;
}

__global__ void k_mk_inkling_dynamic_conv(const float* ring, const uint8_t* w, float* arena, MK p, bool use_ring, const uint32_t* __restrict__ d_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t channels_per_head = p.n / p.heads;
    uint32_t head = c / channels_per_head;
    uint32_t base_pos = resolve_pos(p.pos, d_pos);
    float acc = 0.0f;
    if (use_ring) {
        uint32_t position = base_pos + row;
        uint32_t slot = position % p.capacity;
        for (uint32_t k = 0u; k < p.taps; ++k) {
            float val = (k > position) ? 0.0f : ring[(uint64_t)mk_ring_back(slot, k, p.capacity) * p.n + c];
            float st = mk_load(w, p.w, p.dtype, (uint64_t)k * p.n + c);
            float dy = arena[p.x + (uint64_t)row * p.xs + (uint64_t)head * p.taps + k];
            acc += val * (st + dy);
        }
    } else {
        int64_t position = (int64_t)base_pos + row;
        for (uint32_t k = 0u; k < p.taps; ++k) {
            int64_t q = position - (int64_t)k;
            float val = (q < 0) ? 0.0f : ring[(uint64_t)(q % p.capacity) * p.n + c];
            float st = mk_load(w, p.w, p.dtype, (uint64_t)k * p.n + c);
            float dy = arena[p.x + (uint64_t)row * p.xs + (uint64_t)head * p.taps + k];
            acc += val * (st + dy);
        }
    }
    float res = arena[p.y + (uint64_t)row * p.ys + c];
    float out = (acc + res) * p.scale;
    if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
    arena[p.z + (uint64_t)row * p.zs + c] = out;
}

__global__ void k_mk_inkling_short_conv(const float* ring, const uint8_t* w, float* arena, MK p, bool use_ring, const uint32_t* __restrict__ d_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t base_pos = resolve_pos(p.pos, d_pos);
    float acc = 0.0f;
    if (use_ring) {
        uint32_t position = base_pos + row;
        uint32_t slot = position % p.capacity;
        for (uint32_t k = 0u; k < p.taps; ++k) {
            uint32_t back = p.taps - 1u - k;
            float val = (back > position) ? 0.0f : ring[(uint64_t)mk_ring_back(slot, back, p.capacity) * p.n + c];
            if (p.dtype == 1u) val = __half2float(__float2half(val));
            else if (p.dtype == 2u) val = mk_bf16(val);
            acc += mk_load(w, p.w, p.dtype, (uint64_t)c * p.taps + k) * val;
        }
    } else {
        int64_t position = (int64_t)base_pos + row;
        for (uint32_t k = 0u; k < p.taps; ++k) {
            int64_t q = position - (int64_t)p.taps + 1 + (int64_t)k;
            float val = (q < 0) ? 0.0f : ring[(uint64_t)(q % p.capacity) * p.n + c];
            if (p.dtype == 1u) val = __half2float(__float2half(val));
            else if (p.dtype == 2u) val = mk_bf16(val);
            acc += mk_load(w, p.w, p.dtype, (uint64_t)c * p.taps + k) * val;
        }
    }
    if (p.dtype == 1u) acc = __half2float(__float2half(acc));
    else if (p.dtype == 2u) acc = mk_bf16(acc);
    float res = arena[p.x + (uint64_t)row * p.xs + c];
    float out = (acc + res) * p.scale;
    if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
    arena[p.z + (uint64_t)row * p.zs + c] = out;
}

__global__ void k_mk_inkling_message_merge(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float hidden = arena[p.x + (uint64_t)row * p.xs + c];
    float msg = arena[p.y + (uint64_t)row * p.ys + c];
    float forget = tanhf(arena[p.z + (uint64_t)row * p.zs + c]);
    float gain = tanhf(arena[p.z + (uint64_t)row * p.zs + p.n + c]);
    float output = (1.0f - forget) * hidden + gain * msg;
    if (p.flags & MK_ROUND_BF16) output = mk_bf16(output);
    arena[(uint32_t)p.w + (uint64_t)row * p.every + c] = output;
}

__global__ void k_mk_inkling_softcapped_swiglu(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float gate = arena[p.x + (uint64_t)row * p.xs + c];
    float up = arena[p.y + (uint64_t)row * p.ys + c];
    float gc = tanhf(gate / p.eps) * p.eps;
    float uc = tanhf(up / p.scale) * p.scale;
    float val = gc * mk_sigmoid(gate) * uc;
    if (p.flags & MK_ROUND_BF16) val = mk_bf16(val);
    arena[p.z + (uint64_t)row * p.zs + c] = val;
}

__global__ void k_mk_row_transform(float* arena, MK p, const uint32_t* __restrict__ d_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float x = arena[p.x + (uint64_t)row * p.xs + c];
    if (p.kind == 1u) x = tanhf(x / p.scale) * p.scale;
    else if (p.kind == 2u) x *= 1.0f + p.scale * logf(fmaxf((float)(resolve_pos(p.pos, d_pos) + row + 1u) / (float)p.m, 1.0f));
    arena[p.y + (uint64_t)row * p.ys + c] = (p.flags & MK_ROUND_BF16) ? mk_bf16(x) : x;
}

__global__ void k_mk_grouped_project(float* arena, const uint8_t* w, MK p) {
    uint32_t width = (p.n / p.m) * p.taps;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * width;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / width);
    uint32_t rem = (uint32_t)(i % width);
    uint32_t row = p.row0 + r;
    uint32_t h = rem / p.taps;
    uint32_t d = rem % p.taps;
    const float* x = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    float sum = 0.0f;
    for (uint32_t k = 0u; k < p.dim; ++k) {
        sum = fmaf(x[k], mk_load(w, p.w, p.dtype, (uint64_t)k * p.m + d), sum);
    }
    arena[p.y + (uint64_t)row * p.ys + (uint64_t)h * p.m + d] = (p.flags & MK_ROUND_BF16) ? mk_bf16(sum) : sum;
}

__global__ void k_mk_depth_attention(float* arena, const uint8_t* query, MK p) {
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint32_t row = p.row0 + r;
    __shared__ float partials[8][32];
    __shared__ float weights[32];

    bool aligned4 = ((p.n & 3u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) &&
                    ((p.y & 3u) == 0u) && ((p.ys & 3u) == 0u) && ((p.z & 3u) == 0u) &&
                    ((p.zs & 3u) == 0u) && ((p.w & 15ull) == 0ull || p.dtype == 2u) &&
                    ((((uintptr_t)(query + p.w)) & 7ull) == 0ull);
    uint32_t n4 = p.n >> 2;

    if (aligned4) {
        for (uint32_t c = 0u; c < p.heads; ++c) {
            const float4* vp = reinterpret_cast<const float4*>(
                (c < p.m) ? (arena + p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n)
                          : (arena + p.y + (uint64_t)row * p.ys));
            float acc = 0.0f;
            for (uint32_t d4 = tid; d4 < n4; d4 += 256u) {
                float4 q4 = (p.dtype == 2u) ? mk_load_bf16_4(query, p.w, d4)
                                            : __ldg(reinterpret_cast<const float4*>(query + p.w) + d4);
                float4 v4 = vp[d4];
                acc += q4.x * v4.x;
                acc += q4.y * v4.y;
                acc += q4.z * v4.z;
                acc += q4.w * v4.w;
            }
            acc = warp_sum(acc);
            if (lane == 0u) partials[warp][c] = acc;
        }
    } else {
        for (uint32_t c = 0u; c < p.heads; ++c) {
            float acc = 0.0f;
            for (uint32_t d = tid; d < p.n; d += 256u) {
                float q = mk_load(query, p.w, p.dtype, d);
                float v = (c < p.m)
                    ? arena[p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n + d]
                    : arena[p.y + (uint64_t)row * p.ys + d];
                acc += q * v;
            }
            acc = warp_sum(acc);
            if (lane == 0u) partials[warp][c] = acc;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        float maximum = -INFINITY;
        float logits[32];
        for (uint32_t c = 0u; c < p.heads; ++c) {
            float dot = 0.0f;
            for (uint32_t s = 0u; s < 8u; ++s) dot += partials[s][c];
            logits[c] = dot * p.scale;
            maximum = fmaxf(maximum, logits[c]);
        }
        float denom = 0.0f;
        for (uint32_t c = 0u; c < p.heads; ++c) {
            weights[c] = expf(logits[c] - maximum);
            denom += weights[c];
        }
        for (uint32_t c = 0u; c < p.heads; ++c) weights[c] /= denom;
    }
    __syncthreads();
    if (aligned4) {
        float4* out4 = reinterpret_cast<float4*>(arena + p.z + (uint64_t)row * p.zs);
        for (uint32_t d4 = tid; d4 < n4; d4 += 256u) {
            float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t c = 0u; c < p.heads; ++c) {
                const float4* vp = reinterpret_cast<const float4*>(
                    (c < p.m) ? (arena + p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n)
                              : (arena + p.y + (uint64_t)row * p.ys));
                float4 st = vp[d4];
                float wv = weights[c];
                val.x += wv * st.x;
                val.y += wv * st.y;
                val.z += wv * st.z;
                val.w += wv * st.w;
            }
            out4[d4] = val;
        }
    } else {
        for (uint32_t d = tid; d < p.n; d += 256u) {
            float val = 0.0f;
            for (uint32_t c = 0u; c < p.heads; ++c) {
                float st = (c < p.m)
                    ? arena[p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n + d]
                    : arena[p.y + (uint64_t)row * p.ys + d];
                val += weights[c] * st;
            }
            arena[p.z + (uint64_t)row * p.zs + d] = val;
        }
    }
}

__global__ void k_mk_rope(
    float* arena, const float* tables, MK p,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_slot_pos) {
    uint32_t half_rot = p.rot >> 1;
    uint32_t per_row = p.heads * half_rot;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * per_row;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / per_row);
    uint32_t rem = (uint32_t)(i % per_row);
    uint32_t h = rem / half_rot;
    uint32_t j = rem % half_rot;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    float theta = (float)pos_r * tables[p.z + j];
    float c = cosf(theta), s = sinf(theta);
    float* x = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    float a = x[j], b = x[j + half_rot];
    x[j] = a * c - b * s;
    x[j + half_rot] = a * s + b * c;
}

template <uint32_t MAX_DIM, uint32_t KV_DTYPE>
__global__ void k_mk_attention_impl(
    float* arena, const uint8_t* K_raw, const uint8_t* V_raw, MK p,
    const uint32_t* __restrict__ d_pos, const uint32_t* __restrict__ d_swa_skip) {
    constexpr uint32_t MAX_E = MAX_DIM >> 5;
    __shared__ float maxes[8], sums[8], outs[8][MAX_DIM];
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    if (d_swa_skip != nullptr) {
        uint32_t sk = *d_swa_skip;
        if (sk > start) start = sk;
    }
    uint32_t E = (p.dim + 31u) >> 5;
    float q[MAX_E], o[MAX_E];
    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    #pragma unroll
    for (uint32_t e = 0u; e < MAX_E; ++e) {
        uint32_t d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }
    const float* K_f = reinterpret_cast<const float*>(K_raw);
    const float* V_f = reinterpret_cast<const float*>(V_raw);
    const uint16_t* K_bf = reinterpret_cast<const uint16_t*>(K_raw);
    const uint16_t* V_bf = reinterpret_cast<const uint16_t*>(V_raw);
    float m = -INFINITY, l = 0.0f;
    for (uint32_t t = start + warp; t <= position; t += 8u) {
        uint64_t base = (uint64_t)(t % p.capacity) * (p.kv_heads * p.dim) + (uint64_t)kvh * p.dim;
        float dot = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) {
                float kv = (KV_DTYPE == 1u) ? mk_bf16_u16_to_f32(K_bf[base + d]) : K_f[base + d];
                dot += q[e] * kv;
            }
        }
        dot = warp_sum(dot);
        float nm = fmaxf(m, dot);
        float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
        float es = expf(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) {
                float vv = (KV_DTYPE == 1u) ? mk_bf16_u16_to_f32(V_bf[base + d]) : V_f[base + d];
                o[e] = o[e] * f + es * vv;
            }
        }
    }
    if (lane == 0u) { maxes[warp] = m; sums[warp] = l; }
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) outs[warp][d] = o[e];
    }
    __syncthreads();
    if (warp != 0u) return;
    float M = -INFINITY;
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (sums[s] > 0.0f) M = fmaxf(M, maxes[s]);
    }
    float total = 0.0f;
    float acc[MAX_E];
    #pragma unroll
    for (uint32_t e = 0u; e < MAX_E; ++e) acc[e] = 0.0f;
    for (uint32_t s = 0u; s < 8u; ++s) {
        float f = (sums[s] == 0.0f) ? 0.0f : expf(maxes[s] - M);
        total += sums[s] * f;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) acc[e] += outs[s][d] * f;
        }
    }
    float* out = arena + p.y + (uint64_t)row * p.ys + (uint64_t)h * p.dim;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) out[d] = (total > 0.0f) ? (acc[e] / total) : 0.0f;
    }
}

__global__ void k_mk_attention_gqa_splitk(
    float* __restrict__ arena, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ part, MK p, const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_swa_skip) {
    constexpr uint32_t SPLITS = 16u;
    __shared__ __align__(16) float s_k[256], s_v[256];
    pdl_wait();
    uint32_t kvh = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (r >= p.rows || kvh >= p.kv_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gqa = p.heads / p.kv_heads;
    uint32_t h = kvh * gqa + warp;
    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    if (d_swa_skip != nullptr) {
        uint32_t sk = *d_swa_skip;
        if (sk > start) start = sk;
    }
    uint32_t E = (p.dim + 31u) >> 5;
    uint32_t d4 = p.dim >> 2;

    float q[8], o[8];
    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        uint32_t d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }

    float m = -INFINITY, l = 0.0f;
    uint64_t kv_row_stride = (uint64_t)p.kv_heads * p.dim;
    for (uint32_t t = start + s; t <= position; t += SPLITS) {
        uint64_t base = (uint64_t)(t % p.capacity) * kv_row_stride + (uint64_t)kvh * p.dim;
        if (blockDim.x >= 2u * d4) {
            if (tid < d4) {
                *reinterpret_cast<float4*>(&s_k[tid * 4u]) = *reinterpret_cast<const float4*>(K + base + tid * 4u);
            } else if (tid < 2u * d4) {
                uint32_t j = tid - d4;
                *reinterpret_cast<float4*>(&s_v[j * 4u]) = *reinterpret_cast<const float4*>(V + base + j * 4u);
            }
        } else {
            for (uint32_t j = tid; j < d4; j += blockDim.x) {
                *reinterpret_cast<float4*>(&s_k[j * 4u]) = *reinterpret_cast<const float4*>(K + base + j * 4u);
                *reinterpret_cast<float4*>(&s_v[j * 4u]) = *reinterpret_cast<const float4*>(V + base + j * 4u);
            }
        }
        __syncthreads();

        float dot = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) dot += q[e] * s_k[d];
        }
        dot = warp_sum(dot);
        float nm = fmaxf(m, dot);
        float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
        float es = expf(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) o[e] = o[e] * f + es * s_v[d];
        }
        if (t + SPLITS <= position) __syncthreads();
    }

    uint64_t p_off = ((uint64_t)(r * p.heads + h) * SPLITS + s) * (p.dim + 2u);
    if (lane == 0u) {
        part[p_off + 0u] = m;
        part[p_off + 1u] = l;
    }
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) part[p_off + 2u + d] = o[e];
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

__global__ void k_mk_attention_gqa_merge(
    float* __restrict__ arena, const float* __restrict__ part, MK p) {
    constexpr uint32_t SPLITS = 16u;
    __shared__ float sm[SPLITS], sl[SPLITS];
    pdl_wait();
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    uint32_t d = threadIdx.x;
    if (r >= p.rows || d >= p.dim) return;

    uint64_t base_h = (uint64_t)(r * p.heads + h) * SPLITS * (p.dim + 2u);
    if (d < SPLITS) {
        sm[d] = part[base_h + (uint64_t)d * (p.dim + 2u) + 0u];
        sl[d] = part[base_h + (uint64_t)d * (p.dim + 2u) + 1u];
    }
    __syncthreads();

    float M = -INFINITY;
    #pragma unroll
    for (uint32_t s = 0u; s < SPLITS; ++s) {
        if (sl[s] > 0.0f) M = fmaxf(M, sm[s]);
    }
    float total = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < SPLITS; ++s) {
        float l_s = sl[s];
        if (l_s > 0.0f) {
            float f = expf(sm[s] - M);
            total += l_s * f;
            acc += part[base_h + (uint64_t)s * (p.dim + 2u) + 2u + d] * f;
        }
    }
    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + (uint64_t)h * p.dim + d] = (total > 0.0f) ? (acc / total) : 0.0f;
    __syncthreads();
    if (d == 0u) pdl_trigger();
}

template <uint32_t SPLITS, uint32_t KV_DTYPE>
__global__ void k_mk_attention_gqa_splitk_v2(
    float* __restrict__ arena,
    const uint8_t* __restrict__ K_raw,
    const uint8_t* __restrict__ V_raw,
    float* __restrict__ part,
    MK p,
    uint32_t num_slots,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos,
    const uint32_t* __restrict__ d_swa_skip) {
    __shared__ __align__(16) float s_k[8][256], s_v[8][256];
    pdl_wait();
    uint32_t kvh = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (r >= p.rows || kvh >= p.kv_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t num_warps = blockDim.x >> 5;
    uint32_t gqa = p.heads / p.kv_heads;
    uint32_t h = kvh * gqa + warp;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t position = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t start = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    if (d_swa_skip != nullptr) {
        uint32_t sk = *d_swa_skip;
        if (sk > start) start = sk;
    }
    uint32_t len = (position >= start) ? (position - start + 1u) : 0u;
    uint32_t t0 = start + (uint32_t)(((uint64_t)len * s) / SPLITS);
    uint32_t t1 = start + (uint32_t)(((uint64_t)len * (s + 1u)) / SPLITS);
    uint32_t E = (p.dim + 31u) >> 5;

    float q[8], o[8];
    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        uint32_t d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }

    const float* K_f = reinterpret_cast<const float*>(K_raw);
    const float* V_f = reinterpret_cast<const float*>(V_raw);
    const uint16_t* K_bf16 = reinterpret_cast<const uint16_t*>(K_raw);
    const uint16_t* V_bf16 = reinterpret_cast<const uint16_t*>(V_raw);
    uint64_t q_bytes_total = (uint64_t)num_slots * p.capacity * (uint64_t)p.kv_heads * p.dim;
    const float* K_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(K_raw + q_bytes_total) : nullptr;
    const float* V_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(V_raw + q_bytes_total) : nullptr;
    const uint8_t* K_s4 = (KV_DTYPE == 3u) ? (K_raw + (q_bytes_total >> 1)) : nullptr;
    const uint8_t* V_s4 = (KV_DTYPE == 3u) ? (V_raw + (q_bytes_total >> 1)) : nullptr;
    uint64_t slot_off = (uint64_t)slot_id * p.capacity;
    uint64_t kv_row_stride = (uint64_t)p.kv_heads * p.dim;

    float m = -INFINITY, l = 0.0f;
    for (uint32_t t_base = t0; t_base < t1; t_base += 8u) {
        uint32_t cnt = min(8u, t1 - t_base);
        bool no_wrap = (t_base + cnt) <= p.capacity;

        if constexpr (KV_DTYPE == 0u) {
            uint32_t d4 = p.dim >> 2;
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t t = t_base + k;
                uint64_t kv_t = slot_off + (uint64_t)(no_wrap ? t : (t % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                for (uint32_t j = lane; j < d4; j += 32u) {
                    *reinterpret_cast<float4*>(&s_k[k][j * 4u]) = __ldg(reinterpret_cast<const float4*>(K_f + base + j * 4u));
                    *reinterpret_cast<float4*>(&s_v[k][j * 4u]) = __ldg(reinterpret_cast<const float4*>(V_f + base + j * 4u));
                }
            }
        } else if constexpr (KV_DTYPE == 1u) {
            uint32_t d8 = p.dim >> 3;
            auto unpack_bf16 = [](uint4 raw, float* dst) {
                *reinterpret_cast<float4*>(dst + 0) = make_float4(
                    mk_bf16_u16_to_f32((uint16_t)(raw.x & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.x >> 16)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.y & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.y >> 16)));
                *reinterpret_cast<float4*>(dst + 4) = make_float4(
                    mk_bf16_u16_to_f32((uint16_t)(raw.z & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.z >> 16)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.w & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.w >> 16)));
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t t = t_base + k;
                uint64_t kv_t = slot_off + (uint64_t)(no_wrap ? t : (t % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                for (uint32_t j = lane; j < d8; j += 32u) {
                    uint4 rk = __ldg(reinterpret_cast<const uint4*>(K_bf16 + base + j * 8u));
                    uint4 rv = __ldg(reinterpret_cast<const uint4*>(V_bf16 + base + j * 8u));
                    unpack_bf16(rk, &s_k[k][j * 8u]);
                    unpack_bf16(rv, &s_v[k][j * 8u]);
                }
            }
        } else if constexpr (KV_DTYPE == 2u) {
            uint32_t d16 = p.dim >> 4;
            uint32_t half_lane = lane & 15u;
            uint32_t is_v = lane >> 4;
            auto unpack_fp8 = [](uint4 raw, float sc, float* dst) {
                uint32_t words[4] = { raw.x, raw.y, raw.z, raw.w };
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 a = decode_fp8x2_fast((uint16_t)(words[u] & 0xffffu));
                    float2 b = decode_fp8x2_fast((uint16_t)(words[u] >> 16));
                    *reinterpret_cast<float4*>(dst + u * 4) = make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
                }
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t t = t_base + k;
                uint64_t kv_t = slot_off + (uint64_t)(no_wrap ? t : (t % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                uint64_t scale_idx = kv_t * p.kv_heads + kvh;
                if (d16 <= 16u) {
                    if (half_lane < d16) {
                        const uint8_t* src_q = is_v ? (V_raw + base) : (K_raw + base);
                        float sc = __ldg(is_v ? (V_s + scale_idx) : (K_s + scale_idx));
                        float* dst_s = is_v ? &s_v[k][0] : &s_k[k][0];
                        uint4 raw = __ldg(reinterpret_cast<const uint4*>(src_q + half_lane * 16u));
                        unpack_fp8(raw, sc, dst_s + half_lane * 16u);
                    }
                } else {
                    float ks = __ldg(K_s + scale_idx);
                    float vs = __ldg(V_s + scale_idx);
                    for (uint32_t j = lane; j < d16; j += 32u) {
                        unpack_fp8(__ldg(reinterpret_cast<const uint4*>(K_raw + base + j * 16u)), ks, &s_k[k][j * 16u]);
                        unpack_fp8(__ldg(reinterpret_cast<const uint4*>(V_raw + base + j * 16u)), vs, &s_v[k][j * 16u]);
                    }
                }
            }
        } else {
            uint32_t num_blks = p.dim >> 4;
            uint32_t half_lane = lane & 15u;
            uint32_t is_v = lane >> 4;
            uint64_t kv4_row_stride = (uint64_t)p.kv_heads * (p.dim >> 1);
            uint64_t sc4_row_stride = (uint64_t)p.kv_heads * num_blks;
            auto unpack_nvfp4 = [](uint2 raw, uint8_t sc_u8, float* dst) {
                float sc = decode_fp8_fast(sc_u8);
                uint32_t words[2] = { raw.x, raw.y };
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    uint32_t wd = words[w];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 f2 = decode_fp4x2_fast((uint8_t)((wd >> (u * 8)) & 0xffu));
                        dst[w * 8 + u * 2 + 0] = f2.x * sc;
                        dst[w * 8 + u * 2 + 1] = f2.y * sc;
                    }
                }
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t t = t_base + k;
                uint64_t kv_t = slot_off + (uint64_t)(no_wrap ? t : (t % p.capacity));
                if (half_lane < num_blks) {
                    uint64_t q_off = kv_t * kv4_row_stride + (uint64_t)kvh * (p.dim >> 1) + (uint64_t)half_lane * 8u;
                    uint64_t s_off = kv_t * sc4_row_stride + (uint64_t)kvh * num_blks + half_lane;
                    uint2 raw = __ldg(reinterpret_cast<const uint2*>((is_v ? V_raw : K_raw) + q_off));
                    uint8_t sc_u8 = __ldg((is_v ? V_s4 : K_s4) + s_off);
                    unpack_nvfp4(raw, sc_u8, (is_v ? &s_v[k][0] : &s_k[k][0]) + half_lane * 16u);
                }
            }
        }
        __syncthreads();

        if (cnt == 8u) {
            float dots[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) dots[k] = 0.0f;
            if (p.dim == 256u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    uint32_t d = lane + 32u * e;
                    float qv = q[e];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        dots[k] = fmaf(qv, s_k[k][d], dots[k]);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (e < E) {
                        uint32_t d = lane + 32u * e;
                        if (d < p.dim) {
                            float qv = q[e];
                            #pragma unroll
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                dots[k] = fmaf(qv, s_k[k][d], dots[k]);
                            }
                        }
                    }
                }
            }
            float m_tile = -INFINITY;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                dots[k] = warp_sum(dots[k]);
                m_tile = fmaxf(m_tile, dots[k]);
            }
            float nm = fmaxf(m, m_tile);
            float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
            float my_d = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (lane == k) my_d = dots[k];
            }
            float my_pk = (lane < 8u) ? expf(my_d - nm) : 0.0f;
            float l_tile = 0.0f;
            float w_k[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                float pk = __shfl_sync(0xffffffffu, my_pk, k);
                w_k[k] = pk;
                l_tile += pk;
            }
            m = nm;
            l = l * f + l_tile;
            if (p.dim == 256u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    uint32_t d = lane + 32u * e;
                    float acc_v = o[e] * f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        acc_v = fmaf(w_k[k], s_v[k][d], acc_v);
                    }
                    o[e] = acc_v;
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (e < E) {
                        uint32_t d = lane + 32u * e;
                        if (d < p.dim) {
                            float acc_v = o[e] * f;
                            #pragma unroll
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                acc_v = fmaf(w_k[k], s_v[k][d], acc_v);
                            }
                            o[e] = acc_v;
                        }
                    }
                }
            }
        } else {
            for (uint32_t k = 0u; k < cnt; ++k) {
                float dot = 0.0f;
                for (uint32_t e = 0u; e < E; ++e) {
                    uint32_t d = lane + 32u * e;
                    if (d < p.dim) dot = fmaf(q[e], s_k[k][d], dot);
                }
                dot = warp_sum(dot);
                float nm = fmaxf(m, dot);
                float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
                float es = expf(dot - nm);
                m = nm;
                l = l * f + es;
                for (uint32_t e = 0u; e < E; ++e) {
                    uint32_t d = lane + 32u * e;
                    if (d < p.dim) o[e] = o[e] * f + es * s_v[k][d];
                }
            }
        }
        if (t_base + 8u < t1) __syncthreads();
    }

    uint64_t p_off = ((uint64_t)((uint64_t)r * p.heads + h) * SPLITS + s) * (p.dim + 2u);
    if (lane == 0u) {
        part[p_off + 0u] = m;
        part[p_off + 1u] = l;
    }
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) part[p_off + 2u + d] = o[e];
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

template <uint32_t SPLITS>
__global__ void k_mk_attention_gqa_merge_v2(
    float* __restrict__ arena, const float* __restrict__ part, MK p) {
    __shared__ float sm[SPLITS], sl[SPLITS];
    pdl_wait();
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    uint32_t d = threadIdx.x;
    if (r >= p.rows || d >= p.dim) return;

    uint64_t base_h = ((uint64_t)r * p.heads + h) * SPLITS * (p.dim + 2u);
    for (uint32_t s = d; s < SPLITS; s += blockDim.x) {
        sm[s] = part[base_h + (uint64_t)s * (p.dim + 2u) + 0u];
        sl[s] = part[base_h + (uint64_t)s * (p.dim + 2u) + 1u];
    }
    __syncthreads();

    float M = -INFINITY;
    #pragma unroll 8
    for (uint32_t s = 0u; s < SPLITS; ++s) {
        if (sl[s] > 0.0f) M = fmaxf(M, sm[s]);
    }
    float total = 0.0f;
    float acc = 0.0f;
    #pragma unroll 8
    for (uint32_t s = 0u; s < SPLITS; ++s) {
        float l_s = sl[s];
        if (l_s > 0.0f) {
            float f = expf(sm[s] - M);
            total += l_s * f;
            acc += part[base_h + (uint64_t)s * (p.dim + 2u) + 2u + d] * f;
        }
    }
    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + (uint64_t)h * p.dim + d] = (total > 0.0f) ? (acc / total) : 0.0f;
    __syncthreads();
    if (d == 0u) pdl_trigger();
}

// Tensor-Core GQA Flash Prefill (D=256, GQA=8, BQ=16, BK=32, 8 warps/CTA = 1 warp/head).
// Shares each 32-key K/V tile across all 16 query tokens and all 8 query heads in the GQA group.
template <uint32_t SPLITS, uint32_t KV_DTYPE>
__global__ __launch_bounds__(256, 1) void k_mk_attention_gqa_flash_prefill(
    float* __restrict__ arena,
    const uint8_t* __restrict__ K_raw,
    const uint8_t* __restrict__ V_raw,
    float* __restrict__ part,
    MK p,
    uint32_t num_slots,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_swa_skip) {
    constexpr uint32_t D = 256u, BQ = 16u, BK = 32u;
    constexpr uint32_t LDK = 264u, LDVT = 40u;
    __align__(16) __shared__ uint16_t s_k[BK][LDK];
    __align__(16) __shared__ uint16_t s_vt[D][LDVT];
    pdl_wait();

    uint32_t kvh = blockIdx.x;
    uint32_t q_tile = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (kvh >= p.kv_heads) return;

    uint32_t q0 = q_tile * BQ;
    if (q0 >= p.rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t tid_in_grp = lane & 3u;
    uint32_t gqa = p.heads / p.kv_heads;
    if (warp >= gqa) return;
    uint32_t h = kvh * gqa + warp;

    uint32_t r0_local = q0 + groupID;
    uint32_t r1_local = r0_local + 8u;
    bool ok0 = (r0_local < p.rows);
    bool ok1 = (r1_local < p.rows);

    uint32_t base_pos = resolve_pos(p.pos, d_pos);
    uint32_t row0_abs = p.row0 + (ok0 ? r0_local : 0u);
    uint32_t row1_abs = p.row0 + (ok1 ? r1_local : 0u);
    uint32_t pos0 = base_pos + p.row0 + r0_local;
    uint32_t pos1 = base_pos + p.row0 + r1_local;
    uint32_t min_q_pos = base_pos + p.row0 + q0;
    uint32_t max_q_pos = base_pos + p.row0 + min(q0 + BQ, p.rows) - 1u;

    const float* qp0 = arena + p.x + (uint64_t)row0_abs * p.xs + (uint64_t)h * D;
    const float* qp1 = arena + p.x + (uint64_t)row1_abs * p.xs + (uint64_t)h * D;
    uint32_t q_frag[16][4];
    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
        q_frag[db][0] = ok0 ? pack_bf16x2_rn(qp0[c0], qp0[c0 + 1u]) : 0u;
        q_frag[db][1] = ok1 ? pack_bf16x2_rn(qp1[c0], qp1[c0 + 1u]) : 0u;
        q_frag[db][2] = ok0 ? pack_bf16x2_rn(qp0[c0 + 8u], qp0[c0 + 9u]) : 0u;
        q_frag[db][3] = ok1 ? pack_bf16x2_rn(qp1[c0 + 8u], qp1[c0 + 9u]) : 0u;
    }

    float acc[32][4];
    #pragma unroll
    for (int db = 0; db < 32; ++db) {
        acc[db][0] = 0.0f; acc[db][1] = 0.0f;
        acc[db][2] = 0.0f; acc[db][3] = 0.0f;
    }
    float rmax0 = -INFINITY, rmax1 = -INFINITY;
    float rsum0 = 0.0f, rsum1 = 0.0f;
    float qscale = p.scale * M_LOG2E_F;

    uint32_t swa_skip = (d_swa_skip != nullptr) ? *d_swa_skip : 0u;
    uint32_t k_start = (p.window && min_q_pos + 1u > p.window) ? (min_q_pos + 1u - p.window) : 0u;
    if (swa_skip > k_start) k_start = swa_skip;
    uint32_t k_end = max_q_pos + 1u;
    uint32_t total_k = (k_end > k_start) ? (k_end - k_start) : 0u;
    uint32_t total_tiles = (total_k + 31u) >> 5;
    uint32_t tile0 = (uint32_t)(((uint64_t)total_tiles * s) / SPLITS);
    uint32_t tile1 = (uint32_t)(((uint64_t)total_tiles * (s + 1u)) / SPLITS);
    uint32_t t_start = k_start + tile0 * 32u;
    uint32_t t_end = min(k_end, k_start + tile1 * 32u);

    const float* K_f = reinterpret_cast<const float*>(K_raw);
    const float* V_f = reinterpret_cast<const float*>(V_raw);
    const uint16_t* K_bf16 = reinterpret_cast<const uint16_t*>(K_raw);
    const uint16_t* V_bf16 = reinterpret_cast<const uint16_t*>(V_raw);
    uint64_t q_bytes_total = (uint64_t)num_slots * p.capacity * (uint64_t)p.kv_heads * D;
    const float* K_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(K_raw + q_bytes_total) : nullptr;
    const float* V_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(V_raw + q_bytes_total) : nullptr;
    const uint8_t* K_s4 = (KV_DTYPE == 3u) ? (K_raw + (q_bytes_total >> 1)) : nullptr;
    const uint8_t* V_s4 = (KV_DTYPE == 3u) ? (V_raw + (q_bytes_total >> 1)) : nullptr;
    uint64_t kv_row_stride = (uint64_t)p.kv_heads * D;

    for (uint32_t t_base = t_start; t_base < t_end; t_base += 32u) {
        if constexpr (KV_DTYPE == 1u) {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                uint32_t id = tid + (uint32_t)rep * 256u;
                uint32_t rk = id >> 5;
                uint32_t col = (id & 31u) << 3;
                uint32_t kt = t_base + rk;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u), vv4 = make_uint4(0u, 0u, 0u, 0u);
                if (kt < t_end) {
                    uint32_t slot = (kt < p.capacity) ? kt : (kt % p.capacity);
                    uint64_t off = (uint64_t)slot * kv_row_stride + (uint64_t)kvh * D + col;
                    kv4 = __ldg(reinterpret_cast<const uint4*>(K_bf16 + off));
                    vv4 = __ldg(reinterpret_cast<const uint4*>(V_bf16 + off));
                }
                *reinterpret_cast<uint4*>(&s_k[rk][col]) = kv4;
                s_vt[col + 0u][rk] = (uint16_t)(vv4.x & 0xffffu);
                s_vt[col + 1u][rk] = (uint16_t)(vv4.x >> 16);
                s_vt[col + 2u][rk] = (uint16_t)(vv4.y & 0xffffu);
                s_vt[col + 3u][rk] = (uint16_t)(vv4.y >> 16);
                s_vt[col + 4u][rk] = (uint16_t)(vv4.z & 0xffffu);
                s_vt[col + 5u][rk] = (uint16_t)(vv4.z >> 16);
                s_vt[col + 6u][rk] = (uint16_t)(vv4.w & 0xffffu);
                s_vt[col + 7u][rk] = (uint16_t)(vv4.w >> 16);
            }
        } else if constexpr (KV_DTYPE == 0u) {
            #pragma unroll
            for (int rep = 0; rep < 8; ++rep) {
                uint32_t id = tid + (uint32_t)rep * 256u;
                uint32_t rk = id >> 6;
                uint32_t col = (id & 63u) << 2;
                uint32_t kt = t_base + rk;
                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kt < t_end) {
                    uint32_t slot = (kt < p.capacity) ? kt : (kt % p.capacity);
                    uint64_t off = (uint64_t)slot * kv_row_stride + (uint64_t)kvh * D + col;
                    kv = __ldg(reinterpret_cast<const float4*>(K_f + off));
                    vv = __ldg(reinterpret_cast<const float4*>(V_f + off));
                }
                *reinterpret_cast<uint2*>(&s_k[rk][col]) = make_uint2(
                    pack_bf16x2_rn(kv.x, kv.y), pack_bf16x2_rn(kv.z, kv.w));
                s_vt[col + 0u][rk] = mk_f32_to_bf16_rne(vv.x);
                s_vt[col + 1u][rk] = mk_f32_to_bf16_rne(vv.y);
                s_vt[col + 2u][rk] = mk_f32_to_bf16_rne(vv.z);
                s_vt[col + 3u][rk] = mk_f32_to_bf16_rne(vv.w);
            }
        } else if constexpr (KV_DTYPE == 2u) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                uint32_t id = tid + (uint32_t)rep * 256u;
                uint32_t rk = id >> 4;
                uint32_t col = (id & 15u) << 4;
                uint32_t kt = t_base + rk;
                if (kt < t_end) {
                    uint32_t slot = (kt < p.capacity) ? kt : (kt % p.capacity);
                    uint64_t off = (uint64_t)slot * kv_row_stride + (uint64_t)kvh * D + col;
                    uint64_t sc_idx = (uint64_t)slot * p.kv_heads + kvh;
                    uint4 rk_raw = __ldg(reinterpret_cast<const uint4*>(K_raw + off));
                    uint4 rv_raw = __ldg(reinterpret_cast<const uint4*>(V_raw + off));
                    float ks = __ldg(K_s + sc_idx);
                    float vs = __ldg(V_s + sc_idx);
                    uint32_t kw[4] = { rk_raw.x, rk_raw.y, rk_raw.z, rk_raw.w };
                    uint32_t vw[4] = { rv_raw.x, rv_raw.y, rv_raw.z, rv_raw.w };
                    uint32_t pk_lo[4], pk_hi[4];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 ka = decode_fp8x2_fast((uint16_t)(kw[u] & 0xffffu));
                        float2 kb = decode_fp8x2_fast((uint16_t)(kw[u] >> 16));
                        pk_lo[u] = pack_bf16x2_rn(ka.x * ks, ka.y * ks);
                        pk_hi[u] = pack_bf16x2_rn(kb.x * ks, kb.y * ks);
                        float2 va = decode_fp8x2_fast((uint16_t)(vw[u] & 0xffffu));
                        float2 vb = decode_fp8x2_fast((uint16_t)(vw[u] >> 16));
                        s_vt[col + (uint32_t)u * 4u + 0u][rk] = mk_f32_to_bf16_rne(va.x * vs);
                        s_vt[col + (uint32_t)u * 4u + 1u][rk] = mk_f32_to_bf16_rne(va.y * vs);
                        s_vt[col + (uint32_t)u * 4u + 2u][rk] = mk_f32_to_bf16_rne(vb.x * vs);
                        s_vt[col + (uint32_t)u * 4u + 3u][rk] = mk_f32_to_bf16_rne(vb.y * vs);
                    }
                    *reinterpret_cast<uint4*>(&s_k[rk][col + 0u]) = make_uint4(pk_lo[0], pk_hi[0], pk_lo[1], pk_hi[1]);
                    *reinterpret_cast<uint4*>(&s_k[rk][col + 8u]) = make_uint4(pk_lo[2], pk_hi[2], pk_lo[3], pk_hi[3]);
                } else {
                    *reinterpret_cast<uint4*>(&s_k[rk][col + 0u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_k[rk][col + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s_vt[col + (uint32_t)u][rk] = 0u;
                }
            }
        } else {
            uint32_t rk = tid >> 3;
            uint32_t c32 = (tid & 7u) << 5;
            uint32_t sc_blk = (tid & 7u) << 1;
            uint32_t kt = t_base + rk;
            if (kt < t_end) {
                uint32_t slot = (kt < p.capacity) ? kt : (kt % p.capacity);
                uint64_t q_off = ((uint64_t)slot * p.kv_heads + kvh) * 128u + (c32 >> 1);
                uint64_t sc_off = ((uint64_t)slot * p.kv_heads + kvh) * 16u + sc_blk;
                uint4 rk_raw = __ldg(reinterpret_cast<const uint4*>(K_raw + q_off));
                uint4 rv_raw = __ldg(reinterpret_cast<const uint4*>(V_raw + q_off));
                uint16_t ks2 = __ldg(reinterpret_cast<const uint16_t*>(K_s4 + sc_off));
                uint16_t vs2 = __ldg(reinterpret_cast<const uint16_t*>(V_s4 + sc_off));
                float ks0 = decode_fp8_fast((uint8_t)(ks2 & 0xffu));
                float ks1 = decode_fp8_fast((uint8_t)(ks2 >> 8));
                float vs0 = decode_fp8_fast((uint8_t)(vs2 & 0xffu));
                float vs1 = decode_fp8_fast((uint8_t)(vs2 >> 8));
                uint32_t kw[4] = { rk_raw.x, rk_raw.y, rk_raw.z, rk_raw.w };
                uint32_t vw[4] = { rv_raw.x, rv_raw.y, rv_raw.z, rv_raw.w };
                uint32_t pk_pairs[16];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float ks = (w < 2) ? ks0 : ks1;
                    float vs = (w < 2) ? vs0 : vs1;
                    uint32_t kw_w = kw[w];
                    uint32_t vw_w = vw[w];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 ka = decode_fp4x2_fast((uint8_t)((kw_w >> (u * 8)) & 0xffu));
                        pk_pairs[w * 4 + u] = pack_bf16x2_rn(ka.x * ks, ka.y * ks);
                        float2 va = decode_fp4x2_fast((uint8_t)((vw_w >> (u * 8)) & 0xffu));
                        s_vt[c32 + (uint32_t)w * 8u + (uint32_t)u * 2u + 0u][rk] = mk_f32_to_bf16_rne(va.x * vs);
                        s_vt[c32 + (uint32_t)w * 8u + (uint32_t)u * 2u + 1u][rk] = mk_f32_to_bf16_rne(va.y * vs);
                    }
                }
                #pragma unroll
                for (int s4 = 0; s4 < 4; ++s4) {
                    *reinterpret_cast<uint4*>(&s_k[rk][c32 + (uint32_t)s4 * 8u]) = make_uint4(
                        pk_pairs[s4 * 4 + 0], pk_pairs[s4 * 4 + 1], pk_pairs[s4 * 4 + 2], pk_pairs[s4 * 4 + 3]);
                }
            } else {
                #pragma unroll
                for (int s4 = 0; s4 < 4; ++s4) {
                    *reinterpret_cast<uint4*>(&s_k[rk][c32 + (uint32_t)s4 * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                #pragma unroll
                for (int u = 0; u < 32; ++u) s_vt[c32 + (uint32_t)u][rk] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t k_off = (uint32_t)ks * 16u;
            if (t_base + k_off >= t_end) break;

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
                uint32_t bk0[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_k[k_off + groupID][c0]),
                    *reinterpret_cast<const uint32_t*>(&s_k[k_off + groupID][c0 + 8u])
                };
                mma_m16n8k16_bf16(s0, q_frag[db], bk0, s0);
                uint32_t bk1[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_k[k_off + 8u + groupID][c0]),
                    *reinterpret_cast<const uint32_t*>(&s_k[k_off + 8u + groupID][c0 + 8u])
                };
                mma_m16n8k16_bf16(s1, q_frag[db], bk1, s1);
            }

            bool full_sub = (t_base + k_off >= swa_skip) &&
                            (t_base + k_off + 16u <= min_q_pos + 1u) &&
                            (t_base + k_off + 16u <= t_end) &&
                            (p.window == 0u || (t_base + k_off) + p.window > max_q_pos);

            float sc00, sc01, sc10, sc11, sc20, sc21, sc30, sc31;
            bool v00, v01, v10, v11, v20, v21, v30, v31;
            if (full_sub) {
                sc00 = s0[0] * qscale; sc01 = s0[1] * qscale;
                sc10 = s1[0] * qscale; sc11 = s1[1] * qscale;
                sc20 = s0[2] * qscale; sc21 = s0[3] * qscale;
                sc30 = s1[2] * qscale; sc31 = s1[3] * qscale;
                v00 = ok0; v01 = ok0; v10 = ok0; v11 = ok0;
                v20 = ok1; v21 = ok1; v30 = ok1; v31 = ok1;
                if (!ok0) { sc00 = -INFINITY; sc01 = -INFINITY; sc10 = -INFINITY; sc11 = -INFINITY; }
                if (!ok1) { sc20 = -INFINITY; sc21 = -INFINITY; sc30 = -INFINITY; sc31 = -INFINITY; }
            } else {
                uint32_t kt_a = t_base + k_off + tid_in_grp * 2u;
                auto eval_vis = [&](float raw, uint32_t kt, bool ok, uint32_t pos, float& out_s) -> bool {
                    bool vis = ok && (kt >= swa_skip) && (kt < t_end) && (kt <= pos) && (p.window == 0u || (pos - kt) < p.window);
                    out_s = vis ? (raw * qscale) : -INFINITY;
                    return vis;
                };
                v00 = eval_vis(s0[0], kt_a + 0u, ok0, pos0, sc00);
                v01 = eval_vis(s0[1], kt_a + 1u, ok0, pos0, sc01);
                v10 = eval_vis(s1[0], kt_a + 8u, ok0, pos0, sc10);
                v11 = eval_vis(s1[1], kt_a + 9u, ok0, pos0, sc11);
                v20 = eval_vis(s0[2], kt_a + 0u, ok1, pos1, sc20);
                v21 = eval_vis(s0[3], kt_a + 1u, ok1, pos1, sc21);
                v30 = eval_vis(s1[2], kt_a + 8u, ok1, pos1, sc30);
                v31 = eval_vis(s1[3], kt_a + 9u, ok1, pos1, sc31);
            }

            uint32_t m0 = (v00?1u:0u) | (v01?2u:0u) | (v10?4u:0u) | (v11?8u:0u);
            uint32_t m1 = (v20?1u:0u) | (v21?2u:0u) | (v30?4u:0u) | (v31?8u:0u);
            uint32_t rm0 = m0;
            rm0 |= __shfl_xor_sync(FULL_MASK, rm0, 1);
            rm0 |= __shfl_xor_sync(FULL_MASK, rm0, 2);
            uint32_t rm1 = m1;
            rm1 |= __shfl_xor_sync(FULL_MASK, rm1, 1);
            rm1 |= __shfl_xor_sync(FULL_MASK, rm1, 2);
            bool has0 = (rm0 != 0u), has1 = (rm1 != 0u);

            float tm0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc10, sc11));
            float tm1 = fmaxf(fmaxf(sc20, sc21), fmaxf(sc30, sc31));
            tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 2));

            float nm0 = has0 ? ((rsum0 > 0.0f) ? fmaxf(rmax0, tm0) : tm0) : rmax0;
            float nm1 = has1 ? ((rsum1 > 0.0f) ? fmaxf(rmax1, tm1) : tm1) : rmax1;
            float fac0 = has0 ? ((rsum0 > 0.0f) ? exp2f(rmax0 - nm0) : 0.0f) : 1.0f;
            float fac1 = has1 ? ((rsum1 > 0.0f) ? exp2f(rmax1 - nm1) : 0.0f) : 1.0f;

            float p00 = v00 ? exp2f(sc00 - nm0) : 0.0f;
            float p01 = v01 ? exp2f(sc01 - nm0) : 0.0f;
            float p10 = v10 ? exp2f(sc10 - nm0) : 0.0f;
            float p11 = v11 ? exp2f(sc11 - nm0) : 0.0f;
            float p20 = v20 ? exp2f(sc20 - nm1) : 0.0f;
            float p21 = v21 ? exp2f(sc21 - nm1) : 0.0f;
            float p30 = v30 ? exp2f(sc30 - nm1) : 0.0f;
            float p31 = v31 ? exp2f(sc31 - nm1) : 0.0f;

            float ts0 = (p00 + p01) + (p10 + p11);
            float ts1 = (p20 + p21) + (p30 + p31);
            ts0 += __shfl_xor_sync(FULL_MASK, ts0, 1); ts0 += __shfl_xor_sync(FULL_MASK, ts0, 2);
            ts1 += __shfl_xor_sync(FULL_MASK, ts1, 1); ts1 += __shfl_xor_sync(FULL_MASK, ts1, 2);

            rsum0 = rsum0 * fac0 + ts0; rmax0 = nm0;
            rsum1 = rsum1 * fac1 + ts1; rmax1 = nm1;

            uint32_t p_a[4] = {
                pack_bf16x2_rn(p00, p01), pack_bf16x2_rn(p20, p21),
                pack_bf16x2_rn(p10, p11), pack_bf16x2_rn(p30, p31)
            };
            #pragma unroll
            for (int db = 0; db < 32; ++db) {
                acc[db][0] *= fac0; acc[db][1] *= fac0;
                acc[db][2] *= fac1; acc[db][3] *= fac1;
                uint32_t c_idx = (uint32_t)db * 8u + groupID;
                uint32_t b_v[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][k_off + tid_in_grp * 2u]),
                    *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][k_off + tid_in_grp * 2u + 8u])
                };
                mma_m16n8k16_bf16(acc[db], p_a, b_v, acc[db]);
            }
        }
        if (t_base + 32u < t_end) __syncthreads();
    }

    constexpr float LN2_F = 0.69314718055994530942f;
    if constexpr (SPLITS == 1u) {
        if (ok0) {
            float inv0 = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
            float* op0 = arena + p.y + (uint64_t)row0_abs * p.ys + (uint64_t)h * D;
            #pragma unroll
            for (int db = 0; db < 32; ++db) {
                op0[(uint32_t)db * 8u + tid_in_grp * 2u + 0u] = acc[db][0] * inv0;
                op0[(uint32_t)db * 8u + tid_in_grp * 2u + 1u] = acc[db][1] * inv0;
            }
        }
        if (ok1) {
            float inv1 = (rsum1 > 0.0f) ? (1.0f / rsum1) : 0.0f;
            float* op1 = arena + p.y + (uint64_t)row1_abs * p.ys + (uint64_t)h * D;
            #pragma unroll
            for (int db = 0; db < 32; ++db) {
                op1[(uint32_t)db * 8u + tid_in_grp * 2u + 0u] = acc[db][2] * inv1;
                op1[(uint32_t)db * 8u + tid_in_grp * 2u + 1u] = acc[db][3] * inv1;
            }
        }
    } else {
        if (ok0) {
            uint64_t p_off0 = ((uint64_t)((uint64_t)r0_local * p.heads + h) * SPLITS + s) * (D + 2u);
            if (tid_in_grp == 0u) {
                part[p_off0 + 0u] = (rsum0 > 0.0f) ? (rmax0 * LN2_F) : -INFINITY;
                part[p_off0 + 1u] = rsum0;
            }
            #pragma unroll
            for (int db = 0; db < 32; ++db) {
                part[p_off0 + 2u + (uint32_t)db * 8u + tid_in_grp * 2u + 0u] = acc[db][0];
                part[p_off0 + 2u + (uint32_t)db * 8u + tid_in_grp * 2u + 1u] = acc[db][1];
            }
        }
        if (ok1) {
            uint64_t p_off1 = ((uint64_t)((uint64_t)r1_local * p.heads + h) * SPLITS + s) * (D + 2u);
            if (tid_in_grp == 0u) {
                part[p_off1 + 0u] = (rsum1 > 0.0f) ? (rmax1 * LN2_F) : -INFINITY;
                part[p_off1 + 1u] = rsum1;
            }
            #pragma unroll
            for (int db = 0; db < 32; ++db) {
                part[p_off1 + 2u + (uint32_t)db * 8u + tid_in_grp * 2u + 0u] = acc[db][2];
                part[p_off1 + 2u + (uint32_t)db * 8u + tid_in_grp * 2u + 1u] = acc[db][3];
            }
        }
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}


// ---- Wave Q12: Native Qwen4 Sparse Attention (QSA) Kernels (dim=128 indexer, budget=2048) ----

__global__ void k_mk_qsa_store_raw(
    const float* __restrict__ arena,
    uint16_t* __restrict__ raw_k,
    MK p,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= p.rows || tid >= 128u) return;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    float val = arena[p.y + (uint64_t)row * p.ys + tid];
    __half hv = __float2half_rn(val);
    uint16_t bits;
    memcpy(&bits, &hv, sizeof(bits));
    uint64_t dst_slot = (uint64_t)slot_id * p.capacity + (uint64_t)(pos_r % p.capacity);
    raw_k[dst_slot * 128u + tid] = bits;
}

__global__ void k_mk_qsa_pool_keys(
    const uint8_t* __restrict__ k_norm_w,
    const float* __restrict__ tables,
    const uint16_t* __restrict__ raw_k,
    uint16_t* __restrict__ pooled_k,
    MK p,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ float s_warp[4];
    __shared__ float s_inv;
    __shared__ float s_norm[128];

    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= p.rows || tid >= 128u) return;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    if ((pos_r & 3u) != 3u) return;

    uint32_t g = pos_r >> 2;
    uint32_t base_t = g << 2;
    uint64_t slot_raw_off = (uint64_t)slot_id * p.capacity;
    float sum4 = 0.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        uint32_t slot = (uint32_t)((base_t + m) % p.capacity);
        sum4 += mk_f16_u16_to_f32(raw_k[(slot_raw_off + slot) * 128u + tid]);
    }
    float avg = 0.25f * sum4;
    float wsq = warp_sum(avg * avg);
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = wsq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 4u) ? s_warp[tid] : 0.0f;
        tot += __shfl_xor_sync(FULL_MASK, tot, 1);
        tot += __shfl_xor_sync(FULL_MASK, tot, 2);
        if (tid == 0u) s_inv = rsqrtf(tot * (1.0f / 128.0f) + p.eps);
    }
    __syncthreads();

    float norm_v = (avg * s_inv) * (1.0f + mk_load(k_norm_w, p.w, p.dtype, tid));
    s_norm[tid] = norm_v;
    __syncthreads();

    float out_v = norm_v;
    uint32_t half_rot = p.rot >> 1;
    if (tid < p.rot) {
        uint32_t j = (tid < half_rot) ? tid : (tid - half_rot);
        float theta = (float)base_t * tables[p.z + j];
        float c = cosf(theta), s = sinf(theta);
        float a = s_norm[j], b = s_norm[j + half_rot];
        out_v = (tid < half_rot) ? (a * c - b * s) : (a * s + b * c);
    }
    __half hv_out = __float2half_rn(out_v);
    uint16_t bits;
    memcpy(&bits, &hv_out, sizeof(bits));
    uint64_t dst_g = (uint64_t)slot_id * p.m + g;
    pooled_k[dst_g * 128u + tid] = bits;
}

__global__ void k_mk_qsa_score(
    const float* __restrict__ arena,
    const uint16_t* __restrict__ pooled_k,
    float* __restrict__ scores,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __align__(16) __shared__ float s_iq[4][128];
    uint32_t r = blockIdx.y;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    const float* iq_row = arena + p.z + (uint64_t)row * p.zs;
    reinterpret_cast<float*>(s_iq)[tid] = iq_row[tid];
    reinterpret_cast<float*>(s_iq)[tid + 256u] = iq_row[tid + 256u];
    __syncthreads();

    uint32_t hw = tid >> 4;
    uint32_t l16 = tid & 15u;
    uint32_t half_w = (tid >> 4) & 1u;
    uint32_t sub_mask = 0xffffu << (half_w * 16u);
    uint32_t c0 = l16 << 3;

    float iq0[8], iq1[8], iq2[8], iq3[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        iq0[u] = s_iq[0][c0 + u];
        iq1[u] = s_iq[1][c0 + u];
        iq2[u] = s_iq[2][c0 + u];
        iq3[u] = s_iq[3][c0 + u];
    }

    const uint16_t* pk_slot = pooled_k + (uint64_t)slot_id * p.m * 128u;
    float* out_row = scores + (uint64_t)r * score_stride;
    constexpr float INV_SQRT_128 = 0.08838834764831844f;

    uint32_t step_g = gridDim.x * 16u;
    for (uint32_t g = blockIdx.x * 16u + hw; g < n_complete; g += step_g) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(pk_slot + (uint64_t)g * 128u + c0));
        uint32_t ws[4] = { raw.x, raw.y, raw.z, raw.w };
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 h2;
            memcpy(&h2, &ws[u], sizeof(h2));
            float2 f2 = __half22float2(h2);
            d0 = fmaf(iq0[u * 2 + 0], f2.x, d0);
            d0 = fmaf(iq0[u * 2 + 1], f2.y, d0);
            d1 = fmaf(iq1[u * 2 + 0], f2.x, d1);
            d1 = fmaf(iq1[u * 2 + 1], f2.y, d1);
            d2 = fmaf(iq2[u * 2 + 0], f2.x, d2);
            d2 = fmaf(iq2[u * 2 + 1], f2.y, d2);
            d3 = fmaf(iq3[u * 2 + 0], f2.x, d3);
            d3 = fmaf(iq3[u * 2 + 1], f2.y, d3);
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(sub_mask, d0, off, 16);
            d1 += __shfl_xor_sync(sub_mask, d1, off, 16);
            d2 += __shfl_xor_sync(sub_mask, d2, off, 16);
            d3 += __shfl_xor_sync(sub_mask, d3, off, 16);
        }
        if (l16 == 0u) {
            out_row[g] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * INV_SQRT_128;
        }
    }
}

__global__ __launch_bounds__(128, 2) void k_mk_qsa_score_tc(
    const float* __restrict__ arena,
    const uint16_t* __restrict__ pooled_k,
    float* __restrict__ scores,
    MK p,
    uint32_t score_stride) {
    __align__(16) __shared__ uint16_t s_pk[16][136];
    __align__(16) __shared__ float s_relu[4][16][16];

    uint32_t g_tile0 = blockIdx.x * 64u;
    uint32_t q0 = blockIdx.y * 16u;
    if (q0 >= p.rows) return;
    uint32_t max_q_pos = p.pos + p.row0 + min(q0 + 16u, p.rows) - 1u;
    uint32_t max_n_complete = (max_q_pos + 1u) >> 2;
    if (max_n_complete <= 512u || g_tile0 >= max_n_complete) return;

    uint32_t tid = threadIdx.x;
    uint32_t h = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;

    uint32_t r0 = q0 + groupID;
    uint32_t r1 = r0 + 8u;
    bool ok0 = (r0 < p.rows);
    bool ok1 = (r1 < p.rows);
    const float* qp0 = arena + p.z + (uint64_t)(p.row0 + (ok0 ? r0 : 0u)) * p.zs + (uint64_t)h * 128u;
    const float* qp1 = arena + p.z + (uint64_t)(p.row0 + (ok1 ? r1 : 0u)) * p.zs + (uint64_t)h * 128u;
    uint32_t q_frag[8][4];
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        uint32_t c0 = (uint32_t)db * 16u + t * 2u;
        q_frag[db][0] = ok0 ? pack_f16x2_rn(qp0[c0], qp0[c0 + 1u]) : 0u;
        q_frag[db][1] = ok1 ? pack_f16x2_rn(qp1[c0], qp1[c0 + 1u]) : 0u;
        q_frag[db][2] = ok0 ? pack_f16x2_rn(qp0[c0 + 8u], qp0[c0 + 9u]) : 0u;
        q_frag[db][3] = ok1 ? pack_f16x2_rn(qp1[c0 + 8u], qp1[c0 + 9u]) : 0u;
    }

    constexpr float INV_SQRT_128 = 0.08838834764831844f;
    for (uint32_t sub = 0u; sub < 4u; ++sub) {
        uint32_t g_sub = g_tile0 + sub * 16u;
        if (g_sub >= max_n_complete) break;

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            uint32_t id = tid + (uint32_t)rep * 128u;
            uint32_t rk = id >> 4;
            uint32_t col = (id & 15u) << 3;
            uint32_t g = g_sub + rk;
            *reinterpret_cast<uint4*>(&s_pk[rk][col]) = (g < max_n_complete)
                ? __ldg(reinterpret_cast<const uint4*>(pooled_k + (uint64_t)g * 128u + col))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            uint32_t c0 = (uint32_t)db * 16u + t * 2u;
            uint32_t bk0[2] = {
                *reinterpret_cast<const uint32_t*>(&s_pk[groupID][c0]),
                *reinterpret_cast<const uint32_t*>(&s_pk[groupID][c0 + 8u])
            };
            mma_m16n8k16_f16(s0, q_frag[db], bk0, s0);
            uint32_t bk1[2] = {
                *reinterpret_cast<const uint32_t*>(&s_pk[8u + groupID][c0]),
                *reinterpret_cast<const uint32_t*>(&s_pk[8u + groupID][c0 + 8u])
            };
            mma_m16n8k16_f16(s1, q_frag[db], bk1, s1);
        }
        s_relu[h][groupID][t * 2u + 0u] = fmaxf(s0[0], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID][t * 2u + 1u] = fmaxf(s0[1], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID + 8u][t * 2u + 0u] = fmaxf(s0[2], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID + 8u][t * 2u + 1u] = fmaxf(s0[3], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID][8u + t * 2u + 0u] = fmaxf(s1[0], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID][8u + t * 2u + 1u] = fmaxf(s1[1], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID + 8u][8u + t * 2u + 0u] = fmaxf(s1[2], 0.0f) * INV_SQRT_128;
        s_relu[h][groupID + 8u][8u + t * 2u + 1u] = fmaxf(s1[3], 0.0f) * INV_SQRT_128;
        __syncthreads();

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            uint32_t idx = tid + (uint32_t)rep * 128u;
            uint32_t rq = idx >> 4;
            uint32_t gk = idx & 15u;
            uint32_t r = q0 + rq;
            if (r < p.rows) {
                uint32_t pos_r = p.pos + p.row0 + r;
                uint32_t n_comp = (pos_r + 1u) >> 2;
                if (n_comp > 512u && (g_sub + gk) < n_comp) {
                    float sum4 = s_relu[0][rq][gk] + s_relu[1][rq][gk] + s_relu[2][rq][gk] + s_relu[3][rq][gk];
                    scores[(uint64_t)r * score_stride + g_sub + gk] = sum4;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t qsa_score_key(float v) {
    return (v > 0.0f) ? __float_as_uint(v) : 0u;
}

__global__ void k_mk_qsa_select(
    const float* __restrict__ scores,
    uint32_t* __restrict__ sel,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_gt[8];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ uint32_t s_chosen_bin, s_rem_next, s_cnt_gt, s_cnt_eq, s_out_idx;

    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    const float* sc = scores + (uint64_t)r * score_stride;
    uint32_t* out_sel = sel + (uint64_t)r * 512u;

    uint32_t prefix = 0u;
    uint32_t rem = 512u;
    for (int pass = 0; pass < 4; ++pass) {
        uint32_t shift = (uint32_t)(24 - pass * 8);
        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t g = tid; g < n_complete; g += 256u) {
            uint32_t k = qsa_score_key(sc[g]);
            bool match = (pass == 0) ? true : ((k >> (shift + 8u)) == prefix);
            if (match) {
                atomicAdd(&s_hist[(k >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t cum = 0u;
            uint32_t picked = 0u;
            uint32_t next_r = 1u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = s_hist[bin];
                if (cum + c >= rem) {
                    picked = (uint32_t)bin;
                    next_r = rem - cum;
                    break;
                }
                cum += c;
            }
            s_chosen_bin = picked;
            s_rem_next = next_r;
        }
        __syncthreads();
        prefix = (prefix << 8) | s_chosen_bin;
        rem = s_rem_next;
    }

    uint32_t threshold = prefix;
    uint32_t my_gt_cnt = 0u;
    for (uint32_t g = tid; g < n_complete; g += 256u) {
        if (qsa_score_key(sc[g]) > threshold) my_gt_cnt += 1u;
    }
    for (int off = 16; off > 0; off >>= 1) my_gt_cnt += __shfl_xor_sync(FULL_MASK, my_gt_cnt, off);
    if (lane == 0u) s_warp_gt[warp] = my_gt_cnt;
    __syncthreads();
    if (tid == 0u) {
        uint32_t gt_tot = 0u;
        for (int w = 0; w < 8; ++w) gt_tot += s_warp_gt[w];
        s_cnt_gt = gt_tot;
        s_cnt_eq = 0u;
        s_out_idx = 0u;
    }
    __syncthreads();

    uint32_t eq_budget = (s_cnt_gt < 512u) ? (512u - s_cnt_gt) : 0u;
    uint32_t lane_lt_mask = (1u << lane) - 1u;

    for (uint32_t base = 0u; base < n_complete; base += 256u) {
        uint32_t g = base + tid;
        uint32_t k = (g < n_complete) ? qsa_score_key(sc[g]) : 0u;
        bool is_gt = (g < n_complete) && (k > threshold);
        bool is_eq = (g < n_complete) && (k == threshold);
        bool need_eq_chk = is_eq && (s_cnt_eq < eq_budget);
        if (!__syncthreads_or(is_gt || need_eq_chk)) continue;

        uint32_t eq_mask = __ballot_sync(FULL_MASK, is_eq);
        uint32_t gt_mask = __ballot_sync(FULL_MASK, is_gt);
        if (lane == 0u) {
            s_warp_eq[warp] = __popc(eq_mask);
            s_warp_gt[warp] = __popc(gt_mask);
        }
        __syncthreads();

        uint32_t eq_w_off = 0u;
        for (uint32_t w = 0u; w < warp; ++w) eq_w_off += s_warp_eq[w];
        uint32_t eq_rank = s_cnt_eq + eq_w_off + (uint32_t)__popc(eq_mask & lane_lt_mask);
        bool keep = is_gt || (is_eq && eq_rank < eq_budget);

        uint32_t keep_mask = __ballot_sync(FULL_MASK, keep);
        if (lane == 0u) s_warp_gt[warp] = __popc(keep_mask);
        __syncthreads();

        uint32_t keep_w_off = 0u;
        uint32_t total_keep_chunk = 0u;
        uint32_t total_eq_chunk = 0u;
        for (int w = 0; w < 8; ++w) {
            if ((uint32_t)w < warp) keep_w_off += s_warp_gt[w];
            total_keep_chunk += s_warp_gt[w];
            total_eq_chunk += s_warp_eq[w];
        }
        if (keep) {
            uint32_t out_pos = s_out_idx + keep_w_off + (uint32_t)__popc(keep_mask & lane_lt_mask);
            if (out_pos < 512u) out_sel[out_pos] = g;
        }
        __syncthreads();
        if (tid == 0u) {
            s_out_idx += total_keep_chunk;
            s_cnt_eq += total_eq_chunk;
        }
        __syncthreads();
    }
}

struct QsaSelScratch {
    uint32_t hist0[2048];
    uint32_t hist1[1024];
    uint32_t hist2[1024];
    uint32_t chunk_gt[65];
    uint32_t chunk_eq[65];
    uint32_t bin0;
    uint32_t rem1;
    uint32_t bin1;
    uint32_t rem2;
    uint32_t threshold;
    uint32_t gt_total;
    uint32_t eq_budget;
    uint32_t _pad[7];
};
static_assert(sizeof(QsaSelScratch) == 4240u * 4u, "QsaSelScratch 64B-aligned size mismatch");

__device__ __forceinline__ void qsa_chunk_bounds(
    uint32_t n_complete,
    uint32_t p_idx,
    uint32_t P,
    uint32_t& c_start,
    uint32_t& c_end) {
    uint32_t chunk4 = ((n_complete + P * 4u - 1u) / (P * 4u)) * 4u;
    c_start = p_idx * chunk4;
    c_end = c_start + chunk4;
    if (c_start > n_complete) c_start = n_complete;
    if (c_end > n_complete) c_end = n_complete;
}

__device__ __forceinline__ void qsa_warp_hist_add(uint32_t* s_hist, uint32_t bin, uint32_t lane) {
    uint32_t eq = __match_any_sync(FULL_MASK, bin);
    if (bin != 0xffffffffu) {
        uint32_t leader = (uint32_t)(__ffs(eq) - 1);
        if (lane == leader) atomicAdd(&s_hist[bin], (uint32_t)__popc(eq));
    }
}

__global__ void k_mk_qsa_hist_p0(
    const float* __restrict__ scores,
    QsaSelScratch* __restrict__ ws,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_hist[2048];
    uint32_t r = blockIdx.y;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    const float* sc = scores + (uint64_t)r * score_stride;
    uint32_t c_start, c_end;
    qsa_chunk_bounds(n_complete, blockIdx.x, gridDim.x, c_start, c_end);
    uint32_t span = (c_end > c_start) ? (c_end - c_start) : 0u;
    uint32_t span_aligned = (span + 1023u) & ~1023u;

    for (uint32_t off = 0u; off < span_aligned; off += 1024u) {
        uint32_t g0 = c_start + off + tid * 4u;
        uint32_t b0 = 0xffffffffu, b1 = 0xffffffffu, b2 = 0xffffffffu, b3 = 0xffffffffu;
        if (g0 + 3u < c_end) {
            float4 fv = __ldg(reinterpret_cast<const float4*>(sc + g0));
            b0 = (qsa_score_key(fv.x) >> 20) & 2047u;
            b1 = (qsa_score_key(fv.y) >> 20) & 2047u;
            b2 = (qsa_score_key(fv.z) >> 20) & 2047u;
            b3 = (qsa_score_key(fv.w) >> 20) & 2047u;
        } else {
            if (g0 + 0u < c_end) b0 = (qsa_score_key(sc[g0 + 0u]) >> 20) & 2047u;
            if (g0 + 1u < c_end) b1 = (qsa_score_key(sc[g0 + 1u]) >> 20) & 2047u;
            if (g0 + 2u < c_end) b2 = (qsa_score_key(sc[g0 + 2u]) >> 20) & 2047u;
            if (g0 + 3u < c_end) b3 = (qsa_score_key(sc[g0 + 3u]) >> 20) & 2047u;
        }
        qsa_warp_hist_add(s_hist, b0, lane);
        qsa_warp_hist_add(s_hist, b1, lane);
        qsa_warp_hist_add(s_hist, b2, lane);
        qsa_warp_hist_add(s_hist, b3, lane);
    }
    __syncthreads();

    uint32_t* g_hist = ws[r].hist0;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_hist[i], c);
    }
}

template <int PASS>
__global__ void k_mk_qsa_hist_sub(
    const float* __restrict__ scores,
    QsaSelScratch* __restrict__ ws,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_hist[1024];
    uint32_t r = blockIdx.y;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    #pragma unroll
    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    const uint32_t target = (PASS == 1) ? ws[r].bin0 : ((ws[r].bin0 << 10) | ws[r].bin1);
    const float* sc = scores + (uint64_t)r * score_stride;
    uint32_t c_start, c_end;
    qsa_chunk_bounds(n_complete, blockIdx.x, gridDim.x, c_start, c_end);
    uint32_t span = (c_end > c_start) ? (c_end - c_start) : 0u;
    uint32_t span_aligned = (span + 1023u) & ~1023u;

    auto extract_bin = [&](float v) -> uint32_t {
        uint32_t k = qsa_score_key(v);
        if constexpr (PASS == 1) {
            return ((k >> 20) == target) ? ((k >> 10) & 1023u) : 0xffffffffu;
        } else {
            return ((k >> 10) == target) ? (k & 1023u) : 0xffffffffu;
        }
    };

    for (uint32_t off = 0u; off < span_aligned; off += 1024u) {
        uint32_t g0 = c_start + off + tid * 4u;
        uint32_t b0 = 0xffffffffu, b1 = 0xffffffffu, b2 = 0xffffffffu, b3 = 0xffffffffu;
        if (g0 + 3u < c_end) {
            float4 fv = __ldg(reinterpret_cast<const float4*>(sc + g0));
            b0 = extract_bin(fv.x);
            b1 = extract_bin(fv.y);
            b2 = extract_bin(fv.z);
            b3 = extract_bin(fv.w);
        } else {
            if (g0 + 0u < c_end) b0 = extract_bin(sc[g0 + 0u]);
            if (g0 + 1u < c_end) b1 = extract_bin(sc[g0 + 1u]);
            if (g0 + 2u < c_end) b2 = extract_bin(sc[g0 + 2u]);
            if (g0 + 3u < c_end) b3 = extract_bin(sc[g0 + 3u]);
        }
        qsa_warp_hist_add(s_hist, b0, lane);
        qsa_warp_hist_add(s_hist, b1, lane);
        qsa_warp_hist_add(s_hist, b2, lane);
        qsa_warp_hist_add(s_hist, b3, lane);
    }
    __syncthreads();

    uint32_t* g_hist = (PASS == 1) ? ws[r].hist1 : ws[r].hist2;
    #pragma unroll
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_hist[i], c);
    }
}

template <int PASS, uint32_t NUM_BINS>
__global__ void k_mk_qsa_pick_pass(
    QsaSelScratch* __restrict__ ws,
    MK p,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_warp_tot[8];
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    const uint32_t* hist = (PASS == 0) ? ws[r].hist0 : (PASS == 1) ? ws[r].hist1 : ws[r].hist2;
    uint32_t rem = (PASS == 0) ? 512u : (PASS == 1) ? ws[r].rem1 : ws[r].rem2;
    constexpr uint32_t PER_T = NUM_BINS / 256u;
    uint32_t base = (255u - tid) * PER_T;

    uint32_t my_sum = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < PER_T; ++j) my_sum += hist[base + j];

    uint32_t warp_incl = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(FULL_MASK, warp_incl, off);
        if (lane >= (uint32_t)off) warp_incl += up;
    }
    if (lane == 31u) s_warp_tot[warp] = warp_incl;
    __syncthreads();

    if (warp == 0u) {
        uint32_t wv = (lane < 8u) ? s_warp_tot[lane] : 0u;
        uint32_t wincl = wv;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up_sync(FULL_MASK, wincl, off);
            if (lane >= (uint32_t)off) wincl += up;
        }
        if (lane < 8u) s_warp_tot[lane] = wincl - wv;
    }
    __syncthreads();

    uint32_t cum_before = s_warp_tot[warp] + warp_incl - my_sum;
    if (cum_before < rem && cum_before + my_sum >= rem) {
        uint32_t cum = cum_before;
        uint32_t picked = base;
        uint32_t next_rem = 1u;
        for (int j = (int)PER_T - 1; j >= 0; --j) {
            uint32_t c = hist[base + (uint32_t)j];
            if (cum + c >= rem) {
                picked = base + (uint32_t)j;
                next_rem = rem - cum;
                break;
            }
            cum += c;
        }
        if constexpr (PASS == 0) {
            ws[r].bin0 = picked;
            ws[r].rem1 = next_rem;
        } else if constexpr (PASS == 1) {
            ws[r].bin1 = picked;
            ws[r].rem2 = next_rem;
        } else {
            ws[r].threshold = (ws[r].bin0 << 20) | (ws[r].bin1 << 10) | picked;
            ws[r].eq_budget = next_rem;
            ws[r].gt_total = 512u - next_rem;
        }
    }
}

__global__ void k_mk_qsa_chunk_counts(
    const float* __restrict__ scores,
    QsaSelScratch* __restrict__ ws,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_gt[8], s_eq[8];
    uint32_t r = blockIdx.y;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t thresh = ws[r].threshold;
    const float* sc = scores + (uint64_t)r * score_stride;
    uint32_t c_start, c_end;
    qsa_chunk_bounds(n_complete, blockIdx.x, gridDim.x, c_start, c_end);

    uint32_t my_gt = 0u, my_eq = 0u;
    for (uint32_t g0 = c_start + tid * 4u; g0 < c_end; g0 += 1024u) {
        if (g0 + 3u < c_end) {
            float4 fv = __ldg(reinterpret_cast<const float4*>(sc + g0));
            uint32_t k0 = qsa_score_key(fv.x);
            uint32_t k1 = qsa_score_key(fv.y);
            uint32_t k2 = qsa_score_key(fv.z);
            uint32_t k3 = qsa_score_key(fv.w);
            my_gt += (uint32_t)(k0 > thresh) + (uint32_t)(k1 > thresh) + (uint32_t)(k2 > thresh) + (uint32_t)(k3 > thresh);
            my_eq += (uint32_t)(k0 == thresh) + (uint32_t)(k1 == thresh) + (uint32_t)(k2 == thresh) + (uint32_t)(k3 == thresh);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (g0 + j < c_end) {
                    uint32_t k = qsa_score_key(sc[g0 + j]);
                    my_gt += (uint32_t)(k > thresh);
                    my_eq += (uint32_t)(k == thresh);
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_gt += __shfl_xor_sync(FULL_MASK, my_gt, off);
        my_eq += __shfl_xor_sync(FULL_MASK, my_eq, off);
    }
    if (lane == 0u) {
        s_gt[warp] = my_gt;
        s_eq[warp] = my_eq;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t gt_sum = 0u, eq_sum = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gt_sum += s_gt[w];
            eq_sum += s_eq[w];
        }
        ws[r].chunk_gt[blockIdx.x] = gt_sum;
        ws[r].chunk_eq[blockIdx.x] = eq_sum;
    }
}

__global__ void k_mk_qsa_chunk_prefix(
    QsaSelScratch* __restrict__ ws,
    MK p,
    uint32_t P,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_gt0, s_eq0;
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t gt_val = (tid < P) ? ws[r].chunk_gt[tid] : 0u;
    uint32_t eq_val = (tid < P) ? ws[r].chunk_eq[tid] : 0u;
    uint32_t gt_incl = gt_val;
    uint32_t eq_incl = eq_val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t ug = __shfl_up_sync(FULL_MASK, gt_incl, off);
        uint32_t ue = __shfl_up_sync(FULL_MASK, eq_incl, off);
        if (lane >= (uint32_t)off) {
            gt_incl += ug;
            eq_incl += ue;
        }
    }
    if (tid == 31u) {
        s_gt0 = gt_incl;
        s_eq0 = eq_incl;
    }
    __syncthreads();

    uint32_t w_gt = (tid >= 32u) ? s_gt0 : 0u;
    uint32_t w_eq = (tid >= 32u) ? s_eq0 : 0u;
    uint32_t gt_tot = w_gt + gt_incl;
    uint32_t eq_tot = w_eq + eq_incl;
    if (tid < P) {
        ws[r].chunk_gt[tid] = gt_tot - gt_val;
        ws[r].chunk_eq[tid] = eq_tot - eq_val;
    }
    if (tid == P - 1u) {
        ws[r].chunk_gt[P] = gt_tot;
        ws[r].chunk_eq[P] = eq_tot;
    }
}

__global__ void k_mk_qsa_chunk_emit(
    const float* __restrict__ scores,
    const QsaSelScratch* __restrict__ ws,
    uint32_t* __restrict__ sel,
    MK p,
    uint32_t score_stride,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ uint32_t s_wgt[8], s_weq[8];
    uint32_t r = blockIdx.y;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    if (n_complete <= 512u) return;

    uint32_t p_idx = blockIdx.x;
    uint32_t gt_off = ws[r].chunk_gt[p_idx];
    uint32_t gt_cnt = ws[r].chunk_gt[p_idx + 1u] - gt_off;
    uint32_t eq_off = ws[r].chunk_eq[p_idx];
    uint32_t eq_cnt = ws[r].chunk_eq[p_idx + 1u] - eq_off;
    uint32_t eq_budget = ws[r].eq_budget;
    uint32_t gt_total = ws[r].gt_total;
    if (gt_cnt == 0u && (eq_cnt == 0u || eq_off >= eq_budget)) return;

    uint32_t thresh = ws[r].threshold;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lane_lt_mask = (1u << lane) - 1u;

    const float* sc = scores + (uint64_t)r * score_stride;
    uint32_t* out_sel = sel + (uint64_t)r * 512u;
    uint32_t c_start, c_end;
    qsa_chunk_bounds(n_complete, p_idx, gridDim.x, c_start, c_end);

    uint32_t cur_gt = gt_off;
    uint32_t cur_eq = eq_off;
    for (uint32_t base = c_start; base < c_end; base += 256u) {
        uint32_t g = base + tid;
        bool in_rng = (g < c_end);
        uint32_t k = in_rng ? qsa_score_key(sc[g]) : 0u;
        bool is_gt = in_rng && (k > thresh);
        bool is_eq = in_rng && (k == thresh) && (cur_eq < eq_budget);
        if (!__syncthreads_or(is_gt || is_eq)) continue;

        uint32_t gt_mask = __ballot_sync(FULL_MASK, is_gt);
        uint32_t eq_mask = __ballot_sync(FULL_MASK, is_eq);
        if (lane == 0u) {
            s_wgt[warp] = (uint32_t)__popc(gt_mask);
            s_weq[warp] = (uint32_t)__popc(eq_mask);
        }
        __syncthreads();

        uint32_t wgt_off = 0u, weq_off = 0u, step_gt = 0u, step_eq = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) {
                wgt_off += s_wgt[w];
                weq_off += s_weq[w];
            }
            step_gt += s_wgt[w];
            step_eq += s_weq[w];
        }
        if (is_gt) {
            uint32_t dst = cur_gt + wgt_off + (uint32_t)__popc(gt_mask & lane_lt_mask);
            if (dst < 512u) out_sel[dst] = g;
        } else if (is_eq) {
            uint32_t eq_rank = cur_eq + weq_off + (uint32_t)__popc(eq_mask & lane_lt_mask);
            if (eq_rank < eq_budget) {
                uint32_t dst = gt_total + eq_rank;
                if (dst < 512u) out_sel[dst] = g;
            }
        }
        cur_gt += step_gt;
        cur_eq += step_eq;
        __syncthreads();
    }
}

template <uint32_t SPLITS, uint32_t KV_DTYPE>
__global__ void k_mk_qsa_attn_splitk(
    float* __restrict__ arena,
    const uint8_t* __restrict__ K_raw,
    const uint8_t* __restrict__ V_raw,
    const uint32_t* __restrict__ sel,
    float* __restrict__ part,
    MK p,
    uint32_t num_slots,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    __shared__ __align__(16) float s_k[8][256], s_v[8][256];
    pdl_wait();
    uint32_t kvh = blockIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t s = blockIdx.z;
    if (r >= p.rows || kvh >= p.kv_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t num_warps = blockDim.x >> 5;
    uint32_t gqa = p.heads / p.kv_heads;
    uint32_t h = kvh * gqa + warp;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint32_t pos_r = (d_slot_pos != nullptr) ? d_slot_pos[r] : (resolve_pos(p.pos, d_pos) + row);
    uint32_t n_complete = (pos_r + 1u) >> 2;
    bool sparse = (n_complete > 512u);
    uint32_t total_cells = sparse ? (2048u + ((pos_r + 1u) & 3u)) : (pos_r + 1u);
    uint32_t start = (!sparse && p.window && total_cells > p.window) ? (total_cells - p.window) : 0u;
    uint32_t len = (total_cells > start) ? (total_cells - start) : 0u;
    uint32_t t0 = start + (uint32_t)(((uint64_t)len * s) / SPLITS);
    uint32_t t1 = start + (uint32_t)(((uint64_t)len * (s + 1u)) / SPLITS);
    uint32_t E = (p.dim + 31u) >> 5;

    const uint32_t* sel_r = sparse ? (sel + (uint64_t)r * 512u) : nullptr;
    auto map_cell = [&](uint32_t idx) -> uint32_t {
        if (!sparse) return idx;
        if (idx < 2048u) return (sel_r[idx >> 2] << 2) | (idx & 3u);
        return (n_complete << 2) + (idx - 2048u);
    };

    float q[8], o[8];
    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        uint32_t d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? (p.scale * qp[d]) : 0.0f;
        o[e] = 0.0f;
    }

    const float* K_f = reinterpret_cast<const float*>(K_raw);
    const float* V_f = reinterpret_cast<const float*>(V_raw);
    const uint16_t* K_bf16 = reinterpret_cast<const uint16_t*>(K_raw);
    const uint16_t* V_bf16 = reinterpret_cast<const uint16_t*>(V_raw);
    uint64_t q_bytes_total = (uint64_t)num_slots * p.capacity * (uint64_t)p.kv_heads * p.dim;
    const float* K_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(K_raw + q_bytes_total) : nullptr;
    const float* V_s = (KV_DTYPE == 2u) ? reinterpret_cast<const float*>(V_raw + q_bytes_total) : nullptr;
    const uint8_t* K_s4 = (KV_DTYPE == 3u) ? (K_raw + (q_bytes_total >> 1)) : nullptr;
    const uint8_t* V_s4 = (KV_DTYPE == 3u) ? (V_raw + (q_bytes_total >> 1)) : nullptr;
    uint64_t slot_off = (uint64_t)slot_id * p.capacity;
    uint64_t kv_row_stride = (uint64_t)p.kv_heads * p.dim;

    float m = -INFINITY, l = 0.0f;
    for (uint32_t t_base = t0; t_base < t1; t_base += 8u) {
        uint32_t cnt = min(8u, t1 - t_base);

        if constexpr (KV_DTYPE == 0u) {
            uint32_t d4 = p.dim >> 2;
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t pt = map_cell(t_base + k);
                uint64_t kv_t = slot_off + (uint64_t)((pt < p.capacity) ? pt : (pt % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                for (uint32_t j = lane; j < d4; j += 32u) {
                    *reinterpret_cast<float4*>(&s_k[k][j * 4u]) = __ldg(reinterpret_cast<const float4*>(K_f + base + j * 4u));
                    *reinterpret_cast<float4*>(&s_v[k][j * 4u]) = __ldg(reinterpret_cast<const float4*>(V_f + base + j * 4u));
                }
            }
        } else if constexpr (KV_DTYPE == 1u) {
            uint32_t d8 = p.dim >> 3;
            auto unpack_bf16 = [](uint4 raw, float* dst) {
                *reinterpret_cast<float4*>(dst + 0) = make_float4(
                    mk_bf16_u16_to_f32((uint16_t)(raw.x & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.x >> 16)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.y & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.y >> 16)));
                *reinterpret_cast<float4*>(dst + 4) = make_float4(
                    mk_bf16_u16_to_f32((uint16_t)(raw.z & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.z >> 16)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.w & 0xffffu)),
                    mk_bf16_u16_to_f32((uint16_t)(raw.w >> 16)));
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t pt = map_cell(t_base + k);
                uint64_t kv_t = slot_off + (uint64_t)((pt < p.capacity) ? pt : (pt % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                for (uint32_t j = lane; j < d8; j += 32u) {
                    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(K_bf16 + base + j * 8u)), &s_k[k][j * 8u]);
                    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(V_bf16 + base + j * 8u)), &s_v[k][j * 8u]);
                }
            }
        } else if constexpr (KV_DTYPE == 2u) {
            uint32_t d16 = p.dim >> 4;
            uint32_t half_lane = lane & 15u;
            uint32_t is_v = lane >> 4;
            auto unpack_fp8 = [](uint4 raw, float sc, float* dst) {
                uint32_t words[4] = { raw.x, raw.y, raw.z, raw.w };
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 a = decode_fp8x2_fast((uint16_t)(words[u] & 0xffffu));
                    float2 b = decode_fp8x2_fast((uint16_t)(words[u] >> 16));
                    *reinterpret_cast<float4*>(dst + u * 4) = make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
                }
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t pt = map_cell(t_base + k);
                uint64_t kv_t = slot_off + (uint64_t)((pt < p.capacity) ? pt : (pt % p.capacity));
                uint64_t base = kv_t * kv_row_stride + (uint64_t)kvh * p.dim;
                uint64_t scale_idx = kv_t * p.kv_heads + kvh;
                if (d16 <= 16u) {
                    if (half_lane < d16) {
                        const uint8_t* src_q = is_v ? (V_raw + base) : (K_raw + base);
                        float sc = __ldg(is_v ? (V_s + scale_idx) : (K_s + scale_idx));
                        float* dst_s = is_v ? &s_v[k][0] : &s_k[k][0];
                        unpack_fp8(__ldg(reinterpret_cast<const uint4*>(src_q + half_lane * 16u)), sc, dst_s + half_lane * 16u);
                    }
                } else {
                    float ks = __ldg(K_s + scale_idx);
                    float vs = __ldg(V_s + scale_idx);
                    for (uint32_t j = lane; j < d16; j += 32u) {
                        unpack_fp8(__ldg(reinterpret_cast<const uint4*>(K_raw + base + j * 16u)), ks, &s_k[k][j * 16u]);
                        unpack_fp8(__ldg(reinterpret_cast<const uint4*>(V_raw + base + j * 16u)), vs, &s_v[k][j * 16u]);
                    }
                }
            }
        } else {
            uint32_t num_blks = p.dim >> 4;
            uint32_t half_lane = lane & 15u;
            uint32_t is_v = lane >> 4;
            uint64_t kv4_row_stride = (uint64_t)p.kv_heads * (p.dim >> 1);
            uint64_t sc4_row_stride = (uint64_t)p.kv_heads * num_blks;
            auto unpack_nvfp4 = [](uint2 raw, uint8_t sc_u8, float* dst) {
                float sc = decode_fp8_fast(sc_u8);
                uint32_t words[2] = { raw.x, raw.y };
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    uint32_t wd = words[w];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 f2 = decode_fp4x2_fast((uint8_t)((wd >> (u * 8)) & 0xffu));
                        dst[w * 8 + u * 2 + 0] = f2.x * sc;
                        dst[w * 8 + u * 2 + 1] = f2.y * sc;
                    }
                }
            };
            for (uint32_t k = warp; k < cnt; k += num_warps) {
                uint32_t pt = map_cell(t_base + k);
                uint64_t kv_t = slot_off + (uint64_t)((pt < p.capacity) ? pt : (pt % p.capacity));
                if (half_lane < num_blks) {
                    uint64_t q_off = kv_t * kv4_row_stride + (uint64_t)kvh * (p.dim >> 1) + (uint64_t)half_lane * 8u;
                    uint64_t s_off = kv_t * sc4_row_stride + (uint64_t)kvh * num_blks + half_lane;
                    uint2 raw = __ldg(reinterpret_cast<const uint2*>((is_v ? V_raw : K_raw) + q_off));
                    uint8_t sc_u8 = __ldg((is_v ? V_s4 : K_s4) + s_off);
                    unpack_nvfp4(raw, sc_u8, (is_v ? &s_v[k][0] : &s_k[k][0]) + half_lane * 16u);
                }
            }
        }
        __syncthreads();

        if (cnt == 8u) {
            float dots[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) dots[k] = 0.0f;
            if (p.dim == 256u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    uint32_t d = lane + 32u * e;
                    float qv = q[e];
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) dots[k] = fmaf(qv, s_k[k][d], dots[k]);
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (e < E) {
                        uint32_t d = lane + 32u * e;
                        if (d < p.dim) {
                            float qv = q[e];
                            #pragma unroll
                            for (uint32_t k = 0u; k < 8u; ++k) dots[k] = fmaf(qv, s_k[k][d], dots[k]);
                        }
                    }
                }
            }
            float m_tile = -INFINITY;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                dots[k] = warp_sum(dots[k]);
                m_tile = fmaxf(m_tile, dots[k]);
            }
            float nm = fmaxf(m, m_tile);
            float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
            float my_d = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) if (lane == k) my_d = dots[k];
            float my_pk = (lane < 8u) ? expf(my_d - nm) : 0.0f;
            float l_tile = 0.0f;
            float w_k[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                float pk = __shfl_sync(0xffffffffu, my_pk, k);
                w_k[k] = pk;
                l_tile += pk;
            }
            m = nm;
            l = l * f + l_tile;
            if (p.dim == 256u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    uint32_t d = lane + 32u * e;
                    float acc_v = o[e] * f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) acc_v = fmaf(w_k[k], s_v[k][d], acc_v);
                    o[e] = acc_v;
                }
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (e < E) {
                        uint32_t d = lane + 32u * e;
                        if (d < p.dim) {
                            float acc_v = o[e] * f;
                            #pragma unroll
                            for (uint32_t k = 0u; k < 8u; ++k) acc_v = fmaf(w_k[k], s_v[k][d], acc_v);
                            o[e] = acc_v;
                        }
                    }
                }
            }
        } else {
            for (uint32_t k = 0u; k < cnt; ++k) {
                float dot = 0.0f;
                for (uint32_t e = 0u; e < E; ++e) {
                    uint32_t d = lane + 32u * e;
                    if (d < p.dim) dot = fmaf(q[e], s_k[k][d], dot);
                }
                dot = warp_sum(dot);
                float nm = fmaxf(m, dot);
                float f = (m == -INFINITY) ? 0.0f : expf(m - nm);
                float es = expf(dot - nm);
                m = nm;
                l = l * f + es;
                for (uint32_t e = 0u; e < E; ++e) {
                    uint32_t d = lane + 32u * e;
                    if (d < p.dim) o[e] = o[e] * f + es * s_v[k][d];
                }
            }
        }
        if (t_base + 8u < t1) __syncthreads();
    }

    if constexpr (SPLITS == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* out_p = arena + p.y + (uint64_t)row * p.ys + (uint64_t)h * p.dim;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) out_p[d] = o[e] * inv_l;
        }
    } else {
        uint64_t p_off = ((uint64_t)((uint64_t)r * p.heads + h) * SPLITS + s) * (p.dim + 2u);
        if (lane == 0u) {
            part[p_off + 0u] = m;
            part[p_off + 1u] = l;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) part[p_off + 2u + d] = o[e];
        }
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

// ---- Relative Attention (Fallback + Vectorized 8-Warp + Deterministic Split-K for dim == 128) ----

__global__ void k_mk_relative_attention(float* arena, const float* K, const float* V, MK p, const uint32_t* __restrict__ d_pos) {
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t first = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    uint32_t E = (p.dim + 31u) >> 5;
    float q[8], acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.dim;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        q[e] = (d < p.dim) ? qp[d] : 0.0f;
    }
    float maximum = arena[p.s + (uint64_t)row * p.every + h];
    float denominator = 1.0f;
    uint32_t slot = first % p.capacity;
    uint32_t kv_stride = p.kv_heads * p.dim;
    for (uint32_t t = first; t <= position; ++t) {
        uint64_t base = (uint64_t)slot * kv_stride + (uint64_t)kvh * p.dim;
        if (++slot == p.capacity) slot = 0u;
        float dot = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) dot = fmaf(q[e], K[base + d], dot);
        }
        dot = warp_sum(dot);
        uint32_t distance = position - t;
        float rel = (distance < p.m) ? arena[p.z + (uint64_t)row * p.zs + (uint64_t)h * p.m + distance] : 0.0f;
        float score = dot * p.scale + rel;
        float next_maximum = fmaxf(maximum, score);
        float old_w = expf(maximum - next_maximum);
        float key_w = expf(score - next_maximum);
        denominator = denominator * old_w + key_w;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t d = lane + 32u * e;
            if (d < p.dim) acc[e] = acc[e] * old_w + key_w * V[base + d];
        }
        maximum = next_maximum;
    }
    float inv_d = 1.0f / denominator;
    float* out = arena + p.y + (uint64_t)row * p.ys + (uint64_t)h * p.dim;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) out[d] = acc[e] * inv_d;
    }
}

__host__ __device__ __forceinline__ uint32_t rel_attn_splits(uint32_t vis) {
    if (vis < 256u) return 1u;
    uint32_t s = (vis + 63u) >> 6;
    return s > 16u ? 16u : s;
}

__global__ void k_mk_rel_attn_256(
    float* arena, const float* __restrict__ K, const float* __restrict__ V, MK p, const uint32_t* __restrict__ d_pos) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float4 s_o[8][32];

    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t first = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    uint32_t kv_stride4 = (p.kv_heads * 128u) >> 2;
    uint32_t kvh_off4 = kvh * 32u + lane;

    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * 128u;
    float4 q = (((uintptr_t)qp) & 15ull) == 0ull
        ? reinterpret_cast<const float4*>(qp)[lane]
        : make_float4(qp[lane * 4u + 0u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u]);

    const float* rel_base = arena + p.z + (uint64_t)row * p.zs + (uint64_t)h * p.m;
    const float4* K4 = reinterpret_cast<const float4*>(K);
    const float4* V4 = reinterpret_cast<const float4*>(V);

    float m = -INFINITY;
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t t = first + warp; t <= position; t += 8u) {
        uint32_t slot = t % p.capacity;
        uint64_t idx4 = (uint64_t)slot * kv_stride4 + kvh_off4;
        float4 kv = K4[idx4];
        float4 vv = V4[idx4];
        float dot = q.x * kv.x + q.y * kv.y + q.z * kv.z + q.w * kv.w;
        dot = warp_sum(dot);
        uint32_t distance = position - t;
        float rel = (distance < p.m) ? rel_base[distance] : 0.0f;
        float score = dot * p.scale + rel;
        float nm = fmaxf(m, score);
        float old_w = (l == 0.0f) ? 0.0f : expf(m - nm);
        float key_w = expf(score - nm);
        l = l * old_w + key_w;
        o.x = o.x * old_w + key_w * vv.x;
        o.y = o.y * old_w + key_w * vv.y;
        o.z = o.z * old_w + key_w * vv.z;
        o.w = o.w * old_w + key_w * vv.w;
        m = nm;
    }

    if (lane == 0u) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    s_o[warp][lane] = o;
    __syncthreads();

    if (warp != 0u) return;
    float Mb = -INFINITY;
    float denomb = 0.0f;
    float4 accb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float mw = s_m[w];
            float nm = fmaxf(Mb, mw);
            float sc_prev = (denomb == 0.0f) ? 0.0f : expf(Mb - nm);
            float sc_w = expf(mw - nm);
            float4 ow = s_o[w][lane];
            denomb = denomb * sc_prev + lw * sc_w;
            accb.x = accb.x * sc_prev + sc_w * ow.x;
            accb.y = accb.y * sc_prev + sc_w * ow.y;
            accb.z = accb.z * sc_prev + sc_w * ow.z;
            accb.w = accb.w * sc_prev + sc_w * ow.w;
            Mb = nm;
        }
    }
    float M = arena[p.s + (uint64_t)row * p.every + h];
    float denom = 1.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (denomb > 0.0f) {
        float nm = fmaxf(M, Mb);
        float sc_prev = expf(M - nm);
        float sc_b = expf(Mb - nm);
        denom = denom * sc_prev + denomb * sc_b;
        acc.x = accb.x * sc_b;
        acc.y = accb.y * sc_b;
        acc.z = accb.z * sc_b;
        acc.w = accb.w * sc_b;
    }
    float inv_d = 1.0f / denom;
    float* out = arena + p.y + (uint64_t)row * p.ys + (uint64_t)h * 128u;
    if ((((uintptr_t)out) & 15ull) == 0ull) {
        reinterpret_cast<float4*>(out)[lane] = make_float4(acc.x * inv_d, acc.y * inv_d, acc.z * inv_d, acc.w * inv_d);
    } else {
        out[lane * 4u + 0u] = acc.x * inv_d;
        out[lane * 4u + 1u] = acc.y * inv_d;
        out[lane * 4u + 2u] = acc.z * inv_d;
        out[lane * 4u + 3u] = acc.w * inv_d;
    }
}

__global__ void k_mk_rel_attn_splitk(
    const float* arena, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ parts, MK p, uint32_t max_S, const uint32_t* __restrict__ d_pos) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float4 s_o[8][32];

    uint32_t rh = blockIdx.x / max_S;
    uint32_t s = blockIdx.x % max_S;
    uint32_t r = rh / p.heads;
    uint32_t h = rh % p.heads;
    if (r >= p.rows) return;

    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t first = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    uint32_t my_vis = position - first + 1u;
    uint32_t my_S = rel_attn_splits(my_vis);
    if (s >= my_S) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t chunk = (my_vis + my_S - 1u) / my_S;
    uint32_t t0 = first + s * chunk;
    uint32_t t1 = position + 1u;
    if (t0 + chunk < t1) t1 = t0 + chunk;

    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t kv_stride4 = (p.kv_heads * 128u) >> 2;
    uint32_t kvh_off4 = kvh * 32u + lane;

    const float* qp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * 128u;
    float4 q = (((uintptr_t)qp) & 15ull) == 0ull
        ? reinterpret_cast<const float4*>(qp)[lane]
        : make_float4(qp[lane * 4u + 0u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u]);

    const float* rel_base = arena + p.z + (uint64_t)row * p.zs + (uint64_t)h * p.m;
    const float4* K4 = reinterpret_cast<const float4*>(K);
    const float4* V4 = reinterpret_cast<const float4*>(V);

    float m = -INFINITY;
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t t = t0 + warp; t < t1; t += 8u) {
        uint32_t slot = t % p.capacity;
        uint64_t idx4 = (uint64_t)slot * kv_stride4 + kvh_off4;
        float4 kv = K4[idx4];
        float4 vv = V4[idx4];
        float dot = q.x * kv.x + q.y * kv.y + q.z * kv.z + q.w * kv.w;
        dot = warp_sum(dot);
        uint32_t distance = position - t;
        float rel = (distance < p.m) ? rel_base[distance] : 0.0f;
        float score = dot * p.scale + rel;
        float nm = fmaxf(m, score);
        float old_w = (l == 0.0f) ? 0.0f : expf(m - nm);
        float key_w = expf(score - nm);
        l = l * old_w + key_w;
        o.x = o.x * old_w + key_w * vv.x;
        o.y = o.y * old_w + key_w * vv.y;
        o.z = o.z * old_w + key_w * vv.z;
        o.w = o.w * old_w + key_w * vv.w;
        m = nm;
    }

    if (lane == 0u) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    s_o[warp][lane] = o;
    __syncthreads();

    if (warp != 0u) return;
    float M = -INFINITY;
    float denom = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float mw = s_m[w];
            float nm = fmaxf(M, mw);
            float sc_prev = (denom == 0.0f) ? 0.0f : expf(M - nm);
            float sc_w = expf(mw - nm);
            float4 ow = s_o[w][lane];
            denom = denom * sc_prev + lw * sc_w;
            acc.x = acc.x * sc_prev + sc_w * ow.x;
            acc.y = acc.y * sc_prev + sc_w * ow.y;
            acc.z = acc.z * sc_prev + sc_w * ow.z;
            acc.w = acc.w * sc_prev + sc_w * ow.w;
            M = nm;
        }
    }
    float* dst = parts + ((uint64_t)rh * max_S + s) * 130ull;
    if (lane == 0u) {
        dst[0] = M;
        dst[1] = denom;
    }
    dst[2 + lane * 4u + 0u] = acc.x;
    dst[2 + lane * 4u + 1u] = acc.y;
    dst[2 + lane * 4u + 2u] = acc.z;
    dst[2 + lane * 4u + 3u] = acc.w;
}

__global__ void k_mk_rel_attn_merge(
    float* arena, const float* __restrict__ parts, MK p, uint32_t max_S, const uint32_t* __restrict__ d_pos) {
    uint32_t rh = blockIdx.x;
    uint32_t r = rh / p.heads;
    uint32_t h = rh % p.heads;
    if (r >= p.rows) return;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;
    uint32_t first = (p.window && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    uint32_t my_S = rel_attn_splits(position - first + 1u);

    float M = arena[p.s + (uint64_t)row * p.every + h];
    float denom = 1.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const float* base = parts + ((uint64_t)rh * max_S) * 130ull;
    for (uint32_t s = 0u; s < my_S; ++s) {
        const float* src = base + (uint64_t)s * 130ull;
        float ls = src[1];
        if (ls > 0.0f) {
            float ms = src[0];
            float nm = fmaxf(M, ms);
            float sc_prev = expf(M - nm);
            float sc_s = expf(ms - nm);
            denom = denom * sc_prev + ls * sc_s;
            acc.x = acc.x * sc_prev + sc_s * src[2 + lane * 4u + 0u];
            acc.y = acc.y * sc_prev + sc_s * src[2 + lane * 4u + 1u];
            acc.z = acc.z * sc_prev + sc_s * src[2 + lane * 4u + 2u];
            acc.w = acc.w * sc_prev + sc_s * src[2 + lane * 4u + 3u];
            M = nm;
        }
    }
    float inv_d = 1.0f / denom;
    float* out = arena + p.y + (uint64_t)row * p.ys + (uint64_t)h * 128u;
    if ((((uintptr_t)out) & 15ull) == 0ull) {
        reinterpret_cast<float4*>(out)[lane] = make_float4(acc.x * inv_d, acc.y * inv_d, acc.z * inv_d, acc.w * inv_d);
    } else {
        out[lane * 4u + 0u] = acc.x * inv_d;
        out[lane * 4u + 1u] = acc.y * inv_d;
        out[lane * 4u + 2u] = acc.z * inv_d;
        out[lane * 4u + 3u] = acc.w * inv_d;
    }
}

__global__ void k_mk_l2_clip(float* arena, const uint8_t* scale, MK p) {
    __shared__ float partial[8];
    __shared__ float factor_s;
    uint32_t r = blockIdx.x / p.heads;
    uint32_t h = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint32_t row = p.row0 + r;
    const float* x = arena + p.x + (uint64_t)row * p.xs + (uint64_t)h * p.n;
    float sum = 0.0f;
    for (uint32_t d = tid; d < p.n; d += 256u) {
        float val = x[d];
        if (p.flags & MK_HAS_WEIGHT) val *= mk_load(scale, p.w, p.dtype, (uint64_t)h * p.n + d);
        sum += val * val;
    }
    sum = warp_sum(sum);
    if (lane == 0u) partial[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float tot = warp_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) factor_s = fminf(p.eps / (sqrtf(tot) + 1e-6f), 1.0f);
    }
    __syncthreads();
    float factor = factor_s;
    float* out = arena + p.z + (uint64_t)row * p.zs + (uint64_t)h * p.n;
    for (uint32_t d = tid; d < p.n; d += 256u) {
        float val = x[d];
        if (p.flags & MK_HAS_WEIGHT) val *= mk_load(scale, p.w, p.dtype, (uint64_t)h * p.n + d);
        float res = val * factor;
        out[d] = (p.flags & MK_ROUND_OUT) ? mk_bf16(res) : res;
    }
}

__global__ void k_mk_route_topk(float* arena, const uint8_t* correction, MK p) {
    uint32_t warp_id = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (warp_id >= p.rows) {
        if (lane == 0u) pdl_trigger();
        return;
    }
    float corr[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t expert = lane + 32u * i;
        corr[i] = (expert < p.n) ? mk_load(correction, p.s, 0u, expert) : 0.0f;
    }
    pdl_wait();
    uint32_t row = p.row0 + warp_id;
    float score[4], biased[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t expert = lane + 32u * i;
        float raw = (expert < p.n) ? mk_sigmoid(arena[p.x + (uint64_t)row * p.xs + expert]) : 0.0f;
        score[i] = raw;
        biased[i] = (expert < p.n) ? (raw + corr[i]) : -INFINITY;
    }
    uint32_t my_winner = 0u;
    float my_chosen = 0.0f;
    for (uint32_t k = 0u; k < p.m; ++k) {
        float best = -INFINITY;
        uint32_t best_expert = p.n;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t expert = lane + 32u * i;
            if (expert < p.n && (biased[i] > best || (biased[i] == best && expert < best_expert))) {
                best = biased[i];
                best_expert = expert;
            }
        }
        uint64_t key = ((uint64_t)float_to_ordered_u32(best) << 32) | (uint64_t)(0xffffffffu - best_expert);
        uint64_t top_key = warp_max_u64(key);
        uint32_t winner = 0xffffffffu - (uint32_t)(top_key & 0xffffffffull);
        float sel_s = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t expert = lane + 32u * i;
            if (expert == winner) {
                sel_s = score[i];
                biased[i] = -INFINITY;
            }
        }
        float ch = __shfl_sync(FULL_MASK, sel_s, winner & 31u);
        if (lane == k) {
            my_winner = winner;
            my_chosen = ch;
        }
    }
    float total = 0.0f;
    for (uint32_t k = 0u; k < p.m; ++k) total += __shfl_sync(FULL_MASK, my_chosen, k);
    float inv = 1.0f / (total + p.eps) * p.scale;
    if (lane < p.m) {
        arena[p.y + (uint64_t)row * p.ys + lane] = (float)my_winner;
        arena[p.y + (uint64_t)row * p.ys + p.m + lane] = my_chosen * inv;
    }
    __syncwarp();
    if (lane == 0u) pdl_trigger();
}


// ---- Wave C2 Zero-Serialization K-Tiled SMEM MoE (Bit-Exact T=1, T=2..8, Prefill) ----

struct MoETile {
    uint32_t expert;
    uint32_t start;
    uint32_t count;
    uint32_t pad;
};

__device__ __forceinline__ void moe_load_nvfp4_g16(
    const uint8_t* __restrict__ w, uint64_t w_off, uint64_t row_idx, uint32_t k,
    uint32_t g, uint32_t& w0, uint32_t& w1) {
    uint64_t off = w_off + row_idx * (uint64_t)(k >> 1) + ((uint64_t)g << 3);
    const uint8_t* ptr = w + off;
    if ((((uintptr_t)ptr) & 7ull) == 0ull) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
        w0 = u.x;
        w1 = u.y;
    } else if ((((uintptr_t)ptr) & 3ull) == 0ull) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
        w0 = __ldg(p32);
        w1 = __ldg(p32 + 1);
    } else {
        w0 = (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8) | ((uint32_t)ptr[2] << 16) | ((uint32_t)ptr[3] << 24);
        w1 = (uint32_t)ptr[4] | ((uint32_t)ptr[5] << 8) | ((uint32_t)ptr[6] << 16) | ((uint32_t)ptr[7] << 24);
    }
}

__device__ __forceinline__ void moe_load_mxfp8_g16(
    const uint8_t* __restrict__ w, uint64_t w_off, uint64_t row_idx, uint32_t k,
    uint32_t hg, uint4& wu) {
    uint64_t off = w_off + row_idx * (uint64_t)k + ((uint64_t)hg << 4);
    const uint8_t* ptr = w + off;
    if ((((uintptr_t)ptr) & 15ull) == 0ull) {
        wu = __ldg(reinterpret_cast<const uint4*>(ptr));
    } else if ((((uintptr_t)ptr) & 3ull) == 0ull) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
        wu = make_uint4(__ldg(p32), __ldg(p32 + 1), __ldg(p32 + 2), __ldg(p32 + 3));
    } else {
        wu.x = (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8) | ((uint32_t)ptr[2] << 16) | ((uint32_t)ptr[3] << 24);
        wu.y = (uint32_t)ptr[4] | ((uint32_t)ptr[5] << 8) | ((uint32_t)ptr[6] << 16) | ((uint32_t)ptr[7] << 24);
        wu.z = (uint32_t)ptr[8] | ((uint32_t)ptr[9] << 8) | ((uint32_t)ptr[10] << 16) | ((uint32_t)ptr[11] << 24);
        wu.w = (uint32_t)ptr[12] | ((uint32_t)ptr[13] << 8) | ((uint32_t)ptr[14] << 16) | ((uint32_t)ptr[15] << 24);
    }
}

__device__ __forceinline__ void moe_load_nvfp4_g16_fast(
    const uint8_t* __restrict__ w_row, uint32_t g, bool aligned8,
    uint32_t& w0, uint32_t& w1) {
    const uint8_t* ptr = w_row + ((uint64_t)g << 3);
    if (aligned8) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
        w0 = u.x;
        w1 = u.y;
    } else if ((((uintptr_t)ptr) & 3ull) == 0ull) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
        w0 = __ldg(p32);
        w1 = __ldg(p32 + 1);
    } else {
        w0 = (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8) | ((uint32_t)ptr[2] << 16) | ((uint32_t)ptr[3] << 24);
        w1 = (uint32_t)ptr[4] | ((uint32_t)ptr[5] << 8) | ((uint32_t)ptr[6] << 16) | ((uint32_t)ptr[7] << 24);
    }
}

__device__ __forceinline__ void moe_load_mxfp8_g16_fast(
    const uint8_t* __restrict__ w_row, uint32_t hg, bool aligned16,
    uint4& wu) {
    const uint8_t* ptr = w_row + ((uint64_t)hg << 4);
    if (aligned16) {
        wu = __ldg(reinterpret_cast<const uint4*>(ptr));
    } else if ((((uintptr_t)ptr) & 3ull) == 0ull) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
        wu = make_uint4(__ldg(p32), __ldg(p32 + 1), __ldg(p32 + 2), __ldg(p32 + 3));
    } else {
        wu.x = (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8) | ((uint32_t)ptr[2] << 16) | ((uint32_t)ptr[3] << 24);
        wu.y = (uint32_t)ptr[4] | ((uint32_t)ptr[5] << 8) | ((uint32_t)ptr[6] << 16) | ((uint32_t)ptr[7] << 24);
        wu.z = (uint32_t)ptr[8] | ((uint32_t)ptr[9] << 8) | ((uint32_t)ptr[10] << 16) | ((uint32_t)ptr[11] << 24);
        wu.w = (uint32_t)ptr[12] | ((uint32_t)ptr[13] << 8) | ((uint32_t)ptr[14] << 16) | ((uint32_t)ptr[15] << 24);
    }
}

__device__ __forceinline__ float4 moe_load_x4(const float* xp, uint32_t j, bool x16) {
    if (x16) return __ldg(reinterpret_cast<const float4*>(xp + j));
    return make_float4(xp[j], xp[j + 1u], xp[j + 2u], xp[j + 3u]);
}

__device__ __forceinline__ float moe_dot4_w(float4 xv, float2 w01, float2 w23, float s) {
    s = fmaf(xv.x, w01.x, s);
    s = fmaf(xv.y, w01.y, s);
    s = fmaf(xv.z, w23.x, s);
    s = fmaf(xv.w, w23.y, s);
    return s;
}

__device__ __forceinline__ void moe_decode_fp4_chunk(
    uint32_t gw16, uint32_t uw16,
    float2& g01, float2& g23, float2& u01, float2& u23) {
    g01 = decode_fp4x2_fast((uint8_t)(gw16 & 0xffu));
    g23 = decode_fp4x2_fast((uint8_t)(gw16 >> 8));
    u01 = decode_fp4x2_fast((uint8_t)(uw16 & 0xffu));
    u23 = decode_fp4x2_fast((uint8_t)(uw16 >> 8));
}

__device__ __forceinline__ void moe_decode_fp4_1(uint32_t w16, float2& w01, float2& w23) {
    w01 = decode_fp4x2_fast((uint8_t)(w16 & 0xffu));
    w23 = decode_fp4x2_fast((uint8_t)(w16 >> 8));
}

__device__ __forceinline__ void moe_decode_fp8_chunk(
    uint32_t gw32, uint32_t uw32,
    float2& g01, float2& g23, float2& u01, float2& u23) {
    g01 = decode_fp8x2_fast((uint16_t)(gw32 & 0xffffu));
    g23 = decode_fp8x2_fast((uint16_t)(gw32 >> 16));
    u01 = decode_fp8x2_fast((uint16_t)(uw32 & 0xffffu));
    u23 = decode_fp8x2_fast((uint16_t)(uw32 >> 16));
}

__device__ __forceinline__ void moe_decode_fp8_1(uint32_t w32, float2& w01, float2& w23) {
    w01 = decode_fp8x2_fast((uint16_t)(w32 & 0xffffu));
    w23 = decode_fp8x2_fast((uint16_t)(w32 >> 16));
}

__device__ __forceinline__ void moe_nvfp4_group_step_row1(
    uint32_t gw0, uint32_t gw1, uint32_t uw0, uint32_t uw1,
    float4 x0, float4 x1, float4 x2, float4 x3, float& sub_g, float& sub_u) {
    float2 g01, g23, u01, u23;
    moe_decode_fp4_chunk(gw0 & 0xffffu, uw0 & 0xffffu, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x0, g01, g23, 0.0f);
    sub_u = moe_dot4_w(x0, u01, u23, 0.0f);
    moe_decode_fp4_chunk(gw0 >> 16, uw0 >> 16, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x1, g01, g23, sub_g);
    sub_u = moe_dot4_w(x1, u01, u23, sub_u);
    moe_decode_fp4_chunk(gw1 & 0xffffu, uw1 & 0xffffu, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x2, g01, g23, sub_g);
    sub_u = moe_dot4_w(x2, u01, u23, sub_u);
    moe_decode_fp4_chunk(gw1 >> 16, uw1 >> 16, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x3, g01, g23, sub_g);
    sub_u = moe_dot4_w(x3, u01, u23, sub_u);
}

__device__ __forceinline__ float moe_nvfp4_group_step1_row1(
    uint32_t w0, uint32_t w1,
    float4 x0, float4 x1, float4 x2, float4 x3) {
    float2 w01, w23;
    moe_decode_fp4_1(w0 & 0xffffu, w01, w23);
    float sub = moe_dot4_w(x0, w01, w23, 0.0f);
    moe_decode_fp4_1(w0 >> 16, w01, w23);
    sub = moe_dot4_w(x1, w01, w23, sub);
    moe_decode_fp4_1(w1 & 0xffffu, w01, w23);
    sub = moe_dot4_w(x2, w01, w23, sub);
    moe_decode_fp4_1(w1 >> 16, w01, w23);
    sub = moe_dot4_w(x3, w01, w23, sub);
    return sub;
}

__device__ __forceinline__ void moe_mxfp8_group_step_row1(
    uint4 gwu, uint4 uwu, float4 x0, float4 x1, float4 x2, float4 x3, float& sub_g, float& sub_u) {
    float2 g01, g23, u01, u23;
    moe_decode_fp8_chunk(gwu.x, uwu.x, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x0, g01, g23, 0.0f);
    sub_u = moe_dot4_w(x0, u01, u23, 0.0f);
    moe_decode_fp8_chunk(gwu.y, uwu.y, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x1, g01, g23, sub_g);
    sub_u = moe_dot4_w(x1, u01, u23, sub_u);
    moe_decode_fp8_chunk(gwu.z, uwu.z, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x2, g01, g23, sub_g);
    sub_u = moe_dot4_w(x2, u01, u23, sub_u);
    moe_decode_fp8_chunk(gwu.w, uwu.w, g01, g23, u01, u23);
    sub_g = moe_dot4_w(x3, g01, g23, sub_g);
    sub_u = moe_dot4_w(x3, u01, u23, sub_u);
}

__device__ __forceinline__ float moe_mxfp8_group_step1_row1(
    uint4 wu, float4 x0, float4 x1, float4 x2, float4 x3) {
    float2 w01, w23;
    moe_decode_fp8_1(wu.x, w01, w23);
    float sub = moe_dot4_w(x0, w01, w23, 0.0f);
    moe_decode_fp8_1(wu.y, w01, w23);
    sub = moe_dot4_w(x1, w01, w23, sub);
    moe_decode_fp8_1(wu.z, w01, w23);
    sub = moe_dot4_w(x2, w01, w23, sub);
    moe_decode_fp8_1(wu.w, w01, w23);
    sub = moe_dot4_w(x3, w01, w23, sub);
    return sub;
}

template <int MAX_CNT>
__global__ void k_moe_build_groups(
    const float* arena, MKExpert ep,
    uint32_t* d_num_tiles, MoETile* d_tiles, uint32_t* d_items) {
    __shared__ uint32_t counts[512];
    __shared__ uint32_t offsets[512];
    __shared__ uint32_t tile_offsets[512];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t experts = ep.experts;
    uint32_t P = ep.rows * ep.top_k;

    for (uint32_t e = tid; e < experts; e += 256u) counts[e] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < P; i += 256u) {
        uint32_t r = i / ep.top_k;
        uint32_t slot = i % ep.top_k;
        uint32_t e = (uint32_t)arena[ep.routes + (uint64_t)(ep.row0 + r) * ep.rs + slot];
        if (e < experts) atomicAdd(&counts[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t pos = 0u;
        uint32_t tpos = 0u;
        for (uint32_t e = 0u; e < experts; ++e) {
            uint32_t c = counts[e];
            offsets[e] = pos;
            tile_offsets[e] = tpos;
            pos += c;
            tpos += (c + (uint32_t)(MAX_CNT - 1)) / (uint32_t)MAX_CNT;
        }
        d_num_tiles[0] = tpos;
    }
    __syncthreads();

    for (uint32_t e = tid; e < experts; e += 256u) {
        uint32_t c = counts[e];
        uint32_t off = offsets[e];
        uint32_t toff = tile_offsets[e];
        uint32_t nt = (c + (uint32_t)(MAX_CNT - 1)) / (uint32_t)MAX_CNT;
        for (uint32_t t = 0u; t < nt; ++t) {
            uint32_t rem = c - t * (uint32_t)MAX_CNT;
            MoETile mt;
            mt.expert = e;
            mt.start = off + t * (uint32_t)MAX_CNT;
            mt.count = rem > (uint32_t)MAX_CNT ? (uint32_t)MAX_CNT : rem;
            mt.pad = 0u;
            d_tiles[toff + t] = mt;
        }
        counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t i = tid; i < P; i += 256u) {
        uint32_t r = i / ep.top_k;
        uint32_t slot = i % ep.top_k;
        uint32_t e = (uint32_t)arena[ep.routes + (uint64_t)(ep.row0 + r) * ep.rs + slot];
        if (e < experts) {
            uint32_t dst = atomicAdd(&counts[e], 1u);
            d_items[offsets[e] + dst] = (r << 4) | slot;
        }
    }
    __syncthreads();
    if (tid == 0u) pdl_trigger();
}

// Wave C9 Split-Block + Full-x SMEM-Preload Zero-Loop-Barrier MoE Kernels (PDL)
template <bool NVFP4>
__device__ __forceinline__ void moe_gate_up_step(
    const uint8_t* __restrict__ w_g_ptr, const uint8_t* __restrict__ w_u_ptr,
    bool wg_aligned, bool wu_aligned,
    const uint8_t* __restrict__ s_g_ptr, const uint8_t* __restrict__ s_u_ptr,
    uint32_t g, float4 x0, float4 x1, float4 x2, float4 x3,
    float& ag, float& au) {
    if constexpr (NVFP4) {
        uint32_t gw0, gw1, uw0, uw1;
        moe_load_nvfp4_g16_fast(w_g_ptr, g, wg_aligned, gw0, gw1);
        moe_load_nvfp4_g16_fast(w_u_ptr, g, wu_aligned, uw0, uw1);
        float sc_g = decode_fp8_fast(__ldg(s_g_ptr + g));
        float sc_u = decode_fp8_fast(__ldg(s_u_ptr + g));
        float sg, su;
        moe_nvfp4_group_step_row1(gw0, gw1, uw0, uw1, x0, x1, x2, x3, sg, su);
        ag = fmaf(sg, sc_g, ag);
        au = fmaf(su, sc_u, au);
    } else {
        uint4 gwu, uwu;
        moe_load_mxfp8_g16_fast(w_g_ptr, g, wg_aligned, gwu);
        moe_load_mxfp8_g16_fast(w_u_ptr, g, wu_aligned, uwu);
        float sc_g = decode_e8m0_alu(__ldg(s_g_ptr + (g >> 1)));
        float sc_u = decode_e8m0_alu(__ldg(s_u_ptr + (g >> 1)));
        float sg, su;
        moe_mxfp8_group_step_row1(gwu, uwu, x0, x1, x2, x3, sg, su);
        ag = fmaf(sg, sc_g, ag);
        au = fmaf(su, sc_u, au);
    }
}

template <bool NVFP4>
__device__ __forceinline__ void moe_down_step(
    const uint8_t* __restrict__ w_ptr, bool w_aligned, const uint8_t* __restrict__ s_ptr,
    uint32_t g, float4 x0, float4 x1, float4 x2, float4 x3, float& acc) {
    if constexpr (NVFP4) {
        uint32_t w0, w1;
        moe_load_nvfp4_g16_fast(w_ptr, g, w_aligned, w0, w1);
        float sc = decode_fp8_fast(__ldg(s_ptr + g));
        acc = fmaf(moe_nvfp4_group_step1_row1(w0, w1, x0, x1, x2, x3), sc, acc);
    } else {
        uint4 wu;
        moe_load_mxfp8_g16_fast(w_ptr, g, w_aligned, wu);
        float sc = decode_e8m0_alu(__ldg(s_ptr + (g >> 1)));
        acc = fmaf(moe_mxfp8_group_step1_row1(wu, x0, x1, x2, x3), sc, acc);
    }
}

template <int MAX_CNT, bool NVFP4>
__global__ void __launch_bounds__(MAX_CNT <= 4 ? 128 : 256, MAX_CNT <= 4 ? 6 : 2) k_moe_gate_up_grouped(
    float* arena, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint8_t* __restrict__ amax, const uint8_t* __restrict__ denom, MKExpert ep,
    const uint32_t* __restrict__ d_num_tiles,
    const MoETile* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_items) {
    constexpr uint32_t BLOCK_T = (MAX_CNT <= 4) ? 128u : 256u;
    constexpr uint32_t COLS = BLOCK_T >> 4;
    alignas(16) __shared__ float sx[MAX_CNT][16][20];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) {
        if (tid == 0u) pdl_trigger();
        return;
    }
    MoETile mt = d_tiles[tile_id];
    uint32_t cnt = mt.count;
    if (cnt == 0u) {
        if (tid == 0u) pdl_trigger();
        return;
    }

    uint32_t col_local = tid >> 4;
    uint32_t sub = tid & 15u;
    uint32_t j = blockIdx.x * COLS + col_local;
    bool row_ok = (j < ep.n);
    uint32_t expert = mt.expert;
    uint64_t row_g = ((uint64_t)expert * ep.n + (row_ok ? j : 0u)) * 2ull;
    uint64_t row_u = row_g + 1ull;
    uint32_t ng = ep.k >> 4;
    uint32_t ns = ep.k >> 5;
    uint64_t w_stride = NVFP4 ? (uint64_t)(ep.k >> 1) : (uint64_t)ep.k;
    const uint8_t* w_g_ptr = w + ep.w + row_g * w_stride;
    const uint8_t* w_u_ptr = w + ep.w + row_u * w_stride;
    bool wg_aligned = NVFP4 ? ((((uintptr_t)w_g_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_g_ptr) & 15ull) == 0ull);
    bool wu_aligned = NVFP4 ? ((((uintptr_t)w_u_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_u_ptr) & 15ull) == 0ull);
    const uint8_t* s_g_ptr = s + ep.s + row_g * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);
    const uint8_t* s_u_ptr = s + ep.s + row_u * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);

    if (cnt == 1u) {
        uint32_t code = d_items[mt.start];
        uint32_t r = code >> 4;
        uint32_t slot = code & 15u;
        uint32_t row_abs = ep.row0 + r;
        const float* x = arena + ep.x + (uint64_t)row_abs * ep.xs;
        float ag = 0.0f, au = 0.0f;
        bool x16 = ((ep.k & 3u) == 0u) && ((((uintptr_t)x) & 15ull) == 0ull);
        uint32_t n4 = ep.k >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
            if (x16) {
                if (tid < 64u) {
                    uint32_t k4 = (g0 << 2) + tid;
                    *reinterpret_cast<float4*>(&sx[0][tid >> 2][(tid & 3u) * 4u]) =
                        (k4 < n4) ? __ldg(x4 + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                uint32_t k0 = (g0 << 4) + tid;
                if constexpr (BLOCK_T == 128u) {
                    uint32_t k1 = k0 + 128u;
                    sx[0][col_local][sub] = (k0 < ep.k) ? __ldg(x + k0) : 0.0f;
                    sx[0][col_local + 8u][sub] = (k1 < ep.k) ? __ldg(x + k1) : 0.0f;
                } else {
                    sx[0][col_local][sub] = (k0 < ep.k) ? __ldg(x + k0) : 0.0f;
                }
            }
            __syncthreads();
            uint32_t g = g0 + sub;
            if (row_ok && g < ng) {
                const float4* sx4 = reinterpret_cast<const float4*>(&sx[0][sub][0]);
                moe_gate_up_step<NVFP4>(w_g_ptr, w_u_ptr, wg_aligned, wu_aligned, s_g_ptr, s_u_ptr, g,
                    sx4[0], sx4[1], sx4[2], sx4[3], ag, au);
            }
            __syncthreads();
        }
        float gs = subwarp_sum<16>(ag);
        float us = subwarp_sum<16>(au);
        if (row_ok && sub == 0u) {
            if constexpr (NVFP4) {
                float esc = mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
                gs *= esc;
                us *= esc;
            }
            if (ep.round_bf16) { gs = mk_bf16(gs); us = mk_bf16(us); }
            float val = ((tanhf(gs / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gs)) * (tanhf(us / ep.up_cap) * ep.up_cap);
            arena[ep.y + (uint64_t)row_abs * ep.ys + (uint64_t)slot * ep.n + j] =
                ep.round_bf16 ? mk_bf16(val) : val;
        }
        if (tid == 0u) pdl_trigger();
        return;
    }

    if (cnt == 2u) {
        uint32_t c0 = d_items[mt.start];
        uint32_t c1 = d_items[mt.start + 1u];
        uint32_t r0 = ep.row0 + (c0 >> 4), s0 = c0 & 15u;
        uint32_t r1 = ep.row0 + (c1 >> 4), s1 = c1 & 15u;
        const float* x0p = arena + ep.x + (uint64_t)r0 * ep.xs;
        const float* x1p = arena + ep.x + (uint64_t)r1 * ep.xs;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        bool x01_16 = ((ep.k & 3u) == 0u) && ((((uintptr_t)x0p) & 15ull) == 0ull) && ((((uintptr_t)x1p) & 15ull) == 0ull);
        uint32_t n4 = ep.k >> 2;
        const float4* x0_4 = reinterpret_cast<const float4*>(x0p);
        const float4* x1_4 = reinterpret_cast<const float4*>(x1p);
        for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
            if (x01_16) {
                if (tid < 128u) {
                    uint32_t m = tid >> 6;
                    uint32_t l = tid & 63u;
                    uint32_t k4 = (g0 << 2) + l;
                    *reinterpret_cast<float4*>(&sx[m][l >> 2][(l & 3u) * 4u]) =
                        (k4 < n4) ? __ldg((m == 0u ? x0_4 : x1_4) + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                uint32_t k0 = (g0 << 4) + tid;
                bool ok0 = (k0 < ep.k);
                if constexpr (BLOCK_T == 128u) {
                    uint32_t k1 = k0 + 128u;
                    bool ok1 = (k1 < ep.k);
                    sx[0][col_local][sub] = ok0 ? __ldg(x0p + k0) : 0.0f;
                    sx[0][col_local + 8u][sub] = ok1 ? __ldg(x0p + k1) : 0.0f;
                    sx[1][col_local][sub] = ok0 ? __ldg(x1p + k0) : 0.0f;
                    sx[1][col_local + 8u][sub] = ok1 ? __ldg(x1p + k1) : 0.0f;
                } else {
                    sx[0][col_local][sub] = ok0 ? __ldg(x0p + k0) : 0.0f;
                    sx[1][col_local][sub] = ok0 ? __ldg(x1p + k0) : 0.0f;
                }
            }
            __syncthreads();
            uint32_t g = g0 + sub;
            if (row_ok && g < ng) {
                const float4* s0p = reinterpret_cast<const float4*>(&sx[0][sub][0]);
                const float4* s1p = reinterpret_cast<const float4*>(&sx[1][sub][0]);
                float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
                float sc_g, sc_u;
                if constexpr (NVFP4) {
                    uint32_t gw0, gw1, uw0, uw1;
                    moe_load_nvfp4_g16_fast(w_g_ptr, g, wg_aligned, gw0, gw1);
                    moe_load_nvfp4_g16_fast(w_u_ptr, g, wu_aligned, uw0, uw1);
                    sc_g = decode_fp8_fast(__ldg(s_g_ptr + g));
                    sc_u = decode_fp8_fast(__ldg(s_u_ptr + g));
                    uint32_t gpk[4] = {gw0 & 0xffffu, gw0 >> 16, gw1 & 0xffffu, gw1 >> 16};
                    uint32_t upk[4] = {uw0 & 0xffffu, uw0 >> 16, uw1 & 0xffffu, uw1 >> 16};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 g01, g23, u01, u23;
                        moe_decode_fp4_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                        float4 v0 = s0p[q];
                        float4 v1 = s1p[q];
                        sg0 = moe_dot4_w(v0, g01, g23, sg0);
                        su0 = moe_dot4_w(v0, u01, u23, su0);
                        sg1 = moe_dot4_w(v1, g01, g23, sg1);
                        su1 = moe_dot4_w(v1, u01, u23, su1);
                    }
                } else {
                    uint4 gwu, uwu;
                    moe_load_mxfp8_g16_fast(w_g_ptr, g, wg_aligned, gwu);
                    moe_load_mxfp8_g16_fast(w_u_ptr, g, wu_aligned, uwu);
                    sc_g = decode_e8m0_alu(__ldg(s_g_ptr + (g >> 1)));
                    sc_u = decode_e8m0_alu(__ldg(s_u_ptr + (g >> 1)));
                    uint32_t gpk[4] = {gwu.x, gwu.y, gwu.z, gwu.w};
                    uint32_t upk[4] = {uwu.x, uwu.y, uwu.z, uwu.w};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 g01, g23, u01, u23;
                        moe_decode_fp8_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                        float4 v0 = s0p[q];
                        float4 v1 = s1p[q];
                        sg0 = moe_dot4_w(v0, g01, g23, sg0);
                        su0 = moe_dot4_w(v0, u01, u23, su0);
                        sg1 = moe_dot4_w(v1, g01, g23, sg1);
                        su1 = moe_dot4_w(v1, u01, u23, su1);
                    }
                }
                ag0 = fmaf(sg0, sc_g, ag0);
                au0 = fmaf(su0, sc_u, au0);
                ag1 = fmaf(sg1, sc_g, ag1);
                au1 = fmaf(su1, sc_u, au1);
            }
            __syncthreads();
        }
        float gs0 = subwarp_sum<16>(ag0);
        float us0 = subwarp_sum<16>(au0);
        float gs1 = subwarp_sum<16>(ag1);
        float us1 = subwarp_sum<16>(au1);
        if (row_ok && sub == 0u) {
            if constexpr (NVFP4) {
                float esc = mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
                gs0 *= esc; us0 *= esc; gs1 *= esc; us1 *= esc;
            }
            if (ep.round_bf16) { gs0 = mk_bf16(gs0); us0 = mk_bf16(us0); gs1 = mk_bf16(gs1); us1 = mk_bf16(us1); }
            float v0 = ((tanhf(gs0 / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gs0)) * (tanhf(us0 / ep.up_cap) * ep.up_cap);
            float v1 = ((tanhf(gs1 / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gs1)) * (tanhf(us1 / ep.up_cap) * ep.up_cap);
            arena[ep.y + (uint64_t)r0 * ep.ys + (uint64_t)s0 * ep.n + j] = ep.round_bf16 ? mk_bf16(v0) : v0;
            arena[ep.y + (uint64_t)r1 * ep.ys + (uint64_t)s1 * ep.n + j] = ep.round_bf16 ? mk_bf16(v1) : v1;
        }
        if (tid == 0u) pdl_trigger();
        return;
    }

    if (cnt > (uint32_t)MAX_CNT) cnt = (uint32_t)MAX_CNT;
    uint32_t codes[MAX_CNT];
    const float* xps[MAX_CNT];
    bool x16[MAX_CNT];
    float ag[MAX_CNT], au[MAX_CNT];
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m < (int)cnt) {
            codes[m] = d_items[mt.start + (uint32_t)m];
            xps[m] = arena + ep.x + (uint64_t)(ep.row0 + (codes[m] >> 4)) * ep.xs;
            x16[m] = ((((uintptr_t)xps[m]) & 15ull) == 0ull);
        } else {
            codes[m] = 0u;
            xps[m] = nullptr;
            x16[m] = false;
        }
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }

    uint32_t k_tiles = ng >> 4;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        uint32_t g_base = kt << 4;
        uint32_t k_base = kt << 8;
        uint32_t total_v4 = cnt * 64u;
        for (uint32_t idx = tid; idx < total_v4; idx += BLOCK_T) {
            uint32_t m = idx >> 6;
            uint32_t g4 = idx & 63u;
            uint32_t grp = g4 >> 2;
            uint32_t v4 = g4 & 3u;
            *reinterpret_cast<float4*>(&sx[m][grp][v4 * 4u]) =
                moe_load_x4(xps[m], k_base + grp * 16u + v4 * 4u, x16[m]);
        }
        __syncthreads();

        if (row_ok) {
            uint32_t g = g_base + sub;
            float sg[MAX_CNT], su[MAX_CNT];
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) { sg[m] = 0.0f; su[m] = 0.0f; }

            if constexpr (NVFP4) {
                uint32_t gw0, gw1, uw0, uw1;
                moe_load_nvfp4_g16_fast(w_g_ptr, g, wg_aligned, gw0, gw1);
                moe_load_nvfp4_g16_fast(w_u_ptr, g, wu_aligned, uw0, uw1);
                float sc_g = decode_fp8_fast(__ldg(s_g_ptr + g));
                float sc_u = decode_fp8_fast(__ldg(s_u_ptr + g));
                uint32_t gpk[4] = {gw0 & 0xffffu, gw0 >> 16, gw1 & 0xffffu, gw1 >> 16};
                uint32_t upk[4] = {uw0 & 0xffffu, uw0 >> 16, uw1 & 0xffffu, uw1 >> 16};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 g01, g23, u01, u23;
                    moe_decode_fp4_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = *reinterpret_cast<const float4*>(&sx[m][sub][q * 4]);
                            sg[m] = moe_dot4_w(xv, g01, g23, sg[m]);
                            su[m] = moe_dot4_w(xv, u01, u23, su[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) {
                        ag[m] = fmaf(sg[m], sc_g, ag[m]);
                        au[m] = fmaf(su[m], sc_u, au[m]);
                    }
                }
            } else {
                uint4 gwu, uwu;
                moe_load_mxfp8_g16_fast(w_g_ptr, g, wg_aligned, gwu);
                moe_load_mxfp8_g16_fast(w_u_ptr, g, wu_aligned, uwu);
                float sc_g = decode_e8m0_alu(__ldg(s_g_ptr + (g >> 1)));
                float sc_u = decode_e8m0_alu(__ldg(s_u_ptr + (g >> 1)));
                uint32_t gpk[4] = {gwu.x, gwu.y, gwu.z, gwu.w};
                uint32_t upk[4] = {uwu.x, uwu.y, uwu.z, uwu.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 g01, g23, u01, u23;
                    moe_decode_fp8_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = *reinterpret_cast<const float4*>(&sx[m][sub][q * 4]);
                            sg[m] = moe_dot4_w(xv, g01, g23, sg[m]);
                            su[m] = moe_dot4_w(xv, u01, u23, su[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) {
                        ag[m] = fmaf(sg[m], sc_g, ag[m]);
                        au[m] = fmaf(su[m], sc_u, au[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        for (uint32_t g = (k_tiles << 4) + sub; g < ng; g += 16u) {
            uint32_t j0 = g << 4;
            float sg[MAX_CNT], su[MAX_CNT];
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) { sg[m] = 0.0f; su[m] = 0.0f; }

            if constexpr (NVFP4) {
                uint32_t gw0, gw1, uw0, uw1;
                moe_load_nvfp4_g16_fast(w_g_ptr, g, wg_aligned, gw0, gw1);
                moe_load_nvfp4_g16_fast(w_u_ptr, g, wu_aligned, uw0, uw1);
                float sc_g = decode_fp8_fast(__ldg(s_g_ptr + g));
                float sc_u = decode_fp8_fast(__ldg(s_u_ptr + g));
                uint32_t gpk[4] = {gw0 & 0xffffu, gw0 >> 16, gw1 & 0xffffu, gw1 >> 16};
                uint32_t upk[4] = {uw0 & 0xffffu, uw0 >> 16, uw1 & 0xffffu, uw1 >> 16};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 g01, g23, u01, u23;
                    moe_decode_fp4_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = moe_load_x4(xps[m], j0 + (uint32_t)q * 4u, x16[m]);
                            sg[m] = moe_dot4_w(xv, g01, g23, sg[m]);
                            su[m] = moe_dot4_w(xv, u01, u23, su[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) {
                        ag[m] = fmaf(sg[m], sc_g, ag[m]);
                        au[m] = fmaf(su[m], sc_u, au[m]);
                    }
                }
            } else {
                uint4 gwu, uwu;
                moe_load_mxfp8_g16_fast(w_g_ptr, g, wg_aligned, gwu);
                moe_load_mxfp8_g16_fast(w_u_ptr, g, wu_aligned, uwu);
                float sc_g = decode_e8m0_alu(__ldg(s_g_ptr + (g >> 1)));
                float sc_u = decode_e8m0_alu(__ldg(s_u_ptr + (g >> 1)));
                uint32_t gpk[4] = {gwu.x, gwu.y, gwu.z, gwu.w};
                uint32_t upk[4] = {uwu.x, uwu.y, uwu.z, uwu.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 g01, g23, u01, u23;
                    moe_decode_fp8_chunk(gpk[q], upk[q], g01, g23, u01, u23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = moe_load_x4(xps[m], j0 + (uint32_t)q * 4u, x16[m]);
                            sg[m] = moe_dot4_w(xv, g01, g23, sg[m]);
                            su[m] = moe_dot4_w(xv, u01, u23, su[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) {
                        ag[m] = fmaf(sg[m], sc_g, ag[m]);
                        au[m] = fmaf(su[m], sc_u, au[m]);
                    }
                }
            }
        }
    }

    float esc = (NVFP4 && row_ok && sub == 0u) ? (mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u)) : 1.0f;
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m < (int)cnt) {
            float gs = subwarp_sum<16>(ag[m]);
            float us = subwarp_sum<16>(au[m]);
            if (row_ok && sub == 0u) {
                if constexpr (NVFP4) { gs *= esc; us *= esc; }
                if (ep.round_bf16) { gs = mk_bf16(gs); us = mk_bf16(us); }
                float val = ((tanhf(gs / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gs)) * (tanhf(us / ep.up_cap) * ep.up_cap);
                uint32_t code = codes[m];
                arena[ep.y + (uint64_t)(ep.row0 + (code >> 4)) * ep.ys + (uint64_t)(code & 15u) * ep.n + j] =
                    ep.round_bf16 ? mk_bf16(val) : val;
            }
        }
    }
    if (tid == 0u) pdl_trigger();
}

template <bool NVFP4>
__global__ void __launch_bounds__(128, 8) k_moe_gate_up_row1(
    float* arena, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint8_t* __restrict__ amax, const uint8_t* __restrict__ denom, MKExpert ep) {
    alignas(16) __shared__ float sx[16][20];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t col_local = tid >> 4;
    uint32_t sub = tid & 15u;
    uint32_t j = blockIdx.x * 8u + col_local;
    bool row_ok = (j < ep.n);
    uint32_t slot = blockIdx.y;
    uint32_t r = ep.row0;
    uint32_t expert = (uint32_t)arena[ep.routes + (uint64_t)r * ep.rs + slot];

    if (expert >= ep.experts) {
        if (row_ok && sub == 0u) {
            arena[ep.y + (uint64_t)r * ep.ys + (uint64_t)slot * ep.n + j] = 0.0f;
        }
        __syncthreads();
        if (tid == 0u) pdl_trigger();
        return;
    }

    const float* x = arena + ep.x + (uint64_t)r * ep.xs;
    uint64_t row_g = ((uint64_t)expert * ep.n + (row_ok ? j : 0u)) * 2ull;
    uint64_t row_u = row_g + 1ull;
    uint32_t ng = ep.k >> 4;
    uint32_t ns = ep.k >> 5;
    uint64_t w_stride = NVFP4 ? (uint64_t)(ep.k >> 1) : (uint64_t)ep.k;
    const uint8_t* w_g_ptr = w + ep.w + row_g * w_stride;
    const uint8_t* w_u_ptr = w + ep.w + row_u * w_stride;
    bool wg_aligned = NVFP4 ? ((((uintptr_t)w_g_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_g_ptr) & 15ull) == 0ull);
    bool wu_aligned = NVFP4 ? ((((uintptr_t)w_u_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_u_ptr) & 15ull) == 0ull);
    const uint8_t* s_g_ptr = s + ep.s + row_g * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);
    const uint8_t* s_u_ptr = s + ep.s + row_u * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);
    float ag = 0.0f, au = 0.0f;

    bool x16 = ((ep.k & 3u) == 0u) && ((((uintptr_t)x) & 15ull) == 0ull);
    uint32_t n4 = ep.k >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
        if (x16) {
            if (tid < 64u) {
                uint32_t k4 = (g0 << 2) + tid;
                *reinterpret_cast<float4*>(&sx[tid >> 2][(tid & 3u) * 4u]) =
                    (k4 < n4) ? __ldg(x4 + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            uint32_t k0 = (g0 << 4) + tid;
            uint32_t k1 = k0 + 128u;
            sx[col_local][sub] = (k0 < ep.k) ? __ldg(x + k0) : 0.0f;
            sx[col_local + 8u][sub] = (k1 < ep.k) ? __ldg(x + k1) : 0.0f;
        }
        __syncthreads();
        uint32_t g = g0 + sub;
        if (row_ok && g < ng) {
            const float4* sx4 = reinterpret_cast<const float4*>(&sx[sub][0]);
            moe_gate_up_step<NVFP4>(w_g_ptr, w_u_ptr, wg_aligned, wu_aligned, s_g_ptr, s_u_ptr, g,
                sx4[0], sx4[1], sx4[2], sx4[3], ag, au);
        }
        __syncthreads();
    }

    float gs = subwarp_sum<16>(ag);
    float us = subwarp_sum<16>(au);
    if (row_ok && sub == 0u) {
        if constexpr (NVFP4) {
            float esc = mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
            gs *= esc;
            us *= esc;
        }
        if (ep.round_bf16) { gs = mk_bf16(gs); us = mk_bf16(us); }
        float out_val = ((tanhf(gs / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gs)) * (tanhf(us / ep.up_cap) * ep.up_cap);
        arena[ep.y + (uint64_t)r * ep.ys + (uint64_t)slot * ep.n + j] = ep.round_bf16 ? mk_bf16(out_val) : out_val;
    }
    if (tid == 0u) pdl_trigger();
}

template <int MAX_CNT, bool NVFP4>
__global__ void __launch_bounds__(128, MAX_CNT <= 4 ? 6 : 3) k_moe_down_grouped(
    const float* arena, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint8_t* __restrict__ amax, const uint8_t* __restrict__ denom, MKExpert ep,
    const uint32_t* __restrict__ d_num_tiles,
    const MoETile* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_items,
    float* __restrict__ d_partial) {
    alignas(16) __shared__ union {
        float tiled[MAX_CNT][8][20];
        float full1[72][20];
    } sx_u;
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) {
        if (tid == 0u) pdl_trigger();
        return;
    }
    MoETile mt = d_tiles[tile_id];
    uint32_t cnt = mt.count;
    if (cnt == 0u) {
        if (tid == 0u) pdl_trigger();
        return;
    }

    uint32_t col_local = tid >> 3;
    uint32_t sub = tid & 7u;
    uint32_t j = blockIdx.x * 16u + col_local;
    bool row_ok = (j < ep.n);
    uint32_t expert = mt.expert;
    uint64_t mrow = (uint64_t)expert * ep.n + (row_ok ? j : 0u);
    uint32_t ng = ep.k >> 4;
    uint32_t ns = ep.k >> 5;
    uint64_t w_stride = NVFP4 ? (uint64_t)(ep.k >> 1) : (uint64_t)ep.k;
    const uint8_t* w_ptr = w + ep.w + mrow * w_stride;
    bool w_aligned = NVFP4 ? ((((uintptr_t)w_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_ptr) & 15ull) == 0ull);
    const uint8_t* s_ptr = s + ep.s + mrow * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);

    if (cnt == 1u) {
        uint32_t code = d_items[mt.start];
        uint32_t rr = code >> 4;
        uint32_t ss = code & 15u;
        const float* x = arena + ep.x + (uint64_t)(ep.row0 + rr) * ep.xs + (uint64_t)ss * ep.k;
        float acc = 0.0f;
        if (ep.k <= 1152u && ((ep.k & 3u) == 0u) && ((((uintptr_t)x) & 15ull) == 0ull)) {
            uint32_t n4 = ep.k >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            for (uint32_t idx = tid; idx < n4; idx += 128u) {
                *reinterpret_cast<float4*>(&sx_u.full1[idx >> 2][(idx & 3u) * 4u]) = __ldg(x4 + idx);
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t g = sub; g < ng; g += 8u) {
                    const float4* sx4 = reinterpret_cast<const float4*>(&sx_u.full1[g][0]);
                    moe_down_step<NVFP4>(w_ptr, w_aligned, s_ptr, g, sx4[0], sx4[1], sx4[2], sx4[3], acc);
                }
            }
        } else {
            for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
                uint32_t k_off = (g0 << 4) + tid;
                sx_u.tiled[0][tid >> 4][tid & 15u] = (k_off < ep.k) ? __ldg(x + k_off) : 0.0f;
                __syncthreads();
                uint32_t g = g0 + sub;
                if (row_ok && g < ng) {
                    const float4* sx4 = reinterpret_cast<const float4*>(&sx_u.tiled[0][sub][0]);
                    moe_down_step<NVFP4>(w_ptr, w_aligned, s_ptr, g, sx4[0], sx4[1], sx4[2], sx4[3], acc);
                }
                __syncthreads();
            }
        }
        float dot = subwarp_sum<8>(acc);
        if (row_ok && sub == 0u) {
            if constexpr (NVFP4) dot *= mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
            if (ep.round_bf16) dot = mk_bf16(dot);
            float rw = arena[ep.routes + (uint64_t)(ep.row0 + rr) * ep.rs + ep.top_k + ss];
            d_partial[(uint64_t)(rr * ep.top_k + ss) * ep.n + j] = __fmul_rn(dot, rw);
        }
        if (tid == 0u) pdl_trigger();
        return;
    }

    if (cnt == 2u) {
        uint32_t c0 = d_items[mt.start];
        uint32_t c1 = d_items[mt.start + 1u];
        uint32_t rr0 = c0 >> 4, ss0 = c0 & 15u;
        uint32_t rr1 = c1 >> 4, ss1 = c1 & 15u;
        const float* x0p = arena + ep.x + (uint64_t)(ep.row0 + rr0) * ep.xs + (uint64_t)ss0 * ep.k;
        const float* x1p = arena + ep.x + (uint64_t)(ep.row0 + rr1) * ep.xs + (uint64_t)ss1 * ep.k;
        float acc0 = 0.0f, acc1 = 0.0f;
        auto step_cnt2 = [&](uint32_t g, const float4* s0p, const float4* s1p) {
            float sub0 = 0.0f, sub1 = 0.0f;
            float sc;
            if constexpr (NVFP4) {
                uint32_t w0, w1;
                moe_load_nvfp4_g16_fast(w_ptr, g, w_aligned, w0, w1);
                sc = decode_fp8_fast(__ldg(s_ptr + g));
                uint32_t wpk[4] = {w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, w1 >> 16};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp4_1(wpk[q], w01, w23);
                    float4 v0 = s0p[q];
                    float4 v1 = s1p[q];
                    sub0 = moe_dot4_w(v0, w01, w23, sub0);
                    sub1 = moe_dot4_w(v1, w01, w23, sub1);
                }
            } else {
                uint4 wu;
                moe_load_mxfp8_g16_fast(w_ptr, g, w_aligned, wu);
                sc = decode_e8m0_alu(__ldg(s_ptr + (g >> 1)));
                uint32_t wpk[4] = {wu.x, wu.y, wu.z, wu.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp8_1(wpk[q], w01, w23);
                    float4 v0 = s0p[q];
                    float4 v1 = s1p[q];
                    sub0 = moe_dot4_w(v0, w01, w23, sub0);
                    sub1 = moe_dot4_w(v1, w01, w23, sub1);
                }
            }
            acc0 = fmaf(sub0, sc, acc0);
            acc1 = fmaf(sub1, sc, acc1);
        };
        bool x01_16 = ((ep.k & 3u) == 0u) && ((((uintptr_t)x0p) & 15ull) == 0ull) && ((((uintptr_t)x1p) & 15ull) == 0ull);
        uint32_t n4 = ep.k >> 2;
        const float4* x0_4 = reinterpret_cast<const float4*>(x0p);
        const float4* x1_4 = reinterpret_cast<const float4*>(x1p);
        for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
            if (x01_16) {
                if (tid < 64u) {
                    uint32_t m = tid >> 5;
                    uint32_t l = tid & 31u;
                    uint32_t k4 = (g0 << 2) + l;
                    *reinterpret_cast<float4*>(&sx_u.tiled[m][l >> 2][(l & 3u) * 4u]) =
                        (k4 < n4) ? __ldg((m == 0u ? x0_4 : x1_4) + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                uint32_t k_off = (g0 << 4) + tid;
                bool k_ok = (k_off < ep.k);
                sx_u.tiled[0][tid >> 4][tid & 15u] = k_ok ? __ldg(x0p + k_off) : 0.0f;
                sx_u.tiled[1][tid >> 4][tid & 15u] = k_ok ? __ldg(x1p + k_off) : 0.0f;
            }
            __syncthreads();
            uint32_t g = g0 + sub;
            if (row_ok && g < ng) {
                step_cnt2(g, reinterpret_cast<const float4*>(&sx_u.tiled[0][sub][0]), reinterpret_cast<const float4*>(&sx_u.tiled[1][sub][0]));
            }
            __syncthreads();
        }
        float dot0 = subwarp_sum<8>(acc0);
        float dot1 = subwarp_sum<8>(acc1);
        if (row_ok && sub == 0u) {
            if constexpr (NVFP4) {
                float esc = mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
                dot0 *= esc; dot1 *= esc;
            }
            if (ep.round_bf16) { dot0 = mk_bf16(dot0); dot1 = mk_bf16(dot1); }
            float rw0 = arena[ep.routes + (uint64_t)(ep.row0 + rr0) * ep.rs + ep.top_k + ss0];
            float rw1 = arena[ep.routes + (uint64_t)(ep.row0 + rr1) * ep.rs + ep.top_k + ss1];
            d_partial[(uint64_t)(rr0 * ep.top_k + ss0) * ep.n + j] = __fmul_rn(dot0, rw0);
            d_partial[(uint64_t)(rr1 * ep.top_k + ss1) * ep.n + j] = __fmul_rn(dot1, rw1);
        }
        if (tid == 0u) pdl_trigger();
        return;
    }

    if (cnt > (uint32_t)MAX_CNT) cnt = (uint32_t)MAX_CNT;
    uint32_t rr[MAX_CNT], ss[MAX_CNT];
    const float* xps[MAX_CNT];
    bool x16[MAX_CNT];
    float acc[MAX_CNT];
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m < (int)cnt) {
            uint32_t code = d_items[mt.start + (uint32_t)m];
            rr[m] = code >> 4;
            ss[m] = code & 15u;
            xps[m] = arena + ep.x + (uint64_t)(ep.row0 + rr[m]) * ep.xs + (uint64_t)ss[m] * ep.k;
            x16[m] = ((((uintptr_t)xps[m]) & 15ull) == 0ull);
        } else {
            rr[m] = 0u;
            ss[m] = 0u;
            xps[m] = nullptr;
            x16[m] = false;
        }
        acc[m] = 0.0f;
    }

    uint32_t k_tiles = ng >> 3;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        uint32_t g_base = kt << 3;
        uint32_t k_base = kt << 7;
        uint32_t total_v4 = cnt * 32u;
        for (uint32_t idx = tid; idx < total_v4; idx += 128u) {
            uint32_t m = idx >> 5;
            uint32_t g4 = idx & 31u;
            uint32_t grp = g4 >> 2;
            uint32_t v4 = g4 & 3u;
            *reinterpret_cast<float4*>(&sx_u.tiled[m][grp][v4 * 4u]) =
                moe_load_x4(xps[m], k_base + grp * 16u + v4 * 4u, x16[m]);
        }
        __syncthreads();

        if (row_ok) {
            uint32_t g = g_base + sub;
            float sub_v[MAX_CNT];
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) sub_v[m] = 0.0f;

            if constexpr (NVFP4) {
                uint32_t w0, w1;
                moe_load_nvfp4_g16_fast(w_ptr, g, w_aligned, w0, w1);
                float sc = decode_fp8_fast(__ldg(s_ptr + g));
                uint32_t wpk[4] = {w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, w1 >> 16};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp4_1(wpk[q], w01, w23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = *reinterpret_cast<const float4*>(&sx_u.tiled[m][sub][q * 4]);
                            sub_v[m] = moe_dot4_w(xv, w01, w23, sub_v[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) acc[m] = fmaf(sub_v[m], sc, acc[m]);
                }
            } else {
                uint4 wu;
                moe_load_mxfp8_g16_fast(w_ptr, g, w_aligned, wu);
                float sc = decode_e8m0_alu(__ldg(s_ptr + (g >> 1)));
                uint32_t wpk[4] = {wu.x, wu.y, wu.z, wu.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp8_1(wpk[q], w01, w23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = *reinterpret_cast<const float4*>(&sx_u.tiled[m][sub][q * 4]);
                            sub_v[m] = moe_dot4_w(xv, w01, w23, sub_v[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) acc[m] = fmaf(sub_v[m], sc, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        for (uint32_t g = (k_tiles << 3) + sub; g < ng; g += 8u) {
            uint32_t j0 = g << 4;
            float sub_v[MAX_CNT];
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) sub_v[m] = 0.0f;

            if constexpr (NVFP4) {
                uint32_t w0, w1;
                moe_load_nvfp4_g16_fast(w_ptr, g, w_aligned, w0, w1);
                float sc = decode_fp8_fast(__ldg(s_ptr + g));
                uint32_t wpk[4] = {w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, w1 >> 16};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp4_1(wpk[q], w01, w23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = moe_load_x4(xps[m], j0 + (uint32_t)q * 4u, x16[m]);
                            sub_v[m] = moe_dot4_w(xv, w01, w23, sub_v[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) acc[m] = fmaf(sub_v[m], sc, acc[m]);
                }
            } else {
                uint4 wu;
                moe_load_mxfp8_g16_fast(w_ptr, g, w_aligned, wu);
                float sc = decode_e8m0_alu(__ldg(s_ptr + (g >> 1)));
                uint32_t wpk[4] = {wu.x, wu.y, wu.z, wu.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 w01, w23;
                    moe_decode_fp8_1(wpk[q], w01, w23);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m < (int)cnt) {
                            float4 xv = moe_load_x4(xps[m], j0 + (uint32_t)q * 4u, x16[m]);
                            sub_v[m] = moe_dot4_w(xv, w01, w23, sub_v[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < MAX_CNT; ++m) {
                    if (m < (int)cnt) acc[m] = fmaf(sub_v[m], sc, acc[m]);
                }
            }
        }
    }

    float esc = (NVFP4 && row_ok && sub == 0u) ? (mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u)) : 1.0f;
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m < (int)cnt) {
            float dot = subwarp_sum<8>(acc[m]);
            if (row_ok && sub == 0u) {
                if constexpr (NVFP4) dot *= esc;
                if (ep.round_bf16) dot = mk_bf16(dot);
                float rw = arena[ep.routes + (uint64_t)(ep.row0 + rr[m]) * ep.rs + ep.top_k + ss[m]];
                d_partial[(uint64_t)(rr[m] * ep.top_k + ss[m]) * ep.n + j] = __fmul_rn(dot, rw);
            }
        }
    }
    if (tid == 0u) pdl_trigger();
}

template <bool NVFP4>
__global__ void __launch_bounds__(128, 6) k_moe_down_row1_sub(
    const float* arena, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const uint8_t* __restrict__ amax, const uint8_t* __restrict__ denom, MKExpert ep,
    float* __restrict__ d_partial) {
    alignas(16) __shared__ float sx[8][20];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t col_local = tid >> 3;
    uint32_t sub = tid & 7u;
    uint32_t j = blockIdx.x * 16u + col_local;
    bool row_ok = (j < ep.n);
    uint32_t slot = blockIdx.y;
    uint32_t r = ep.row0;
    const float* routes = arena + ep.routes + (uint64_t)r * ep.rs;
    uint32_t expert = (uint32_t)routes[slot];
    if (expert >= ep.experts) {
        if (row_ok && sub == 0u) d_partial[(uint64_t)slot * ep.n + j] = 0.0f;
        __syncthreads();
        if (tid == 0u) pdl_trigger();
        return;
    }

    const float* x = arena + ep.x + (uint64_t)r * ep.xs + (uint64_t)slot * ep.k;
    uint64_t mrow = (uint64_t)expert * ep.n + (row_ok ? j : 0u);
    uint32_t ng = ep.k >> 4;
    uint32_t ns = ep.k >> 5;
    uint64_t w_stride = NVFP4 ? (uint64_t)(ep.k >> 1) : (uint64_t)ep.k;
    const uint8_t* w_ptr = w + ep.w + mrow * w_stride;
    bool w_aligned = NVFP4 ? ((((uintptr_t)w_ptr) & 7ull) == 0ull) : ((((uintptr_t)w_ptr) & 15ull) == 0ull);
    const uint8_t* s_ptr = s + ep.s + mrow * (NVFP4 ? (uint64_t)ng : (uint64_t)ns);
    float acc = 0.0f;

    bool x16 = ((ep.k & 3u) == 0u) && ((((uintptr_t)x) & 15ull) == 0ull);
    uint32_t n4 = ep.k >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
        if (x16) {
            if (tid < 32u) {
                uint32_t k4 = (g0 << 2) + tid;
                *reinterpret_cast<float4*>(&sx[tid >> 2][(tid & 3u) * 4u]) =
                    (k4 < n4) ? __ldg(x4 + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            uint32_t k_off = (g0 << 4) + tid;
            sx[tid >> 4][tid & 15u] = (k_off < ep.k) ? __ldg(x + k_off) : 0.0f;
        }
        __syncthreads();
        uint32_t g = g0 + sub;
        if (row_ok && g < ng) {
            const float4* sx4 = reinterpret_cast<const float4*>(&sx[sub][0]);
            moe_down_step<NVFP4>(w_ptr, w_aligned, s_ptr, g, sx4[0], sx4[1], sx4[2], sx4[3], acc);
        }
        __syncthreads();
    }

    float dot = subwarp_sum<8>(acc);
    if (row_ok && sub == 0u) {
        if constexpr (NVFP4) dot *= mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
        if (ep.round_bf16) dot = mk_bf16(dot);
        float rw = routes[ep.top_k + slot];
        d_partial[(uint64_t)slot * ep.n + j] = __fmul_rn(dot, rw);
    }
    if (tid == 0u) pdl_trigger();
}

__global__ void k_moe_down_reduce4(
    float* arena, const float* __restrict__ d_partial, MKExpert ep) {
    pdl_wait();
    uint32_t n4 = ep.n >> 2;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)ep.rows * n4;
    if (gid < total) {
        uint32_t r = (uint32_t)(gid / n4);
        uint32_t j4 = (uint32_t)(gid % n4);
        uint32_t abs_r = ep.row0 + r;
        const float* routes = arena + ep.routes + (uint64_t)abs_r * ep.rs;
        const float4* base = reinterpret_cast<const float4*>(d_partial + (uint64_t)r * ep.top_k * ep.n) + j4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t slot = 0u; slot < ep.top_k; ++slot) {
            uint32_t expert = (uint32_t)routes[slot];
            if (expert >= ep.experts) continue;
            float4 v = base[(uint64_t)slot * n4];
            s0 = __fadd_rn(s0, v.x);
            s1 = __fadd_rn(s1, v.y);
            s2 = __fadd_rn(s2, v.z);
            s3 = __fadd_rn(s3, v.w);
        }
        if (ep.round_bf16) {
            s0 = mk_bf16(s0); s1 = mk_bf16(s1); s2 = mk_bf16(s2); s3 = mk_bf16(s3);
        }
        reinterpret_cast<float4*>(arena + ep.y + (uint64_t)abs_r * ep.ys)[j4] = make_float4(s0, s1, s2, s3);
    }
    if (threadIdx.x == 0u) pdl_trigger();
}

__global__ void k_moe_down_reduce(
    float* arena, const float* __restrict__ d_partial, MKExpert ep) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)ep.rows * ep.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / ep.n);
    uint32_t j = (uint32_t)(gid % ep.n);
    uint32_t abs_r = ep.row0 + r;
    const float* routes = arena + ep.routes + (uint64_t)abs_r * ep.rs;
    const float* base = d_partial + (uint64_t)r * ep.top_k * ep.n + j;
    float s = 0.0f;
    for (uint32_t slot = 0u; slot < ep.top_k; ++slot) {
        uint32_t expert = (uint32_t)routes[slot];
        if (expert >= ep.experts) continue;
        s = __fadd_rn(s, base[(uint64_t)slot * ep.n]);
    }
    arena[ep.y + (uint64_t)abs_r * ep.ys + j] = ep.round_bf16 ? mk_bf16(s) : s;
}

static __device__ __forceinline__ float mk_expert_dot_warp(
    const float* x, const uint8_t* w, const uint8_t* s, const uint8_t* amax, const uint8_t* denom,
    const MKExpert& ep, uint32_t expert, uint64_t row_idx, uint32_t lane) {
    float acc = 0.0f;
    if (ep.nvfp4) {
        uint32_t ng = ep.k >> 4;
        uint32_t g_base = lane << 2;
        if (g_base < ng) { (void)g_base; }
        for (uint32_t col = lane; col < ep.k; col += 32u) {
            uint64_t index = row_idx * ep.k + col;
            uint32_t raw = ((const uint8_t*)w)[ep.w + (index >> 1)];
            uint32_t code = (index & 1ull) ? (raw >> 4) : (raw & 15u);
            float scale = decode_fp8_e4m3_alu(s[ep.s + index / 16ull]);
            acc += (mk_fp4_e2m1(code) * scale) * x[col];
        }
        float sum = warp_sum(acc);
        if (lane == 0u) sum *= mk_load(amax, ep.amax, 0u, expert) / mk_load(denom, ep.denominator, 0u, 0u);
        return ep.round_bf16 ? mk_bf16(sum) : sum;
    } else {
        for (uint32_t col = lane; col < ep.k; col += 32u) {
            uint64_t index = row_idx * ep.k + col;
            float val = mk_fp8_e4m3(w[ep.w + index]) * decode_e8m0_alu(s[ep.s + index / 32ull]);
            acc += val * x[col];
        }
        float sum = warp_sum(acc);
        return ep.round_bf16 ? mk_bf16(sum) : sum;
    }
}

__global__ void k_mk_expert_gate_up(
    float* arena, const uint8_t* w, const uint8_t* s,
    const uint8_t* amax, const uint8_t* denom, MKExpert ep) {
    uint64_t task = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t total_tasks = (uint64_t)ep.rows * ep.top_k * ep.n;
    if (task >= total_tasks) return;
    uint32_t r = ep.row0 + (uint32_t)(task / ((uint64_t)ep.top_k * ep.n));
    uint64_t rem = task % ((uint64_t)ep.top_k * ep.n);
    uint32_t slot = (uint32_t)(rem / ep.n);
    uint32_t j = (uint32_t)(rem % ep.n);
    uint32_t expert = (uint32_t)arena[ep.routes + (uint64_t)r * ep.rs + slot];
    float val = 0.0f;
    if (expert < ep.experts) {
        uint64_t base = ((uint64_t)expert * ep.n + j) * 2ull;
        const float* x = arena + ep.x + (uint64_t)r * ep.xs;
        float gate = mk_expert_dot_warp(x, w, s, amax, denom, ep, expert, base, lane);
        float up = mk_expert_dot_warp(x, w, s, amax, denom, ep, expert, base + 1ull, lane);
        if (lane == 0u) {
            val = ((tanhf(gate / ep.gate_cap) * ep.gate_cap) * mk_sigmoid(gate)) * (tanhf(up / ep.up_cap) * ep.up_cap);
        }
    }
    if (lane == 0u) {
        arena[ep.y + (uint64_t)r * ep.ys + (uint64_t)slot * ep.n + j] = ep.round_bf16 ? mk_bf16(val) : val;
    }
}

__global__ void k_mk_expert_down(
    float* arena, const uint8_t* w, const uint8_t* s,
    const uint8_t* amax, const uint8_t* denom, MKExpert ep) {
    uint64_t task = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t total_tasks = (uint64_t)ep.rows * ep.n;
    if (task >= total_tasks) return;
    uint32_t r = ep.row0 + (uint32_t)(task / ep.n);
    uint32_t j = (uint32_t)(task % ep.n);
    const float* routes = arena + ep.routes + (uint64_t)r * ep.rs;
    float value = 0.0f;
    for (uint32_t slot = 0u; slot < ep.top_k; ++slot) {
        uint32_t expert = (uint32_t)routes[slot];
        if (expert >= ep.experts) continue;
        const float* x = arena + ep.x + (uint64_t)r * ep.xs + (uint64_t)slot * ep.k;
        float dot = mk_expert_dot_warp(x, w, s, amax, denom, ep, expert, (uint64_t)expert * ep.n + j, lane);
        if (lane == 0u) value = __fadd_rn(value, __fmul_rn(dot, routes[ep.top_k + slot]));
    }
    if (lane == 0u) {
        arena[ep.y + (uint64_t)r * ep.ys + j] = ep.round_bf16 ? mk_bf16(value) : value;
    }
}

static int dispatch_moe_kernel(
    CudaCtx* ctx, bool down, CudaBuf** bufs, const MKExpert& ep_in) {
    if (ep_in.rows == 0u) return 1;
    if ((ep_in.k & 15u) != 0u || ep_in.experts > 512u || ep_in.top_k > 16u || ep_in.top_k == 0u) {
        ctx->moe_cache_valid = false;
        if (!down) {
            uint64_t tasks = (uint64_t)ep_in.rows * ep_in.top_k * ep_in.n;
            uint32_t grid = (uint32_t)((tasks + 3ull) >> 2);
            if (grid > 0u) {
                k_mk_expert_gate_up<<<grid, 128, 0, ctx->stream>>>(
                    (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                    (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in);
                CUDA_OK(cudaGetLastError());
            }
        } else {
            uint64_t tasks = (uint64_t)ep_in.rows * ep_in.n;
            uint32_t grid = (uint32_t)((tasks + 3ull) >> 2);
            if (grid > 0u) {
                k_mk_expert_down<<<grid, 128, 0, ctx->stream>>>(
                    (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                    (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in);
                CUDA_OK(cudaGetLastError());
            }
        }
        return 1;
    }
    if (ep_in.rows == 1u) {
        ctx->moe_cache_valid = false;
        if (!down) {
            dim3 gdim((ep_in.n + 7u) >> 3, ep_in.top_k);
            if (gdim.x > 0u && gdim.y > 0u) {
                cudaError_t err;
                if (ep_in.nvfp4) {
                    err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_gate_up_row1<true>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in);
                } else {
                    err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_gate_up_row1<false>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in);
                }
                CUDA_OK(err);
            }
        } else {
            size_t part_floats = (size_t)ep_in.top_k * ep_in.n;
            if (!cuda_ensure_moe_part(ctx, part_floats)) return 0;
            float* d_partial = ctx->d_moe_part;
            dim3 gdim((ep_in.n + 15u) >> 4, ep_in.top_k);
            if (gdim.x > 0u && gdim.y > 0u) {
                cudaError_t err;
                if (ep_in.nvfp4) {
                    err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_row1_sub<true>,
                        (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in, d_partial);
                } else {
                    err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_row1_sub<false>,
                        (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep_in, d_partial);
                }
                CUDA_OK(err);
            }
            if ((ep_in.n & 3u) == 0u && (ep_in.y & 3u) == 0u && (ep_in.ys & 3u) == 0u) {
                uint32_t rgrid = ((ep_in.n >> 2) + 255u) >> 8;
                if (rgrid > 0u) CUDA_OK(pdl_launch(ctx, dim3(rgrid), dim3(256), 0, k_moe_down_reduce4, (float*)bufs[0]->dev, d_partial, ep_in));
            } else {
                uint32_t rgrid = (ep_in.n + 255u) >> 8;
                if (rgrid > 0u) {
                    k_moe_down_reduce<<<rgrid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, d_partial, ep_in);
                    CUDA_OK(cudaGetLastError());
                }
            }
        }
        return 1;
    }

    constexpr uint32_t TILE_ROWS = 512u;
    bool can_cache = (ep_in.rows <= TILE_ROWS);
    for (uint32_t off = 0u; off < ep_in.rows; off += TILE_ROWS) {
        MKExpert ep = ep_in;
        ep.row0 = ep_in.row0 + off;
        uint32_t rem = ep_in.rows - off;
        ep.rows = rem > TILE_ROWS ? TILE_ROWS : rem;
        bool use_tile8 = (ep.rows >= 16u);
        uint32_t tile_m = use_tile8 ? 8u : 4u;

        uint32_t P = ep.rows * ep.top_k;
        uint32_t act_exp = P < ep.experts ? P : ep.experts;
        uint32_t max_tiles = ((tile_m - 1u) * act_exp + P) / tile_m + 1u;
        if (max_tiles > P) max_tiles = P;

        size_t hdr_bytes = 16ull;
        size_t tiles_bytes = (size_t)max_tiles * sizeof(MoETile);
        size_t items_bytes = (((size_t)P * sizeof(uint32_t)) + 15ull) & ~15ull;
        size_t need_bytes = hdr_bytes + tiles_bytes + items_bytes;
        if (!cuda_ensure_moe_scratch(ctx, need_bytes)) return 0;

        uint8_t* scratch = (uint8_t*)ctx->d_moe_scratch;
        uint32_t* d_num_tiles = reinterpret_cast<uint32_t*>(scratch);
        MoETile* d_tiles = reinterpret_cast<MoETile*>(scratch + hdr_bytes);
        uint32_t* d_items = reinterpret_cast<uint32_t*>(scratch + hdr_bytes + tiles_bytes);

        bool cache_hit = down && can_cache && ctx->moe_cache_valid &&
            ctx->moe_routes_buf == bufs[0]->dev &&
            ctx->moe_routes_off == ep.routes &&
            ctx->moe_rs == ep.rs &&
            ctx->moe_row0 == ep.row0 &&
            ctx->moe_rows == ep.rows &&
            ctx->moe_experts == ep.experts &&
            ctx->moe_top_k == ep.top_k;

        if (!cache_hit) {
            cudaError_t berr;
            if (use_tile8) {
                berr = pdl_launch(ctx, dim3(1), dim3(256), 0, k_moe_build_groups<8>,
                    (const float*)bufs[0]->dev, ep, d_num_tiles, d_tiles, d_items);
            } else {
                berr = pdl_launch(ctx, dim3(1), dim3(256), 0, k_moe_build_groups<4>,
                    (const float*)bufs[0]->dev, ep, d_num_tiles, d_tiles, d_items);
            }
            CUDA_OK(berr);
            if (!down && can_cache) {
                ctx->moe_cache_valid = true;
                ctx->moe_routes_buf = bufs[0]->dev;
                ctx->moe_routes_off = ep.routes;
                ctx->moe_rs = ep.rs;
                ctx->moe_row0 = ep.row0;
                ctx->moe_rows = ep.rows;
                ctx->moe_experts = ep.experts;
                ctx->moe_top_k = ep.top_k;
            } else {
                ctx->moe_cache_valid = false;
            }
        } else {
            ctx->moe_cache_valid = false;
        }

        if (!down) {
            uint32_t cols = use_tile8 ? 16u : 8u;
            dim3 gdim((ep.n + cols - 1u) / cols, max_tiles);
            if (gdim.x > 0u && gdim.y > 0u) {
                cudaError_t err;
                if (use_tile8) {
                    if (ep.nvfp4) {
                        err = pdl_launch(ctx, gdim, dim3(256), 0, k_moe_gate_up_grouped<8, true>,
                            (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items);
                    } else {
                        err = pdl_launch(ctx, gdim, dim3(256), 0, k_moe_gate_up_grouped<8, false>,
                            (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items);
                    }
                } else {
                    if (ep.nvfp4) {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_gate_up_grouped<4, true>,
                            (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items);
                    } else {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_gate_up_grouped<4, false>,
                            (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items);
                    }
                }
                CUDA_OK(err);
            }
        } else {
            size_t part_floats = (size_t)P * ep.n;
            if (!cuda_ensure_moe_part(ctx, part_floats)) return 0;
            float* d_partial = ctx->d_moe_part;
            dim3 gdim((ep.n + 15u) >> 4, max_tiles);
            if (gdim.x > 0u && gdim.y > 0u) {
                cudaError_t err;
                if (use_tile8) {
                    if (ep.nvfp4) {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_grouped<8, true>,
                            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items, d_partial);
                    } else {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_grouped<8, false>,
                            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items, d_partial);
                    }
                } else {
                    if (ep.nvfp4) {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_grouped<4, true>,
                            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items, d_partial);
                    } else {
                        err = pdl_launch(ctx, gdim, dim3(128), 0, k_moe_down_grouped<4, false>,
                            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            (const uint8_t*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, ep,
                            d_num_tiles, d_tiles, d_items, d_partial);
                    }
                }
                CUDA_OK(err);
            }
            if ((ep.n & 3u) == 0u && (ep.y & 3u) == 0u && (ep.ys & 3u) == 0u) {
                uint32_t rgrid = (uint32_t)(((uint64_t)ep.rows * (ep.n >> 2) + 255ull) >> 8);
                if (rgrid > 0u) {
                    CUDA_OK(pdl_launch(ctx, dim3(rgrid), dim3(256), 0, k_moe_down_reduce4, (float*)bufs[0]->dev, d_partial, ep));
                }
            } else {
                uint32_t rgrid = (uint32_t)(((uint64_t)ep.rows * ep.n + 255ull) >> 8);
                if (rgrid > 0u) {
                    k_moe_down_reduce<<<rgrid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, d_partial, ep);
                    CUDA_OK(cudaGetLastError());
                }
            }
        }
    }
    return 1;
}

// ---- Two-Stage & Single-Stage Argmax ----

__global__ void k_mk_dec_argmax_part(const float* arena, float* P, MK p) {
    __shared__ float best_v[32];
    __shared__ uint32_t best_i[32], bad[32];
    uint32_t r = blockIdx.x / p.every;
    uint32_t g = blockIdx.x % p.every;
    if (r >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t warp = lid >> 5;
    const float* x = arena + p.x + (uint64_t)(p.row0 + r) * p.xs;
    uint32_t lo = g * p.m;
    uint32_t hi = lo + p.m;
    if (hi > p.n) hi = p.n;
    float best = -INFINITY;
    uint32_t index = 0xffffffffu, invalid = 0u;
    for (uint32_t i = lo + lid; i < hi; i += tg) {
        float v = x[i];
        invalid |= isfinite(v) ? 0u : 1u;
        if (v > best) { best = v; index = i; }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(FULL_MASK, best, d);
        uint32_t oi = __shfl_down_sync(FULL_MASK, index, d);
        if (ov > best || (ov == best && oi < index)) { best = ov; index = oi; }
    }
    uint32_t any_bad = warp_max_u32(invalid);
    uint32_t nwarp = (tg + 31u) >> 5;
    if (lane == 0u) { best_v[warp] = best; best_i[warp] = index; bad[warp] = any_bad; }
    __syncthreads();
    if (warp != 0u) return;
    float bv = (lane < nwarp) ? best_v[lane] : -INFINITY;
    uint32_t bi = (lane < nwarp) ? best_i[lane] : 0xffffffffu;
    uint32_t bb = (lane < nwarp) ? bad[lane] : 0u;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(FULL_MASK, bv, d);
        uint32_t oi = __shfl_down_sync(FULL_MASK, bi, d);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    bb = warp_max_u32(bb);
    if (lane == 0u) {
        float* o = P + ((uint64_t)r * p.every + g) * 3ull;
        o[0] = bv;
        o[1] = __uint_as_float(bi);
        o[2] = __uint_as_float(bb);
    }
}

__global__ void k_mk_dec_argmax_final(float* arena, const float* P, MK p) {
    __shared__ float best_v[32];
    __shared__ uint32_t best_i[32], bad[32];
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t warp = lid >> 5;
    float best = -INFINITY;
    uint32_t index = 0xffffffffu, invalid = 0u;
    for (uint32_t g = lid; g < p.every; g += tg) {
        const float* q = P + ((uint64_t)r * p.every + g) * 3ull;
        float v = q[0];
        uint32_t i = __float_as_uint(q[1]);
        invalid |= __float_as_uint(q[2]);
        if (v > best || (v == best && i < index)) { best = v; index = i; }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(FULL_MASK, best, d);
        uint32_t oi = __shfl_down_sync(FULL_MASK, index, d);
        if (ov > best || (ov == best && oi < index)) { best = ov; index = oi; }
    }
    uint32_t any_bad = warp_max_u32(invalid);
    uint32_t nwarp = (tg + 31u) >> 5;
    if (lane == 0u) { best_v[warp] = best; best_i[warp] = index; bad[warp] = any_bad; }
    __syncthreads();
    if (warp != 0u) return;
    float bv = (lane < nwarp) ? best_v[lane] : -INFINITY;
    uint32_t bi = (lane < nwarp) ? best_i[lane] : 0xffffffffu;
    uint32_t bb = (lane < nwarp) ? bad[lane] : 0u;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_down_sync(FULL_MASK, bv, d);
        uint32_t oi = __shfl_down_sync(FULL_MASK, bi, d);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    bb = warp_max_u32(bb);
    if (lane == 0u) {
        arena[p.y + (uint64_t)(p.row0 + r) * p.ys] = __uint_as_float(bb ? 0xffffffffu : bi);
    }
}

__global__ void k_mk_argmax(float* arena, MK p) {
    __shared__ float best_v[32];
    __shared__ uint32_t best_i[32], bad[32];
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t warp = lid >> 5;
    uint32_t row = p.row0 + r;
    const float* x = arena + p.x + (uint64_t)row * p.xs;
    float best = -INFINITY;
    uint32_t index = 0xffffffffu, invalid = 0u;
    for (uint32_t i = lid; i < p.n; i += tg) {
        float v = x[i];
        invalid |= isfinite(v) ? 0u : 1u;
        if (v > best || (v == best && i < index)) { best = v; index = i; }
    }
    float top = warp_max(best);
    uint32_t winner = warp_min_u32(best == top ? index : 0xffffffffu);
    uint32_t any_bad = warp_max_u32(invalid);
    uint32_t nwarp = (tg + 31u) >> 5;
    if (lane == 0u) { best_v[warp] = top; best_i[warp] = winner; bad[warp] = any_bad; }
    __syncthreads();
    if (warp != 0u) return;
    float v = (lane < nwarp) ? best_v[lane] : -INFINITY;
    uint32_t i = (lane < nwarp) ? best_i[lane] : 0xffffffffu;
    uint32_t b = (lane < nwarp) ? bad[lane] : 0u;
    float t = warp_max(v);
    uint32_t w = warp_min_u32(v == t ? i : 0xffffffffu);
    b = warp_max_u32(b);
    if (lane == 0u) arena[p.y + (uint64_t)row * p.ys] = __uint_as_float(b ? 0xffffffffu : w);
}

__global__ void k_mk_select_halves(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    uint32_t half_n = p.m;
    bool second = c >= half_n;
    uint32_t k = second ? (c - half_n) : c;
    uint32_t g = k / p.dim;
    uint32_t d = k % p.dim;
    uint32_t src_c = g * (2u * p.dim) + (second ? p.dim : 0u) + d;
    arena[p.y + (uint64_t)row * p.ys + c] = arena[p.x + (uint64_t)row * p.xs + src_c];
}

__global__ void k_mk_copy_slot(const float* arena, float* dst, MK p) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    dst[(uint64_t)(p.row0 + r) * p.ys + p.y + c] = arena[p.x + (uint64_t)(p.pos + r) * p.xs + c];
}

__global__ void k_mk_copy_slots4(const float* arena, float* dst, MKX x) {
    const MK& p = x.p;
    uint32_t width = p.n;
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * width;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / width);
    uint32_t c = (uint32_t)(gid % width);
    if (x.act_a != 0u) {
        uint64_t dst_row_base = (uint64_t)(p.row0 + r) * (p.ys >> 2);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t k = 0u; k < x.count; ++k) {
            const MKMat& m = x.mat[k];
            if (c < (m.m >> 2)) {
                const float4 v = reinterpret_cast<const float4*>(arena + m.y + (uint64_t)(p.pos + r) * m.ys)[c];
                dst4[dst_row_base + (m.w >> 2) + c] = v;
            }
        }
    } else {
        uint64_t dst_row_base = (uint64_t)(p.row0 + r) * p.ys;
        for (uint32_t k = 0u; k < x.count; ++k) {
            const MKMat& m = x.mat[k];
            if (c < m.m) {
                dst[dst_row_base + m.w + c] = arena[m.y + (uint64_t)(p.pos + r) * m.ys + c];
            }
        }
    }
}

__global__ void k_mk_loopcd_contrast_fixed(float* arena, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    float strong = arena[p.x + (uint64_t)row * p.xs + c];
    float weak = arena[p.y + (uint64_t)row * p.ys + c];
    float out = strong + p.scale * (strong - weak);
    if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
    arena[p.z + (uint64_t)row * p.zs + c] = out;
}

__global__ void k_mk_loopcd_contrast_adaptive(float* arena, MK p) {
    __shared__ float tg_m1[8], tg_m2[8], tg_d[8];
    uint32_t r = blockIdx.x;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint32_t row = p.row0 + r;
    const float* strong_row = arena + p.x + (uint64_t)row * p.xs;

    float m1 = -INFINITY, m2 = -INFINITY;
    for (uint32_t c = tid; c < p.n; c += 256u) {
        float v = strong_row[c];
        if (!isfinite(v)) continue;
        if (v >= m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float o1 = __shfl_down_sync(FULL_MASK, m1, d);
        float o2 = __shfl_down_sync(FULL_MASK, m2, d);
        if (o1 >= m1) { m2 = fmaxf(m1, o2); m1 = o1; }
        else if (o1 > m2) { m2 = o1; }
    }
    if (lane == 0u) { tg_m1[warp] = m1; tg_m2[warp] = m2; }
    __syncthreads();
    if (tid == 0u) {
        float rm1 = -INFINITY, rm2 = -INFINITY;
        for (uint32_t s = 0u; s < 8u; ++s) {
            float o1 = tg_m1[s], o2 = tg_m2[s];
            if (o1 >= rm1) { rm2 = fmaxf(rm1, o2); rm1 = o1; }
            else if (o1 > rm2) { rm2 = o1; }
        }
        tg_m1[0] = rm1; tg_m2[0] = rm2;
    }
    __syncthreads();

    float max1 = tg_m1[0], max2 = tg_m2[0];
    float denom_acc = 0.0f;
    if (isfinite(max1)) {
        for (uint32_t c = tid; c < p.n; c += 256u) {
            float v = strong_row[c];
            if (isfinite(v)) denom_acc += expf(v - max1);
        }
    }
    denom_acc = warp_sum(denom_acc);
    if (lane == 0u) tg_d[warp] = denom_acc;
    __syncthreads();
    if (tid == 0u) {
        float z = 0.0f;
        for (uint32_t s = 0u; s < 8u; ++s) z += tg_d[s];
        float w = 0.0f;
        if (p.scale != 0.0f && isfinite(max1) && z > 0.0f && isfinite(z)) {
            float p1 = 1.0f / z;
            float p2 = isfinite(max2) ? (expf(max2 - max1) / z) : 0.0f;
            float gap = fminf(fmaxf(p1 - p2, 0.0f), 1.0f);
            w = p.scale * (1.0f - gap);
        }
        tg_d[0] = w;
    }
    __syncthreads();
    float w = tg_d[0];
    const float* weak_row = arena + p.y + (uint64_t)row * p.ys;
    float* out_row = arena + p.z + (uint64_t)row * p.zs;
    for (uint32_t c = tid; c < p.n; c += 256u) {
        float s = strong_row[c];
        float out = (w == 0.0f) ? s : (s + w * (s - weak_row[c]));
        if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
        out_row[c] = out;
    }
}

__global__ void k_mk_scatter_embeds(float* arena, const float* vis_buf, const int32_t* row_map, MK p) {
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (gid >= total) return;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    int32_t src = row_map[r];
    if (src < 0) return;
    float v = vis_buf[p.x + (uint64_t)(uint32_t)src * p.xs + c];
    if (p.flags & MK_ROUND_OUT) v = mk_bf16(v);
    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + c] = v;
}


// ---- Wave C2 LoopCD Adaptive 2-Pass & Inkling Fused Kernels ----

__device__ __forceinline__ float4 mk_fast_load4(const uint8_t* base, uint64_t offset, uint32_t dtype, uint64_t idx4) {
    if (dtype == 2u) return mk_load_bf16_4(base, offset, idx4);
    if (dtype == 0u && ((offset + idx4 * 16ull) & 15ull) == 0ull) {
        return reinterpret_cast<const float4*>(base + offset)[idx4];
    }
    uint64_t b = idx4 << 2;
    return make_float4(
        mk_load(base, offset, dtype, b + 0ull),
        mk_load(base, offset, dtype, b + 1ull),
        mk_load(base, offset, dtype, b + 2ull),
        mk_load(base, offset, dtype, b + 3ull));
}

__device__ __forceinline__ void mk_loopcd_merge(float& m1, float& m2, float& z, float o1, float o2, float oz) {
    if (oz <= 0.0f) return;
    if (z <= 0.0f) { m1 = o1; m2 = o2; z = oz; return; }
    if (o1 >= m1) {
        z = z * expf(m1 - o1) + oz;
        m2 = fmaxf(m1, o2);
        m1 = o1;
    } else {
        z = z + oz * expf(o1 - m1);
        if (o1 > m2) m2 = o1;
    }
}

__global__ void k_mk_loopcd_adaptive_part(const float* arena, float* P, MK p) {
    __shared__ float tg_m1[32], tg_m2[32], tg_z[32];
    uint32_t r = blockIdx.x / p.every;
    uint32_t g = blockIdx.x % p.every;
    if (r >= p.rows || p.n == 0u) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t simd = lid >> 5;
    uint32_t nsimd = (tg + 31u) >> 5;
    const float* strong_row = arena + p.x + (uint64_t)(p.row0 + r) * p.xs;
    uint32_t lo = g * p.m;
    uint32_t hi = lo + p.m;
    if (hi > p.n) hi = p.n;
    float m1 = -INFINITY, m2 = -INFINITY, z = 0.0f;
    for (uint32_t i = lo + lid; i < hi; i += tg) {
        float v = strong_row[i];
        if (!isfinite(v)) continue;
        mk_loopcd_merge(m1, m2, z, v, -INFINITY, 1.0f);
    }
    #pragma unroll
    for (uint32_t d = 16u; d > 0u; d >>= 1) {
        float o1 = __shfl_down_sync(FULL_MASK, m1, d);
        float o2 = __shfl_down_sync(FULL_MASK, m2, d);
        float oz = __shfl_down_sync(FULL_MASK, z, d);
        mk_loopcd_merge(m1, m2, z, o1, o2, oz);
    }
    if (lane == 0u) { tg_m1[simd] = m1; tg_m2[simd] = m2; tg_z[simd] = z; }
    __syncthreads();
    if (simd == 0u) {
        m1 = (lane < nsimd) ? tg_m1[lane] : -INFINITY;
        m2 = (lane < nsimd) ? tg_m2[lane] : -INFINITY;
        z  = (lane < nsimd) ? tg_z[lane]  : 0.0f;
        #pragma unroll
        for (uint32_t d = 16u; d > 0u; d >>= 1) {
            float o1 = __shfl_down_sync(FULL_MASK, m1, d);
            float o2 = __shfl_down_sync(FULL_MASK, m2, d);
            float oz = __shfl_down_sync(FULL_MASK, z, d);
            mk_loopcd_merge(m1, m2, z, o1, o2, oz);
        }
        if (lane == 0u) {
            float* o = P + ((uint64_t)r * p.every + g) * 3ull;
            o[0] = m1; o[1] = m2; o[2] = z;
        }
    }
}

__global__ void k_mk_loopcd_adaptive_apply(float* arena, const float* P, MK p) {
    __shared__ float sh_w[1];
    uint32_t r = blockIdx.x / p.every;
    uint32_t g = blockIdx.x % p.every;
    if (r >= p.rows || p.n == 0u) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t simd = lid >> 5;
    if (simd == 0u) {
        float m1 = -INFINITY, m2 = -INFINITY, z = 0.0f;
        for (uint32_t k = lane; k < p.every; k += 32u) {
            const float* q = P + ((uint64_t)r * p.every + k) * 3ull;
            mk_loopcd_merge(m1, m2, z, q[0], q[1], q[2]);
        }
        #pragma unroll
        for (uint32_t d = 16u; d > 0u; d >>= 1) {
            float o1 = __shfl_down_sync(FULL_MASK, m1, d);
            float o2 = __shfl_down_sync(FULL_MASK, m2, d);
            float oz = __shfl_down_sync(FULL_MASK, z, d);
            mk_loopcd_merge(m1, m2, z, o1, o2, oz);
        }
        if (lane == 0u) {
            float w = 0.0f;
            if (p.scale != 0.0f && isfinite(m1) && z > 0.0f && isfinite(z)) {
                float p1 = 1.0f / z;
                float p2 = isfinite(m2) ? (expf(m2 - m1) / z) : 0.0f;
                float gap = fminf(fmaxf(p1 - p2, 0.0f), 1.0f);
                w = p.scale * (1.0f - gap);
            }
            sh_w[0] = w;
        }
    }
    __syncthreads();
    float w = sh_w[0];
    uint32_t row = p.row0 + r;
    const float* strong_row = arena + p.x + (uint64_t)row * p.xs;
    const float* weak_row = arena + p.y + (uint64_t)row * p.ys;
    float* out_row = arena + p.z + (uint64_t)row * p.zs;
    uint32_t lo = g * p.m;
    uint32_t hi = lo + p.m;
    if (hi > p.n) hi = p.n;
    for (uint32_t i = lo + lid; i < hi; i += tg) {
        float s = strong_row[i];
        float out = (w == 0.0f) ? s : (s + w * (s - weak_row[i]));
        if (p.flags & MK_ROUND_BF16) out = mk_bf16(out);
        out_row[i] = out;
    }
}

__global__ void k_mk_add_norm_2048(const uint8_t* w, float* arena, MK p) {
    __shared__ float partial[17];
    uint32_t lid = threadIdx.x;
    uint32_t lane = lid & 31u;
    uint32_t simd = lid >> 5;
    uint32_t base = lid << 2;
    float r[4], acc = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t c = base + j;
        r[j] = arena[p.x + c] + arena[p.y + c];
        arena[p.z + c] = r[j];
        acc += r[j] * r[j];
    }
    acc = warp_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    __syncthreads();
    if (simd == 0u) {
        acc = warp_sum(lane < 16u ? partial[lane] : 0.0f);
        if (lane == 0u) partial[16] = rsqrtf(acc / 2048.0f + p.eps);
    }
    __syncthreads();
    float inv = partial[16];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t c = base + j;
        arena[p.every + c] = mk_load(w, p.w, p.dtype, c) * (r[j] * inv);
    }
}

__global__ void k_mk_add_norm_vec(const uint8_t* w, float* arena, MK p) {
    __shared__ float partial[33];
    pdl_wait();
    uint32_t tgid = blockIdx.x;
    if (tgid >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t simd = lid >> 5;
    uint32_t nsimds = tg >> 5;
    uint32_t row = p.row0 + tgid;
    bool active = (lid * 4u < p.n);
    const float4* ap = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)row * p.xs);
    const float4* bp = reinterpret_cast<const float4*>(arena + p.y + (uint64_t)row * p.ys);
    float4* rp = reinterpret_cast<float4*>(arena + p.z + (uint64_t)row * p.zs);
    float4* op = reinterpret_cast<float4*>(arena + p.every + (uint64_t)row * p.pad_k);
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        float4 a = ap[lid], b = bp[lid];
        rv = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        if (p.flags & 64u) {
            rv.x = mk_bf16(rv.x); rv.y = mk_bf16(rv.y); rv.z = mk_bf16(rv.z); rv.w = mk_bf16(rv.w);
        }
        rp[lid] = rv;
    }
    float d = active ? (rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w) : 0.0f;
    float acc = warp_sum(d);
    if (lane == 0u) partial[simd] = acc;
    __syncthreads();
    if (simd == 0u) {
        float tot = warp_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = rsqrtf(tot / (float)p.n + p.eps);
    }
    __syncthreads();
    if (active) {
        float inv = partial[32];
        float v0 = rv.x * inv, v1 = rv.y * inv, v2 = rv.z * inv, v3 = rv.w * inv;
        if (p.flags & MK_ROUND_BF16) {
            v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3);
        }
        if (p.flags & MK_HAS_WEIGHT) {
            float4 wv = mk_fast_load4(w, p.w, p.dtype, lid);
            v0 *= wv.x; v1 *= wv.y; v2 *= wv.z; v3 *= wv.w;
        }
        if (p.flags & MK_ROUND_OUT) {
            v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3);
        }
        op[lid] = make_float4(v0, v1, v2, v3);
    }
    if (lid == 0u) pdl_trigger();
}

__global__ void k_mk_inkling_merge_norm_vec(const uint8_t* w, float* arena, MK p) {
    __shared__ float partial[33];
    uint32_t tgid = blockIdx.x;
    if (tgid >= p.rows) return;
    uint32_t lid = threadIdx.x;
    uint32_t tg = blockDim.x;
    uint32_t lane = lid & 31u;
    uint32_t simd = lid >> 5;
    uint32_t nsimds = tg >> 5;
    uint32_t row = p.row0 + tgid;
    bool active = (lid * 4u < p.n);
    const float4* hp = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)row * p.xs);
    const float4* mp = reinterpret_cast<const float4*>(arena + p.y + (uint64_t)row * p.ys);
    const float4* gp0 = reinterpret_cast<const float4*>(arena + p.z + (uint64_t)row * p.zs);
    const float4* gp1 = reinterpret_cast<const float4*>(arena + p.z + (uint64_t)row * p.zs + p.n);
    float4* op = reinterpret_cast<float4*>(arena + p.every + (uint64_t)row * p.pad_k);
    float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        float4 hid = hp[lid], msg = mp[lid], g0 = gp0[lid], g1 = gp1[lid];
        mv.x = (1.0f - tanhf(g0.x)) * hid.x + tanhf(g1.x) * msg.x;
        mv.y = (1.0f - tanhf(g0.y)) * hid.y + tanhf(g1.y) * msg.y;
        mv.z = (1.0f - tanhf(g0.z)) * hid.z + tanhf(g1.z) * msg.z;
        mv.w = (1.0f - tanhf(g0.w)) * hid.w + tanhf(g1.w) * msg.w;
        if (p.flags & 64u) {
            mv.x = mk_bf16(mv.x); mv.y = mk_bf16(mv.y); mv.z = mk_bf16(mv.z); mv.w = mk_bf16(mv.w);
        }
    }
    float d = active ? (mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w) : 0.0f;
    float acc = warp_sum(d);
    if (lane == 0u) partial[simd] = acc;
    __syncthreads();
    if (simd == 0u) {
        float tot = warp_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = rsqrtf(tot / (float)p.n + p.eps);
    }
    __syncthreads();
    if (!active) return;
    float inv = partial[32];
    float v0 = mv.x * inv, v1 = mv.y * inv, v2 = mv.z * inv, v3 = mv.w * inv;
    if (p.flags & MK_ROUND_BF16) {
        v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3);
    }
    if (p.flags & MK_HAS_WEIGHT) {
        float4 wv = mk_fast_load4(w, p.w, p.dtype, lid);
        v0 *= wv.x; v1 *= wv.y; v2 *= wv.z; v3 *= wv.w;
    }
    if (p.flags & MK_ROUND_OUT) {
        v0 = mk_bf16(v0); v1 = mk_bf16(v1); v2 = mk_bf16(v2); v3 = mk_bf16(v3);
    }
    op[lid] = make_float4(v0, v1, v2, v3);
}

template <uint32_t TG, uint32_t SIMDS, uint32_t MODE>
__global__ void k_mk_depth_reg(float* arena, const uint8_t* query, const uint8_t* norm_w, MK p) {
    __shared__ float partials[SIMDS][8];
    __shared__ float weights[8];
    pdl_wait();
    uint32_t tid = threadIdx.x;
    uint32_t d4 = tid;
    bool active = (d4 * 4u < p.n);
    float4 q = active ? __ldg(reinterpret_cast<const float4*>(query + p.w) + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t group = blockIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t simd = tid >> 5;
    uint32_t row = p.row0 + group;
    auto load_v = [&](uint32_t c) -> float4 {
        if (!active || c >= p.heads) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return (c < p.m)
            ? __ldg(reinterpret_cast<const float4*>(arena + p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n) + d4)
            : __ldg(reinterpret_cast<const float4*>(arena + p.y + (uint64_t)row * p.ys) + d4);
    };
    float4 v0 = load_v(0u);
    float4 v1 = load_v(1u);
    float4 v2 = load_v(2u);
    float4 v3 = load_v(3u);
    float4 v4 = load_v(4u);
    float4 v5 = load_v(5u);
    float4 v6 = load_v(6u);
    float4 v7 = load_v(7u);
    auto dot_q = [&](float4 vc) -> float {
        return q.x * vc.x + q.y * vc.y + q.z * vc.z + q.w * vc.w;
    };
    float d0 = dot_q(v0), d1 = dot_q(v1), d2 = dot_q(v2), d3 = dot_q(v3);
    float s0, s1, s2, s3, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    warp_sum4_tree(d0, d1, d2, d3, s0, s1, s2, s3);
    if (p.heads > 4u) {
        float d4v = dot_q(v4), d5 = dot_q(v5), d6 = dot_q(v6), d7 = dot_q(v7);
        warp_sum4_tree(d4v, d5, d6, d7, s4, s5, s6, s7);
    }
    if (lane == 0u) {
        if (0u < p.heads) partials[simd][0] = s0;
        if (1u < p.heads) partials[simd][1] = s1;
        if (2u < p.heads) partials[simd][2] = s2;
        if (3u < p.heads) partials[simd][3] = s3;
        if (4u < p.heads) partials[simd][4] = s4;
        if (5u < p.heads) partials[simd][5] = s5;
        if (6u < p.heads) partials[simd][6] = s6;
        if (7u < p.heads) partials[simd][7] = s7;
    }
    __syncthreads();
    if (simd == 0u) {
        float dot_c = 0.0f;
        if (lane < p.heads) {
            float dot_a = 0.0f, dot_b = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s + 1u < SIMDS; s += 2u) {
                dot_a += partials[s][lane];
                dot_b += partials[s + 1u][lane];
            }
            if constexpr ((SIMDS & 1u) != 0u) dot_a += partials[SIMDS - 1u][lane];
            dot_c = dot_a + dot_b;
        }
        float logit = (lane < p.heads) ? (dot_c * p.scale) : -INFINITY;
        float m = warp_max(logit);
        float ew = (lane < p.heads) ? expf(logit - m) : 0.0f;
        float denom = warp_sum(ew);
        if (lane < p.heads) weights[lane] = ew / denom;
    }
    __syncthreads();
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto accum_v = [&](uint32_t c, float4 vc) {
        if (c >= p.heads) return;
        float wc = weights[c];
        val.x = fmaf(wc, vc.x, val.x);
        val.y = fmaf(wc, vc.y, val.y);
        val.z = fmaf(wc, vc.z, val.z);
        val.w = fmaf(wc, vc.w, val.w);
    };
    accum_v(0u, v0);
    accum_v(1u, v1);
    accum_v(2u, v2);
    accum_v(3u, v3);
    accum_v(4u, v4);
    accum_v(5u, v5);
    accum_v(6u, v6);
    accum_v(7u, v7);

    if constexpr (MODE == 0u) {
        if (active) reinterpret_cast<float4*>(arena + p.z + (uint64_t)row * p.zs)[d4] = val;
    } else if constexpr (MODE == 1u) {
        float s = warp_sum(active ? (val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w) : 0.0f);
        if (lane == 0u) partials[simd][0] = s;
        __syncthreads();
        if (simd == 0u) {
            float tot = warp_sum(lane < SIMDS ? partials[lane][0] : 0.0f);
            if (lane == 0u) weights[0] = rsqrtf(tot / (float)p.n + p.eps);
        }
        __syncthreads();
        if (active) {
            float inv = weights[0];
            float o0 = val.x * inv, o1 = val.y * inv, o2 = val.z * inv, o3 = val.w * inv;
            if (p.flags & MK_ROUND_BF16) {
                o0 = mk_bf16(o0); o1 = mk_bf16(o1); o2 = mk_bf16(o2); o3 = mk_bf16(o3);
            }
            if (p.flags & MK_HAS_WEIGHT) {
                float4 wv = mk_fast_load4(norm_w, p.s, p.sdtype, d4);
                o0 *= wv.x; o1 *= wv.y; o2 *= wv.z; o3 *= wv.w;
            }
            if (p.flags & MK_ROUND_OUT) {
                o0 = mk_bf16(o0); o1 = mk_bf16(o1); o2 = mk_bf16(o2); o3 = mk_bf16(o3);
            }
            reinterpret_cast<float4*>(arena + p.z + (uint64_t)row * p.zs)[d4] = make_float4(o0, o1, o2, o3);
        }
    }
    if constexpr (MODE == 2u) {
        if (active) reinterpret_cast<float4*>(arena + p.z + (uint64_t)row * p.zs)[d4] = val;
        float4 inp = active ? __ldg(reinterpret_cast<const float4*>(arena + p.every + (uint64_t)row * p.pad_k) + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float s0 = warp_sum(active ? (inp.x * inp.x + inp.y * inp.y + inp.z * inp.z + inp.w * inp.w) : 0.0f);
        float s1 = warp_sum(active ? (val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w) : 0.0f);
        if (lane == 0u) { partials[simd][0] = s0; partials[simd][1] = s1; }
        __syncthreads();
        if (simd == 0u) {
            float tot0 = warp_sum(lane < SIMDS ? partials[lane][0] : 0.0f);
            float tot1 = warp_sum(lane < SIMDS ? partials[lane][1] : 0.0f);
            if (lane == 0u) {
                weights[0] = rsqrtf(tot0 / (float)p.n + p.eps);
                weights[1] = rsqrtf(tot1 / (float)p.n + p.eps);
            }
        }
        __syncthreads();
        if (active) {
            float o00 = inp.x * weights[0], o01 = inp.y * weights[0], o02 = inp.z * weights[0], o03 = inp.w * weights[0];
            float o10 = val.x * weights[1], o11 = val.y * weights[1], o12 = val.z * weights[1], o13 = val.w * weights[1];
            if (p.flags & (MK_ROUND_BF16 | MK_ROUND_OUT)) {
                o00 = mk_bf16(o00); o01 = mk_bf16(o01); o02 = mk_bf16(o02); o03 = mk_bf16(o03);
                o10 = mk_bf16(o10); o11 = mk_bf16(o11); o12 = mk_bf16(o12); o13 = mk_bf16(o13);
            }
            reinterpret_cast<float4*>(arena + p.rot + (uint64_t)row * p.kind)[d4] = make_float4(o00, o01, o02, o03);
            reinterpret_cast<float4*>(arena + p.rot + (uint64_t)row * p.kind + p.n)[d4] = make_float4(o10, o11, o12, o13);
        }
    }
    if (tid == 0u) pdl_trigger();
}

__global__ void k_mk_store_inkling_short_conv_ring(float* ring, const uint8_t* w, float* arena, MK p, const uint32_t* __restrict__ d_pos) {
    pdl_wait();
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < p.n) {
        uint32_t row = p.row0;
        uint32_t position = resolve_pos(p.pos, d_pos) + row;
        uint32_t slot = position % p.capacity;
        float xval = arena[p.x + (uint64_t)row * p.xs + c];
        ring[(uint64_t)slot * p.n + c] = xval;
        float acc = 0.0f;
        if (p.dtype == 2u && p.taps == 4u && (((uintptr_t)(w + p.w)) & 7ull) == 0ull) {
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(w + p.w) + c);
            uint16_t kw[4] = {
                (uint16_t)(w4.x & 0xffffu), (uint16_t)(w4.x >> 16),
                (uint16_t)(w4.y & 0xffffu), (uint16_t)(w4.y >> 16)
            };
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t back = 3u - k;
                float value = (back > position) ? 0.0f
                    : (back == 0u ? xval : ring[(uint64_t)mk_ring_back(slot, back, p.capacity) * p.n + c]);
                acc += mk_bf16_u16_to_f32(kw[k]) * mk_bf16(value);
            }
            acc = mk_bf16(acc);
        } else {
            for (uint32_t k = 0u; k < p.taps; ++k) {
                uint32_t back = p.taps - 1u - k;
                float value = (back > position) ? 0.0f
                    : (back == 0u ? xval : ring[(uint64_t)mk_ring_back(slot, back, p.capacity) * p.n + c]);
                if (p.dtype == 1u) value = __half2float(__float2half(value));
                else if (p.dtype == 2u) value = mk_bf16(value);
                acc += mk_load(w, p.w, p.dtype, (uint64_t)c * p.taps + k) * value;
            }
            if (p.dtype == 1u) acc = __half2float(__float2half(acc));
            else if (p.dtype == 2u) acc = mk_bf16(acc);
        }
        float output = (acc + xval) * p.scale;
        if (p.flags & MK_ROUND_BF16) output = mk_bf16(output);
        arena[p.z + (uint64_t)row * p.zs + c] = output;
    }
    if (threadIdx.x == 0u) pdl_trigger();
}

__global__ void k_mk_store_inkling_short_conv_ring_batch(float* ring, const uint8_t* w, float* arena, MK p, const uint32_t* __restrict__ d_pos) {
    pdl_wait();
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = (uint32_t)(gid / p.n);
    uint32_t c = (uint32_t)(gid % p.n);
    if (r < p.rows) {
        uint32_t row = p.row0 + r;
        uint32_t position = resolve_pos(p.pos, d_pos) + row;
        uint32_t slot = position % p.capacity;
        float xval = arena[p.x + (uint64_t)row * p.xs + c];
        ring[(uint64_t)slot * p.n + c] = xval;
        float acc = 0.0f;
        if (p.dtype == 2u && p.taps == 4u && (((uintptr_t)(w + p.w)) & 7ull) == 0ull) {
            uint2 w4 = __ldg(reinterpret_cast<const uint2*>(w + p.w) + c);
            uint16_t kw[4] = {
                (uint16_t)(w4.x & 0xffffu), (uint16_t)(w4.x >> 16),
                (uint16_t)(w4.y & 0xffffu), (uint16_t)(w4.y >> 16)
            };
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t back = 3u - k;
                float value = 0.0f;
                if (back <= position) {
                    if (back <= r) value = arena[p.x + (uint64_t)(row - back) * p.xs + c];
                    else value = ring[(uint64_t)mk_ring_back(slot, back, p.capacity) * p.n + c];
                }
                acc += mk_bf16_u16_to_f32(kw[k]) * mk_bf16(value);
            }
            acc = mk_bf16(acc);
        } else {
            for (uint32_t k = 0u; k < p.taps; ++k) {
                uint32_t back = p.taps - 1u - k;
                float value = 0.0f;
                if (back <= position) {
                    if (back <= r) value = arena[p.x + (uint64_t)(row - back) * p.xs + c];
                    else value = ring[(uint64_t)mk_ring_back(slot, back, p.capacity) * p.n + c];
                }
                if (p.dtype == 1u) value = __half2float(__float2half(value));
                else if (p.dtype == 2u) value = mk_bf16(value);
                acc += mk_load(w, p.w, p.dtype, (uint64_t)c * p.taps + k) * value;
            }
            if (p.dtype == 1u) acc = __half2float(__float2half(acc));
            else if (p.dtype == 2u) acc = mk_bf16(acc);
        }
        float output = (acc + xval) * p.scale;
        if (p.flags & MK_ROUND_BF16) output = mk_bf16(output);
        arena[p.z + (uint64_t)row * p.zs + c] = output;
    }
    if (threadIdx.x == 0u) pdl_trigger();
}


template <int ROWS>
__global__ void k_q8_linear_softcap_r4(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const int8_t* __restrict__ q_base, const __half* __restrict__ s_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 4u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u, out2 = out0 + 2u, out3 = out0 + 3u;
        bool has1 = (out1 < m), has2 = (out2 < m), has3 = (out3 < m);
        uint32_t ng = n >> 5;
        const uint4* qv0 = reinterpret_cast<const uint4*>(q_base + (uint64_t)out0 * n);
        const uint4* qv1 = has1 ? reinterpret_cast<const uint4*>(q_base + (uint64_t)out1 * n) : nullptr;
        const uint4* qv2 = has2 ? reinterpret_cast<const uint4*>(q_base + (uint64_t)out2 * n) : nullptr;
        const uint4* qv3 = has3 ? reinterpret_cast<const uint4*>(q_base + (uint64_t)out3 * n) : nullptr;
        const __half* sv0 = s_base + (uint64_t)out0 * ng;
        const __half* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        const __half* sv2 = has2 ? (s_base + (uint64_t)out2 * ng) : nullptr;
        const __half* sv3 = has3 ? (s_base + (uint64_t)out3 * ng) : nullptr;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS], acc2[ROWS], acc3[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; acc2[r] = 0.0f; acc3[r] = 0.0f; }

        uint32_t n16 = n >> 4;
        for (uint32_t idx16 = lane; idx16 < n16; idx16 += 32u) {
            uint4 r0 = __ldg(qv0 + idx16);
            uint4 r1 = has1 ? __ldg(qv1 + idx16) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r2 = has2 ? __ldg(qv2 + idx16) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r3 = has3 ? __ldg(qv3 + idx16) : make_uint4(0u, 0u, 0u, 0u);
            float sc0 = __half2float(__ldg(sv0 + (idx16 >> 1)));
            float sc1 = has1 ? __half2float(__ldg(sv1 + (idx16 >> 1))) : 0.0f;
            float sc2 = has2 ? __half2float(__ldg(sv2 + (idx16 >> 1))) : 0.0f;
            float sc3 = has3 ? __half2float(__ldg(sv3 + (idx16 >> 1))) : 0.0f;
            {
                float4 x0[ROWS], x1[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * xs;
                    x0[r] = q_load_f4(xr, idx16 * 4u + 0u, x_aligned);
                    x1[r] = q_load_f4(xr, idx16 * 4u + 1u, x_aligned);
                }
                q8_accum_rows<ROWS>(make_uint2(r0.x, r0.y), sc0, x0, x1, acc0);
                if (has1) q8_accum_rows<ROWS>(make_uint2(r1.x, r1.y), sc1, x0, x1, acc1);
                if (has2) q8_accum_rows<ROWS>(make_uint2(r2.x, r2.y), sc2, x0, x1, acc2);
                if (has3) q8_accum_rows<ROWS>(make_uint2(r3.x, r3.y), sc3, x0, x1, acc3);
            }
            {
                float4 x2[ROWS], x3[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * xs;
                    x2[r] = q_load_f4(xr, idx16 * 4u + 2u, x_aligned);
                    x3[r] = q_load_f4(xr, idx16 * 4u + 3u, x_aligned);
                }
                q8_accum_rows<ROWS>(make_uint2(r0.z, r0.w), sc0, x2, x3, acc0);
                if (has1) q8_accum_rows<ROWS>(make_uint2(r1.z, r1.w), sc1, x2, x3, acc1);
                if (has2) q8_accum_rows<ROWS>(make_uint2(r2.z, r2.w), sc2, x2, x3, acc2);
                if (has3) q8_accum_rows<ROWS>(make_uint2(r3.z, r3.w), sc3, x2, x3, acc3);
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
            if (has2) {
                float s2 = warp_sum(acc2[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out2] = tanhf(mk_bf16(s2) / scale) * scale;
            }
            if (has3) {
                float s3 = warp_sum(acc3[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out3] = tanhf(mk_bf16(s3) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS>
__global__ void k_q8_linear_softcap(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const int8_t* __restrict__ q_base, const __half* __restrict__ s_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);
        uint32_t ng = n >> 5;
        const uint4* qv0 = reinterpret_cast<const uint4*>(q_base + (uint64_t)out0 * n);
        const uint4* qv1 = has1 ? reinterpret_cast<const uint4*>(q_base + (uint64_t)out1 * n) : nullptr;
        const __half* sv0 = s_base + (uint64_t)out0 * ng;
        const __half* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        const uint2* qv0_8 = reinterpret_cast<const uint2*>(qv0);
        const uint2* qv1_8 = reinterpret_cast<const uint2*>(qv1);
        uint32_t n8 = n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w0[8], w1[8];
            q8_unpack8(__ldg(qv0_8 + idx), __half2float(__ldg(sv0 + (idx >> 2))), w0);
            if (has1) q8_unpack8(__ldg(qv1_8 + idx), __half2float(__ldg(sv1 + (idx >> 2))), w1);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float* xr = xr_base + (uint64_t)r * xs;
                float4 x0 = q_load_f4(xr, idx * 2u + 0u, x_aligned);
                float4 x1 = q_load_f4(xr, idx * 2u + 1u, x_aligned);
                acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]);
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]);
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS>
__global__ void k_nvfp4_linear_softcap_r4(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ q_base, const uint8_t* __restrict__ s_base, const float* __restrict__ r_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 4u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u, out2 = out0 + 2u, out3 = out0 + 3u;
        bool has1 = (out1 < m), has2 = (out2 < m), has3 = (out3 < m);
        uint32_t half_n = n >> 1;
        uint32_t ng = n >> 4;
        const uint2* qv0 = reinterpret_cast<const uint2*>(q_base + (uint64_t)out0 * half_n);
        const uint2* qv1 = has1 ? reinterpret_cast<const uint2*>(q_base + (uint64_t)out1 * half_n) : nullptr;
        const uint2* qv2 = has2 ? reinterpret_cast<const uint2*>(q_base + (uint64_t)out2 * half_n) : nullptr;
        const uint2* qv3 = has3 ? reinterpret_cast<const uint2*>(q_base + (uint64_t)out3 * half_n) : nullptr;
        const uint8_t* sv0 = s_base + (uint64_t)out0 * ng;
        const uint8_t* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        const uint8_t* sv2 = has2 ? (s_base + (uint64_t)out2 * ng) : nullptr;
        const uint8_t* sv3 = has3 ? (s_base + (uint64_t)out3 * ng) : nullptr;
        float rsc0 = __ldg(r_base + out0);
        float rsc1 = has1 ? __ldg(r_base + out1) : 0.0f;
        float rsc2 = has2 ? __ldg(r_base + out2) : 0.0f;
        float rsc3 = has3 ? __ldg(r_base + out3) : 0.0f;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS], acc2[ROWS], acc3[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; acc2[r] = 0.0f; acc3[r] = 0.0f; }

        uint32_t n16 = n >> 4;
        for (uint32_t idx16 = lane; idx16 < n16; idx16 += 32u) {
            uint2 q0 = __ldg(qv0 + idx16);
            uint2 q1 = has1 ? __ldg(qv1 + idx16) : make_uint2(0u, 0u);
            uint2 q2 = has2 ? __ldg(qv2 + idx16) : make_uint2(0u, 0u);
            uint2 q3 = has3 ? __ldg(qv3 + idx16) : make_uint2(0u, 0u);
            float sc0 = decode_fp8_fast(__ldg(sv0 + idx16));
            float sc1 = has1 ? decode_fp8_fast(__ldg(sv1 + idx16)) : 0.0f;
            float sc2 = has2 ? decode_fp8_fast(__ldg(sv2 + idx16)) : 0.0f;
            float sc3 = has3 ? decode_fp8_fast(__ldg(sv3 + idx16)) : 0.0f;
            {
                float4 x0[ROWS], x1[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * xs;
                    x0[r] = q_load_f4(xr, idx16 * 4u + 0u, x_aligned);
                    x1[r] = q_load_f4(xr, idx16 * 4u + 1u, x_aligned);
                }
                nvfp4_accum_rows<ROWS>(q0.x, sc0, x0, x1, acc0);
                if (has1) nvfp4_accum_rows<ROWS>(q1.x, sc1, x0, x1, acc1);
                if (has2) nvfp4_accum_rows<ROWS>(q2.x, sc2, x0, x1, acc2);
                if (has3) nvfp4_accum_rows<ROWS>(q3.x, sc3, x0, x1, acc3);
            }
            {
                float4 x2[ROWS], x3[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float* xr = xr_base + (uint64_t)r * xs;
                    x2[r] = q_load_f4(xr, idx16 * 4u + 2u, x_aligned);
                    x3[r] = q_load_f4(xr, idx16 * 4u + 3u, x_aligned);
                }
                nvfp4_accum_rows<ROWS>(q0.y, sc0, x2, x3, acc0);
                if (has1) nvfp4_accum_rows<ROWS>(q1.y, sc1, x2, x3, acc1);
                if (has2) nvfp4_accum_rows<ROWS>(q2.y, sc2, x2, x3, acc2);
                if (has3) nvfp4_accum_rows<ROWS>(q3.y, sc3, x2, x3, acc3);
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]) * rsc0;
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]) * rsc1;
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
            if (has2) {
                float s2 = warp_sum(acc2[r]) * rsc2;
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out2] = tanhf(mk_bf16(s2) / scale) * scale;
            }
            if (has3) {
                float s3 = warp_sum(acc3[r]) * rsc3;
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out3] = tanhf(mk_bf16(s3) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS>
__global__ void k_nvfp4_linear_softcap(
    const float* __restrict__ x_base, uint32_t x_off, uint32_t xs,
    const uint8_t* __restrict__ q_base, const uint8_t* __restrict__ s_base, const float* __restrict__ r_base,
    float* __restrict__ y_base, uint32_t y_off, uint32_t ys,
    uint32_t row0, uint32_t m, uint32_t n, float scale) {
    pdl_wait();
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t out0 = warp_id * 2u;
    if (out0 < m) {
        uint32_t out1 = out0 + 1u;
        bool has1 = (out1 < m);
        uint32_t half_n = n >> 1;
        uint32_t ng = n >> 4;
        const uint2* qv0 = reinterpret_cast<const uint2*>(q_base + (uint64_t)out0 * half_n);
        const uint2* qv1 = has1 ? reinterpret_cast<const uint2*>(q_base + (uint64_t)out1 * half_n) : nullptr;
        const uint8_t* sv0 = s_base + (uint64_t)out0 * ng;
        const uint8_t* sv1 = has1 ? (s_base + (uint64_t)out1 * ng) : nullptr;
        float rsc0 = __ldg(r_base + out0);
        float rsc1 = has1 ? __ldg(r_base + out1) : 0.0f;
        const float* xr_base = x_base + x_off + (uint64_t)row0 * xs;
        bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((xs & 3u) == 0u);

        float acc0[ROWS], acc1[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

        const uint32_t* qv0_8 = reinterpret_cast<const uint32_t*>(qv0);
        const uint32_t* qv1_8 = reinterpret_cast<const uint32_t*>(qv1);
        uint32_t n8 = n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w0[8], w1[8];
            nvfp4_unpack8(__ldg(qv0_8 + idx), decode_fp8_fast(__ldg(sv0 + (idx >> 1))), w0);
            if (has1) nvfp4_unpack8(__ldg(qv1_8 + idx), decode_fp8_fast(__ldg(sv1 + (idx >> 1))), w1);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float* xr = xr_base + (uint64_t)r * xs;
                float4 x0 = q_load_f4(xr, idx * 2u + 0u, x_aligned);
                float4 x1 = q_load_f4(xr, idx * 2u + 1u, x_aligned);
                acc0[r] = dot8_f4x2(x0, x1, w0, acc0[r]);
                if (has1) acc1[r] = dot8_f4x2(x0, x1, w1, acc1[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s0 = warp_sum(acc0[r]) * rsc0;
            if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out0] = tanhf(mk_bf16(s0) / scale) * scale;
            if (has1) {
                float s1 = warp_sum(acc1[r]) * rsc1;
                if (lane == 0u) y_base[y_off + (uint64_t)(row0 + r) * ys + out1] = tanhf(mk_bf16(s1) / scale) * scale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, bool FIXED>
__global__ void __launch_bounds__(256, 2) k_q8_linear_softcap_loopcd(
    float* __restrict__ arena, const int8_t* __restrict__ q_base, const __half* __restrict__ s_base, MK p) {
    pdl_wait();
    uint32_t out = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (out < p.m) {
        const uint4* qv = reinterpret_cast<const uint4*>(q_base + (uint64_t)out * p.n);
        const __half* sv = s_base + (uint64_t)out * (p.n >> 5);
        const float* xs_base = arena + p.x + (uint64_t)p.row0 * p.xs;
        const float* xw_base = arena + p.z + (uint64_t)p.row0 * p.zs;
        bool s_aligned = ((((uintptr_t)xs_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);
        bool w_aligned = ((((uintptr_t)xw_base) & 15ull) == 0ull) && ((p.zs & 3u) == 0u);

        float acc_s[ROWS], acc_w[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc_s[r] = 0.0f; acc_w[r] = 0.0f; }

        const uint2* qv8 = reinterpret_cast<const uint2*>(qv);
        uint32_t n8 = p.n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w[8];
            q8_unpack8(__ldg(qv8 + idx), __half2float(__ldg(sv + (idx >> 2))), w);
            auto step_row = [&](int r) {
                const float* sr = xs_base + (uint64_t)r * p.xs;
                float4 s0 = q_load_f4(sr, idx * 2u + 0u, s_aligned);
                float4 s1 = q_load_f4(sr, idx * 2u + 1u, s_aligned);
                acc_s[r] = dot8_f4x2(s0, s1, w, acc_s[r]);
                const float* wr = xw_base + (uint64_t)r * p.zs;
                float4 b0 = q_load_f4(wr, idx * 2u + 0u, w_aligned);
                float4 b1 = q_load_f4(wr, idx * 2u + 1u, w_aligned);
                acc_w[r] = dot8_f4x2(b0, b1, w, acc_w[r]);
            };
            if constexpr (ROWS <= 4) {
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) step_row(r);
            } else {
                #pragma unroll 1
                for (int r = 0; r < ROWS; ++r) step_row(r);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ss_dot = warp_sum(acc_s[r]);
            float sw_dot = warp_sum(acc_w[r]);
            if (lane == 0u) {
                float ss = tanhf(mk_bf16(ss_dot) / p.scale) * p.scale;
                float sw = tanhf(mk_bf16(sw_dot) / p.scale) * p.scale;
                if (FIXED) {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = (p.eps == 0.0f) ? ss : (ss + p.eps * (ss - sw));
                } else {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = ss;
                    arena[p.every + (uint64_t)(p.row0 + r) * p.pad_k + out] = sw;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

template <int ROWS, bool FIXED>
__global__ void __launch_bounds__(256, 2) k_nvfp4_linear_softcap_loopcd(
    float* __restrict__ arena, const uint8_t* __restrict__ q_base, const uint8_t* __restrict__ s_base, const float* __restrict__ r_base, MK p) {
    pdl_wait();
    uint32_t out = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (out < p.m) {
        const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)out * (p.n >> 1));
        const uint8_t* sv = s_base + (uint64_t)out * (p.n >> 4);
        float row_sc = __ldg(r_base + out);
        const float* xs_base = arena + p.x + (uint64_t)p.row0 * p.xs;
        const float* xw_base = arena + p.z + (uint64_t)p.row0 * p.zs;
        bool s_aligned = ((((uintptr_t)xs_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);
        bool w_aligned = ((((uintptr_t)xw_base) & 15ull) == 0ull) && ((p.zs & 3u) == 0u);

        float acc_s[ROWS], acc_w[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) { acc_s[r] = 0.0f; acc_w[r] = 0.0f; }

        const uint32_t* qv8 = reinterpret_cast<const uint32_t*>(qv);
        uint32_t n8 = p.n >> 3;
        for (uint32_t idx = lane; idx < n8; idx += 32u) {
            float w[8];
            nvfp4_unpack8(__ldg(qv8 + idx), decode_fp8_fast(__ldg(sv + (idx >> 1))), w);
            auto step_row = [&](int r) {
                const float* sr = xs_base + (uint64_t)r * p.xs;
                float4 s0 = q_load_f4(sr, idx * 2u + 0u, s_aligned);
                float4 s1 = q_load_f4(sr, idx * 2u + 1u, s_aligned);
                acc_s[r] = dot8_f4x2(s0, s1, w, acc_s[r]);
                const float* wr = xw_base + (uint64_t)r * p.zs;
                float4 b0 = q_load_f4(wr, idx * 2u + 0u, w_aligned);
                float4 b1 = q_load_f4(wr, idx * 2u + 1u, w_aligned);
                acc_w[r] = dot8_f4x2(b0, b1, w, acc_w[r]);
            };
            if constexpr (ROWS <= 4) {
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) step_row(r);
            } else {
                #pragma unroll 1
                for (int r = 0; r < ROWS; ++r) step_row(r);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float ss_dot = warp_sum(acc_s[r]) * row_sc;
            float sw_dot = warp_sum(acc_w[r]) * row_sc;
            if (lane == 0u) {
                float ss = tanhf(mk_bf16(ss_dot) / p.scale) * p.scale;
                float sw = tanhf(mk_bf16(sw_dot) / p.scale) * p.scale;
                if (FIXED) {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = (p.eps == 0.0f) ? ss : (ss + p.eps * (ss - sw));
                } else {
                    arena[p.y + (uint64_t)(p.row0 + r) * p.ys + out] = ss;
                    arena[p.every + (uint64_t)(p.row0 + r) * p.pad_k + out] = sw;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) pdl_trigger();
}

static int cuda_bf16_softcap(CudaCtx* ctx, CudaBuf* w_buf, float* arena, const MK& p) {
    if (p.rows == 0u || p.m == 0u) return 1;
    const uint8_t* w_base = (const uint8_t*)w_buf->dev;
    if (p.rows <= 8u) {
        uint8_t fmt = resolve_target_fmt(ctx->target_quant, p.m, p.n, true);
        QuantEntry qe{};
        if (fmt != MK_QFMT_BF16 && bf16_qcache_get_or_quantize(ctx, w_buf, p.w, p.m, p.n, fmt, &qe)) {
            if (p.rows <= 4u) {
                uint32_t warps = (p.m + 3u) >> 2;
                uint32_t grid = (warps + 7u) >> 3;
                if (grid > 0u) {
                    cudaError_t err = cudaSuccess;
                    if (fmt == MK_QFMT_Q8) {
                        switch (p.rows) {
                            case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_r4<1>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_r4<2>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_r4<3>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_r4<4>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        }
                    } else {
                        switch (p.rows) {
                            case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_r4<1>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_r4<2>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_r4<3>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                            case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_r4<4>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        }
                    }
                    CUDA_OK(err);
                }
                return 1;
            }
            uint32_t warps = (p.m + 1u) >> 1;
            uint32_t grid = (warps + 7u) >> 3;
            if (grid > 0u) {
                cudaError_t err = cudaSuccess;
                if (fmt == MK_QFMT_Q8) {
                    switch (p.rows) {
                        case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap<5>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap<6>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap<7>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap<8>, arena, p.x, p.xs, (const int8_t*)qe.d_q, (const __half*)qe.d_s, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                    }
                } else {
                    switch (p.rows) {
                        case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap<5>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap<6>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap<7>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                        case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap<8>, arena, p.x, p.xs, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                    }
                }
                CUDA_OK(err);
            }
            return 1;
        }
        if (p.rows <= 4u) {
            uint32_t warps = (p.m + 3u) >> 2;
            uint32_t grid = (warps + 7u) >> 3;
            if (grid > 0u) {
                cudaError_t err = cudaSuccess;
                switch (p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_r4<1>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                    case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_r4<2>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                    case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_r4<3>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                    case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_r4<4>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                }
                CUDA_OK(err);
            }
            return 1;
        }
        uint32_t warps = (p.m + 1u) >> 1;
        uint32_t grid = (warps + 7u) >> 3;
        if (grid > 0u) {
            cudaError_t err = cudaSuccess;
            switch (p.rows) {
                case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap<5>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap<6>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap<7>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
                case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap<8>, arena, p.x, p.xs, w_base, p.w, arena, p.y, p.ys, p.row0, p.m, p.n, p.scale); break;
            }
            CUDA_OK(err);
        }
        return 1;
    }
    for (uint32_t off = 0u; off < p.rows; off += 8u) {
        MK cp = p;
        cp.row0 = p.row0 + off;
        uint32_t rem = p.rows - off;
        cp.rows = rem > 8u ? 8u : rem;
        if (!cuda_bf16_softcap(ctx, w_buf, arena, cp)) return 0;
    }
    return 1;
}

template <bool FIXED>
static int cuda_bf16_softcap_loopcd(CudaCtx* ctx, CudaBuf* w_buf, float* arena, const MK& p) {
    if (p.rows == 0u || p.m == 0u) return 1;
    const uint8_t* w_base = (const uint8_t*)w_buf->dev;
    if (p.rows <= 8u) {
        uint8_t fmt = resolve_target_fmt(ctx->target_quant, p.m, p.n, true);
        QuantEntry qe{};
        bool has_q = (fmt != MK_QFMT_BF16) && bf16_qcache_get_or_quantize(ctx, w_buf, p.w, p.m, p.n, fmt, &qe);
        uint32_t grid = (p.m + 7u) >> 3;
        if (grid > 0u) {
            cudaError_t err = cudaSuccess;
            if (has_q && fmt == MK_QFMT_Q8) {
                switch (p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<1, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<2, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<3, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<4, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<5, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<6, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<7, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                    case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_q8_linear_softcap_loopcd<8, FIXED>, arena, (const int8_t*)qe.d_q, (const __half*)qe.d_s, p); break;
                }
            } else if (has_q && fmt == MK_QFMT_NVFP4) {
                switch (p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<1, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<2, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<3, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<4, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<5, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<6, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<7, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                    case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_nvfp4_linear_softcap_loopcd<8, FIXED>, arena, qe.d_q, (const uint8_t*)qe.d_s, qe.d_r, p); break;
                }
            } else {
                switch (p.rows) {
                    case 1: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<1, FIXED>, arena, w_base, p); break;
                    case 2: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<2, FIXED>, arena, w_base, p); break;
                    case 3: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<3, FIXED>, arena, w_base, p); break;
                    case 4: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<4, FIXED>, arena, w_base, p); break;
                    case 5: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<5, FIXED>, arena, w_base, p); break;
                    case 6: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<6, FIXED>, arena, w_base, p); break;
                    case 7: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<7, FIXED>, arena, w_base, p); break;
                    case 8: err = pdl_launch(ctx, dim3(grid), dim3(256), 0, k_bf16_linear_softcap_loopcd<8, FIXED>, arena, w_base, p); break;
                }
            }
            CUDA_OK(err);
        }
        return 1;
    }
    for (uint32_t off = 0u; off < p.rows; off += 8u) {
        MK cp = p;
        cp.row0 = p.row0 + off;
        uint32_t rem = p.rows - off;
        cp.rows = rem > 8u ? 8u : rem;
        if (!cuda_bf16_softcap_loopcd<FIXED>(ctx, w_buf, arena, cp)) return 0;
    }
    return 1;
}


// ---- Wave C3 Store/Pack BF16, Grouped Project, QKVR Prep, Relative Decode & Tensor Core Prefill ----

template <bool StoreF32>
__global__ void k_mk_pack_bf16_impl(
    const float* __restrict__ arena, float* __restrict__ dst_f32, uint16_t* __restrict__ dst_u16, MK p, const uint32_t* __restrict__ d_pos) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t c = (uint32_t)(i % p.n);
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t slot = (resolve_pos(p.pos, d_pos) + row) % p.capacity;
    float val = arena[p.x + (uint64_t)row * p.xs + c];
    uint64_t idx = (uint64_t)slot * p.n + c;
    if constexpr (StoreF32) dst_f32[idx] = val;
    uint16_t h = (uint16_t)(__float_as_uint(val) >> 16);
    dst_u16[idx] = h;
    if (slot < 16u) dst_u16[(uint64_t)(p.capacity + slot) * p.n + c] = h;
}

template <bool StoreF32>
__global__ void k_mk_pack_bf16_vec4(
    const float* __restrict__ arena, float* __restrict__ dst_f32, uint16_t* __restrict__ dst_u16, MK p, const uint32_t* __restrict__ d_pos) {
    uint32_t n4 = p.n >> 2;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = (uint32_t)(i / n4);
    uint32_t c4 = (uint32_t)(i % n4);
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t slot = (resolve_pos(p.pos, d_pos) + row) % p.capacity;
    float4 val = reinterpret_cast<const float4*>(arena + p.x + (uint64_t)row * p.xs)[c4];
    uint64_t idx4 = ((uint64_t)slot * p.n) >> 2;
    if constexpr (StoreF32) reinterpret_cast<float4*>(dst_f32)[idx4 + c4] = val;
    uint32_t lo = (__float_as_uint(val.x) >> 16) | ((__float_as_uint(val.y) >> 16) << 16);
    uint32_t hi = (__float_as_uint(val.z) >> 16) | ((__float_as_uint(val.w) >> 16) << 16);
    uint2 h2 = make_uint2(lo, hi);
    reinterpret_cast<uint2*>(dst_u16)[idx4 + c4] = h2;
    if (slot < 16u) {
        uint64_t wrap4 = ((uint64_t)(p.capacity + slot) * p.n) >> 2;
        reinterpret_cast<uint2*>(dst_u16)[wrap4 + c4] = h2;
    }
}

__device__ __forceinline__ void mk_load_bf16_8(
    const uint16_t* __restrict__ base, float (&out0)[4], float (&out1)[4]) {
    if ((((uintptr_t)base) & 15ull) == 0ull) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
        out0[0] = mk_bf16_u16_to_f32((uint16_t)(raw.x & 0xffffu));
        out0[1] = mk_bf16_u16_to_f32((uint16_t)(raw.x >> 16));
        out0[2] = mk_bf16_u16_to_f32((uint16_t)(raw.y & 0xffffu));
        out0[3] = mk_bf16_u16_to_f32((uint16_t)(raw.y >> 16));
        out1[0] = mk_bf16_u16_to_f32((uint16_t)(raw.z & 0xffffu));
        out1[1] = mk_bf16_u16_to_f32((uint16_t)(raw.z >> 16));
        out1[2] = mk_bf16_u16_to_f32((uint16_t)(raw.w & 0xffffu));
        out1[3] = mk_bf16_u16_to_f32((uint16_t)(raw.w >> 16));
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) out0[j] = mk_bf16_u16_to_f32(__ldg(base + j));
        #pragma unroll
        for (int j = 0; j < 4; ++j) out1[j] = mk_bf16_u16_to_f32(__ldg(base + 4 + j));
    }
}

__global__ void k_mk_grouped_project_bf16d8_row1(
    float* __restrict__ arena, const uint8_t* __restrict__ w, MK p) {
    pdl_wait();
    uint32_t d = blockIdx.x * 128u + threadIdx.x;
    uint32_t r = blockIdx.z;
    if (d >= p.taps || r >= p.rows) return;
    uint32_t groups = p.n / p.m;
    uint32_t h0 = blockIdx.y * 4u;
    if (h0 >= groups) return;
    uint32_t row = p.row0 + r;
    const uint16_t* weight = reinterpret_cast<const uint16_t*>(w + p.w) + d;
    float wk[16];
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        wk[k] = mk_bf16_u16_to_f32(__ldg(weight + (uint64_t)k * p.m));
    }
    const float* x_row = arena + p.x + (uint64_t)row * p.xs;
    float* y_row = arena + p.y + (uint64_t)row * p.ys;
    bool round_bf = (p.flags & MK_ROUND_BF16) != 0u;
    #pragma unroll
    for (uint32_t dh = 0u; dh < 4u; ++dh) {
        uint32_t h = h0 + dh;
        if (h < groups) {
            const float* xh = x_row + h * 16u;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                sum = fmaf(__ldg(xh + k), wk[k], sum);
            }
            y_row[h * p.m + d] = round_bf ? mk_bf16(sum) : sum;
        }
    }
}

template <bool Pack>
__global__ void k_mk_grouped_project_bf16d8(
    float* __restrict__ arena, const uint8_t* __restrict__ w, MK p) {
    pdl_wait();
    uint32_t d = blockIdx.x * 128u + threadIdx.x;
    uint32_t r = blockIdx.z * 2u;
    if (d >= p.taps || r >= p.rows) return;
    uint32_t groups = p.n / p.m;
    uint32_t h0 = blockIdx.y * 4u;
    if (h0 >= groups) return;
    uint32_t row = p.row0 + r;
    const uint16_t* weight = reinterpret_cast<const uint16_t*>(w + p.w) + d;
    float wk[16];
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        wk[k] = mk_bf16_u16_to_f32(__ldg(weight + (uint64_t)k * p.m));
    }
    const float* x0_row = arena + p.x + (uint64_t)row * p.xs;
    const float* x1_row = x0_row + p.xs;
    float* y0_row = arena + p.y + (uint64_t)row * p.ys;
    float* y1_row = y0_row + p.ys;
    bool round_bf = (p.flags & MK_ROUND_BF16) != 0u;
    #pragma unroll
    for (uint32_t dh = 0u; dh < 4u; ++dh) {
        uint32_t h = h0 + dh;
        if (h < groups) {
            const float* xh0 = x0_row + h * 16u;
            const float* xh1 = x1_row + h * 16u;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                float wv = wk[k];
                s0 = fmaf(__ldg(xh0 + k), wv, s0);
                s1 = fmaf(__ldg(xh1 + k), wv, s1);
            }
            if constexpr (Pack) {
                reinterpret_cast<uint16_t*>(y0_row)[h * p.m + d] = (uint16_t)(__float_as_uint(mk_bf16(s0)) >> 16);
                reinterpret_cast<uint16_t*>(y1_row)[h * p.m + d] = (uint16_t)(__float_as_uint(mk_bf16(s1)) >> 16);
            } else {
                y0_row[h * p.m + d] = round_bf ? mk_bf16(s0) : s0;
                y1_row[h * p.m + d] = round_bf ? mk_bf16(s1) : s1;
            }
        }
    }
}

template <bool Pack>
__global__ void k_mk_grouped_project_bf16x4(
    float* __restrict__ arena, const uint8_t* __restrict__ w, MK p) {
    uint32_t width = (p.n / p.m) * p.taps;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = (uint32_t)(i / width) * 4u;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t rem = (uint32_t)(i % width);
    uint32_t h = rem / p.taps, d = rem % p.taps;
    const float* x = arena + p.x + (uint64_t)row * p.xs + h * 16u;
    const uint16_t* weight = reinterpret_cast<const uint16_t*>(w + p.w) + d;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        float wi = mk_bf16_u16_to_f32(__ldg(weight + (uint64_t)k * p.m));
        sum.x = fmaf(x[k], wi, sum.x);
        sum.y = fmaf(x[p.xs + k], wi, sum.y);
        sum.z = fmaf(x[p.xs * 2u + k], wi, sum.z);
        sum.w = fmaf(x[p.xs * 3u + k], wi, sum.w);
    }
    bool round_bf = (p.flags & MK_ROUND_BF16) != 0u;
    float vals[4] = {sum.x, sum.y, sum.z, sum.w};
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        if constexpr (Pack) {
            reinterpret_cast<uint16_t*>(arena + p.y + (uint64_t)(row + t) * p.ys)[h * p.m + d] =
                (uint16_t)(__float_as_uint(mk_bf16(vals[t])) >> 16);
        } else {
            arena[p.y + (uint64_t)(row + t) * p.ys + h * p.m + d] = round_bf ? mk_bf16(vals[t]) : vals[t];
        }
    }
}

__device__ __forceinline__ float4 mk_bf16_vec4(float4 v) {
    return make_float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
}

template <bool Sconv>
__global__ void k_mk_inkling_qkvr_prep(
    float* __restrict__ arena, float* __restrict__ k_ring, float* __restrict__ v_ring,
    float* __restrict__ keys_f32, uint16_t* __restrict__ keys_u16,
    float* __restrict__ vals_f32, uint16_t* __restrict__ vals_u16,
    const uint8_t* __restrict__ wq_scale, const uint8_t* __restrict__ wr_scale,
    const uint8_t* __restrict__ wk_w, const uint8_t* __restrict__ wv_w,
    MKX x, const uint32_t* __restrict__ d_pos) {
    pdl_wait();
    const MK& p = x.p;
    uint32_t units = (p.rot > 0u ? 2u : 1u) * p.heads + 2u * p.kv_heads;
    uint32_t simd_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = simd_id / units;
    if (r < p.rows) {
    uint32_t u = simd_id % units;
    uint32_t row = p.row0 + r;
    uint32_t position = resolve_pos(p.pos, d_pos) + row;

    if (u < p.heads) {
        uint32_t h = u;
        float* qp = arena + p.x + (uint64_t)row * p.xs + h * 128u + lane;
        uint64_t s_base = (uint64_t)h * 128u + lane;
        float val[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            val[j] = qp[j * 32u] * mk_load(wq_scale, x.mat[0].w, x.mat[0].sdtype, s_base + j * 32u);
        }
        float total = (warp_sum(val[0] * val[0]) + warp_sum(val[1] * val[1])) +
                      (warp_sum(val[2] * val[2]) + warp_sum(val[3] * val[3]));
        float factor = fminf(__uint_as_float(x.mat[0].m) / (sqrtf(total) + 1e-6f), 1.0f);
        float lscale = Sconv ? 1.0f : (1.0f + p.scale * logf(fmaxf((float)(position + 1u) / (float)p.m, 1.0f)));
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float res = mk_bf16(val[j] * factor);
            if constexpr (!Sconv) res = mk_bf16(res * lscale);
            qp[j * 32u] = res;
        }
    } else if (u < p.heads + p.kv_heads) {
        uint32_t kvh = u - p.heads;
        uint32_t kv_width = p.kv_heads * 128u;
        uint32_t kv_base = kvh * 128u + lane;
        float val[4];
        if constexpr (Sconv) {
            uint32_t ring_cap = x.mat[2].m;
            const float* in_base = arena + x.mat[2].y;
            uint32_t slot = position % ring_cap;
            uint32_t dtype = x.mat[2].sdtype;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t c = kv_base + j * 32u;
                float xcur = in_base[(uint64_t)row * x.mat[2].ys + c];
                k_ring[(uint64_t)slot * kv_width + c] = xcur;
                float acc = 0.0f;
                if (dtype == 2u && p.taps == 4u && (((uintptr_t)(wk_w + x.mat[2].w)) & 7ull) == 0ull) {
                    uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wk_w + x.mat[2].w) + c);
                    uint16_t kw[4] = {
                        (uint16_t)(w4.x & 0xffffu), (uint16_t)(w4.x >> 16),
                        (uint16_t)(w4.y & 0xffffu), (uint16_t)(w4.y >> 16)
                    };
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        uint32_t back = 3u - k;
                        float tap = 0.0f;
                        if (back == 0u) tap = xcur;
                        else if (back <= r) tap = in_base[(uint64_t)(row - back) * x.mat[2].ys + c];
                        else if (back <= position) tap = k_ring[(uint64_t)mk_ring_back(slot, back, ring_cap) * kv_width + c];
                        acc += mk_bf16_u16_to_f32(kw[k]) * mk_bf16(tap);
                    }
                } else {
                    for (uint32_t k = 0u; k < p.taps; ++k) {
                        uint32_t back = p.taps - 1u - k;
                        float tap = 0.0f;
                        if (back == 0u) tap = xcur;
                        else if (back <= r) tap = in_base[(uint64_t)(row - back) * x.mat[2].ys + c];
                        else if (back <= position) tap = k_ring[(uint64_t)mk_ring_back(slot, back, ring_cap) * kv_width + c];
                        if (dtype == 1u) tap = __half2float(__float2half(tap));
                        else if (dtype == 2u) tap = mk_bf16(tap);
                        acc += mk_load(wk_w, x.mat[2].w, dtype, (uint64_t)c * p.taps + k) * tap;
                    }
                }
                if (dtype == 1u) acc = __half2float(__float2half(acc));
                else if (dtype == 2u) acc = mk_bf16(acc);
                val[j] = mk_bf16((acc + xcur) * p.scale);
            }
        } else {
            const float* ck_in = arena + x.mat[2].y + (uint64_t)row * x.mat[2].ys + kv_base;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) val[j] = ck_in[j * 32u];
        }
        float total = (warp_sum(val[0] * val[0]) + warp_sum(val[1] * val[1])) +
                      (warp_sum(val[2] * val[2]) + warp_sum(val[3] * val[3]));
        float factor = fminf(__uint_as_float(x.mat[1].pad) / (sqrtf(total) + 1e-6f), 1.0f);
        uint32_t kv_slot = position % p.every;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float res = mk_bf16(val[j] * factor);
            uint64_t dst_idx = (uint64_t)kv_slot * kv_width + kv_base + j * 32u;
            keys_f32[dst_idx] = res;
            uint16_t h = (uint16_t)(__float_as_uint(res) >> 16);
            keys_u16[dst_idx] = h;
            if (kv_slot < 16u) keys_u16[(uint64_t)(p.every + kv_slot) * kv_width + kv_base + j * 32u] = h;
        }
    } else if (u < p.heads + 2u * p.kv_heads) {
        uint32_t kvh = u - (p.heads + p.kv_heads);
        uint32_t kv_width = p.kv_heads * 128u;
        uint32_t kv_elem_off = kvh * 128u + lane * 4u;
        float4 val;
        if constexpr (Sconv) {
            uint32_t ring_cap = x.mat[3].m;
            const float* in_base = arena + x.mat[3].y;
            float4 xcur = *reinterpret_cast<const float4*>(in_base + (uint64_t)row * x.mat[3].ys + kv_elem_off);
            uint32_t slot = position % ring_cap;
            *reinterpret_cast<float4*>(v_ring + (uint64_t)slot * kv_width + kv_elem_off) = xcur;
            uint32_t dtype = x.mat[3].sdtype;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dtype == 2u && p.taps == 4u && (((uintptr_t)(wv_w + x.mat[3].w)) & 7ull) == 0ull) {
                const uint2* wp = reinterpret_cast<const uint2*>(wv_w + x.mat[3].w) + kv_elem_off;
                uint2 wv0 = __ldg(wp + 0u);
                uint2 wv1 = __ldg(wp + 1u);
                uint2 wv2 = __ldg(wp + 2u);
                uint2 wv3 = __ldg(wp + 3u);
                uint16_t kw0[4] = {(uint16_t)(wv0.x & 0xffffu), (uint16_t)(wv0.x >> 16), (uint16_t)(wv0.y & 0xffffu), (uint16_t)(wv0.y >> 16)};
                uint16_t kw1[4] = {(uint16_t)(wv1.x & 0xffffu), (uint16_t)(wv1.x >> 16), (uint16_t)(wv1.y & 0xffffu), (uint16_t)(wv1.y >> 16)};
                uint16_t kw2[4] = {(uint16_t)(wv2.x & 0xffffu), (uint16_t)(wv2.x >> 16), (uint16_t)(wv2.y & 0xffffu), (uint16_t)(wv2.y >> 16)};
                uint16_t kw3[4] = {(uint16_t)(wv3.x & 0xffffu), (uint16_t)(wv3.x >> 16), (uint16_t)(wv3.y & 0xffffu), (uint16_t)(wv3.y >> 16)};
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t back = 3u - k;
                    float4 tap = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (back == 0u) tap = xcur;
                    else if (back <= r) tap = *reinterpret_cast<const float4*>(in_base + (uint64_t)(row - back) * x.mat[3].ys + kv_elem_off);
                    else if (back <= position) tap = *reinterpret_cast<const float4*>(v_ring + (uint64_t)mk_ring_back(slot, back, ring_cap) * kv_width + kv_elem_off);
                    tap = mk_bf16_vec4(tap);
                    acc.x += mk_bf16_u16_to_f32(kw0[k]) * tap.x;
                    acc.y += mk_bf16_u16_to_f32(kw1[k]) * tap.y;
                    acc.z += mk_bf16_u16_to_f32(kw2[k]) * tap.z;
                    acc.w += mk_bf16_u16_to_f32(kw3[k]) * tap.w;
                }
            } else {
                for (uint32_t k = 0u; k < p.taps; ++k) {
                    uint32_t back = p.taps - 1u - k;
                    float4 tap = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (back == 0u) tap = xcur;
                    else if (back <= r) tap = *reinterpret_cast<const float4*>(in_base + (uint64_t)(row - back) * x.mat[3].ys + kv_elem_off);
                    else if (back <= position) tap = *reinterpret_cast<const float4*>(v_ring + (uint64_t)mk_ring_back(slot, back, ring_cap) * kv_width + kv_elem_off);
                    if (dtype == 1u) {
                        tap.x = __half2float(__float2half(tap.x));
                        tap.y = __half2float(__float2half(tap.y));
                        tap.z = __half2float(__float2half(tap.z));
                        tap.w = __half2float(__float2half(tap.w));
                    } else if (dtype == 2u) {
                        tap = mk_bf16_vec4(tap);
                    }
                    acc.x += mk_load(wv_w, x.mat[3].w, dtype, (uint64_t)(kv_elem_off + 0u) * p.taps + k) * tap.x;
                    acc.y += mk_load(wv_w, x.mat[3].w, dtype, (uint64_t)(kv_elem_off + 1u) * p.taps + k) * tap.y;
                    acc.z += mk_load(wv_w, x.mat[3].w, dtype, (uint64_t)(kv_elem_off + 2u) * p.taps + k) * tap.z;
                    acc.w += mk_load(wv_w, x.mat[3].w, dtype, (uint64_t)(kv_elem_off + 3u) * p.taps + k) * tap.w;
                }
            }
            if (dtype == 1u) {
                acc.x = __half2float(__float2half(acc.x));
                acc.y = __half2float(__float2half(acc.y));
                acc.z = __half2float(__float2half(acc.z));
                acc.w = __half2float(__float2half(acc.w));
            } else if (dtype == 2u) {
                acc = mk_bf16_vec4(acc);
            }
            val = mk_bf16_vec4(make_float4((acc.x + xcur.x) * p.scale, (acc.y + xcur.y) * p.scale,
                                           (acc.z + xcur.z) * p.scale, (acc.w + xcur.w) * p.scale));
        } else {
            val = *reinterpret_cast<const float4*>(arena + x.mat[3].y + (uint64_t)row * x.mat[3].ys + kv_elem_off);
        }
        float tot = warp_sum(val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w);
        float inv = rsqrtf(tot / 128.0f + p.eps);
        val = mk_bf16_vec4(make_float4(val.x * inv, val.y * inv, val.z * inv, val.w * inv));
        uint32_t kv_slot = position % p.pad_k;
        uint64_t dst_idx = (uint64_t)kv_slot * kv_width + kv_elem_off;
        *reinterpret_cast<float4*>(vals_f32 + dst_idx) = val;
        uint32_t lo = (__float_as_uint(val.x) >> 16) | ((__float_as_uint(val.y) >> 16) << 16);
        uint32_t hi = (__float_as_uint(val.z) >> 16) | ((__float_as_uint(val.w) >> 16) << 16);
        uint2 h4 = make_uint2(lo, hi);
        *reinterpret_cast<uint2*>(vals_u16 + dst_idx) = h4;
        if (kv_slot < 16u) *reinterpret_cast<uint2*>(vals_u16 + (uint64_t)(p.pad_k + kv_slot) * kv_width + kv_elem_off) = h4;
    } else {
    uint32_t h = u - (p.heads + 2u * p.kv_heads);
    uint64_t r_base = p.y + (uint64_t)row * p.ys + h * 16u;
    bool active = (lane < 16u);
    float val = active ? arena[r_base + lane] * mk_load(wr_scale, x.mat[1].w, x.mat[1].sdtype, (uint64_t)h * 16u + lane) : 0.0f;
    float total = subwarp_sum<16>(active ? (val * val) : 0.0f);
    if (active) {
        float factor = fminf(__uint_as_float(x.mat[1].m) / (sqrtf(total) + 1e-6f), 1.0f);
        val = mk_bf16(val * factor);
        if constexpr (!Sconv) {
            float lscale = 1.0f + p.scale * logf(fmaxf((float)(position + 1u) / (float)p.m, 1.0f));
            val = mk_bf16(val * lscale);
        }
        arena[r_base + lane] = val;
    }
    }
    }
    if (threadIdx.x == 0u) pdl_trigger();
}

__device__ __forceinline__ uint32_t mk_long_fast_taps(uint32_t visible) {
    uint32_t stripe = (visible <= 2048u) ? 64u : (visible <= 16384u) ? 256u : (visible <= 524288u) ? 512u : 1024u;
    return (visible + stripe - 1u) / stripe;
}

__device__ __forceinline__ float4 mk_bf16x4_ptr(const uint16_t* base, uint64_t i) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + i));
    return make_float4(
        mk_bf16_u16_to_f32((uint16_t)(raw.x & 0xffffu)),
        mk_bf16_u16_to_f32((uint16_t)(raw.x >> 16)),
        mk_bf16_u16_to_f32((uint16_t)(raw.y & 0xffffu)),
        mk_bf16_u16_to_f32((uint16_t)(raw.y >> 16)));
}

template <bool InlineBias>
__global__ void k_mk_relative_long_keys_fast(
    const float* __restrict__ arena, const uint16_t* __restrict__ key,
    const uint16_t* __restrict__ val, float* __restrict__ parts,
    const uint8_t* __restrict__ rel_w_bytes, MK p, const uint32_t* __restrict__ d_pos) {
    __shared__ float4 red_acc[3 * 8 * 32];
    __shared__ float red_m[3 * 8];
    __shared__ float red_d[3 * 8];

    uint32_t kv_parts = p.kv_heads * p.taps;
    uint32_t g = blockIdx.x;
    uint32_t r = g / kv_parts, rem = g % kv_parts;
    if (r >= p.rows) return;
    uint32_t kvh = rem / p.taps, part = rem % p.taps;
    uint32_t row = p.row0 + r, pos = resolve_pos(p.pos, d_pos) + row;
    uint32_t visible = p.window ? min(p.window, pos + 1u) : (pos + 1u);
    uint32_t row_taps = (p.rows == 1u) ? p.taps : mk_long_fast_taps(visible);
    if (part >= row_taps) return;

    uint32_t first = pos + 1u - visible;
    uint32_t s_off = (uint32_t)(((uint64_t)visible * part) / row_taps);
    uint32_t e_off = (uint32_t)(((uint64_t)visible * (part + 1u)) / row_taps);
    uint32_t start = first + s_off;
    uint32_t n = e_off - s_off;
    uint32_t stride = p.kv_heads * 128u;
    uint32_t h0 = kvh * 3u;
    uint32_t simd = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t simds = 8u;
    float qscale = p.scale * M_LOG2E_F;

    float4 q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float4 qv = ld_f4_safe(arena + p.x + (uint64_t)row * p.xs + (h0 + h) * 128u + lane * 4u);
        q[h] = make_float4(qv.x * qscale, qv.y * qscale, qv.z * qscale, qv.w * qscale);
    }

    bool stripe_has_rel = (n > 0u) && ((pos - (start + n - 1u)) < p.m);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    const uint16_t* rel_w = InlineBias ? reinterpret_cast<const uint16_t*>(rel_w_bytes + p.w) : nullptr;
    if constexpr (InlineBias) {
        if (stripe_has_rel && lane < 16u) {
            const float* rp = arena + p.z + (uint64_t)row * p.zs;
            r0 = rp[(h0 + 0u) * 16u + lane];
            r1 = rp[(h0 + 1u) * 16u + lane];
            r2 = rp[(h0 + 2u) * 16u + lane];
        }
    }

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float d[3] = {0.0f, 0.0f, 0.0f};
    float4 acc[3] = {make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0)};
    const float* bias_base = InlineBias ? nullptr : (arena + p.z + (uint64_t)row * p.zs + h0 * p.m);
    uint32_t k_off = kvh * 128u + lane * 4u;

    if (simd < n) {
        bool linear_slot = (p.window == 0u);
        uint32_t slot = linear_slot ? (start + simd) : ((start + simd) % p.capacity);
        uint32_t step = linear_slot ? simds : (simds % p.capacity);
        for (uint32_t i = simd; i < n; i += simds) {
            uint32_t t = start + i;
            uint64_t kv_idx = (uint64_t)slot * stride + k_off;
            float4 k = mk_bf16x4_ptr(key, kv_idx);
            float4 v = mk_bf16x4_ptr(val, kv_idx);
            slot += step;
            if (!linear_slot && slot >= p.capacity) slot -= p.capacity;
            float d0 = q[0].x * k.x + q[0].y * k.y + q[0].z * k.z + q[0].w * k.w;
            float d1 = q[1].x * k.x + q[1].y * k.y + q[1].z * k.z + q[1].w * k.w;
            float d2 = q[2].x * k.x + q[2].y * k.y + q[2].z * k.z + q[2].w * k.w;
            float s0, s1, s2, dummy;
            warp_sum4_tree(d0, d1, d2, 0.0f, s0, s1, s2, dummy);
            uint32_t distance = pos - t;
            float sc[3];
            if (stripe_has_rel && distance < p.m) {
                if constexpr (InlineBias) {
                    float wk = (lane < 16u) ? mk_bf16_u16_to_f32(__ldg(rel_w + (uint64_t)lane * p.m + distance)) : 0.0f;
                    float b0 = mk_bf16(warp_sum(r0 * wk));
                    float b1 = mk_bf16(warp_sum(r1 * wk));
                    float b2 = mk_bf16(warp_sum(r2 * wk));
                    sc[0] = s0 + b0 * M_LOG2E_F;
                    sc[1] = s1 + b1 * M_LOG2E_F;
                    sc[2] = s2 + b2 * M_LOG2E_F;
                } else {
                    sc[0] = s0 + bias_base[distance] * M_LOG2E_F;
                    sc[1] = s1 + bias_base[p.m + distance] * M_LOG2E_F;
                    sc[2] = s2 + bias_base[2u * p.m + distance] * M_LOG2E_F;
                }
            } else {
                sc[0] = s0; sc[1] = s1; sc[2] = s2;
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                if (d[h] == 0.0f) {
                    m[h] = sc[h]; d[h] = 1.0f; acc[h] = v;
                } else {
                    float nm = fmaxf(m[h], sc[h]);
                    float prev = exp2f(m[h] - nm);
                    float w = exp2f(sc[h] - nm);
                    d[h] = d[h] * prev + w;
                    acc[h].x = fmaf(acc[h].x, prev, w * v.x);
                    acc[h].y = fmaf(acc[h].y, prev, w * v.y);
                    acc[h].z = fmaf(acc[h].z, prev, w * v.z);
                    acc[h].w = fmaf(acc[h].w, prev, w * v.w);
                    m[h] = nm;
                }
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        red_acc[(h * 8u + simd) * 32u + lane] = acc[h];
        if (lane == 0u) {
            red_m[h * 8u + simd] = m[h];
            red_d[h * 8u + simd] = d[h];
        }
    }
    __syncthreads();
    if (simd < 3u) {
        uint32_t h = simd;
        uint32_t off = h * 8u;
        float sd = (lane < 8u) ? red_d[off + lane] : 0.0f;
        float sm = (sd > 0.0f) ? red_m[off + lane] : -INFINITY;
        float gm = warp_max(sm);
        float scale_my = (sd > 0.0f) ? exp2f(sm - gm) : 0.0f;
        float gd = warp_sum(sd * scale_my);
        float4 gout = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float ws = __shfl_sync(FULL_MASK, scale_my, s);
            float4 av = red_acc[(off + s) * 32u + lane];
            gout.x = fmaf(av.x, ws, gout.x);
            gout.y = fmaf(av.y, ws, gout.y);
            gout.z = fmaf(av.z, ws, gout.z);
            gout.w = fmaf(av.w, ws, gout.w);
        }
        float* dst = parts + (((uint64_t)r * p.heads + (h0 + h)) * p.taps + part) * 130u;
        dst[lane * 4u + 0u] = gout.x;
        dst[lane * 4u + 1u] = gout.y;
        dst[lane * 4u + 2u] = gout.z;
        dst[lane * 4u + 3u] = gout.w;
        if (lane == 0u) { dst[128] = gm; dst[129] = gd; }
    }
}

template <int MAX_R, bool InlineBias>
__global__ void k_mk_relative_mma_keys(
    const float* __restrict__ arena, const uint16_t* __restrict__ key,
    const uint16_t* __restrict__ val, float* __restrict__ parts,
    const uint8_t* __restrict__ rel_w_bytes, MK p, const uint32_t* __restrict__ d_pos) {
    __shared__ float s_q[MAX_R][3][128];
    __shared__ float s_r[MAX_R][3][16];
    __shared__ float4 red_acc[3][8][32];
    __shared__ float red_m[3][8];
    __shared__ float red_d[3][8];
    pdl_wait();

    uint32_t g = blockIdx.x;
    uint32_t kvh = g / p.taps, part = g % p.taps;
    if (kvh >= p.kv_heads || part >= p.taps) {
        if (threadIdx.x == 0u) pdl_trigger();
        return;
    }

    uint32_t total_rows = min(p.rows, 8u);
    uint32_t r_base = blockIdx.y * (uint32_t)MAX_R;
    if (r_base >= total_rows) {
        if (threadIdx.x == 0u) pdl_trigger();
        return;
    }
    uint32_t local_rows = min((uint32_t)MAX_R, total_rows - r_base);

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t h0 = kvh * 3u;
    float qscale = p.scale * M_LOG2E_F;

    // Cooperative load of Q (and inline R vectors if active) into SMEM.
    for (uint32_t idx = tid; idx < local_rows * 3u * 32u; idx += 256u) {
        uint32_t rl = idx / 96u;
        uint32_t rem = idx % 96u;
        uint32_t sh = rem >> 5;
        uint32_t l = rem & 31u;
        uint32_t row_abs = p.row0 + r_base + rl;
        float4 qv = ld_f4_safe(arena + p.x + (uint64_t)row_abs * p.xs + (h0 + sh) * 128u + l * 4u);
        s_q[rl][sh][l * 4u + 0u] = qv.x * qscale;
        s_q[rl][sh][l * 4u + 1u] = qv.y * qscale;
        s_q[rl][sh][l * 4u + 2u] = qv.z * qscale;
        s_q[rl][sh][l * 4u + 3u] = qv.w * qscale;
    }
    if constexpr (InlineBias) {
        for (uint32_t idx = tid; idx < local_rows * 3u * 16u; idx += 256u) {
            uint32_t rl = idx / 48u;
            uint32_t rem = idx % 48u;
            uint32_t sh = rem >> 4;
            uint32_t rc = rem & 15u;
            uint32_t row_abs = p.row0 + r_base + rl;
            s_r[rl][sh][rc] = arena[p.z + (uint64_t)row_abs * p.zs + (h0 + sh) * 16u + rc];
        }
    } else {
        (void)s_r;
    }
    __syncthreads();

    float4 h_q0, h_q1, h_q2;
    if constexpr (MAX_R == 1) {
        h_q0 = *reinterpret_cast<const float4*>(&s_q[0][0][lane * 4u]);
        h_q1 = *reinterpret_cast<const float4*>(&s_q[0][1][lane * 4u]);
        h_q2 = *reinterpret_cast<const float4*>(&s_q[0][2][lane * 4u]);
    }

    uint32_t pos_in = resolve_pos(p.pos, d_pos);
    uint32_t pos0 = pos_in + p.row0;
    uint32_t pos_last = pos0 + total_rows - 1u;
    uint32_t vis0 = p.window ? min(p.window, pos0 + 1u) : (pos0 + 1u);
    uint32_t first_min = pos0 + 1u - vis0;
    uint32_t block_start = d_pos ? ((first_min / p.kind) * p.kind) : p.rot;
    uint32_t start = block_start + part * p.kind;
    uint32_t stripe_end = min(start + p.kind, pos_last + 1u);
    uint32_t n = (stripe_end > start) ? (stripe_end - start) : 0u;
    uint32_t i0 = (first_min > start) ? (((first_min - start) >> 3) << 3) : 0u;

    uint32_t stride = p.kv_heads * 128u;
    uint32_t k_off = kvh * 128u + lane * 4u;
    const uint16_t* rel_w = InlineBias ? reinterpret_cast<const uint16_t*>(rel_w_bytes + p.w) : nullptr;

    float m[MAX_R][3], d[MAX_R][3];
    float4 acc[MAX_R][3];
    uint32_t first_r[MAX_R], diag_r[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        uint32_t diag = pos0 + r_base + (uint32_t)r;
        diag_r[r] = diag;
        first_r[r] = p.window ? (diag + 1u - min(diag + 1u, p.window)) : 0u;
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            m[r][h] = -INFINITY;
            d[r][h] = 0.0f;
            acc[r][h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    for (uint32_t i = i0 + warp; i < n; i += 8u) {
        uint32_t t = start + i;
        uint32_t slot = (p.window == 0u && t < p.capacity) ? t : (t % p.capacity);
        uint64_t kv_idx = (uint64_t)slot * stride + k_off;
        float4 kv = mk_bf16x4_ptr(key, kv_idx);
        float4 vv = mk_bf16x4_ptr(val, kv_idx);

        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if ((uint32_t)r >= local_rows) break;
            bool vis = (t >= first_r[r]) && (t <= diag_r[r]);
            if (!vis) continue;
            float4 q0, q1, q2;
            if constexpr (MAX_R == 1) {
                q0 = h_q0; q1 = h_q1; q2 = h_q2;
            } else {
                q0 = *reinterpret_cast<const float4*>(&s_q[r][0][lane * 4u]);
                q1 = *reinterpret_cast<const float4*>(&s_q[r][1][lane * 4u]);
                q2 = *reinterpret_cast<const float4*>(&s_q[r][2][lane * 4u]);
            }
            float pd0 = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
            float pd1 = q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
            float pd2 = q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w;
            float s0, s1, s2, dummy;
            warp_sum4_tree(pd0, pd1, pd2, 0.0f, s0, s1, s2, dummy);
            uint32_t dist = diag_r[r] - t;
            float sc[3] = {s0, s1, s2};
            if (p.m > 0u && dist < p.m) {
                if constexpr (InlineBias) {
                    float wk = (lane < 16u) ? mk_bf16_u16_to_f32(__ldg(rel_w + (uint64_t)lane * p.m + dist)) : 0.0f;
                    float rk0 = (lane < 16u) ? s_r[r][0][lane] : 0.0f;
                    float rk1 = (lane < 16u) ? s_r[r][1][lane] : 0.0f;
                    float rk2 = (lane < 16u) ? s_r[r][2][lane] : 0.0f;
                    sc[0] += mk_bf16(warp_sum(rk0 * wk)) * M_LOG2E_F;
                    sc[1] += mk_bf16(warp_sum(rk1 * wk)) * M_LOG2E_F;
                    sc[2] += mk_bf16(warp_sum(rk2 * wk)) * M_LOG2E_F;
                } else {
                    const float* bb = arena + p.z + (uint64_t)(p.row0 + r_base + (uint32_t)r) * p.zs + h0 * p.m;
                    sc[0] += bb[dist] * M_LOG2E_F;
                    sc[1] += bb[p.m + dist] * M_LOG2E_F;
                    sc[2] += bb[2u * p.m + dist] * M_LOG2E_F;
                }
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                if (d[r][h] == 0.0f) {
                    m[r][h] = sc[h]; d[r][h] = 1.0f; acc[r][h] = vv;
                } else {
                    float nm = fmaxf(m[r][h], sc[h]);
                    float prev = exp2f(m[r][h] - nm);
                    float w = exp2f(sc[h] - nm);
                    d[r][h] = d[r][h] * prev + w;
                    acc[r][h].x = fmaf(acc[r][h].x, prev, w * vv.x);
                    acc[r][h].y = fmaf(acc[r][h].y, prev, w * vv.y);
                    acc[r][h].z = fmaf(acc[r][h].z, prev, w * vv.z);
                    acc[r][h].w = fmaf(acc[r][h].w, prev, w * vv.w);
                    m[r][h] = nm;
                }
            }
        }
    }

    for (uint32_t r = 0u; r < local_rows; ++r) {
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            red_acc[h][warp][lane] = acc[r][h];
            if (lane == 0u) {
                red_m[h][warp] = m[r][h];
                red_d[h][warp] = d[r][h];
            }
        }
        __syncthreads();
        if (warp < 3u) {
            uint32_t sh = warp;
            float sd = (lane < 8u) ? red_d[sh][lane] : 0.0f;
            float sm = (sd > 0.0f) ? red_m[sh][lane] : -INFINITY;
            float gm = warp_max(sm);
            float scale_my = (sd > 0.0f) ? exp2f(sm - gm) : 0.0f;
            float gd = warp_sum(sd * scale_my);
            float4 gout = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                float ws = __shfl_sync(FULL_MASK, scale_my, s);
                float4 av = red_acc[sh][s][lane];
                gout.x = fmaf(av.x, ws, gout.x);
                gout.y = fmaf(av.y, ws, gout.y);
                gout.z = fmaf(av.z, ws, gout.z);
                gout.w = fmaf(av.w, ws, gout.w);
            }
            float* dst = parts + (((uint64_t)(r_base + r) * p.heads + (h0 + sh)) * p.taps + part) * 130u;
            dst[lane * 4u + 0u] = gout.x;
            dst[lane * 4u + 1u] = gout.y;
            dst[lane * 4u + 2u] = gout.z;
            dst[lane * 4u + 3u] = gout.w;
            if (lane == 0u) { dst[128] = gm; dst[129] = gd; }
        }
    }
    if (tid == 0u) pdl_trigger();
}

template <bool Gated>
__global__ void k_mk_relative_long_merge_fast(
    float* __restrict__ arena, const float* __restrict__ parts, MK p, const uint32_t* __restrict__ d_pos) {
    __shared__ float group[4];
    __shared__ float factor[1024];
    __shared__ float fd[1024];
    pdl_wait();

    uint32_t gid = blockIdx.x;
    uint32_t r = gid / p.heads, h = gid % p.heads;
    if (r >= p.rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t simd = tid >> 5;
    uint32_t row = p.row0 + r, pos = resolve_pos(p.pos, d_pos) + row;
    uint32_t visible = p.window ? min(p.window, pos + 1u) : (pos + 1u);
    uint32_t row_taps = (p.rows == 1u || (p.flags & MK_FIXED_TAPS) != 0u) ? p.taps : mk_long_fast_taps(visible);
    if (row_taps > 1024u) row_taps = 1024u;

    const float* src = parts + ((uint64_t)r * p.heads + h) * p.taps * 130u;
    float sink = arena[p.s + (uint64_t)row * p.every + h] * M_LOG2E_F;
    float m = -INFINITY;
    for (uint32_t k = tid; k < row_taps; k += 128u) {
        if (src[(uint64_t)k * 130u + 129u] > 0.0f) m = fmaxf(m, src[(uint64_t)k * 130u + 128u]);
    }
    m = warp_max(m);
    if (lane == 0u) group[simd] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3])), sink);
    __syncthreads();

    float denominator;
    if ((p.flags & MK_FIXED_TAPS) != 0u) {
        for (uint32_t k = tid; k < row_taps; k += 128u) {
            float dk = src[(uint64_t)k * 130u + 129u];
            float f = (dk > 0.0f) ? exp2f(src[(uint64_t)k * 130u + 128u] - m) : 0.0f;
            factor[k] = f;
            fd[k] = f * dk;
        }
        __syncthreads();
        float d = 0.0f;
        for (uint32_t k = 0u; k < row_taps; ++k) d += fd[k];
        denominator = exp2f(sink - m) + d;
    } else {
        float d = 0.0f;
        for (uint32_t k = tid; k < row_taps; k += 128u) {
            float dk = src[(uint64_t)k * 130u + 129u];
            float f = (dk > 0.0f) ? exp2f(src[(uint64_t)k * 130u + 128u] - m) : 0.0f;
            factor[k] = f;
            d += f * dk;
        }
        d = warp_sum(d);
        if (lane == 0u) group[simd] = d;
        __syncthreads();
        denominator = exp2f(sink - m) + ((group[0] + group[1]) + (group[2] + group[3]));
    }

    float acc = 0.0f;
    for (uint32_t k = 0u; k < row_taps; ++k) {
        float fk = factor[k];
        if (fk != 0.0f) acc += fk * src[(uint64_t)k * 130u + tid];
    }
    float out_v = acc / denominator;
    if constexpr (Gated) {
        if (p.flags & MK_ROUND_BF16) out_v = mk_bf16(out_v);
        float res = out_v * mk_sigmoid(arena[p.z + (uint64_t)row * p.zs + h * 128u + tid]);
        arena[p.y + (uint64_t)row * p.ys + h * 128u + tid] = (p.flags & MK_ROUND_OUT) ? mk_bf16(res) : res;
    } else {
        arena[p.y + (uint64_t)row * p.ys + h * 128u + tid] = (p.flags & MK_ROUND_OUT) ? mk_bf16(out_v) : out_v;
    }
}

__global__ void k_mk_relative_long_keys(
    const float* __restrict__ arena, const uint16_t* __restrict__ key,
    const uint16_t* __restrict__ val, float* __restrict__ parts, MK p, const uint32_t* __restrict__ d_pos) {
    __shared__ float4 sum[16 * 3 * 32];
    __shared__ float total[16 * 3];
    __shared__ float red_m2[16 * 3];
    uint32_t g = blockIdx.x;
    uint32_t kvh = g / p.taps, part = g % p.taps;
    uint32_t row = p.row0, pos = resolve_pos(p.pos, d_pos) + row;
    uint32_t visible = p.window ? min(p.window, pos + 1u) : (pos + 1u);
    uint32_t start = pos + 1u - visible + (uint32_t)(((uint64_t)visible * part) / p.taps);
    uint32_t n = pos + 1u - visible + (uint32_t)(((uint64_t)visible * (part + 1u)) / p.taps) - start;
    uint32_t stride = p.kv_heads * 128u;
    uint32_t h0 = kvh * 3u;
    uint32_t simd = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t simds = blockDim.x >> 5;

    float4 q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) q[h] = ld_f4_safe(arena + p.x + (uint64_t)row * p.xs + (h0 + h) * 128u + lane * 4u);

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float d[3] = {0.0f, 0.0f, 0.0f};
    float4 acc[3] = {make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0)};
    const float* bias_base = arena + p.z + (uint64_t)row * p.zs + h0 * p.m;
    uint32_t k_off = kvh * 128u + lane * 4u;
    for (uint32_t i = simd; i < n; i += simds) {
        uint32_t t = start + i;
        uint64_t kv_idx = (uint64_t)(t % p.capacity) * stride + k_off;
        float4 k = mk_bf16x4_ptr(key, kv_idx);
        float4 v = mk_bf16x4_ptr(val, kv_idx);
        float d0 = q[0].x*k.x + q[0].y*k.y + q[0].z*k.z + q[0].w*k.w;
        float d1 = q[1].x*k.x + q[1].y*k.y + q[1].z*k.z + q[1].w*k.w;
        float d2 = q[2].x*k.x + q[2].y*k.y + q[2].z*k.z + q[2].w*k.w;
        float s0, s1, s2, dummy;
        warp_sum4_tree(d0, d1, d2, 0.0f, s0, s1, s2, dummy);
        uint32_t dist = pos - t;
        float sc[3];
        sc[0] = (s0 * p.scale + (dist < p.m ? bias_base[dist] : 0.0f)) * M_LOG2E_F;
        sc[1] = (s1 * p.scale + (dist < p.m ? bias_base[p.m + dist] : 0.0f)) * M_LOG2E_F;
        sc[2] = (s2 * p.scale + (dist < p.m ? bias_base[2u * p.m + dist] : 0.0f)) * M_LOG2E_F;
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            if (d[h] == 0.0f) { m[h] = sc[h]; d[h] = 1.0f; acc[h] = v; }
            else {
                float nm = fmaxf(m[h], sc[h]);
                float prev = exp2f(m[h] - nm);
                float w = exp2f(sc[h] - nm);
                d[h] = d[h] * prev + w;
                acc[h].x = fmaf(acc[h].x, prev, w * v.x);
                acc[h].y = fmaf(acc[h].y, prev, w * v.y);
                acc[h].z = fmaf(acc[h].z, prev, w * v.z);
                acc[h].w = fmaf(acc[h].w, prev, w * v.w);
                m[h] = nm;
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        sum[(simd * 3u + h) * 32u + lane] = acc[h];
        if (lane == 0u) {
            total[simd * 3u + h] = d[h];
            red_m2[simd * 3u + h] = m[h];
        }
    }
    __syncthreads();
    if (simd < 3u) {
        uint32_t h = simd;
        float sd = (lane < simds) ? total[lane * 3u + h] : 0.0f;
        float sm = (sd > 0.0f) ? red_m2[lane * 3u + h] : -INFINITY;
        float gm = warp_max(sm);
        float scale_my = (sd > 0.0f) ? exp2f(sm - gm) : 0.0f;
        float gd = warp_sum(sd * scale_my);
        float4 gout = make_float4(0,0,0,0);
        for (uint32_t s = 0u; s < simds; ++s) {
            float ws = __shfl_sync(FULL_MASK, scale_my, s);
            float4 av = sum[(s * 3u + h) * 32u + lane];
            gout.x = fmaf(av.x, ws, gout.x); gout.y = fmaf(av.y, ws, gout.y);
            gout.z = fmaf(av.z, ws, gout.z); gout.w = fmaf(av.w, ws, gout.w);
        }
        float* dst = parts + ((uint64_t)(h0 + h) * p.taps + part) * 130u;
        dst[lane * 4u + 0u] = gout.x;
        dst[lane * 4u + 1u] = gout.y;
        dst[lane * 4u + 2u] = gout.z;
        dst[lane * 4u + 3u] = gout.w;
        if (lane == 0u) { dst[128] = gm; dst[129] = gd; }
    }
}

__global__ void k_mk_relative_split_keys(
    const float* __restrict__ arena, const float* __restrict__ key,
    const float* __restrict__ val, float* __restrict__ parts, MK p, const uint32_t* __restrict__ d_pos) {
    uint32_t g = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t qh = g / p.taps, part = g % p.taps;
    uint32_t h = qh % p.heads, row = p.row0 + qh / p.heads;
    uint32_t pos = resolve_pos(p.pos, d_pos) + row;
    uint32_t kvh = h / (p.heads / p.kv_heads);
    uint32_t visible = p.window ? min(p.window, pos + 1u) : (pos + 1u);
    uint32_t first = pos + 1u - visible;
    uint32_t start = first + (uint32_t)(((uint64_t)visible * part) / p.taps);
    uint32_t end = first + (uint32_t)(((uint64_t)visible * (part + 1u)) / p.taps);
    uint32_t E = (p.dim + 31u) >> 5;
    float q[8], acc[8] = {0};
    const float* qp = arena + p.x + (uint64_t)row * p.xs + h * p.dim;
    const float* rb = arena + p.z + (uint64_t)row * p.zs + h * p.m;
    for (uint32_t e = 0u; e < E; ++e) { uint32_t d = lane + 32u * e; q[e] = d < p.dim ? qp[d] : 0.0f; }
    float maximum = -INFINITY, denominator = 0.0f;
    uint32_t slot = start % p.capacity;
    for (uint32_t t = start; t < end; ++t) {
        uint64_t base = (uint64_t)slot * (p.kv_heads * p.dim) + kvh * p.dim;
        if (++slot == p.capacity) slot = 0u;
        float dot = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) { uint32_t d = lane + 32u * e; if (d < p.dim) dot += q[e] * key[base + d]; }
        dot = warp_sum(dot);
        uint32_t dist = pos - t;
        float sc = dot * p.scale + (dist < p.m ? rb[dist] : 0.0f);
        float m = fmaxf(maximum, sc);
        float prev = (t == start) ? 0.0f : expf(maximum - m);
        float w = expf(sc - m);
        denominator = denominator * prev + w;
        for (uint32_t e = 0u; e < E; ++e) { uint32_t d = lane + 32u * e; if (d < p.dim) acc[e] = acc[e] * prev + w * val[base + d]; }
        maximum = m;
    }
    float* dst = parts + (uint64_t)g * (p.dim + 2u);
    for (uint32_t e = 0u; e < E; ++e) { uint32_t d = lane + 32u * e; if (d < p.dim) dst[d] = acc[e]; }
    if (lane == 0u) { dst[p.dim] = maximum; dst[p.dim + 1u] = denominator; }
}

__global__ void k_mk_relative_split_merge(
    float* __restrict__ arena, const float* __restrict__ parts, MK p) {
    uint32_t qh = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = qh % p.heads, row = p.row0 + qh / p.heads;
    const float* base = parts + (uint64_t)qh * p.taps * (p.dim + 2u);
    float sink = arena[p.s + (uint64_t)row * p.every + h];
    float m = sink;
    for (uint32_t k = 0u; k < p.taps; ++k) m = fmaxf(m, base[(uint64_t)k * (p.dim + 2u) + p.dim]);
    float denom = expf(sink - m);
    for (uint32_t k = 0u; k < p.taps; ++k) denom += expf(base[(uint64_t)k * (p.dim + 2u) + p.dim] - m) * base[(uint64_t)k * (p.dim + 2u) + p.dim + 1u];
    uint32_t E = (p.dim + 31u) >> 5;
    float* out = arena + p.y + (uint64_t)row * p.ys + h * p.dim;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t d = lane + 32u * e;
        if (d < p.dim) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < p.taps; ++k) s += expf(base[(uint64_t)k * (p.dim + 2u) + p.dim] - m) * base[(uint64_t)k * (p.dim + 2u) + d];
            out[d] = s / denom;
        }
    }
}

// Unified Tensor Core FlashAttention for Inkling Prefill (D=128, BQ=64, BK=16, 4 warps/CTA).
// Supports both BF16 mirror KV (FloatKV=false) and FP32 KV (FloatKV=true),
// and both full pass (Striped=false) and striped split-K (Striped=true).
template <bool FloatKV, bool Striped>
__global__ void k_mk_relative_prefill_tc(
    float* __restrict__ arena, const void* __restrict__ k_ptr, const void* __restrict__ v_ptr,
    float* __restrict__ parts, MK p) {
    constexpr uint32_t D = 128u, BQ = 64u, BK = 16u;
    constexpr uint32_t LDK = 136u, LDVT = 26u;
    __align__(16) __shared__ uint16_t s_k[BK][LDK];
    __align__(16) __shared__ uint16_t s_vt[D][LDVT];

    uint32_t L = p.rows;
    uint32_t q_tiles = (L + BQ - 1u) >> 6;
    uint32_t h, part, q_tile_rev;
    if constexpr (Striped) {
        uint32_t g = blockIdx.x;
        part = g % p.taps;
        uint32_t qh = g / p.taps;
        h = qh % p.heads;
        q_tile_rev = qh / p.heads;
    } else {
        part = 0u;
        h = blockIdx.x % p.heads;
        q_tile_rev = blockIdx.x / p.heads;
    }
    if (q_tile_rev >= q_tiles) return;

    uint32_t q0 = (q_tiles - 1u - q_tile_rev) * BQ;
    uint32_t kv_head = h / (p.heads / p.kv_heads);
    uint32_t S = p.pos + p.row0 + p.rows;
    uint32_t tid = threadIdx.x;
    uint32_t sg = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t r0_local = q0 + sg * 16u + groupID;
    uint32_t r1_local = r0_local + 8u;
    bool ok0 = (r0_local < L);
    bool ok1 = (r1_local < L);
    uint32_t row0_abs = p.row0 + (ok0 ? r0_local : 0u);
    uint32_t row1_abs = p.row0 + (ok1 ? r1_local : 0u);
    uint32_t diag0 = S - L + r0_local;
    uint32_t diag1 = S - L + r1_local;

    const float* qp0 = arena + p.x + (uint64_t)row0_abs * p.xs + h * D;
    const float* qp1 = arena + p.x + (uint64_t)row1_abs * p.xs + h * D;
    uint32_t q_frag[8][4];
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
        q_frag[db][0] = ok0 ? pack_bf16x2_rn(qp0[c0], qp0[c0 + 1u]) : 0u;
        q_frag[db][1] = ok1 ? pack_bf16x2_rn(qp1[c0], qp1[c0 + 1u]) : 0u;
        q_frag[db][2] = ok0 ? pack_bf16x2_rn(qp0[c0 + 8u], qp0[c0 + 9u]) : 0u;
        q_frag[db][3] = ok1 ? pack_bf16x2_rn(qp1[c0 + 8u], qp1[c0 + 9u]) : 0u;
    }

    float acc[16][4];
    #pragma unroll
    for (int db = 0; db < 16; ++db) { acc[db][0] = 0.0f; acc[db][1] = 0.0f; acc[db][2] = 0.0f; acc[db][3] = 0.0f; }

    float rmax0 = (ok0 && (!Striped || part == 0u)) ? arena[p.s + (uint64_t)row0_abs * p.every + h] * M_LOG2E_F : (Striped ? -1e30f : 0.0f);
    float rmax1 = (ok1 && (!Striped || part == 0u)) ? arena[p.s + (uint64_t)row1_abs * p.every + h] * M_LOG2E_F : (Striped ? -1e30f : 0.0f);
    float rsum0 = (!Striped || part == 0u) ? 1.0f : 0.0f;
    float rsum1 = (!Striped || part == 0u) ? 1.0f : 0.0f;

    float qscale = p.scale * M_LOG2E_F;
    bool bias_packed = (p.flags & MK_BIAS16) != 0u;
    const float* bias_f0 = arena + p.z + (uint64_t)row0_abs * p.zs + h * p.m;
    const float* bias_f1 = arena + p.z + (uint64_t)row1_abs * p.zs + h * p.m;
    const uint16_t* bias_b0 = reinterpret_cast<const uint16_t*>(arena + p.z + (uint64_t)row0_abs * p.zs) + h * p.m;
    const uint16_t* bias_b1 = reinterpret_cast<const uint16_t*>(arena + p.z + (uint64_t)row1_abs * p.zs) + h * p.m;

    uint64_t kv_stride = (uint64_t)p.kv_heads * D;
    const uint16_t* k16 = reinterpret_cast<const uint16_t*>(k_ptr);
    const uint16_t* v16 = reinterpret_cast<const uint16_t*>(v_ptr);
    const float* k32 = reinterpret_cast<const float*>(k_ptr);
    const float* v32 = reinterpret_cast<const float*>(v_ptr);

    auto load_kv_tile = [&](uint32_t k0, bool do_mod) {
        if constexpr (!FloatKV) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                uint32_t id = tid + (uint32_t)rep * 128u;
                uint32_t rk = id >> 4;
                uint32_t col = (id & 15u) << 3;
                uint32_t key_pos = k0 + rk;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u), vv4 = make_uint4(0u, 0u, 0u, 0u);
                if (key_pos < S) {
                    uint32_t slot = do_mod ? (key_pos % p.capacity) : key_pos;
                    uint64_t off = (uint64_t)slot * kv_stride + kv_head * D + col;
                    kv4 = __ldg(reinterpret_cast<const uint4*>(k16 + off));
                    vv4 = __ldg(reinterpret_cast<const uint4*>(v16 + off));
                }
                *reinterpret_cast<uint4*>(&s_k[rk][col]) = kv4;
                s_vt[col + 0u][rk] = (uint16_t)(vv4.x & 0xffffu);
                s_vt[col + 1u][rk] = (uint16_t)(vv4.x >> 16);
                s_vt[col + 2u][rk] = (uint16_t)(vv4.y & 0xffffu);
                s_vt[col + 3u][rk] = (uint16_t)(vv4.y >> 16);
                s_vt[col + 4u][rk] = (uint16_t)(vv4.z & 0xffffu);
                s_vt[col + 5u][rk] = (uint16_t)(vv4.z >> 16);
                s_vt[col + 6u][rk] = (uint16_t)(vv4.w & 0xffffu);
                s_vt[col + 7u][rk] = (uint16_t)(vv4.w >> 16);
            }
        } else {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                uint32_t id = tid + (uint32_t)rep * 128u;
                uint32_t rk = id >> 5;
                uint32_t col = (id & 31u) << 2;
                uint32_t key_pos = k0 + rk;
                float4 kv = make_float4(0,0,0,0), vv = make_float4(0,0,0,0);
                if (key_pos < S) {
                    uint32_t slot = do_mod ? (key_pos % p.capacity) : key_pos;
                    uint64_t off = (uint64_t)slot * kv_stride + kv_head * D + col;
                    kv = __ldg(reinterpret_cast<const float4*>(k32 + off));
                    vv = __ldg(reinterpret_cast<const float4*>(v32 + off));
                }
                uint32_t klo = pack_bf16x2_rn(kv.x, kv.y), khi = pack_bf16x2_rn(kv.z, kv.w);
                *reinterpret_cast<uint2*>(&s_k[rk][col]) = make_uint2(klo, khi);
                s_vt[col + 0u][rk] = mk_f32_to_bf16_rne(vv.x);
                s_vt[col + 1u][rk] = mk_f32_to_bf16_rne(vv.y);
                s_vt[col + 2u][rk] = mk_f32_to_bf16_rne(vv.z);
                s_vt[col + 3u][rk] = mk_f32_to_bf16_rne(vv.w);
            }
        }
        __syncthreads();
    };

    auto run_mma_pv = [&](const uint32_t p_a[4], float f0, float f1) {
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            acc[db][0] *= f0; acc[db][1] *= f0;
            acc[db][2] *= f1; acc[db][3] *= f1;
            uint32_t c_idx = (uint32_t)db * 8u + groupID;
            uint32_t b_v[2];
            b_v[0] = *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][tid_in_grp * 2u]);
            b_v[1] = *reinterpret_cast<const uint32_t*>(&s_vt[c_idx][tid_in_grp * 2u + 8u]);
            mma_m16n8k16_bf16(acc[db], p_a, b_v, acc[db]);
        }
    };

    auto run_qk = [&](float s0[4], float s1[4]) {
        s0[0] = 0; s0[1] = 0; s0[2] = 0; s0[3] = 0;
        s1[0] = 0; s1[1] = 0; s1[2] = 0; s1[3] = 0;
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            uint32_t c0 = (uint32_t)db * 16u + tid_in_grp * 2u;
            uint32_t bk0[2], bk1[2];
            bk0[0] = *reinterpret_cast<const uint32_t*>(&s_k[groupID][c0]);
            bk0[1] = *reinterpret_cast<const uint32_t*>(&s_k[groupID][c0 + 8u]);
            mma_m16n8k16_bf16(s0, q_frag[db], bk0, s0);
            bk1[0] = *reinterpret_cast<const uint32_t*>(&s_k[8u + groupID][c0]);
            bk1[1] = *reinterpret_cast<const uint32_t*>(&s_k[8u + groupID][c0 + 8u]);
            mma_m16n8k16_bf16(s1, q_frag[db], bk1, s1);
        }
    };

    uint32_t first_diag = S - L + q0;
    uint32_t last_diag = S - L + min(q0 + BQ, L) - 1u;
    uint32_t near_start, near_end;

    if constexpr (!Striped) {
        uint32_t first_key = (p.window > 0u && first_diag + 1u > p.window) ? (first_diag + 1u - p.window) : 0u;
        uint32_t far_end = (p.window == 0u && first_diag + 1u > p.m) ? (((first_diag + 1u - p.m) >> 4) << 4) : 0u;
        bool use_far = (p.window == 0u) && (far_end > 0u) && (far_end <= p.capacity);
        near_start = use_far ? far_end : ((first_key >> 4) << 4);
        near_end = last_diag + 1u;

        if (use_far) {
            for (uint32_t k0 = 0u; k0 < far_end; k0 += BK) {
                load_kv_tile(k0, false);
                float s0[4], s1[4];
                run_qk(s0, s1);
                s0[0] *= qscale; s0[1] *= qscale; s0[2] *= qscale; s0[3] *= qscale;
                s1[0] *= qscale; s1[1] *= qscale; s1[2] *= qscale; s1[3] *= qscale;
                float tm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                float tm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 2));
                float nm0 = fmaxf(rmax0, tm0), nm1 = fmaxf(rmax1, tm1);
                float fac0 = exp2f(rmax0 - nm0), fac1 = exp2f(rmax1 - nm1);
                float p00 = ok0 ? exp2f(s0[0] - nm0) : 0.0f, p01 = ok0 ? exp2f(s0[1] - nm0) : 0.0f;
                float p10 = ok0 ? exp2f(s1[0] - nm0) : 0.0f, p11 = ok0 ? exp2f(s1[1] - nm0) : 0.0f;
                float p20 = ok1 ? exp2f(s0[2] - nm1) : 0.0f, p21 = ok1 ? exp2f(s0[3] - nm1) : 0.0f;
                float p30 = ok1 ? exp2f(s1[2] - nm1) : 0.0f, p31 = ok1 ? exp2f(s1[3] - nm1) : 0.0f;
                float ts0 = (p00 + p01) + (p10 + p11);
                float ts1 = (p20 + p21) + (p30 + p31);
                ts0 += __shfl_xor_sync(FULL_MASK, ts0, 1); ts0 += __shfl_xor_sync(FULL_MASK, ts0, 2);
                ts1 += __shfl_xor_sync(FULL_MASK, ts1, 1); ts1 += __shfl_xor_sync(FULL_MASK, ts1, 2);
                rsum0 = rsum0 * fac0 + ts0; rmax0 = nm0;
                rsum1 = rsum1 * fac1 + ts1; rmax1 = nm1;
                uint32_t p_a[4] = {
                    pack_bf16x2_rn(p00, p01), pack_bf16x2_rn(p20, p21),
                    pack_bf16x2_rn(p10, p11), pack_bf16x2_rn(p30, p31)
                };
                run_mma_pv(p_a, fac0, fac1);
                __syncthreads();
            }
        }
    } else {
        uint32_t start = p.pos + p.row0;
        uint32_t earliest = p.window ? (start + 1u - min(start + 1u, p.window)) : 0u;
        uint32_t qfirst = start + q0;
        uint32_t lower = p.window ? (qfirst + 1u - min(qfirst + 1u, p.window)) : 0u;
        uint32_t block0 = earliest + ((lower - earliest) / BK) * BK;
        uint32_t tiles = (last_diag - block0) / BK + 1u;
        near_start = block0 + BK * (uint32_t)(((uint64_t)tiles * part) / p.taps);
        near_end = block0 + BK * (uint32_t)(((uint64_t)tiles * (part + 1u)) / p.taps);
    }

    for (uint32_t k0 = near_start; k0 < near_end; k0 += BK) {
        load_kv_tile(k0, true);
        float s0[4], s1[4];
        run_qk(s0, s1);

        auto score_one = [&](float raw, uint32_t k_idx, bool ok, uint32_t diag, const float* bf, const uint16_t* bb, float& sc_out) -> bool {
            uint32_t kp = k0 + k_idx;
            bool vis = ok && (kp <= diag) && (p.window == 0u || (diag - kp) < p.window);
            if (!vis) { sc_out = -INFINITY; return false; }
            float sc = raw * qscale;
            uint32_t dist = diag - kp;
            if (p.m > 0u && dist < p.m) {
                float b = bias_packed ? mk_bf16_u16_to_f32(bb[dist]) : bf[dist];
                sc += b * M_LOG2E_F;
            }
            sc_out = sc;
            return true;
        };

        float sc00, sc01, sc10, sc11, sc20, sc21, sc30, sc31;
        uint32_t c_a = tid_in_grp * 2u, c_b = c_a + 1u;
        bool v00 = score_one(s0[0], c_a, ok0, diag0, bias_f0, bias_b0, sc00);
        bool v01 = score_one(s0[1], c_b, ok0, diag0, bias_f0, bias_b0, sc01);
        bool v10 = score_one(s1[0], 8u + c_a, ok0, diag0, bias_f0, bias_b0, sc10);
        bool v11 = score_one(s1[1], 8u + c_b, ok0, diag0, bias_f0, bias_b0, sc11);
        bool v20 = score_one(s0[2], c_a, ok1, diag1, bias_f1, bias_b1, sc20);
        bool v21 = score_one(s0[3], c_b, ok1, diag1, bias_f1, bias_b1, sc21);
        bool v30 = score_one(s1[2], 8u + c_a, ok1, diag1, bias_f1, bias_b1, sc30);
        bool v31 = score_one(s1[3], 8u + c_b, ok1, diag1, bias_f1, bias_b1, sc31);

        uint32_t m0 = (v00?1u:0u) | (v01?2u:0u) | (v10?4u:0u) | (v11?8u:0u);
        uint32_t m1 = (v20?1u:0u) | (v21?2u:0u) | (v30?4u:0u) | (v31?8u:0u);
        uint32_t rm0 = m0;
        rm0 |= __shfl_xor_sync(FULL_MASK, rm0, 1);
        rm0 |= __shfl_xor_sync(FULL_MASK, rm0, 2);
        uint32_t rm1 = m1;
        rm1 |= __shfl_xor_sync(FULL_MASK, rm1, 1);
        rm1 |= __shfl_xor_sync(FULL_MASK, rm1, 2);
        bool has0 = (rm0 != 0u), has1 = (rm1 != 0u);

        float tm0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc10, sc11));
        float tm1 = fmaxf(fmaxf(sc20, sc21), fmaxf(sc30, sc31));
        tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(FULL_MASK, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(FULL_MASK, tm1, 2));

        float nm0 = has0 ? ((rsum0 > 0.0f) ? fmaxf(rmax0, tm0) : tm0) : rmax0;
        float nm1 = has1 ? ((rsum1 > 0.0f) ? fmaxf(rmax1, tm1) : tm1) : rmax1;
        float fac0 = has0 ? ((rsum0 > 0.0f) ? exp2f(rmax0 - nm0) : 0.0f) : 1.0f;
        float fac1 = has1 ? ((rsum1 > 0.0f) ? exp2f(rmax1 - nm1) : 0.0f) : 1.0f;

        float p00 = v00 ? exp2f(sc00 - nm0) : 0.0f, p01 = v01 ? exp2f(sc01 - nm0) : 0.0f;
        float p10 = v10 ? exp2f(sc10 - nm0) : 0.0f, p11 = v11 ? exp2f(sc11 - nm0) : 0.0f;
        float p20 = v20 ? exp2f(sc20 - nm1) : 0.0f, p21 = v21 ? exp2f(sc21 - nm1) : 0.0f;
        float p30 = v30 ? exp2f(sc30 - nm1) : 0.0f, p31 = v31 ? exp2f(sc31 - nm1) : 0.0f;

        float ts0 = (p00 + p01) + (p10 + p11);
        float ts1 = (p20 + p21) + (p30 + p31);
        ts0 += __shfl_xor_sync(FULL_MASK, ts0, 1); ts0 += __shfl_xor_sync(FULL_MASK, ts0, 2);
        ts1 += __shfl_xor_sync(FULL_MASK, ts1, 1); ts1 += __shfl_xor_sync(FULL_MASK, ts1, 2);

        rsum0 = rsum0 * fac0 + ts0; rmax0 = nm0;
        rsum1 = rsum1 * fac1 + ts1; rmax1 = nm1;

        uint32_t p_a[4] = {
            pack_bf16x2_rn(p00, p01), pack_bf16x2_rn(p20, p21),
            pack_bf16x2_rn(p10, p11), pack_bf16x2_rn(p30, p31)
        };
        run_mma_pv(p_a, fac0, fac1);
        __syncthreads();
    }

    if constexpr (!Striped) {
        if (ok0) {
            float inv0 = 1.0f / rsum0;
            float* op0 = arena + p.y + (uint64_t)row0_abs * p.ys + h * D;
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                op0[db * 8 + tid_in_grp * 2u + 0u] = acc[db][0] * inv0;
                op0[db * 8 + tid_in_grp * 2u + 1u] = acc[db][1] * inv0;
            }
        }
        if (ok1) {
            float inv1 = 1.0f / rsum1;
            float* op1 = arena + p.y + (uint64_t)row1_abs * p.ys + h * D;
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                op1[db * 8 + tid_in_grp * 2u + 0u] = acc[db][2] * inv1;
                op1[db * 8 + tid_in_grp * 2u + 1u] = acc[db][3] * inv1;
            }
        }
    } else {
        if (ok0) {
            float* dst0 = parts + (((uint64_t)r0_local * p.heads + h) * p.taps + part) * 130u;
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                dst0[db * 8 + tid_in_grp * 2u + 0u] = acc[db][0];
                dst0[db * 8 + tid_in_grp * 2u + 1u] = acc[db][1];
            }
            if (tid_in_grp == 0u) { dst0[128] = rmax0; dst0[129] = rsum0; }
        }
        if (ok1) {
            float* dst1 = parts + (((uint64_t)r1_local * p.heads + h) * p.taps + part) * 130u;
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                dst1[db * 8 + tid_in_grp * 2u + 0u] = acc[db][2];
                dst1[db * 8 + tid_in_grp * 2u + 1u] = acc[db][3];
            }
            if (tid_in_grp == 0u) { dst1[128] = rmax1; dst1[129] = rsum1; }
        }
    }
}

__global__ void k_mk_relative_prefill_merge(
    float* __restrict__ arena, const float* __restrict__ parts, MK p) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d = (uint32_t)(i & 127ull);
    uint32_t qh = (uint32_t)(i >> 7);
    uint32_t h = qh % p.heads;
    uint32_t local = qh / p.heads;
    if (local >= p.rows) return;
    const float* src = parts + (uint64_t)qh * p.taps * 130u;
    float maximum = -INFINITY;
    for (uint32_t k = 0u; k < p.taps; ++k) {
        if (src[(uint64_t)k * 130u + 129u] > 0.0f) maximum = fmaxf(maximum, src[(uint64_t)k * 130u + 128u]);
    }
    float acc = 0.0f, denominator = 0.0f;
    for (uint32_t k = 0u; k < p.taps; ++k) {
        float dk = src[(uint64_t)k * 130u + 129u];
        if (dk > 0.0f) {
            float f = exp2f(src[(uint64_t)k * 130u + 128u] - maximum);
            denominator += f * dk;
            acc += f * src[(uint64_t)k * 130u + d];
        }
    }
    arena[p.y + (uint64_t)(p.row0 + local) * p.ys + h * 128u + d] = acc / denominator;
}

// ---- Dispatcher ----


// ---- Qwen4 MoE (GDN, HC4, PLE, Softmax-TopK, ModelOpt NVFP4 MoE) ----

struct PleDeviceDesc {
    uint64_t shard_ptrs[128];
    uint64_t vocab[32];
    uint64_t offsets[32];
    uint64_t mult[8];
    uint64_t shard_rows;
    float weight_scale;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t head_dim;
    uint32_t eos_token_id;
    uint32_t shard_parts;
    uint32_t _pad;
};
static_assert(sizeof(PleDeviceDesc) == 1640, "PleDeviceDesc size mismatch");

struct ModelOptExpertDesc {
    uint64_t gate_w;
    uint64_t gate_s;
    float gate_s2;
    float up_s2;
    uint64_t up_w;
    uint64_t up_s;
    uint64_t down_w;
    uint64_t down_s;
    float down_s2;
    uint32_t _pad;
};
static_assert(sizeof(ModelOptExpertDesc) == 64, "ModelOptExpertDesc size mismatch");

struct ModelOptGroupTable {
    uint32_t num_unique;
    uint32_t unique_expert[64];
    uint8_t count[64];
    uint8_t rk_list[64][8];
};

__device__ __forceinline__ uint4 ld_u4_safe(const uint8_t* p) {
    uintptr_t a = (uintptr_t)p;
    if ((a & 15ull) == 0ull) return __ldg(reinterpret_cast<const uint4*>(p));
    if ((a & 7ull) == 0ull) {
        const uint2* q = reinterpret_cast<const uint2*>(p);
        uint2 v0 = __ldg(q + 0);
        uint2 v1 = __ldg(q + 1);
        return make_uint4(v0.x, v0.y, v1.x, v1.y);
    }
    if ((a & 3ull) == 0ull) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(__ldg(q + 0), __ldg(q + 1), __ldg(q + 2), __ldg(q + 3));
    }
    uint32_t w[4];
    for (int k = 0; k < 4; ++k) {
        int b = k * 4;
        w[k] = (uint32_t)p[b] | ((uint32_t)p[b+1] << 8) | ((uint32_t)p[b+2] << 16) | ((uint32_t)p[b+3] << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint2 ld_u2_safe(const uint8_t* p) {
    uintptr_t a = (uintptr_t)p;
    if ((a & 7ull) == 0ull) return *reinterpret_cast<const uint2*>(p);
    if ((a & 3ull) == 0ull) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
        return make_uint2(q[0], q[1]);
    }
    uint32_t lo = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    uint32_t hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float4 gdn_load_f16x4(const uint16_t* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    __half2 h0, h1;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void gdn_store_f16x4(uint16_t* p, float4 v) {
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out2;
    memcpy(&out2.x, &h0, sizeof(h0));
    memcpy(&out2.y, &h1, sizeof(h1));
    *reinterpret_cast<uint2*>(p) = out2;
}

__global__ void k_mk_gated_delta_net(
    const uint8_t* __restrict__ a_log,
    const uint8_t* __restrict__ dt_bias,
    float* __restrict__ arena,
    float* __restrict__ state,
    float* __restrict__ snap,
    MK p) {
    uint32_t simd_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (simd_id >= p.heads * p.m) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hv = simd_id / p.m;
    uint32_t dv = simd_id % p.m;
    uint32_t hk = hv / (p.heads / p.kv_heads);
    uint32_t key_dim = p.kv_heads * p.dim;
    uint32_t E = (p.dim + 31u) >> 5;
    uint64_t state_words = (uint64_t)p.heads * p.m * p.dim;
    uint64_t st_off = ((uint64_t)hv * p.m + dv) * p.dim;
    bool fp16_state = (p.flags & 2u) != 0u;

    float* st_ptr = state + st_off;
    uint16_t* st16_ptr = reinterpret_cast<uint16_t*>(state) + st_off;
    if (p.dim == 128u) {
        float4 st4 = fp16_state
            ? gdn_load_f16x4(st16_ptr + lane * 4u)
            : *reinterpret_cast<const float4*>(st_ptr + lane * 4u);
        if (snap) *reinterpret_cast<float4*>(snap + st_off + lane * 4u) = st4;

        float a_exp = expf(mk_load(a_log, p.w, p.dtype, hv));
        float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
        float scale_q = rsqrtf(128.0f);

        for (uint32_t r = 0u; r < p.rows; ++r) {
            uint32_t row = p.row0 + r;
            const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
            const float* q_ptr = row_qkv + (uint64_t)hk * 128u;
            const float* k_ptr = row_qkv + key_dim + (uint64_t)hk * 128u;
            float v_val = row_qkv[2u * key_dim + (uint64_t)hv * p.m + dv];
            float a_val = arena[p.y + (uint64_t)row * p.ys + hv];
            float b_val = arena[p.z + (uint64_t)row * p.zs + hv];

            float sp_in = a_val + dt_b;
            float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
            float g_val = expf(-a_exp * sp);
            float beta_val = mk_sigmoid(b_val);

            float4 q4 = ld_f4_safe(q_ptr + lane * 4u);
            float4 k4 = ld_f4_safe(k_ptr + lane * 4u);
            float q2 = (q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w);
            float k2 = (k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w);
            float q_inv = rsqrtf(warp_sum(q2) + p.eps) * scale_q;
            float k_inv = rsqrtf(warp_sum(k2) + p.eps);

            st4.x *= g_val; st4.y *= g_val; st4.z *= g_val; st4.w *= g_val;
            float kx = k4.x * k_inv, ky = k4.y * k_inv, kz = k4.z * k_inv, kw = k4.w * k_inv;
            float kv_mem = (st4.x * kx + st4.y * ky) + (st4.z * kz + st4.w * kw);
            kv_mem = warp_sum(kv_mem);
            float delta = (v_val - kv_mem) * beta_val;

            st4.x += kx * delta; st4.y += ky * delta; st4.z += kz * delta; st4.w += kw * delta;
            float out = (st4.x * (q4.x * q_inv) + st4.y * (q4.y * q_inv)) +
                        (st4.z * (q4.z * q_inv) + st4.w * (q4.w * q_inv));
            out = warp_sum(out);
            if (lane == 0u) arena[p.every + (uint64_t)row * p.pad_k + (uint64_t)hv * p.m + dv] = out;

            if (snap && (r + 1u) < p.rows && r < 8u) {
                *reinterpret_cast<float4*>(snap + (uint64_t)(r + 1u) * state_words + st_off + lane * 4u) = st4;
            }
        }
        if (fp16_state) gdn_store_f16x4(st16_ptr + lane * 4u, st4);
        else *reinterpret_cast<float4*>(st_ptr + lane * 4u) = st4;
        return;
    }

    float st[8];
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        float sv = 0.0f;
        if (c < p.dim) {
            if (fp16_state) {
                __half hv_raw;
                memcpy(&hv_raw, &st16_ptr[c], sizeof(hv_raw));
                sv = __half2float(hv_raw);
            } else {
                sv = st_ptr[c];
            }
        }
        st[e] = sv;
        if (snap && c < p.dim) snap[st_off + c] = sv;
    }

    float a_exp = expf(mk_load(a_log, p.w, p.dtype, hv));
    float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    float scale_q = rsqrtf((float)p.dim);

    for (uint32_t r = 0u; r < p.rows; ++r) {
        uint32_t row = p.row0 + r;
        const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
        const float* q_ptr = row_qkv + (uint64_t)hk * p.dim;
        const float* k_ptr = row_qkv + key_dim + (uint64_t)hk * p.dim;
        float v_val = row_qkv[2u * key_dim + (uint64_t)hv * p.m + dv];
        float a_val = arena[p.y + (uint64_t)row * p.ys + hv];
        float b_val = arena[p.z + (uint64_t)row * p.zs + hv];

        float sp_in = a_val + dt_b;
        float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
        float g_val = expf(-a_exp * sp);
        float beta_val = mk_sigmoid(b_val);

        float qv[8], kv[8], q2 = 0.0f, k2 = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t c = E * lane + e;
            float qq = (c < p.dim) ? q_ptr[c] : 0.0f;
            float kk = (c < p.dim) ? k_ptr[c] : 0.0f;
            qv[e] = qq;
            kv[e] = kk;
            q2 += qq * qq;
            k2 += kk * kk;
        }
        float q_inv = rsqrtf(warp_sum(q2) + p.eps) * scale_q;
        float k_inv = rsqrtf(warp_sum(k2) + p.eps);

        float kv_mem = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            st[e] *= g_val;
            kv_mem += st[e] * (kv[e] * k_inv);
        }
        kv_mem = warp_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;

        float out = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            st[e] += (kv[e] * k_inv) * delta;
            out += st[e] * (qv[e] * q_inv);
        }
        out = warp_sum(out);
        if (lane == 0u) arena[p.every + (uint64_t)row * p.pad_k + (uint64_t)hv * p.m + dv] = out;

        if (snap && r < 8u) {
            float* sp_dst = snap + (uint64_t)(r + 1u) * state_words + st_off;
            for (uint32_t e = 0u; e < E; ++e) {
                uint32_t c = E * lane + e;
                if (c < p.dim) sp_dst[c] = st[e];
            }
        }
    }

    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        if (c < p.dim) {
            if (fp16_state) {
                __half hv_out = __float2half_rn(st[e]);
                memcpy(&st16_ptr[c], &hv_out, sizeof(hv_out));
            } else {
                st_ptr[c] = st[e];
            }
        }
    }
}

template <bool FP16_STATE>
__global__ void k_mk_gated_delta_net_slots(
    const uint8_t* __restrict__ a_log,
    const uint8_t* __restrict__ dt_bias,
    float* __restrict__ arena,
    float* __restrict__ state,
    MK p) {
    uint32_t simd_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (simd_id >= p.heads * p.m) return;
    uint32_t b = blockIdx.y;
    if (b >= p.rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hv = simd_id / p.m;
    uint32_t dv = simd_id % p.m;
    uint32_t hk = hv / (p.heads / p.kv_heads);
    uint32_t key_dim = p.kv_heads * p.dim;
    uint32_t E = (p.dim + 31u) >> 5;
    uint64_t state_words = (uint64_t)p.heads * p.m * p.dim;
    uint64_t st_off = ((uint64_t)hv * p.m + dv) * p.dim;
    float* st_ptr = state + (uint64_t)b * state_words + st_off;
    uint16_t* st16_ptr = reinterpret_cast<uint16_t*>(state) + (uint64_t)b * state_words + st_off;
    uint32_t row = p.row0 + b;

    if (p.dim == 128u) {
        float4 st4 = FP16_STATE
            ? gdn_load_f16x4(st16_ptr + lane * 4u)
            : *reinterpret_cast<const float4*>(st_ptr + lane * 4u);
        float a_exp = expf(mk_load(a_log, p.w, p.dtype, hv));
        float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
        float scale_q = rsqrtf(128.0f);

        const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
        const float* q_ptr = row_qkv + (uint64_t)hk * 128u;
        const float* k_ptr = row_qkv + key_dim + (uint64_t)hk * 128u;
        float v_val = row_qkv[2u * key_dim + (uint64_t)hv * p.m + dv];
        float a_val = arena[p.y + (uint64_t)row * p.ys + hv];
        float b_val = arena[p.z + (uint64_t)row * p.zs + hv];

        float sp_in = a_val + dt_b;
        float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
        float g_val = expf(-a_exp * sp);
        float beta_val = mk_sigmoid(b_val);

        float4 q4 = ld_f4_safe(q_ptr + lane * 4u);
        float4 k4 = ld_f4_safe(k_ptr + lane * 4u);
        float q2 = (q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w);
        float k2 = (k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w);
        float q_inv = rsqrtf(warp_sum(q2) + p.eps) * scale_q;
        float k_inv = rsqrtf(warp_sum(k2) + p.eps);

        st4.x *= g_val; st4.y *= g_val; st4.z *= g_val; st4.w *= g_val;
        float kx = k4.x * k_inv, ky = k4.y * k_inv, kz = k4.z * k_inv, kw = k4.w * k_inv;
        float kv_mem = (st4.x * kx + st4.y * ky) + (st4.z * kz + st4.w * kw);
        kv_mem = warp_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;

        st4.x += kx * delta; st4.y += ky * delta; st4.z += kz * delta; st4.w += kw * delta;
        float out = (st4.x * (q4.x * q_inv) + st4.y * (q4.y * q_inv)) +
                    (st4.z * (q4.z * q_inv) + st4.w * (q4.w * q_inv));
        out = warp_sum(out);
        if (lane == 0u) arena[p.every + (uint64_t)row * p.pad_k + (uint64_t)hv * p.m + dv] = out;
        if constexpr (FP16_STATE) gdn_store_f16x4(st16_ptr + lane * 4u, st4);
        else *reinterpret_cast<float4*>(st_ptr + lane * 4u) = st4;
        return;
    }

    float st[8], qv[8], kv[8];
    float a_exp = expf(mk_load(a_log, p.w, p.dtype, hv));
    float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    float scale_q = rsqrtf((float)p.dim);
    const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
    const float* q_ptr = row_qkv + (uint64_t)hk * p.dim;
    const float* k_ptr = row_qkv + key_dim + (uint64_t)hk * p.dim;
    float v_val = row_qkv[2u * key_dim + (uint64_t)hv * p.m + dv];
    float a_val = arena[p.y + (uint64_t)row * p.ys + hv];
    float b_val = arena[p.z + (uint64_t)row * p.zs + hv];
    float sp_in = a_val + dt_b;
    float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
    float g_val = expf(-a_exp * sp);
    float beta_val = mk_sigmoid(b_val);
    float q2 = 0.0f, k2 = 0.0f;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        if (c < p.dim) {
            if constexpr (FP16_STATE) {
                __half hv_raw;
                memcpy(&hv_raw, &st16_ptr[c], sizeof(hv_raw));
                st[e] = __half2float(hv_raw);
            } else {
                st[e] = st_ptr[c];
            }
            qv[e] = q_ptr[c];
            kv[e] = k_ptr[c];
        } else {
            st[e] = 0.0f; qv[e] = 0.0f; kv[e] = 0.0f;
        }
        q2 += qv[e] * qv[e];
        k2 += kv[e] * kv[e];
    }
    float q_inv = rsqrtf(warp_sum(q2) + p.eps) * scale_q;
    float k_inv = rsqrtf(warp_sum(k2) + p.eps);
    float kv_mem = 0.0f;
    for (uint32_t e = 0u; e < E; ++e) {
        st[e] *= g_val;
        kv_mem += st[e] * (kv[e] * k_inv);
    }
    kv_mem = warp_sum(kv_mem);
    float delta = (v_val - kv_mem) * beta_val;
    float out = 0.0f;
    for (uint32_t e = 0u; e < E; ++e) {
        st[e] += (kv[e] * k_inv) * delta;
        out += st[e] * (qv[e] * q_inv);
    }
    out = warp_sum(out);
    if (lane == 0u) arena[p.every + (uint64_t)row * p.pad_k + (uint64_t)hv * p.m + dv] = out;
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t c = E * lane + e;
        if (c < p.dim) {
            if constexpr (FP16_STATE) {
                __half hv_out = __float2half_rn(st[e]);
                memcpy(&st16_ptr[c], &hv_out, sizeof(hv_out));
            } else {
                st_ptr[c] = st[e];
            }
        }
    }
}

// ---- Two-Pass Split-BF16 Chunked WY Tensor-Core GDN Prefill (dim=128, m=128, chunk=32) ----

struct alignas(16) GdnWyChunkRecord {
    float U[32][128];
    float W[32][128];
    float Qs[32][128];
    float Kw[32][128];
    float P[32][32];
    float chunk_decay;
    float _pad[3];
};

__device__ __forceinline__ void split_bf16_hilo(float x, uint16_t& hi, uint16_t& lo) {
    hi = mk_f32_to_bf16_rne(x);
    float hi_f = mk_bf16_u16_to_f32(hi);
    lo = mk_f32_to_bf16_rne(x - hi_f);
}

__device__ __forceinline__ void mma_split_bf16_step(
    float d[4],
    const uint32_t ah[4], const uint32_t al[4],
    const uint32_t bh[2], const uint32_t bl[2]) {
    mma_m16n8k16_bf16(d, ah, bh, d);
    mma_m16n8k16_bf16(d, ah, bl, d);
    mma_m16n8k16_bf16(d, al, bh, d);
}

__global__ __launch_bounds__(128, 1) void k_mk_gdn_wy_prep(
    const uint8_t* __restrict__ a_log,
    const uint8_t* __restrict__ dt_bias,
    const float* __restrict__ arena,
    GdnWyChunkRecord* __restrict__ ws,
    MK p) {
    __align__(16) __shared__ float s_QV[32][132];
    __align__(16) __shared__ float s_K[32][132];
    __align__(16) __shared__ float s_A[32][33];
    __align__(16) __shared__ float s_T[32][33];
    __shared__ float s_glog[32], s_G[32], s_beta[32], s_expG[32];

    uint32_t c = blockIdx.x;
    uint32_t hv = blockIdx.y;
    uint32_t num_chunks = (p.rows + 31u) >> 5;
    if (c >= num_chunks || hv >= p.heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hk = hv / (p.heads / p.kv_heads);
    uint32_t key_dim = p.kv_heads * 128u;
    uint32_t tok0 = c * 32u;
    uint32_t L = min(32u, p.rows - tok0);

    float a_exp = expf(mk_load(a_log, p.w, p.dtype, hv));
    float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    float scale_q = rsqrtf(128.0f);

    // Step 1: 4 warps load & L2-normalize Q and K across 32 tokens (8 tokens per warp).
    for (uint32_t i = warp; i < 32u; i += 4u) {
        if (i < L) {
            uint32_t row = p.row0 + tok0 + i;
            const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
            float4 q4 = ld_f4_safe(row_qkv + (uint64_t)hk * 128u + lane * 4u);
            float4 k4 = ld_f4_safe(row_qkv + key_dim + (uint64_t)hk * 128u + lane * 4u);
            float q2 = (q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w);
            float k2 = (k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w);
            float q_inv = rsqrtf(warp_sum(q2) + p.eps) * scale_q;
            float k_inv = rsqrtf(warp_sum(k2) + p.eps);
            *reinterpret_cast<float4*>(&s_QV[i][lane * 4u]) = make_float4(
                q4.x * q_inv, q4.y * q_inv, q4.z * q_inv, q4.w * q_inv);
            *reinterpret_cast<float4*>(&s_K[i][lane * 4u]) = make_float4(
                k4.x * k_inv, k4.y * k_inv, k4.z * k_inv, k4.w * k_inv);
            if (lane == 0u) {
                float a_val = arena[p.y + (uint64_t)row * p.ys + hv];
                float b_val = arena[p.z + (uint64_t)row * p.zs + hv];
                float sp_in = a_val + dt_b;
                float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_glog[i] = -a_exp * sp;
                s_beta[i] = mk_sigmoid(b_val);
            }
        } else {
            *reinterpret_cast<float4*>(&s_QV[i][lane * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&s_K[i][lane * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane == 0u) {
                s_glog[i] = 0.0f;
                s_beta[i] = 0.0f;
            }
        }
    }
    __syncthreads();

    GdnWyChunkRecord* rec = ws + (uint64_t)hv * num_chunks + c;
    if (tid == 0u) {
        float acc_g = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            acc_g += s_glog[i];
            s_G[i] = acc_g;
            s_expG[i] = expf(acc_g);
        }
        rec->chunk_decay = expf(s_G[L - 1u]);
    }
    __syncthreads();

    // Step 2: Build P[32][32] = tril(Q K^T * exp(G_i - G_j)) and A[32][32] = tril_strict(beta_i * (K K^T) * exp(G_i - G_j)).
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t i = idx >> 5;
        uint32_t j = idx & 31u;
        float p_val = 0.0f;
        float a_val = 0.0f;
        if (i < L && j <= i) {
            float gam = (j == i) ? 1.0f : expf(fminf(s_G[i] - s_G[j], 0.0f));
            float qk = 0.0f;
            float kk = 0.0f;
            if (j < i) {
                #pragma unroll 8
                for (uint32_t d = 0u; d < 128u; d += 4u) {
                    float4 q4 = *reinterpret_cast<const float4*>(&s_QV[i][d]);
                    float4 ki4 = *reinterpret_cast<const float4*>(&s_K[i][d]);
                    float4 kj4 = *reinterpret_cast<const float4*>(&s_K[j][d]);
                    qk += q4.x * kj4.x + q4.y * kj4.y + q4.z * kj4.z + q4.w * kj4.w;
                    kk += ki4.x * kj4.x + ki4.y * kj4.y + ki4.z * kj4.z + ki4.w * kj4.w;
                }
                a_val = s_beta[i] * gam * kk;
            } else {
                #pragma unroll 8
                for (uint32_t d = 0u; d < 128u; d += 4u) {
                    float4 q4 = *reinterpret_cast<const float4*>(&s_QV[i][d]);
                    float4 kj4 = *reinterpret_cast<const float4*>(&s_K[j][d]);
                    qk += q4.x * kj4.x + q4.y * kj4.y + q4.z * kj4.z + q4.w * kj4.w;
                }
            }
            p_val = gam * qk;
        }
        rec->P[i][j] = p_val;
        s_A[i][j] = a_val;
    }

    // Step 3: Write Qs = exp(G_i) * Q_i and Kw = exp(G_last - G_i) * K_i while Q is still in s_QV.
    float g_last = s_G[L - 1u];
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (i < L) {
            float eg = s_expG[i];
            float gk = expf(fminf(g_last - s_G[i], 0.0f));
            rec->Qs[i][tid] = eg * s_QV[i][tid];
            rec->Kw[i][tid] = gk * s_K[i][tid];
        } else {
            rec->Qs[i][tid] = 0.0f;
            rec->Kw[i][tid] = 0.0f;
        }
    }
    __syncthreads();

    // Step 4: Load V into s_QV (pre-scaled by beta) and scale K in-place by beta*exp(G), while warp 0 computes T = (I + A)^{-1}.
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (i < L) {
            uint32_t row = p.row0 + tok0 + i;
            const float* row_qkv = arena + p.x + (uint64_t)row * p.xs;
            float b = s_beta[i];
            s_QV[i][tid] = b * row_qkv[2u * key_dim + (uint64_t)hv * p.m + tid];
            s_K[i][tid] *= (b * s_expG[i]);
        } else {
            s_QV[i][tid] = 0.0f;
            s_K[i][tid] = 0.0f;
        }
    }
    if (warp == 0u) {
        uint32_t j = lane;
        for (uint32_t i = 0u; i < 32u; ++i) {
            float val = 0.0f;
            if (j == i) {
                val = 1.0f;
            } else if (j < i) {
                float sum = 0.0f;
                for (uint32_t m = j; m < i; ++m) sum += s_A[i][m] * s_T[m][j];
                val = -sum;
            }
            s_T[i][j] = val;
        }
    }
    __syncthreads();

    // Step 5: Compute U = T @ (beta * V) and W = T @ (beta * exp(G) * K) for column d = tid.
    for (uint32_t i = 0u; i < 32u; ++i) {
        float u_val = 0.0f, w_val = 0.0f;
        if (i < L) {
            #pragma unroll 8
            for (uint32_t m = 0u; m <= i; ++m) {
                float tm = s_T[i][m];
                u_val = fmaf(tm, s_QV[m][tid], u_val);
                w_val = fmaf(tm, s_K[m][tid], w_val);
            }
        }
        rec->U[i][tid] = u_val;
        rec->W[i][tid] = w_val;
    }
}

template <bool FP16_STATE>
__global__ __launch_bounds__(128, 1) void k_mk_gdn_wy_scan(
    float* __restrict__ arena,
    float* __restrict__ state,
    const GdnWyChunkRecord* __restrict__ ws,
    MK p) {
    constexpr uint32_t LDK = 136u;
    constexpr uint32_t LDT = 42u;
    union ScanSharedMem {
        float init_s[32][132];
        struct {
            uint16_t s_hi[32][LDK];
            uint16_t s_lo[32][LDK];
            uint16_t a_hi[32][LDK];
            uint16_t a_lo[32][LDK];
        } p12;
        struct {
            uint16_t kwt_hi[128][LDT];
            uint16_t kwt_lo[128][LDT];
        } p3;
    };
    __align__(16) __shared__ ScanSharedMem sm;
    __align__(16) __shared__ uint16_t s_dt_hi[32][LDT];
    __align__(16) __shared__ uint16_t s_dt_lo[32][LDT];
    __align__(16) __shared__ uint16_t s_p_hi[32][LDT];
    __align__(16) __shared__ uint16_t s_p_lo[32][LDT];

    uint32_t dv_tile = blockIdx.x;
    uint32_t hv = blockIdx.y;
    if (dv_tile >= 4u || hv >= p.heads) return;

    uint32_t dv0 = dv_tile * 32u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t wm = (warp >> 1) * 16u;
    uint32_t wn = (warp & 1u) * 16u;

    uint64_t head_st_off = (uint64_t)hv * 128u * 128u + (uint64_t)dv0 * 128u;
    float* st_ptr = state + head_st_off;
    uint16_t* st16_ptr = reinterpret_cast<uint16_t*>(state) + head_st_off;

    // Load initial state tile S[dv0..dv0+31][0..127] into registers st[mt][nt][4].
    for (uint32_t dv_loc = warp; dv_loc < 32u; dv_loc += 4u) {
        if constexpr (FP16_STATE) {
            *reinterpret_cast<float4*>(&sm.init_s[dv_loc][lane * 4u]) =
                gdn_load_f16x4(st16_ptr + (uint64_t)dv_loc * 128u + lane * 4u);
        } else {
            *reinterpret_cast<float4*>(&sm.init_s[dv_loc][lane * 4u]) =
                *reinterpret_cast<const float4*>(st_ptr + (uint64_t)dv_loc * 128u + lane * 4u);
        }
    }
    __syncthreads();

    float st[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        uint32_t dk0 = warp * 32u + (uint32_t)mt * 16u + g;
        uint32_t dk1 = dk0 + 8u;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t dv_a = (uint32_t)nt * 8u + t * 2u;
            st[mt][nt][0] = sm.init_s[dv_a + 0u][dk0];
            st[mt][nt][1] = sm.init_s[dv_a + 1u][dk0];
            st[mt][nt][2] = sm.init_s[dv_a + 0u][dk1];
            st[mt][nt][3] = sm.init_s[dv_a + 1u][dk1];
        }
    }
    __syncthreads();

    uint32_t num_chunks = (p.rows + 31u) >> 5;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const GdnWyChunkRecord* rec = ws + (uint64_t)hv * num_chunks + c;
        uint32_t tok0 = c * 32u;
        uint32_t chunk_rows = min(32u, p.rows - tok0);

        // Stage register S -> sm.p12.s_hi/lo[dv_loc][dk], and global W -> sm.p12.a_hi/lo[tok][dk].
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t dk0 = warp * 32u + (uint32_t)mt * 16u + g;
            uint32_t dk1 = dk0 + 8u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t dv_a = (uint32_t)nt * 8u + t * 2u;
                uint16_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                split_bf16_hilo(st[mt][nt][0], hi0, lo0);
                split_bf16_hilo(st[mt][nt][1], hi1, lo1);
                split_bf16_hilo(st[mt][nt][2], hi2, lo2);
                split_bf16_hilo(st[mt][nt][3], hi3, lo3);
                sm.p12.s_hi[dv_a + 0u][dk0] = hi0; sm.p12.s_lo[dv_a + 0u][dk0] = lo0;
                sm.p12.s_hi[dv_a + 1u][dk0] = hi1; sm.p12.s_lo[dv_a + 1u][dk0] = lo1;
                sm.p12.s_hi[dv_a + 0u][dk1] = hi2; sm.p12.s_lo[dv_a + 0u][dk1] = lo2;
                sm.p12.s_hi[dv_a + 1u][dk1] = hi3; sm.p12.s_lo[dv_a + 1u][dk1] = lo3;
            }
        }
        for (uint32_t tok = 0u; tok < 32u; ++tok) {
            uint16_t hi, lo;
            split_bf16_hilo(rec->W[tok][tid], hi, lo);
            sm.p12.a_hi[tok][tid] = hi;
            sm.p12.a_lo[tok][tid] = lo;
        }
        __syncthreads();

        // Phase 1: WS = W @ S, then D = U - WS -> split & store transposed in s_dt_hi/lo[dv_loc][tok].
        float ws_acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            ws_acc[nt][0] = 0.0f; ws_acc[nt][1] = 0.0f;
            ws_acc[nt][2] = 0.0f; ws_acc[nt][3] = 0.0f;
        }
        for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
            uint32_t ah[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g + 8u][k0 + 8u + t * 2u])
            };
            uint32_t al[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g + 8u][k0 + 8u + t * 2u])
            };
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t col_n = wn + (uint32_t)nt * 8u + g;
                uint32_t bh[2] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_hi[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_hi[col_n][k0 + 8u + t * 2u])
                };
                uint32_t bl[2] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_lo[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_lo[col_n][k0 + 8u + t * 2u])
                };
                mma_split_bf16_step(ws_acc[nt], ah, al, bh, bl);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t dv_a = wn + (uint32_t)nt * 8u + t * 2u;
            uint32_t t0 = wm + g;
            uint32_t t1 = wm + g + 8u;
            float d0 = rec->U[t0][dv0 + dv_a + 0u] - ws_acc[nt][0];
            float d1 = rec->U[t0][dv0 + dv_a + 1u] - ws_acc[nt][1];
            float d2 = rec->U[t1][dv0 + dv_a + 0u] - ws_acc[nt][2];
            float d3 = rec->U[t1][dv0 + dv_a + 1u] - ws_acc[nt][3];
            uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
            split_bf16_hilo(d0, h0, l0);
            split_bf16_hilo(d1, h1, l1);
            split_bf16_hilo(d2, h2, l2);
            split_bf16_hilo(d3, h3, l3);
            s_dt_hi[dv_a + 0u][t0] = h0; s_dt_lo[dv_a + 0u][t0] = l0;
            s_dt_hi[dv_a + 1u][t0] = h1; s_dt_lo[dv_a + 1u][t0] = l1;
            s_dt_hi[dv_a + 0u][t1] = h2; s_dt_lo[dv_a + 0u][t1] = l2;
            s_dt_hi[dv_a + 1u][t1] = h3; s_dt_lo[dv_a + 1u][t1] = l3;
        }
        __syncthreads();

        // Phase 2: O = Qs @ S + P @ D. Stage Qs -> sm.p12.a_hi/lo and P -> s_p_hi/lo.
        for (uint32_t tok = 0u; tok < 32u; ++tok) {
            uint16_t hi, lo;
            split_bf16_hilo(rec->Qs[tok][tid], hi, lo);
            sm.p12.a_hi[tok][tid] = hi;
            sm.p12.a_lo[tok][tid] = lo;
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t i = idx >> 5;
            uint32_t j = idx & 31u;
            uint16_t hi, lo;
            split_bf16_hilo(rec->P[i][j], hi, lo);
            s_p_hi[i][j] = hi;
            s_p_lo[i][j] = lo;
        }
        __syncthreads();

        float out_acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f;
            out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
        }
        for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
            uint32_t ah[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_hi[wm + g + 8u][k0 + 8u + t * 2u])
            };
            uint32_t al[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&sm.p12.a_lo[wm + g + 8u][k0 + 8u + t * 2u])
            };
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t col_n = wn + (uint32_t)nt * 8u + g;
                uint32_t bh[2] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_hi[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_hi[col_n][k0 + 8u + t * 2u])
                };
                uint32_t bl[2] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_lo[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p12.s_lo[col_n][k0 + 8u + t * 2u])
                };
                mma_split_bf16_step(out_acc[nt], ah, al, bh, bl);
            }
        }
        for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
            uint32_t ah[4] = {
                *reinterpret_cast<const uint32_t*>(&s_p_hi[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_hi[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_hi[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_hi[wm + g + 8u][k0 + 8u + t * 2u])
            };
            uint32_t al[4] = {
                *reinterpret_cast<const uint32_t*>(&s_p_lo[wm + g][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_lo[wm + g + 8u][k0 + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_lo[wm + g][k0 + 8u + t * 2u]),
                *reinterpret_cast<const uint32_t*>(&s_p_lo[wm + g + 8u][k0 + 8u + t * 2u])
            };
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t col_n = wn + (uint32_t)nt * 8u + g;
                uint32_t bh[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_dt_hi[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&s_dt_hi[col_n][k0 + 8u + t * 2u])
                };
                uint32_t bl[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_dt_lo[col_n][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&s_dt_lo[col_n][k0 + 8u + t * 2u])
                };
                mma_split_bf16_step(out_acc[nt], ah, al, bh, bl);
            }
        }
        {
            uint32_t t0 = wm + g;
            uint32_t t1 = wm + g + 8u;
            bool o0 = (t0 < chunk_rows);
            bool o1 = (t1 < chunk_rows);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t dv_col = dv0 + wn + (uint32_t)nt * 8u + t * 2u;
                if (o0) {
                    float* dst0 = arena + p.every + (uint64_t)(p.row0 + tok0 + t0) * p.pad_k + (uint64_t)hv * 128u + dv_col;
                    dst0[0] = out_acc[nt][0];
                    dst0[1] = out_acc[nt][1];
                }
                if (o1) {
                    float* dst1 = arena + p.every + (uint64_t)(p.row0 + tok0 + t1) * p.pad_k + (uint64_t)hv * 128u + dv_col;
                    dst1[0] = out_acc[nt][2];
                    dst1[1] = out_acc[nt][3];
                }
            }
        }
        __syncthreads();

        // Phase 3: Stage Kw transposed -> sm.p3.kwt_hi/lo[dk][tok], then S = decay * S + Kw^T @ D.
        for (uint32_t tok = 0u; tok < 32u; ++tok) {
            uint16_t hi, lo;
            split_bf16_hilo(rec->Kw[tok][tid], hi, lo);
            sm.p3.kwt_hi[tid][tok] = hi;
            sm.p3.kwt_lo[tid][tok] = lo;
        }
        __syncthreads();

        float dec = rec->chunk_decay;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                st[mt][nt][0] *= dec; st[mt][nt][1] *= dec;
                st[mt][nt][2] *= dec; st[mt][nt][3] *= dec;
            }
        }
        for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
            uint32_t bh[4][2], bl[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t col_n = (uint32_t)nt * 8u + g;
                bh[nt][0] = *reinterpret_cast<const uint32_t*>(&s_dt_hi[col_n][k0 + t * 2u]);
                bh[nt][1] = *reinterpret_cast<const uint32_t*>(&s_dt_hi[col_n][k0 + 8u + t * 2u]);
                bl[nt][0] = *reinterpret_cast<const uint32_t*>(&s_dt_lo[col_n][k0 + t * 2u]);
                bl[nt][1] = *reinterpret_cast<const uint32_t*>(&s_dt_lo[col_n][k0 + 8u + t * 2u]);
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t row_m = warp * 32u + (uint32_t)mt * 16u + g;
                uint32_t ah[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_hi[row_m][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_hi[row_m + 8u][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_hi[row_m][k0 + 8u + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_hi[row_m + 8u][k0 + 8u + t * 2u])
                };
                uint32_t al[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_lo[row_m][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_lo[row_m + 8u][k0 + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_lo[row_m][k0 + 8u + t * 2u]),
                    *reinterpret_cast<const uint32_t*>(&sm.p3.kwt_lo[row_m + 8u][k0 + 8u + t * 2u])
                };
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_split_bf16_step(st[mt][nt], ah, al, bh[nt], bl[nt]);
                }
            }
        }
        __syncthreads();
    }

    // Store final state tile S[dv0..dv0+31][0..127] back cleanly.
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        uint32_t dk0 = warp * 32u + (uint32_t)mt * 16u + g;
        uint32_t dk1 = dk0 + 8u;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t dv_a = (uint32_t)nt * 8u + t * 2u;
            sm.init_s[dv_a + 0u][dk0] = st[mt][nt][0];
            sm.init_s[dv_a + 1u][dk0] = st[mt][nt][1];
            sm.init_s[dv_a + 0u][dk1] = st[mt][nt][2];
            sm.init_s[dv_a + 1u][dk1] = st[mt][nt][3];
        }
    }
    __syncthreads();
    for (uint32_t dv_loc = warp; dv_loc < 32u; dv_loc += 4u) {
        float4 out4 = *reinterpret_cast<const float4*>(&sm.init_s[dv_loc][lane * 4u]);
        if constexpr (FP16_STATE) {
            gdn_store_f16x4(st16_ptr + (uint64_t)dv_loc * 128u + lane * 4u, out4);
        } else {
            *reinterpret_cast<float4*>(st_ptr + (uint64_t)dv_loc * 128u + lane * 4u) = out4;
        }
    }
}

__global__ void k_mk_hc_broadcast(float* arena, MK p) {
    uint64_t hc_dim = (uint64_t)p.heads * p.n;
    uint64_t total = (uint64_t)p.rows * hc_dim;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / hc_dim);
    uint32_t cd = (uint32_t)(i % hc_dim);
    uint32_t d = cd % p.n;
    uint32_t row = p.row0 + r;
    arena[p.y + (uint64_t)row * p.ys + cd] = arena[p.x + (uint64_t)row * p.xs + d];
}

__global__ void k_mk_hc_mix(float* arena, MK p) {
    uint64_t total = (uint64_t)p.rows * p.n;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / p.n);
    uint32_t d = (uint32_t)(i % p.n);
    uint32_t row = p.row0 + r;
    const float* xn = arena + p.x + (uint64_t)row * p.xs;
    const float* g = arena + p.y + (uint64_t)row * p.ys;
    float s = 0.0f;
    for (uint32_t c = 0u; c < p.heads; ++c) {
        uint64_t idx = (uint64_t)c * p.n + d;
        s = fmaf(xn[idx], mk_sigmoid(g[idx]), s);
    }
    arena[p.z + (uint64_t)row * p.zs + d] = s / (float)p.heads;
}

__global__ void k_mk_hc_write(float* arena, MK p) {
    uint64_t hc_dim = (uint64_t)p.heads * p.n;
    uint64_t total = (uint64_t)p.rows * hc_dim;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint32_t r = (uint32_t)(i / hc_dim);
    uint32_t cd = (uint32_t)(i % hc_dim);
    uint32_t c = cd / p.n;
    uint32_t d = cd % p.n;
    uint32_t row = p.row0 + r;
    float bo = arena[p.y + (uint64_t)row * p.ys + d];
    float inj = arena[p.z + (uint64_t)row * p.zs + c];
    float sc = 2.0f * mk_sigmoid(inj / (float)p.heads);
    arena[p.x + (uint64_t)row * p.xs + cd] = fmaf(bo, sc, arena[p.x + (uint64_t)row * p.xs + cd]);
}

__global__ void k_mk_ple_gather(
    const PleDeviceDesc* __restrict__ desc,
    const uint32_t* __restrict__ tok_ring,
    float* __restrict__ arena,
    MK p,
    const uint32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_slot_pos) {
    uint32_t n_heads = (desc->ngram_size - 1u) * desc->heads_per_ngram;
    uint32_t head_dim = desc->head_dim;
    uint32_t width = n_heads * head_dim;
    uint64_t total = (uint64_t)p.rows * width;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    uint32_t r = (uint32_t)(i / width);
    uint32_t rem = (uint32_t)(i % width);
    uint32_t h = rem / head_dim;
    uint32_t d = rem % head_dim;
    uint32_t row = p.row0 + r;
    uint32_t slot_id = (d_slot_pos != nullptr) ? r : 0u;
    uint64_t position = (d_slot_pos != nullptr) ? (uint64_t)d_slot_pos[r] : ((uint64_t)resolve_pos(p.pos, d_pos) + row);
    const uint32_t* tr = tok_ring + (uint64_t)slot_id * p.capacity;

    int32_t eos = (int32_t)desc->eos_token_id;
    int64_t ctx_toks[4];
    ctx_toks[0] = (int64_t)(int32_t)tr[position % p.capacity];
    bool cut = false;
    for (uint32_t s = 1u; s < desc->ngram_size; ++s) {
        int32_t pt = -1;
        if (!cut && position >= (uint64_t)s) {
            pt = (int32_t)tr[(position - s) % p.capacity];
        }
        cut = cut || (pt < 0) || (pt == eos);
        ctx_toks[s] = cut ? (int64_t)eos : (int64_t)pt;
    }

    uint32_t order = 2u + (h / desc->heads_per_ngram);
    uint64_t mixed = (uint64_t)ctx_toks[0] * desc->mult[0];
    for (uint32_t j = 1u; j < order; ++j) mixed ^= (uint64_t)ctx_toks[j] * desc->mult[j];

    uint64_t row_id = (mixed % desc->vocab[h]) + desc->offsets[h];
    uint32_t shard = (uint32_t)(row_id / desc->shard_rows);
    uint64_t local_row = row_id % desc->shard_rows;
    const uint8_t* sp = reinterpret_cast<const uint8_t*>((uintptr_t)desc->shard_ptrs[shard]);
    uint8_t fp8 = sp[local_row * head_dim + d];
    arena[p.y + (uint64_t)row * p.ys + rem] = decode_fp8_fast(fp8) * desc->weight_scale;
}

__global__ void k_mk_ple_gate_broadcast(float* __restrict__ arena, MK p) {
    __shared__ float sh_sum[32];
    __shared__ float s_gate;
    uint32_t r = blockIdx.x / p.heads;
    uint32_t c = blockIdx.x % p.heads;
    if (r >= p.rows) return;
    uint32_t row = p.row0 + r;
    uint32_t lid = threadIdx.x;
    uint32_t lane = lid & 31u;
    uint32_t warp = lid >> 5;
    uint32_t nwarps = (blockDim.x + 31u) >> 5;

    const float* nkp = arena + p.x + (uint64_t)row * p.xs + (uint64_t)c * p.n;
    const float* nqp = arena + p.y + (uint64_t)row * p.ys + (uint64_t)c * p.n;
    const float* valp = arena + p.z + (uint64_t)row * p.zs;
    float* outp = arena + p.every + (uint64_t)row * p.pad_k + (uint64_t)c * p.n;

    float dot = 0.0f;
    for (uint32_t d = lid; d < p.n; d += blockDim.x) dot += nkp[d] * nqp[d];
    dot = warp_sum(dot);
    if (lane == 0u) sh_sum[warp] = dot;
    __syncthreads();
    if (warp == 0u) {
        float tot = warp_sum((lane < nwarps) ? sh_sum[lane] : 0.0f);
        if (lane == 0u) {
            float s = tot * rsqrtf((float)p.n);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            s_gate = 1.0f / (1.0f + expf(-sgn * mag));
        }
    }
    __syncthreads();
    float g = s_gate;
    for (uint32_t d = lid; d < p.n; d += blockDim.x) outp[d] = valp[d] * g;
}

__global__ void k_mk_route_softmax_topk(float* __restrict__ arena, MK p) {
    uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= p.rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = p.row0 + r;
    const float* lg = arena + p.x + (uint64_t)row * p.xs;

    constexpr int MAX_REG = 8;
    float v[MAX_REG];
    float mx = -INFINITY;
    for (int i = 0; i < MAX_REG; ++i) {
        uint32_t e = lane + (uint32_t)i * 32u;
        float x = (e < p.m) ? lg[e] : -INFINITY;
        v[i] = x;
        mx = fmaxf(mx, x);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
    for (int i = 0; i < MAX_REG; ++i) {
        uint32_t e = lane + (uint32_t)i * 32u;
        if (e < p.m) {
            v[i] = expf(v[i] - mx);
            sum += v[i];
        } else {
            v[i] = -INFINITY;
        }
    }
    float rcp = 1.0f / warp_sum(sum);
    for (int i = 0; i < MAX_REG; ++i) {
        uint32_t e = lane + (uint32_t)i * 32u;
        if (e < p.m) {
            v[i] *= rcp;
            if (isnan(v[i])) v[i] = -3.402823466e+38f;
        }
    }

    uint32_t* ids_out = reinterpret_cast<uint32_t*>(arena + p.y + (uint64_t)row * p.ys);
    float* w_out = arena + p.y + (uint64_t)row * p.ys + p.dim;
    float selected_w = 0.0f;
    float selected_sum = 0.0f;
    for (uint32_t rank = 0u; rank < p.dim; ++rank) {
        float best = v[0];
        uint32_t ex = lane;
        for (int i = 1; i < MAX_REG; ++i) {
            if (v[i] > best) { best = v[i]; ex = lane + (uint32_t)i * 32u; }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ob = __shfl_xor_sync(FULL_MASK, best, m);
            uint32_t oi = __shfl_xor_sync(FULL_MASK, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31u) == lane) {
            v[ex >> 5] = -INFINITY;
            selected_sum += best;
        }
        if (lane == 0u) ids_out[rank] = ex;
        if (rank == lane) selected_w = best;
    }
    float inv_sel = 1.0f / fmaxf(warp_sum(selected_sum), p.eps);
    if (lane < p.dim) w_out[lane] = selected_w * inv_sel;
}

__device__ __forceinline__ float4 ld_f4_ldg_safe(const float* p) {
    if ((((uintptr_t)p) & 15ull) == 0ull) return __ldg(reinterpret_cast<const float4*>(p));
    return make_float4(__ldg(p + 0u), __ldg(p + 1u), __ldg(p + 2u), __ldg(p + 3u));
}

__device__ __forceinline__ void nvfp4_decode8_u32(uint32_t q32, float2 (&w)[4]) {
    w[0] = decode_fp4x2_fast((uint8_t)(q32 & 0xffu));
    w[1] = decode_fp4x2_fast((uint8_t)((q32 >> 8) & 0xffu));
    w[2] = decode_fp4x2_fast((uint8_t)((q32 >> 16) & 0xffu));
    w[3] = decode_fp4x2_fast((uint8_t)(q32 >> 24));
}

__device__ __forceinline__ float nvfp4_dot8_decoded(const float2 (&w)[4], float4 x0, float4 x1) {
    float acc = 0.0f;
    acc = fmaf(x0.x, w[0].x, acc);
    acc = fmaf(x0.y, w[0].y, acc);
    acc = fmaf(x0.z, w[1].x, acc);
    acc = fmaf(x0.w, w[1].y, acc);
    acc = fmaf(x1.x, w[2].x, acc);
    acc = fmaf(x1.y, w[2].y, acc);
    acc = fmaf(x1.z, w[3].x, acc);
    acc = fmaf(x1.w, w[3].y, acc);
    return acc;
}

__global__ void k_mk_moe_modelopt_group(
    const float* __restrict__ arena,
    ModelOptGroupTable* __restrict__ table,
    MK p) {
    __shared__ uint32_t s_ids[64];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_overflow;
    uint32_t tid = threadIdx.x;
    uint32_t total = p.rows * p.dim;
    if (tid == 0u) s_overflow = 0u;
    __syncthreads();
    if (tid < total) {
        uint32_t r = tid / p.dim;
        uint32_t k = tid % p.dim;
        uint32_t row = p.row0 + r;
        const uint32_t* ids = reinterpret_cast<const uint32_t*>(arena + p.y + (uint64_t)row * p.ys);
        uint32_t ex = ids[k];
        s_ids[tid] = ex;
        if (ex >= 256u) atomicOr(&s_overflow, 1u);
    }
    __syncthreads();

    if (s_overflow == 0u) {
        uint32_t my_cnt = 0u;
        uint8_t my_rk[8];
        for (uint32_t idx = 0u; idx < total; ++idx) {
            if (s_ids[idx] == tid) {
                if (my_cnt < 8u) my_rk[my_cnt] = (uint8_t)idx;
                my_cnt++;
            }
        }
        uint32_t mask = __ballot_sync(FULL_MASK, my_cnt > 0u);
        uint32_t warp = tid >> 5;
        uint32_t lane = tid & 31u;
        if (lane == 0u) s_warp_off[warp] = (uint32_t)__popc(mask);
        __syncthreads();
        if (tid == 0u) {
            uint32_t sum = 0u;
            for (int w = 0; w < 8; ++w) {
                uint32_t c = s_warp_off[w];
                s_warp_off[w] = sum;
                sum += c;
            }
            table->num_unique = sum;
        }
        __syncthreads();
        if (my_cnt > 0u) {
            uint32_t u = s_warp_off[warp] + (uint32_t)__popc(mask & ((1u << lane) - 1u));
            table->unique_expert[u] = tid;
            uint8_t cnt = (uint8_t)(my_cnt < 8u ? my_cnt : 8u);
            table->count[u] = cnt;
            for (uint8_t c = 0u; c < cnt; ++c) table->rk_list[u][c] = my_rk[c];
        }
    } else if (tid == 0u) {
        uint32_t num_u = 0u;
        for (uint32_t idx = 0u; idx < total; ++idx) {
            uint32_t ex = s_ids[idx];
            uint32_t found = num_u;
            for (uint32_t u = 0u; u < num_u; ++u) {
                if (table->unique_expert[u] == ex) { found = u; break; }
            }
            if (found == num_u) {
                table->unique_expert[num_u] = ex;
                table->count[num_u] = 0u;
                num_u++;
            }
            uint8_t cnt = table->count[found];
            if (cnt < 8u) {
                table->rk_list[found][cnt] = (uint8_t)idx;
                table->count[found] = cnt + 1u;
            }
        }
        table->num_unique = num_u;
    }
}

__global__ void k_mk_moe_modelopt_gate_up_grouped(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ arena,
    const ModelOptGroupTable* __restrict__ table,
    float* __restrict__ mid,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_unique) return;
    uint32_t cnt = min((uint32_t)table->count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) float s_x[8][1152];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t j0 = blockIdx.x * 16u + warp * 2u;
    uint32_t j1 = j0 + 1u;
    bool has0 = (j0 < p.m);
    bool has1 = (j1 < p.m);

    uint8_t rk_local[8];
    uint8_t r_local[8];
    for (uint32_t t = 0u; t < cnt; ++t) {
        uint8_t rk = table->rk_list[u][t];
        rk_local[t] = rk;
        r_local[t] = (uint8_t)(rk / p.dim);
    }

    uint32_t ex = table->unique_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    uint32_t ng = p.n >> 4;
    uint64_t wstride = (uint64_t)(p.n >> 1);
    const uint8_t* gw0 = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_w) + (uint64_t)j0 * wstride) : nullptr;
    const uint8_t* gs0_r = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_s) + (uint64_t)j0 * ng) : nullptr;
    const uint8_t* uw0 = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_w) + (uint64_t)j0 * wstride) : nullptr;
    const uint8_t* us0_r = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_s) + (uint64_t)j0 * ng) : nullptr;
    const uint8_t* gw1 = has1 ? (gw0 + wstride) : nullptr;
    const uint8_t* gs1_r = has1 ? (gs0_r + ng) : nullptr;
    const uint8_t* uw1 = has1 ? (uw0 + wstride) : nullptr;
    const uint8_t* us1_r = has1 ? (us0_r + ng) : nullptr;

    const float* xr_base = arena + p.x + (uint64_t)p.row0 * p.xs;
    bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    float g_acc0[8] = {0,0,0,0,0,0,0,0}, u_acc0[8] = {0,0,0,0,0,0,0,0};
    float g_acc1[8] = {0,0,0,0,0,0,0,0}, u_acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint32_t k0 = 0u; k0 < p.n; k0 += 1024u) {
        uint32_t tw = min(1024u, p.n - k0);
        uint32_t tw4 = tw >> 2;
        if (tid < tw4) {
            uint32_t grp = tid >> 3;
            uint32_t sub = tid & 7u;
            uint32_t soff = grp * 36u + sub * 4u;
            uint32_t xoff = k0 + tid * 4u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float* xp = xr_base + (uint64_t)r_local[t] * p.xs + xoff;
                float4 xv = x_aligned ? __ldg(reinterpret_cast<const float4*>(xp)) : ld_f4_ldg_safe(xp);
                *reinterpret_cast<float4*>(&s_x[t][soff]) = xv;
            }
        }
        __syncthreads();
        if (has0 && lane < (tw >> 5)) {
            uint32_t g16 = (k0 >> 4) + (lane << 1);
            uint32_t soff = lane * 36u;
            {
                uint4 gw = ld_u4_safe(gw0 + (uint64_t)g16 * 8u);
                uint4 uw = ld_u4_safe(uw0 + (uint64_t)g16 * 8u);
                float gs_a = decode_fp8_fast(__ldg(&gs0_r[g16 + 0u]));
                float gs_b = decode_fp8_fast(__ldg(&gs0_r[g16 + 1u]));
                float us_a = decode_fp8_fast(__ldg(&us0_r[g16 + 0u]));
                float us_b = decode_fp8_fast(__ldg(&us0_r[g16 + 1u]));
                float2 wgx[4], wgy[4], wgz[4], wgw[4], wux[4], wuy[4], wuz[4], wuw[4];
                nvfp4_decode8_u32(gw.x, wgx); nvfp4_decode8_u32(gw.y, wgy);
                nvfp4_decode8_u32(gw.z, wgz); nvfp4_decode8_u32(gw.w, wgw);
                nvfp4_decode8_u32(uw.x, wux); nvfp4_decode8_u32(uw.y, wuy);
                nvfp4_decode8_u32(uw.z, wuz); nvfp4_decode8_u32(uw.w, wuw);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                    float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                    float4 x4 = sp[4], x5 = sp[5], x6 = sp[6], x7 = sp[7];
                    g_acc0[t] += (nvfp4_dot8_decoded(wgx, x0, x1) + nvfp4_dot8_decoded(wgy, x2, x3)) * gs_a;
                    g_acc0[t] += (nvfp4_dot8_decoded(wgz, x4, x5) + nvfp4_dot8_decoded(wgw, x6, x7)) * gs_b;
                    u_acc0[t] += (nvfp4_dot8_decoded(wux, x0, x1) + nvfp4_dot8_decoded(wuy, x2, x3)) * us_a;
                    u_acc0[t] += (nvfp4_dot8_decoded(wuz, x4, x5) + nvfp4_dot8_decoded(wuw, x6, x7)) * us_b;
                }
            }
            if (has1) {
                uint4 gw = ld_u4_safe(gw1 + (uint64_t)g16 * 8u);
                uint4 uw = ld_u4_safe(uw1 + (uint64_t)g16 * 8u);
                float gs_a = decode_fp8_fast(__ldg(&gs1_r[g16 + 0u]));
                float gs_b = decode_fp8_fast(__ldg(&gs1_r[g16 + 1u]));
                float us_a = decode_fp8_fast(__ldg(&us1_r[g16 + 0u]));
                float us_b = decode_fp8_fast(__ldg(&us1_r[g16 + 1u]));
                float2 wgx[4], wgy[4], wgz[4], wgw[4], wux[4], wuy[4], wuz[4], wuw[4];
                nvfp4_decode8_u32(gw.x, wgx); nvfp4_decode8_u32(gw.y, wgy);
                nvfp4_decode8_u32(gw.z, wgz); nvfp4_decode8_u32(gw.w, wgw);
                nvfp4_decode8_u32(uw.x, wux); nvfp4_decode8_u32(uw.y, wuy);
                nvfp4_decode8_u32(uw.z, wuz); nvfp4_decode8_u32(uw.w, wuw);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                    float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                    float4 x4 = sp[4], x5 = sp[5], x6 = sp[6], x7 = sp[7];
                    g_acc1[t] += (nvfp4_dot8_decoded(wgx, x0, x1) + nvfp4_dot8_decoded(wgy, x2, x3)) * gs_a;
                    g_acc1[t] += (nvfp4_dot8_decoded(wgz, x4, x5) + nvfp4_dot8_decoded(wgw, x6, x7)) * gs_b;
                    u_acc1[t] += (nvfp4_dot8_decoded(wux, x0, x1) + nvfp4_dot8_decoded(wuy, x2, x3)) * us_a;
                    u_acc1[t] += (nvfp4_dot8_decoded(wuz, x4, x5) + nvfp4_dot8_decoded(wuw, x6, x7)) * us_b;
                }
            }
        }
        if (k0 + 1024u < p.n) __syncthreads();
    }
    if (has0) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float gs = warp_sum(g_acc0[t]) * d.gate_s2;
            float us = warp_sum(u_acc0[t]) * d.up_s2;
            if (lane == 0u) mid[(uint64_t)rk_local[t] * p.m + j0] = (gs * mk_sigmoid(gs)) * us;
        }
    }
    if (has1) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float gs = warp_sum(g_acc1[t]) * d.gate_s2;
            float us = warp_sum(u_acc1[t]) * d.up_s2;
            if (lane == 0u) mid[(uint64_t)rk_local[t] * p.m + j1] = (gs * mk_sigmoid(gs)) * us;
        }
    }
}

__global__ void k_mk_moe_modelopt_down_grouped(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ mid,
    const ModelOptGroupTable* __restrict__ table,
    float* __restrict__ part,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_unique) return;
    uint32_t cnt = min((uint32_t)table->count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) float s_mid[8][640];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t d_out = blockIdx.x * 8u + warp;

    uint8_t rk_local[8];
    for (uint32_t t = 0u; t < cnt; ++t) rk_local[t] = table->rk_list[u][t];

    uint32_t ex = table->unique_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    uint32_t ng = p.m >> 4;
    const uint8_t* dw_row = (d_out < p.n) ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w) + (uint64_t)d_out * (p.m >> 1)) : nullptr;
    const uint8_t* ds_row = (d_out < p.n) ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s) + (uint64_t)d_out * ng) : nullptr;
    bool mid_aligned = ((((uintptr_t)mid) & 15ull) == 0ull);

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k0 = 0u; k0 < p.m; k0 += 512u) {
        uint32_t tw = min(512u, p.m - k0);
        uint32_t tw4 = tw >> 2;
        if (tid < tw4) {
            uint32_t grp = tid >> 2;
            uint32_t sub = tid & 3u;
            uint32_t soff = grp * 20u + sub * 4u;
            uint32_t xoff = k0 + tid * 4u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float* mp = mid + (uint64_t)rk_local[t] * p.m + xoff;
                float4 mv = mid_aligned ? __ldg(reinterpret_cast<const float4*>(mp)) : ld_f4_ldg_safe(mp);
                *reinterpret_cast<float4*>(&s_mid[t][soff]) = mv;
            }
        }
        __syncthreads();
        if (d_out < p.n && (lane << 4) < tw) {
            uint32_t g16 = (k0 >> 4) + lane;
            uint2 dw = ld_u2_safe(dw_row + (uint64_t)g16 * 8u);
            float ds = decode_fp8_fast(__ldg(&ds_row[g16]));
            uint32_t soff = lane * 20u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float4* sp = reinterpret_cast<const float4*>(&s_mid[t][soff]);
                float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                acc[t] += (nvfp4_dot8_u32(dw.x, x0, x1) + nvfp4_dot8_u32(dw.y, x2, x3)) * ds;
            }
        }
        if (k0 + 512u < p.m) __syncthreads();
    }
    if (d_out < p.n) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float s = warp_sum(acc[t]) * d.down_s2;
            if (lane == 0u) part[(uint64_t)rk_local[t] * p.n + d_out] = s;
        }
    }
}

__global__ void k_mk_moe_modelopt_down_reduce(
    float* __restrict__ arena,
    const float* __restrict__ part,
    MK p) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)p.rows * p.n;
    if (idx >= total) return;
    uint32_t r = (uint32_t)(idx / p.n);
    uint32_t d_out = (uint32_t)(idx % p.n);
    uint32_t row = p.row0 + r;
    const float* wts = arena + p.y + (uint64_t)row * p.ys + p.dim;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < p.dim; ++k) {
        acc += wts[k] * part[((uint64_t)r * p.dim + k) * p.n + d_out];
    }
    arena[p.z + (uint64_t)row * p.zs + d_out] = acc;
}

static constexpr uint32_t MOE_BIG_MAX_TILES = 2304u;
struct ModelOptBigGroupTable {
    uint32_t num_tiles;
    uint32_t tile_expert[MOE_BIG_MAX_TILES];
    uint8_t tile_count[MOE_BIG_MAX_TILES];
    uint16_t tile_rk[MOE_BIG_MAX_TILES][8];
};

__global__ void k_mk_moe_modelopt_group_big(
    const float* __restrict__ arena,
    ModelOptBigGroupTable* __restrict__ table,
    MK p) {
    __shared__ uint32_t s_count[256];
    __shared__ uint32_t s_tile_off[256];
    __shared__ uint32_t s_pos[256];
    __shared__ uint32_t s_overflow;
    __shared__ uint8_t s_ex_all[16384];

    uint32_t tid = threadIdx.x;
    uint32_t total = p.rows * p.dim;
    s_count[tid] = 0u;
    s_pos[tid] = 0u;
    if (tid == 0u) s_overflow = 0u;
    __syncthreads();

    if (total <= 16384u) {
        for (uint32_t idx = tid; idx < total; idx += 256u) {
            uint32_t r = idx / p.dim;
            uint32_t k = idx % p.dim;
            uint32_t row = p.row0 + r;
            const uint32_t* ids = reinterpret_cast<const uint32_t*>(arena + p.y + (uint64_t)row * p.ys);
            uint32_t ex = ids[k];
            if (ex >= 256u) {
                atomicOr(&s_overflow, 1u);
                s_ex_all[idx] = 0u;
            } else {
                s_ex_all[idx] = (uint8_t)ex;
                atomicAdd(&s_count[ex], 1u);
            }
        }
    } else if (tid == 0u) {
        s_overflow = 1u;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t tsum = 0u;
        if (s_overflow == 0u) {
            for (uint32_t e = 0u; e < 256u; ++e) {
                s_tile_off[e] = tsum;
                uint32_t c = s_count[e];
                tsum += (c + 7u) >> 3;
            }
        }
        if (s_overflow != 0u || tsum > MOE_BIG_MAX_TILES) tsum = 0u;
        table->num_tiles = tsum;
    }
    __syncthreads();

    uint32_t num_tiles = table->num_tiles;
    if (num_tiles == 0u) return;

    uint32_t c = s_count[tid];
    uint32_t nt = (c + 7u) >> 3;
    uint32_t t0 = s_tile_off[tid];
    for (uint32_t u = 0u; u < nt; ++u) {
        uint32_t rem = c - u * 8u;
        table->tile_expert[t0 + u] = tid;
        table->tile_count[t0 + u] = (uint8_t)(rem > 8u ? 8u : rem);
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total; idx += 256u) {
        uint32_t ex = (uint32_t)s_ex_all[idx];
        uint32_t pos = atomicAdd(&s_pos[ex], 1u);
        uint32_t tile = s_tile_off[ex] + (pos >> 3);
        table->tile_rk[tile][pos & 7u] = (uint16_t)idx;
    }
}

__device__ __forceinline__ uint4 nvfp4_u32_to_bf16x8(uint32_t q32, float sc) {
    float2 w0 = decode_fp4x2_fast((uint8_t)(q32 & 0xffu));
    float2 w1 = decode_fp4x2_fast((uint8_t)((q32 >> 8) & 0xffu));
    float2 w2 = decode_fp4x2_fast((uint8_t)((q32 >> 16) & 0xffu));
    float2 w3 = decode_fp4x2_fast((uint8_t)(q32 >> 24));
    return make_uint4(
        pack_bf16x2_rn(w0.x * sc, w0.y * sc),
        pack_bf16x2_rn(w1.x * sc, w1.y * sc),
        pack_bf16x2_rn(w2.x * sc, w2.y * sc),
        pack_bf16x2_rn(w3.x * sc, w3.y * sc));
}

__device__ __forceinline__ void mma_nvfp4_k128_step(
    float d[4],
    const uint8_t* __restrict__ w_lo_ptr,
    const uint8_t* __restrict__ s_lo_ptr,
    const uint8_t* __restrict__ w_hi_ptr,
    const uint8_t* __restrict__ s_hi_ptr,
    const uint16_t* __restrict__ sx_tok_k0,
    uint32_t k0,
    uint32_t t,
    bool ok_lo,
    bool ok_hi) {
    uint4 wlo = ok_lo ? ld_u4_safe(w_lo_ptr + (k0 >> 1) + (uint64_t)t * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 whi = ok_hi ? ld_u4_safe(w_hi_ptr + (k0 >> 1) + (uint64_t)t * 16u) : make_uint4(0u, 0u, 0u, 0u);
    transpose4x4_u4(wlo, t);
    transpose4x4_u4(whi, t);

    uint2 sc_lo = ok_lo ? ld_u2_safe(s_lo_ptr + (k0 >> 4)) : make_uint2(0u, 0u);
    uint2 sc_hi = ok_hi ? ld_u2_safe(s_hi_ptr + (k0 >> 4)) : make_uint2(0u, 0u);
    uint32_t half_s = t >> 1;

    uint32_t qls[4] = { wlo.x, wlo.y, wlo.z, wlo.w };
    uint32_t qhs[4] = { whi.x, whi.y, whi.z, whi.w };
    uint8_t sl_b[4] = {
        (uint8_t)((sc_lo.x >> (half_s * 8u)) & 0xffu),
        (uint8_t)((sc_lo.x >> ((2u + half_s) * 8u)) & 0xffu),
        (uint8_t)((sc_lo.y >> (half_s * 8u)) & 0xffu),
        (uint8_t)((sc_lo.y >> ((2u + half_s) * 8u)) & 0xffu),
    };
    uint8_t sh_b[4] = {
        (uint8_t)((sc_hi.x >> (half_s * 8u)) & 0xffu),
        (uint8_t)((sc_hi.x >> ((2u + half_s) * 8u)) & 0xffu),
        (uint8_t)((sc_hi.y >> (half_s * 8u)) & 0xffu),
        (uint8_t)((sc_hi.y >> ((2u + half_s) * 8u)) & 0xffu),
    };

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float f_sl = ok_lo ? decode_fp8_fast(sl_b[c]) : 0.0f;
        float f_sh = ok_hi ? decode_fp8_fast(sh_b[c]) : 0.0f;
        uint4 alo = nvfp4_u32_to_bf16x8(qls[c], f_sl);
        uint4 ahi = nvfp4_u32_to_bf16x8(qhs[c], f_sh);
        transpose4x4_u4(alo, t);
        transpose4x4_u4(ahi, t);
        const uint32_t* sx_row = reinterpret_cast<const uint32_t*>(sx_tok_k0 + c * 32u);
        uint32_t b0[2] = { sx_row[t], sx_row[t + 4u] };
        uint32_t a0[4] = { alo.x, ahi.x, alo.y, ahi.y };
        mma_m16n8k16_bf16(d, a0, b0, d);
        uint32_t b1[2] = { sx_row[t + 8u], sx_row[t + 12u] };
        uint32_t a1[4] = { alo.z, ahi.z, alo.w, ahi.w };
        mma_m16n8k16_bf16(d, a1, b1, d);
    }
}

__global__ void k_mk_moe_modelopt_gate_up_mma_big(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ arena,
    const ModelOptBigGroupTable* __restrict__ table,
    float* __restrict__ mid,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_tiles) return;
    uint32_t cnt = min((uint32_t)table->tile_count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) uint16_t s_x[8][136];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;

    uint32_t out0 = blockIdx.x * 64u + warp * 16u;
    uint32_t r_lo = out0 + groupID;
    uint32_t r_hi = r_lo + 8u;
    bool ok_lo = (r_lo < p.m);
    bool ok_hi = (r_hi < p.m);

    uint16_t rk_local[8];
    uint16_t r_local[8];
    for (uint32_t tok = 0u; tok < cnt; ++tok) {
        uint16_t rk = table->tile_rk[u][tok];
        rk_local[tok] = rk;
        r_local[tok] = (uint16_t)(rk / p.dim);
    }
    for (uint32_t tok = cnt; tok < 8u; ++tok) {
        if (tid < 32u) *reinterpret_cast<uint2*>(&s_x[tok][tid << 2]) = make_uint2(0u, 0u);
    }

    uint32_t ex = table->tile_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    uint32_t ng = p.n >> 4;
    uint64_t wstride = (uint64_t)(p.n >> 1);
    const uint8_t* gw_lo = ok_lo ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_w) + (uint64_t)r_lo * wstride) : nullptr;
    const uint8_t* gs_lo = ok_lo ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_s) + (uint64_t)r_lo * ng) : nullptr;
    const uint8_t* gw_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_w) + (uint64_t)r_hi * wstride) : nullptr;
    const uint8_t* gs_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_s) + (uint64_t)r_hi * ng) : nullptr;
    const uint8_t* uw_lo = ok_lo ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_w) + (uint64_t)r_lo * wstride) : nullptr;
    const uint8_t* us_lo = ok_lo ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_s) + (uint64_t)r_lo * ng) : nullptr;
    const uint8_t* uw_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_w) + (uint64_t)r_hi * wstride) : nullptr;
    const uint8_t* us_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_s) + (uint64_t)r_hi * ng) : nullptr;

    const float* xr_base = arena + p.x + (uint64_t)p.row0 * p.xs;
    bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    float g_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t total4 = cnt * 32u;

    for (uint32_t k0 = 0u; k0 < p.n; k0 += 128u) {
        for (uint32_t idx = tid; idx < total4; idx += 128u) {
            uint32_t tok = idx >> 5;
            uint32_t c4 = idx & 31u;
            const float* xp = xr_base + (uint64_t)r_local[tok] * p.xs + k0 + (c4 << 2);
            float4 xv = x_aligned ? __ldg(reinterpret_cast<const float4*>(xp)) : ld_f4_ldg_safe(xp);
            *reinterpret_cast<uint2*>(&s_x[tok][c4 << 2]) =
                make_uint2(pack_bf16x2_rn(xv.x, xv.y), pack_bf16x2_rn(xv.z, xv.w));
        }
        __syncthreads();
        if (ok_lo) {
            mma_nvfp4_k128_step(g_d, gw_lo, gs_lo, gw_hi, gs_hi, &s_x[groupID][0], k0, t, ok_lo, ok_hi);
            mma_nvfp4_k128_step(u_d, uw_lo, us_lo, uw_hi, us_hi, &s_x[groupID][0], k0, t, ok_lo, ok_hi);
        }
        if (k0 + 128u < p.n) __syncthreads();
    }

    uint32_t tok0 = t * 2u;
    uint32_t tok1 = tok0 + 1u;
    if (ok_lo) {
        if (tok0 < cnt) {
            float gs = g_d[0] * d.gate_s2;
            float us = u_d[0] * d.up_s2;
            mid[(uint64_t)rk_local[tok0] * p.m + r_lo] = (gs * mk_sigmoid(gs)) * us;
        }
        if (tok1 < cnt) {
            float gs = g_d[1] * d.gate_s2;
            float us = u_d[1] * d.up_s2;
            mid[(uint64_t)rk_local[tok1] * p.m + r_lo] = (gs * mk_sigmoid(gs)) * us;
        }
    }
    if (ok_hi) {
        if (tok0 < cnt) {
            float gs = g_d[2] * d.gate_s2;
            float us = u_d[2] * d.up_s2;
            mid[(uint64_t)rk_local[tok0] * p.m + r_hi] = (gs * mk_sigmoid(gs)) * us;
        }
        if (tok1 < cnt) {
            float gs = g_d[3] * d.gate_s2;
            float us = u_d[3] * d.up_s2;
            mid[(uint64_t)rk_local[tok1] * p.m + r_hi] = (gs * mk_sigmoid(gs)) * us;
        }
    }
}

__global__ void k_mk_moe_modelopt_down_mma_big(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ mid,
    const ModelOptBigGroupTable* __restrict__ table,
    float* __restrict__ part,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_tiles) return;
    uint32_t cnt = min((uint32_t)table->tile_count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) uint16_t s_mid[8][520];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t groupID = lane >> 2;
    uint32_t t = lane & 3u;

    uint32_t out0 = blockIdx.x * 64u + warp * 16u;
    uint32_t r_lo = out0 + groupID;
    uint32_t r_hi = r_lo + 8u;
    bool ok_lo = (r_lo < p.n);
    bool ok_hi = (r_hi < p.n);

    uint16_t rk_local[8];
    for (uint32_t tok = 0u; tok < cnt; ++tok) rk_local[tok] = table->tile_rk[u][tok];
    for (uint32_t tok = cnt; tok < 8u; ++tok) {
        *reinterpret_cast<uint2*>(&s_mid[tok][tid << 2]) = make_uint2(0u, 0u);
    }

    uint32_t ex = table->tile_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    bool mid_aligned = ((((uintptr_t)mid) & 15ull) == 0ull);
    uint32_t total4 = cnt * 128u;
    for (uint32_t idx = tid; idx < total4; idx += 128u) {
        uint32_t tok = idx >> 7;
        uint32_t c4 = idx & 127u;
        const float* mp = mid + (uint64_t)rk_local[tok] * 512u + (c4 << 2);
        float4 mv = mid_aligned ? __ldg(reinterpret_cast<const float4*>(mp)) : ld_f4_ldg_safe(mp);
        *reinterpret_cast<uint2*>(&s_mid[tok][c4 << 2]) =
            make_uint2(pack_bf16x2_rn(mv.x, mv.y), pack_bf16x2_rn(mv.z, mv.w));
    }
    __syncthreads();

    if (ok_lo) {
        uint64_t wstride = 256ull;
        uint64_t sstride = 32ull;
        const uint8_t* dw_lo = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w) + (uint64_t)r_lo * wstride;
        const uint8_t* ds_lo = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s) + (uint64_t)r_lo * sstride;
        const uint8_t* dw_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w) + (uint64_t)r_hi * wstride) : nullptr;
        const uint8_t* ds_hi = ok_hi ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s) + (uint64_t)r_hi * sstride) : nullptr;

        float d_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t k0 = 0u; k0 < 512u; k0 += 128u) {
            mma_nvfp4_k128_step(d_acc, dw_lo, ds_lo, dw_hi, ds_hi, &s_mid[groupID][k0], k0, t, ok_lo, ok_hi);
        }

        uint32_t tok0 = t * 2u;
        uint32_t tok1 = tok0 + 1u;
        if (tok0 < cnt) part[(uint64_t)rk_local[tok0] * p.n + r_lo] = d_acc[0] * d.down_s2;
        if (tok1 < cnt) part[(uint64_t)rk_local[tok1] * p.n + r_lo] = d_acc[1] * d.down_s2;
        if (ok_hi) {
            if (tok0 < cnt) part[(uint64_t)rk_local[tok0] * p.n + r_hi] = d_acc[2] * d.down_s2;
            if (tok1 < cnt) part[(uint64_t)rk_local[tok1] * p.n + r_hi] = d_acc[3] * d.down_s2;
        }
    }
}

__global__ void k_mk_moe_modelopt_gate_up_grouped_big(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ arena,
    const ModelOptBigGroupTable* __restrict__ table,
    float* __restrict__ mid,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_tiles) return;
    uint32_t cnt = min((uint32_t)table->tile_count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) float s_x[8][640];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t j0 = blockIdx.x * 16u + warp * 2u;
    uint32_t j1 = j0 + 1u;
    bool has0 = (j0 < p.m);
    bool has1 = (j1 < p.m);

    uint16_t rk_local[8];
    uint16_t r_local[8];
    for (uint32_t t = 0u; t < cnt; ++t) {
        uint16_t rk = table->tile_rk[u][t];
        rk_local[t] = rk;
        r_local[t] = (uint16_t)(rk / p.dim);
    }

    uint32_t ex = table->tile_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    uint32_t ng = p.n >> 4;
    uint64_t wstride = (uint64_t)(p.n >> 1);
    const uint8_t* gw0 = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_w) + (uint64_t)j0 * wstride) : nullptr;
    const uint8_t* gs0_r = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_s) + (uint64_t)j0 * ng) : nullptr;
    const uint8_t* uw0 = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_w) + (uint64_t)j0 * wstride) : nullptr;
    const uint8_t* us0_r = has0 ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.up_s) + (uint64_t)j0 * ng) : nullptr;
    const uint8_t* gw1 = has1 ? (gw0 + wstride) : nullptr;
    const uint8_t* gs1_r = has1 ? (gs0_r + ng) : nullptr;
    const uint8_t* uw1 = has1 ? (uw0 + wstride) : nullptr;
    const uint8_t* us1_r = has1 ? (us0_r + ng) : nullptr;

    const float* xr_base = arena + p.x + (uint64_t)p.row0 * p.xs;
    bool x_aligned = ((((uintptr_t)xr_base) & 15ull) == 0ull) && ((p.xs & 3u) == 0u);

    float g_acc0[8] = {0,0,0,0,0,0,0,0}, u_acc0[8] = {0,0,0,0,0,0,0,0};
    float g_acc1[8] = {0,0,0,0,0,0,0,0}, u_acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint32_t k0 = 0u; k0 < p.n; k0 += 512u) {
        uint32_t tw = min(512u, p.n - k0);
        uint32_t tw4 = tw >> 2;
        if (tw4 == 128u) {
            uint32_t total4 = cnt * 128u;
            for (uint32_t idx = tid; idx < total4; idx += 256u) {
                uint32_t t = idx >> 7;
                uint32_t c4 = idx & 127u;
                uint32_t grp = c4 >> 2;
                uint32_t sub = c4 & 3u;
                uint32_t soff = grp * 20u + sub * 4u;
                const float* xp = xr_base + (uint64_t)r_local[t] * p.xs + k0 + (c4 << 2);
                *reinterpret_cast<float4*>(&s_x[t][soff]) =
                    x_aligned ? __ldg(reinterpret_cast<const float4*>(xp)) : ld_f4_ldg_safe(xp);
            }
        } else if (tid < tw4) {
            uint32_t grp = tid >> 2;
            uint32_t sub = tid & 3u;
            uint32_t soff = grp * 20u + sub * 4u;
            uint32_t xoff = k0 + tid * 4u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float* xp = xr_base + (uint64_t)r_local[t] * p.xs + xoff;
                float4 xv = x_aligned ? __ldg(reinterpret_cast<const float4*>(xp)) : ld_f4_ldg_safe(xp);
                *reinterpret_cast<float4*>(&s_x[t][soff]) = xv;
            }
        }
        __syncthreads();
        if (has0 && (lane << 4) < tw) {
            uint32_t g16 = (k0 >> 4) + lane;
            uint32_t soff = lane * 20u;
            {
                uint2 w = ld_u2_safe(gw0 + (uint64_t)g16 * 8u);
                float sc = decode_fp8_fast(__ldg(&gs0_r[g16]));
                float2 wx[4], wy[4];
                nvfp4_decode8_u32(w.x, wx);
                nvfp4_decode8_u32(w.y, wy);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                    float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                    g_acc0[t] += (nvfp4_dot8_decoded(wx, x0, x1) + nvfp4_dot8_decoded(wy, x2, x3)) * sc;
                }
            }
            {
                uint2 w = ld_u2_safe(uw0 + (uint64_t)g16 * 8u);
                float sc = decode_fp8_fast(__ldg(&us0_r[g16]));
                float2 wx[4], wy[4];
                nvfp4_decode8_u32(w.x, wx);
                nvfp4_decode8_u32(w.y, wy);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                    float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                    u_acc0[t] += (nvfp4_dot8_decoded(wx, x0, x1) + nvfp4_dot8_decoded(wy, x2, x3)) * sc;
                }
            }
            if (has1) {
                {
                    uint2 w = ld_u2_safe(gw1 + (uint64_t)g16 * 8u);
                    float sc = decode_fp8_fast(__ldg(&gs1_r[g16]));
                    float2 wx[4], wy[4];
                    nvfp4_decode8_u32(w.x, wx);
                    nvfp4_decode8_u32(w.y, wy);
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                        float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                        g_acc1[t] += (nvfp4_dot8_decoded(wx, x0, x1) + nvfp4_dot8_decoded(wy, x2, x3)) * sc;
                    }
                }
                {
                    uint2 w = ld_u2_safe(uw1 + (uint64_t)g16 * 8u);
                    float sc = decode_fp8_fast(__ldg(&us1_r[g16]));
                    float2 wx[4], wy[4];
                    nvfp4_decode8_u32(w.x, wx);
                    nvfp4_decode8_u32(w.y, wy);
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        const float4* sp = reinterpret_cast<const float4*>(&s_x[t][soff]);
                        float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                        u_acc1[t] += (nvfp4_dot8_decoded(wx, x0, x1) + nvfp4_dot8_decoded(wy, x2, x3)) * sc;
                    }
                }
            }
        }
        if (k0 + 512u < p.n) __syncthreads();
    }
    if (has0) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float gs = warp_sum(g_acc0[t]) * d.gate_s2;
            float us = warp_sum(u_acc0[t]) * d.up_s2;
            if (lane == 0u) mid[(uint64_t)rk_local[t] * p.m + j0] = (gs * mk_sigmoid(gs)) * us;
        }
    }
    if (has1) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float gs = warp_sum(g_acc1[t]) * d.gate_s2;
            float us = warp_sum(u_acc1[t]) * d.up_s2;
            if (lane == 0u) mid[(uint64_t)rk_local[t] * p.m + j1] = (gs * mk_sigmoid(gs)) * us;
        }
    }
}

__global__ void k_mk_moe_modelopt_down_grouped_big(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ mid,
    const ModelOptBigGroupTable* __restrict__ table,
    float* __restrict__ part,
    MK p) {
    uint32_t u = blockIdx.y;
    if (u >= table->num_tiles) return;
    uint32_t cnt = min((uint32_t)table->tile_count[u], 8u);
    if (cnt == 0u) return;

    __shared__ __align__(16) float s_mid[8][640];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    uint16_t rk_local[8];
    for (uint32_t t = 0u; t < cnt; ++t) rk_local[t] = table->tile_rk[u][t];

    uint32_t ex = table->tile_expert[u];
    const ModelOptExpertDesc d = descs[ex];
    bool mid_aligned = ((((uintptr_t)mid) & 15ull) == 0ull);

    if (p.m == 512u) {
        uint32_t total4 = cnt * 128u;
        for (uint32_t idx = tid; idx < total4; idx += 256u) {
            uint32_t t = idx >> 7;
            uint32_t c4 = idx & 127u;
            uint32_t grp = c4 >> 2;
            uint32_t sub = c4 & 3u;
            uint32_t soff = grp * 20u + sub * 4u;
            const float* mp = mid + (uint64_t)rk_local[t] * 512u + (c4 << 2);
            *reinterpret_cast<float4*>(&s_mid[t][soff]) =
                mid_aligned ? __ldg(reinterpret_cast<const float4*>(mp)) : ld_f4_ldg_safe(mp);
        }
        __syncthreads();
        const uint8_t* dw_base = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w);
        const uint8_t* ds_base = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s);
        uint32_t soff = lane * 20u;
        #pragma unroll 1
        for (uint32_t r_out = 0u; r_out < 8u; ++r_out) {
            uint32_t j = blockIdx.x * 64u + r_out * 8u + warp;
            if (j >= p.n) continue;
            uint2 dw = ld_u2_safe(dw_base + (uint64_t)j * 256u + (uint64_t)lane * 8u);
            float ds = decode_fp8_fast(__ldg(ds_base + (uint64_t)j * 32u + lane));
            float2 wx[4], wy[4];
            nvfp4_decode8_u32(dw.x, wx);
            nvfp4_decode8_u32(dw.y, wy);
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float4* sp = reinterpret_cast<const float4*>(&s_mid[t][soff]);
                float acc = (nvfp4_dot8_decoded(wx, sp[0], sp[1]) + nvfp4_dot8_decoded(wy, sp[2], sp[3])) * ds;
                float s = warp_sum(acc) * d.down_s2;
                if (lane == 0u) part[(uint64_t)rk_local[t] * p.n + j] = s;
            }
        }
        return;
    }

    uint32_t d_out = blockIdx.x * 8u + warp;
    uint32_t ng = p.m >> 4;
    const uint8_t* dw_row = (d_out < p.n) ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w) + (uint64_t)d_out * (p.m >> 1)) : nullptr;
    const uint8_t* ds_row = (d_out < p.n) ? (reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s) + (uint64_t)d_out * ng) : nullptr;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t k0 = 0u; k0 < p.m; k0 += 512u) {
        uint32_t tw = min(512u, p.m - k0);
        uint32_t tw4 = tw >> 2;
        if (tid < tw4) {
            uint32_t grp = tid >> 2;
            uint32_t sub = tid & 3u;
            uint32_t soff = grp * 20u + sub * 4u;
            uint32_t xoff = k0 + tid * 4u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float* mp = mid + (uint64_t)rk_local[t] * p.m + xoff;
                float4 mv = mid_aligned ? __ldg(reinterpret_cast<const float4*>(mp)) : ld_f4_ldg_safe(mp);
                *reinterpret_cast<float4*>(&s_mid[t][soff]) = mv;
            }
        }
        __syncthreads();
        if (d_out < p.n && (lane << 4) < tw) {
            uint32_t g16 = (k0 >> 4) + lane;
            uint2 dw = ld_u2_safe(dw_row + (uint64_t)g16 * 8u);
            float ds = decode_fp8_fast(__ldg(&ds_row[g16]));
            float2 wx[4], wy[4];
            nvfp4_decode8_u32(dw.x, wx);
            nvfp4_decode8_u32(dw.y, wy);
            uint32_t soff = lane * 20u;
            for (uint32_t t = 0u; t < cnt; ++t) {
                const float4* sp = reinterpret_cast<const float4*>(&s_mid[t][soff]);
                float4 x0 = sp[0], x1 = sp[1], x2 = sp[2], x3 = sp[3];
                acc[t] += (nvfp4_dot8_decoded(wx, x0, x1) + nvfp4_dot8_decoded(wy, x2, x3)) * ds;
            }
        }
        if (k0 + 512u < p.m) __syncthreads();
    }
    if (d_out < p.n) {
        for (uint32_t t = 0u; t < cnt; ++t) {
            float s = warp_sum(acc[t]) * d.down_s2;
            if (lane == 0u) part[(uint64_t)rk_local[t] * p.n + d_out] = s;
        }
    }
}

__global__ void k_mk_moe_modelopt_gate_up(
    const ModelOptExpertDesc* __restrict__ descs,
    const float* __restrict__ arena,
    float* __restrict__ mid,
    MK p) {
    uint64_t warp_id = (uint64_t)(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = (uint64_t)p.rows * p.dim * p.m;
    if (warp_id >= total_warps) return;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t j = (uint32_t)(warp_id % p.m);
    uint64_t rk = warp_id / p.m;
    uint32_t r = (uint32_t)(rk / p.dim);
    uint32_t k = (uint32_t)(rk % p.dim);
    uint32_t row = p.row0 + r;

    uint32_t ex = reinterpret_cast<const uint32_t*>(arena + p.y + (uint64_t)row * p.ys)[k];
    const ModelOptExpertDesc d = descs[ex];
    const float* xr = arena + p.x + (uint64_t)row * p.xs;
    uint32_t ng = p.n >> 4;
    uint64_t row_w_off = (uint64_t)j * (p.n >> 1);
    uint64_t row_s_off = (uint64_t)j * ng;
    const uint8_t* gw_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_w) + row_w_off;
    const uint8_t* gs_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.gate_s) + row_s_off;
    const uint8_t* uw_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.up_w) + row_w_off;
    const uint8_t* us_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.up_s) + row_s_off;

    float g_acc = 0.0f, u_acc = 0.0f;
    if ((ng & 1u) == 0u) {
        uint32_t ng2 = ng >> 1;
        for (uint32_t g2 = lane; g2 < ng2; g2 += 32u) {
            uint32_t g16 = g2 << 1;
            const float* xp0 = xr + g16 * 16u;
            float4 x0 = ld_f4_safe(xp0 + 0u);
            float4 x1 = ld_f4_safe(xp0 + 4u);
            float4 x2 = ld_f4_safe(xp0 + 8u);
            float4 x3 = ld_f4_safe(xp0 + 12u);
            float4 x4 = ld_f4_safe(xp0 + 16u);
            float4 x5 = ld_f4_safe(xp0 + 20u);
            float4 x6 = ld_f4_safe(xp0 + 24u);
            float4 x7 = ld_f4_safe(xp0 + 28u);
            uint4 gw = ld_u4_safe(gw_row + g16 * 8u);
            uint4 uw = ld_u4_safe(uw_row + g16 * 8u);
            float gs0 = decode_fp8_fast(gs_row[g16 + 0u]);
            float gs1 = decode_fp8_fast(gs_row[g16 + 1u]);
            float us0 = decode_fp8_fast(us_row[g16 + 0u]);
            float us1 = decode_fp8_fast(us_row[g16 + 1u]);
            g_acc += (nvfp4_dot8_u32(gw.x, x0, x1) + nvfp4_dot8_u32(gw.y, x2, x3)) * gs0;
            g_acc += (nvfp4_dot8_u32(gw.z, x4, x5) + nvfp4_dot8_u32(gw.w, x6, x7)) * gs1;
            u_acc += (nvfp4_dot8_u32(uw.x, x0, x1) + nvfp4_dot8_u32(uw.y, x2, x3)) * us0;
            u_acc += (nvfp4_dot8_u32(uw.z, x4, x5) + nvfp4_dot8_u32(uw.w, x6, x7)) * us1;
        }
    } else {
        for (uint32_t g16 = lane; g16 < ng; g16 += 32u) {
            const float* xp = xr + g16 * 16u;
            float4 x0 = ld_f4_safe(xp + 0u);
            float4 x1 = ld_f4_safe(xp + 4u);
            float4 x2 = ld_f4_safe(xp + 8u);
            float4 x3 = ld_f4_safe(xp + 12u);
            uint2 gw = ld_u2_safe(gw_row + g16 * 8u);
            uint2 uw = ld_u2_safe(uw_row + g16 * 8u);
            float gs = decode_fp8_fast(gs_row[g16]);
            float us = decode_fp8_fast(us_row[g16]);
            g_acc += (nvfp4_dot8_u32(gw.x, x0, x1) + nvfp4_dot8_u32(gw.y, x2, x3)) * gs;
            u_acc += (nvfp4_dot8_u32(uw.x, x0, x1) + nvfp4_dot8_u32(uw.y, x2, x3)) * us;
        }
    }
    g_acc = warp_sum(g_acc) * d.gate_s2;
    u_acc = warp_sum(u_acc) * d.up_s2;
    if (lane == 0u) {
        mid[((uint64_t)r * p.dim + k) * p.m + j] = (g_acc * mk_sigmoid(g_acc)) * u_acc;
    }
}

__global__ void k_mk_moe_modelopt_down(
    const ModelOptExpertDesc* __restrict__ descs,
    float* __restrict__ arena,
    const float* __restrict__ mid,
    MK p) {
    uint64_t warp_id = (uint64_t)(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = (uint64_t)p.rows * p.n;
    if (warp_id >= total_warps) return;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t r = (uint32_t)(warp_id / p.n);
    uint32_t d_out = (uint32_t)(warp_id % p.n);
    uint32_t row = p.row0 + r;

    const uint32_t* ids = reinterpret_cast<const uint32_t*>(arena + p.y + (uint64_t)row * p.ys);
    const float* wts = arena + p.y + (uint64_t)row * p.ys + p.dim;
    uint32_t ng = p.m >> 4;
    uint64_t row_w_off = (uint64_t)d_out * (p.m >> 1);
    uint64_t row_s_off = (uint64_t)d_out * ng;

    float total = 0.0f;
    for (uint32_t k = 0u; k < p.dim; ++k) {
        uint32_t ex = ids[k];
        float wk = wts[k];
        const ModelOptExpertDesc d = descs[ex];
        const float* mp = mid + ((uint64_t)r * p.dim + k) * p.m;
        const uint8_t* dw_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_w) + row_w_off;
        const uint8_t* ds_row = reinterpret_cast<const uint8_t*>((uintptr_t)d.down_s) + row_s_off;
        float acc = 0.0f;
        for (uint32_t g16 = lane; g16 < ng; g16 += 32u) {
            const float* xp = mp + g16 * 16u;
            float4 x0 = ld_f4_safe(xp + 0u);
            float4 x1 = ld_f4_safe(xp + 4u);
            float4 x2 = ld_f4_safe(xp + 8u);
            float4 x3 = ld_f4_safe(xp + 12u);
            uint2 dw = ld_u2_safe(dw_row + g16 * 8u);
            float ds = decode_fp8_fast(ds_row[g16]);
            acc += (nvfp4_dot8_u32(dw.x, x0, x1) + nvfp4_dot8_u32(dw.y, x2, x3)) * ds;
        }
        total += wk * (warp_sum(acc) * d.down_s2);
    }
    if (lane == 0u) arena[p.z + (uint64_t)row * p.zs + d_out] = total;
}

template <uint32_t S> struct MkSplitTag { static constexpr uint32_t value = S; };

int dispatch_inkling_kernel(
    CudaCtx* ctx, const char* name, CudaBuf** bufs, size_t nbufs,
    const void* params, size_t psize, size_t threads, size_t group) {
    (void)threads;
    if (psize == sizeof(MKX)) {
        MKX x{};
        memcpy(&x, params, sizeof(MKX));
        if (strcmp(name, "mk_copy_slots4") == 0) {
            uint64_t total = (uint64_t)x.p.rows * x.p.n;
            uint32_t grid = (uint32_t)((total + 255ull) >> 8);
            if (grid > 0u) {
                k_mk_copy_slots4<<<grid, 256, 0, ctx->stream>>>(
                    (const float*)bufs[0]->dev, (float*)bufs[1]->dev, x);
                CUDA_OK(cudaGetLastError());
            }
            return 1;
        }

        if (strcmp(name, "mk_inkling_qkvr_sconv_fused") == 0 && nbufs >= 8) {
            uint32_t units = (x.p.rot > 0u ? 2u : 1u) * x.p.heads + 2u * x.p.kv_heads;
            uint32_t warps = x.p.rows * units;
            if (warps > 0u) {
                const uint8_t* wbuf = (const uint8_t*)bufs[7]->dev;
                CUDA_OK(pdl_launch(ctx, dim3(warps), dim3(32), 0, k_mk_inkling_qkvr_prep<true>,
                    (float*)bufs[0]->dev, (float*)bufs[1]->dev, (float*)bufs[2]->dev,
                    (float*)bufs[3]->dev, (uint16_t*)bufs[4]->dev,
                    (float*)bufs[5]->dev, (uint16_t*)bufs[6]->dev,
                    wbuf, wbuf, wbuf, wbuf, x, ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr));
            }
            return 1;
        }
        if (strcmp(name, "mk_inkling_qkvr_dyn_prep_fused") == 0 && nbufs >= 7) {
            uint32_t units = (x.p.rot > 0u ? 2u : 1u) * x.p.heads + 2u * x.p.kv_heads;
            uint32_t warps = x.p.rows * units;
            if (warps > 0u) {
                CUDA_OK(pdl_launch(ctx, dim3(warps), dim3(32), 0, k_mk_inkling_qkvr_prep<false>,
                    (float*)bufs[0]->dev, (float*)nullptr, (float*)nullptr,
                    (float*)bufs[1]->dev, (uint16_t*)bufs[2]->dev,
                    (float*)bufs[3]->dev, (uint16_t*)bufs[4]->dev,
                    (const uint8_t*)bufs[5]->dev, (const uint8_t*)bufs[6]->dev,
                    (const uint8_t*)nullptr, (const uint8_t*)nullptr, x, ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr));
            }
            return 1;
        }
        if ((strcmp(name, "mk_multi_bf16_4x1_vec") == 0 ||
             strcmp(name, "mk_multi_bf16_4x1_vec8") == 0 ||
             strcmp(name, "mk_multi_bf16_2xR_vec") == 0 ||
             strcmp(name, "mk_multi_bf16_2xR_vec8") == 0 ||
             strcmp(name, "mk_multi_bf16_1xR_vec8") == 0 ||
             strcmp(name, "mk_multi_bf16_mma_m8n16_direct") == 0) && nbufs >= 2) {
            return cuda_multi_bf16_linear(ctx, bufs[0], (const float*)bufs[1]->dev, (float*)bufs[1]->dev, x);
        }
        return -1;
    }
    if (psize == sizeof(MKExpert)) {
        MKExpert ep{};
        memcpy(&ep, params, sizeof(MKExpert));
        if (strcmp(name, "mk_expert_gate_up") == 0) {
            return dispatch_moe_kernel(ctx, false, bufs, ep);
        }
        if (strcmp(name, "mk_expert_down") == 0) {
            return dispatch_moe_kernel(ctx, true, bufs, ep);
        }
        return -1;
    }
    if (psize != sizeof(MK)) return -1;
    MK p{};
    memcpy(&p, params, sizeof(MK));

    if ((strcmp(name, "mk_bf16_linear_4x1") == 0 ||
         strcmp(name, "mk_bf16_linear_4x1_vec") == 0 ||
         strcmp(name, "mk_bf16_linear_4x1_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_2xR_vec") == 0 ||
         strcmp(name, "mk_bf16_linear_1xR_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_4x4") == 0 ||
         strcmp(name, "mk_bf16_linear_4x8_full") == 0 ||
         strcmp(name, "mk_bf16_linear_4x8_full_vec") == 0 ||
         strcmp(name, "mk_bf16_linear_4x16_full") == 0 ||
         strcmp(name, "mk_bf16_linear_4x32_full") == 0 ||
         strcmp(name, "mk_bf16_linear_splitk") == 0 ||
         strcmp(name, "mk_bf16_linear_splitk_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_splitk_rows") == 0 ||
         strcmp(name, "mk_bf16_linear_splitk_rows_vec8") == 0 ||
         strcmp(name, "mk_bf16_prefill_matrix16") == 0 ||
         strcmp(name, "mk_bf16_prefill_matrix32") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n16_direct") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n32_direct") == 0) && nbufs >= 2) {
        float* arena = (float*)bufs[1]->dev;
        return cuda_target_bf16_linear(
            ctx, arena, p.x, p.xs,
            bufs[0], p.w,
            arena, p.y, p.ys, p.rows, p.row0, p.m, p.n, p.flags, p.m >= 32768u);
    }
    if (strcmp(name, "mk_bf16_mma_m8n8_intg_splitk") == 0 && nbufs >= 3) {
        return cuda_target_bf16_linear(
            ctx, (const float*)bufs[0]->dev, p.x, p.xs,
            bufs[1], p.w,
            (float*)bufs[2]->dev, p.y, p.ys, p.rows, p.row0, p.m, p.n, p.flags, p.m >= 32768u);
    }
    if (strcmp(name, "df_bf16_mma_m8n16_direct") == 0 && nbufs >= 3) {
        return cuda_bf16_linear(
            ctx, (const float*)bufs[0]->dev, p.x, p.xs,
            (const uint8_t*)bufs[1]->dev, p.w,
            (float*)bufs[2]->dev, p.y, p.ys, p.rows, p.row0, p.m, p.n, p.flags);
    }
    if ((strcmp(name, "mk_bf16_linear_4x1_softcap") == 0 ||
         strcmp(name, "mk_bf16_linear_4x1_softcap_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_2xR_softcap") == 0 ||
         strcmp(name, "mk_bf16_linear_2xR_softcap_vec8") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n16_softcap_direct") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n32_softcap_direct") == 0) && nbufs >= 2) {
        return cuda_bf16_softcap(ctx, bufs[0], (float*)bufs[1]->dev, p);
    }
    if ((strcmp(name, "mk_bf16_linear_4x2_softcap_loopcd") == 0 ||
         strcmp(name, "mk_bf16_linear_4x2_softcap_loopcd_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_1xR_softcap_loopcd") == 0 ||
         strcmp(name, "mk_bf16_linear_1xR_softcap_loopcd_vec8") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n16_softcap_loopcd_direct") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n32_softcap_loopcd_direct") == 0) && nbufs >= 2) {
        return cuda_bf16_softcap_loopcd<true>(ctx, bufs[0], (float*)bufs[1]->dev, p);
    }
    if ((strcmp(name, "mk_bf16_linear_4x2_softcap_dual") == 0 ||
         strcmp(name, "mk_bf16_linear_4x2_softcap_dual_vec8") == 0 ||
         strcmp(name, "mk_bf16_linear_1xR_softcap_dual") == 0 ||
         strcmp(name, "mk_bf16_linear_1xR_softcap_dual_vec8") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n16_softcap_dual_direct") == 0 ||
         strcmp(name, "mk_bf16_mma_m8n32_softcap_dual_direct") == 0) && nbufs >= 2) {
        return cuda_bf16_softcap_loopcd<false>(ctx, bufs[0], (float*)bufs[1]->dev, p);
    }
    if ((strcmp(name, "mk_bf16_controller_merge") == 0 ||
         strcmp(name, "mk_bf16_controller_merge_rows") == 0 ||
         strcmp(name, "mk_bf16_controller_merge_mma") == 0) && nbufs >= 3) {
        uint64_t warps = (uint64_t)p.rows * ((p.m + 3u) >> 2);
        uint32_t grid = (uint32_t)((warps + 7ull) >> 3);
        if (grid > 0u) {
            CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(256), 0, k_mk_bf16_controller_merge,
                (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p));
        }
        return 1;
    }
    if (strcmp(name, "mk_add_norm_2048") == 0 && nbufs >= 2) {
        k_mk_add_norm_2048<<<1, 512, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_add_norm_vec") == 0 && nbufs >= 2) {
        uint32_t blk = (uint32_t)(group < 32 ? 32 : (group > 1024 ? 1024 : group));
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(blk), 0, k_mk_add_norm_vec, (const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_inkling_merge_norm_vec") == 0 && nbufs >= 2) {
        uint32_t blk = (uint32_t)(group < 32 ? 32 : (group > 1024 ? 1024 : group));
        if (p.rows > 0u) k_mk_inkling_merge_norm_vec<<<p.rows, blk, 0, ctx->stream>>>((const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_depth_attention_reg") == 0 && nbufs >= 2) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(576), 0, k_mk_depth_reg<576u, 18u, 0u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_depth_attention_vec") == 0 && nbufs >= 2) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(256), 0, k_mk_depth_reg<256u, 8u, 0u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_depth_norm_2304") == 0 && nbufs >= 3) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(576), 0, k_mk_depth_reg<576u, 18u, 1u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_depth_norm_vec") == 0 && nbufs >= 3) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(256), 0, k_mk_depth_reg<256u, 8u, 1u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_controller_depth_norms_2304") == 0 && nbufs >= 2) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(576), 0, k_mk_depth_reg<576u, 18u, 2u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_controller_depth_norms_vec") == 0 && nbufs >= 2) {
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(256), 0, k_mk_depth_reg<256u, 8u, 2u>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_store_inkling_short_conv_ring") == 0 && nbufs >= 3) {
        uint32_t grid = (p.n + 255u) >> 8;
        if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(256), 0, k_mk_store_inkling_short_conv_ring, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p, ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr));
        return 1;
    }
    if (strcmp(name, "mk_store_inkling_short_conv_ring_batch") == 0 && nbufs >= 3) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(256), 0, k_mk_store_inkling_short_conv_ring_batch, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p, ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr));
        return 1;
    }
    if (strcmp(name, "mk_loopcd_adaptive_part") == 0 && nbufs >= 2) {
        uint32_t blk = (uint32_t)(group < 32 ? 32 : (group > 1024 ? 1024 : group));
        uint32_t grid = p.rows * p.every;
        if (grid > 0u) k_mk_loopcd_adaptive_part<<<grid, blk, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_loopcd_adaptive_apply") == 0 && nbufs >= 2) {
        uint32_t blk = (uint32_t)(group < 32 ? 32 : (group > 1024 ? 1024 : group));
        uint32_t grid = p.rows * p.every;
        if (grid > 0u) k_mk_loopcd_adaptive_apply<<<grid, blk, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_embed") == 0 && nbufs >= 4) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) {
            k_mk_embed<<<grid, 256, 0, ctx->stream>>>(
                (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
                (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, p);
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if ((strcmp(name, "mk_rmsnorm") == 0 || strcmp(name, "mk_rmsnorm_vec") == 0) && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        uint32_t blk = (uint32_t)(group < 32 ? 32 : (group > 1024 ? 1024 : group));
        if (grid > 0u) {
            CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(blk), 0, k_mk_rmsnorm,
                (const uint8_t*)bufs[0]->dev, (float*)bufs[1]->dev, p));
        }
        return 1;
    }
    if (strcmp(name, "mk_linear_generic") == 0 && nbufs >= 4) {
        if (p.bits == 0u && p.dtype == 2u) {
            float* arena = (float*)bufs[3]->dev;
            return cuda_target_bf16_linear(
                ctx, arena, p.x, p.xs,
                bufs[0], p.w,
                arena, p.y, p.ys, p.rows, p.row0, p.m, p.n, p.flags, false);
        }
        uint64_t warps = (uint64_t)p.m * p.rows;
        uint32_t grid = (uint32_t)((warps + 3ull) >> 2);
        if (grid > 0u) {
            k_mk_linear_generic<<<grid, 128, 0, ctx->stream>>>(
                (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
                (const uint8_t*)bufs[2]->dev, (float*)bufs[3]->dev, p);
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if (strcmp(name, "mk_binary") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_binary<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_concat") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * (p.n + p.m) + 255ull) >> 8);
        if (grid > 0u) k_mk_concat<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_activate") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_activate<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_store") == 0 && nbufs >= 2) {
        const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
        const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
        if (p.dtype == 3u && p.kv_heads > 0u && p.dim > 0u && (p.dim & 15u) == 0u) {
            uint32_t grid = p.rows * p.kv_heads;
            uint32_t num_slots = (ctx->active_slots > 0u) ? ctx->active_slots : 1u;
            if (grid > 0u) k_mk_store_kv_nvfp4<<<grid, 256, 0, ctx->stream>>>(
                (const float*)bufs[0]->dev, (uint8_t*)bufs[1]->dev, p, num_slots, d_pos, d_slot_pos);
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        if (p.dtype == 2u && p.kv_heads > 0u && p.dim > 0u) {
            uint32_t grid = p.rows * p.kv_heads;
            uint32_t num_slots = (ctx->active_slots > 0u) ? ctx->active_slots : 1u;
            if (grid > 0u) k_mk_store_kv_fp8<<<grid, 256, 0, ctx->stream>>>(
                (const float*)bufs[0]->dev, (uint8_t*)bufs[1]->dev, p, num_slots, d_pos, d_slot_pos);
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        if (p.dtype == 1u) {
            uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
            if (grid > 0u) k_mk_store_kv_bf16<<<grid, 256, 0, ctx->stream>>>(
                (const float*)bufs[0]->dev, (uint16_t*)bufs[1]->dev, p, d_pos, d_slot_pos);
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_store<<<grid, 256, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (float*)bufs[1]->dev, p, d_pos, d_slot_pos);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_conv") == 0 && nbufs >= 3) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
        const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
        if (grid > 0u) k_mk_conv<<<grid, 256, 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p, d_pos, d_slot_pos);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if ((strcmp(name, "mk_inkling_dynamic_conv") == 0 || strcmp(name, "mk_inkling_dynamic_conv_ring") == 0) && nbufs >= 3) {
        bool ring = (strcmp(name, "mk_inkling_dynamic_conv_ring") == 0);
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_inkling_dynamic_conv<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p, ring, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if ((strcmp(name, "mk_inkling_short_conv") == 0 || strcmp(name, "mk_inkling_short_conv_ring") == 0) && nbufs >= 3) {
        bool ring = (strcmp(name, "mk_inkling_short_conv_ring") == 0);
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_inkling_short_conv<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (float*)bufs[2]->dev, p, ring, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_inkling_message_merge") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_inkling_message_merge<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_inkling_softcapped_swiglu") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_inkling_softcapped_swiglu<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_row_transform") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_row_transform<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }

    if (strcmp(name, "mk_store_pack_bf16") == 0 && nbufs >= 3) {
        if (p.rows > 0u) {
            if ((p.n & 3u) == 0u && (p.x & 3u) == 0u && (p.xs & 3u) == 0u) {
                uint32_t grid = (uint32_t)((((uint64_t)p.rows * (p.n >> 2)) + 255ull) >> 8);
                if (grid > 0u) k_mk_pack_bf16_vec4<true><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, (uint16_t*)bufs[2]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
            } else {
                uint32_t grid = (uint32_t)((((uint64_t)p.rows * p.n) + 255ull) >> 8);
                if (grid > 0u) k_mk_pack_bf16_impl<true><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, (uint16_t*)bufs[2]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
            }
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if (strcmp(name, "mk_pack_bf16") == 0 && nbufs >= 2) {
        if (p.rows > 0u) {
            if ((p.n & 3u) == 0u && (p.x & 3u) == 0u && (p.xs & 3u) == 0u) {
                uint32_t grid = (uint32_t)((((uint64_t)p.rows * (p.n >> 2)) + 255ull) >> 8);
                if (grid > 0u) k_mk_pack_bf16_vec4<false><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, nullptr, (uint16_t*)bufs[1]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
            } else {
                uint32_t grid = (uint32_t)((((uint64_t)p.rows * p.n) + 255ull) >> 8);
                if (grid > 0u) k_mk_pack_bf16_impl<false><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, nullptr, (uint16_t*)bufs[1]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
            }
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if (strcmp(name, "mk_grouped_project_bf16d8_row1") == 0 && nbufs >= 2) {
        uint32_t groups = p.n / p.m;
        uint32_t bx = (p.taps + 127u) >> 7;
        uint32_t by = (groups + 3u) >> 2;
        if (bx > 0u && by > 0u && p.rows > 0u) {
            dim3 gdim(bx, by, p.rows);
            CUDA_OK(pdl_launch(ctx, gdim, dim3(128), 0, k_mk_grouped_project_bf16d8_row1, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p));
        }
        return 1;
    }
    if ((strcmp(name, "mk_grouped_project_bf16d8") == 0 || strcmp(name, "mk_grouped_project_bf16d8_pack") == 0) && nbufs >= 2) {
        bool pack = (strcmp(name, "mk_grouped_project_bf16d8_pack") == 0);
        uint32_t groups = p.n / p.m;
        uint32_t pairs = p.rows >> 1;
        uint32_t bx = (p.taps + 127u) >> 7;
        uint32_t by = (groups + 3u) >> 2;
        if (bx > 0u && by > 0u && pairs > 0u) {
            dim3 gdim(bx, by, pairs);
            cudaError_t err;
            if (pack) err = pdl_launch(ctx, gdim, dim3(128), 0, k_mk_grouped_project_bf16d8<true>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
            else err = pdl_launch(ctx, gdim, dim3(128), 0, k_mk_grouped_project_bf16d8<false>, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
            CUDA_OK(err);
        }
        return 1;
    }
    if ((strcmp(name, "mk_grouped_project_bf16x4") == 0 || strcmp(name, "mk_grouped_project_bf16x4_pack") == 0) && nbufs >= 2) {
        bool pack = (strcmp(name, "mk_grouped_project_bf16x4_pack") == 0);
        uint64_t total = (uint64_t)(p.rows >> 2) * (p.n / p.m) * p.taps;
        uint32_t grid = (uint32_t)((total + 255ull) >> 8);
        if (grid > 0u) {
            if (pack) k_mk_grouped_project_bf16x4<true><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
            else k_mk_grouped_project_bf16x4<false><<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
            CUDA_OK(cudaGetLastError());
        }
        return 1;
    }
    if (strcmp(name, "mk_relative_long_keys_fast") == 0 && nbufs >= 4) {
        uint32_t grid = p.rows * p.kv_heads * p.taps;
        if (grid > 0u) k_mk_relative_long_keys_fast<false><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, nullptr, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_long_keys_inline_fast") == 0 && nbufs >= 5) {
        uint32_t grid = p.rows * p.kv_heads * p.taps;
        if (grid > 0u) k_mk_relative_long_keys_fast<true><<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_mma_keys") == 0 && nbufs >= 4) {
        uint32_t rows = min(p.rows, 8u);
        const uint32_t* dpos = ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr;
        if (rows == 1u) {
            uint32_t grid = p.kv_heads * p.taps;
            if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(256), 0, k_mk_relative_mma_keys<1, false>, (const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint8_t*)nullptr, p, dpos));
        } else if (rows > 1u) {
            dim3 gdim(p.kv_heads * p.taps, (rows + 3u) >> 2);
            if (gdim.x > 0u) CUDA_OK(pdl_launch(ctx, gdim, dim3(256), 0, k_mk_relative_mma_keys<4, false>, (const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint8_t*)nullptr, p, dpos));
        }
        return 1;
    }
    if (strcmp(name, "mk_relative_mma_keys_inline") == 0 && nbufs >= 5) {
        uint32_t rows = min(p.rows, 8u);
        const uint32_t* dpos = ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr;
        if (rows == 1u) {
            uint32_t grid = p.kv_heads * p.taps;
            if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(256), 0, k_mk_relative_mma_keys<1, true>, (const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, p, dpos));
        } else if (rows > 1u) {
            dim3 gdim(p.kv_heads * p.taps, (rows + 3u) >> 2);
            if (gdim.x > 0u) CUDA_OK(pdl_launch(ctx, gdim, dim3(256), 0, k_mk_relative_mma_keys<4, true>, (const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, (const uint8_t*)bufs[4]->dev, p, dpos));
        }
        return 1;
    }
    if ((strcmp(name, "mk_relative_long_merge_fast") == 0 || strcmp(name, "mk_relative_long_merge") == 0) && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        const uint32_t* dpos = ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr;
        if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(128), 0, k_mk_relative_long_merge_fast<false>, (float*)bufs[0]->dev, (const float*)bufs[1]->dev, p, dpos));
        return 1;
    }
    if (strcmp(name, "mk_relative_long_merge_gated") == 0 && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        const uint32_t* dpos = ctx->capturing ? (const uint32_t*)ctx->d_step_pos : (const uint32_t*)nullptr;
        if (grid > 0u) CUDA_OK(pdl_launch(ctx, dim3(grid), dim3(128), 0, k_mk_relative_long_merge_fast<true>, (float*)bufs[0]->dev, (const float*)bufs[1]->dev, p, dpos));
        return 1;
    }
    if (strcmp(name, "mk_relative_long_keys") == 0 && nbufs >= 4) {
        uint32_t grid = p.kv_heads * p.taps;
        if (grid > 0u) k_mk_relative_long_keys<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const uint16_t*)bufs[1]->dev, (const uint16_t*)bufs[2]->dev, (float*)bufs[3]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if ((strcmp(name, "mk_relative_split_keys") == 0 || strcmp(name, "mk_relative_split_keys4") == 0) && nbufs >= 4) {
        uint32_t grid = p.rows * p.heads * p.taps;
        if (grid > 0u) k_mk_relative_split_keys<<<grid, 32, 0, ctx->stream>>>((const float*)bufs[0]->dev, (const float*)bufs[1]->dev, (const float*)bufs[2]->dev, (float*)bufs[3]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_split_merge") == 0 && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0u) k_mk_relative_split_merge<<<grid, 32, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if ((strcmp(name, "mk_relative_prefill_fast") == 0 || strcmp(name, "mk_relative_prefill_tiles") == 0) && nbufs >= 3) {
        uint32_t grid = ((p.rows + 63u) >> 6) * p.heads;
        if (grid > 0u) k_mk_relative_prefill_tc<false, false><<<grid, 128, 0, ctx->stream>>>((float*)bufs[0]->dev, bufs[1]->dev, bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_attention_prefill") == 0 && nbufs >= 3) {
        uint32_t grid = ((p.rows + 63u) >> 6) * p.heads;
        if (grid > 0u) k_mk_relative_prefill_tc<true, false><<<grid, 128, 0, ctx->stream>>>((float*)bufs[0]->dev, bufs[1]->dev, bufs[2]->dev, nullptr, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_prefill_stripes") == 0 && nbufs >= 4) {
        uint32_t grid = ((p.rows + 63u) >> 6) * p.heads * p.taps;
        if (grid > 0u) k_mk_relative_prefill_tc<false, true><<<grid, 128, 0, ctx->stream>>>((float*)bufs[0]->dev, bufs[1]->dev, bufs[2]->dev, (float*)bufs[3]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_prefill_merge") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.heads * 128u + 255ull) >> 8);
        if (grid > 0u) k_mk_relative_prefill_merge<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_grouped_project") == 0 && nbufs >= 2) {
        uint32_t width = (p.n / p.m) * p.taps;
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * width + 255ull) >> 8);
        if (grid > 0u) k_mk_grouped_project<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_depth_attention") == 0 && nbufs >= 2) {
        if (p.rows > 0u) k_mk_depth_attention<<<p.rows, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_rope") == 0 && nbufs >= 2) {
        uint32_t per_row = p.heads * (p.rot >> 1);
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * per_row + 255ull) >> 8);
        const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
        const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
        if (grid > 0u) k_mk_rope<<<grid, 256, 0, ctx->stream>>>(
            (float*)bufs[0]->dev, (const float*)bufs[1]->dev, p, d_pos, d_slot_pos);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_qsa_update_keys") == 0 && nbufs >= 5) {
        if (p.rows == 0u) return 1;
        const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
        const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
        k_mk_qsa_store_raw<<<dim3(p.rows), dim3(128u), 0, ctx->stream>>>(
            (const float*)bufs[0]->dev, (uint16_t*)bufs[3]->dev, p, d_pos, d_slot_pos);
        k_mk_qsa_pool_keys<<<dim3(p.rows), dim3(128u), 0, ctx->stream>>>(
            (const uint8_t*)bufs[1]->dev, (const float*)bufs[2]->dev,
            (const uint16_t*)bufs[3]->dev, (uint16_t*)bufs[4]->dev,
            p, d_pos, d_slot_pos);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_qsa_attention") == 0 && nbufs >= 4) {
        if (p.rows == 0u) return 1;
        uint32_t kv_dt = (p.dtype > 0u) ? p.dtype : ctx->kv_dtype;
        if (kv_dt > 3u) kv_dt = 0u;
        uint32_t max_pos = (ctx->active_slots > 0u) ? ctx->slot_max_pos : (p.pos + p.row0 + p.rows - 1u);
        bool force_dense = (!ctx->capturing && max_pos < 2051u) ||
                           (ctx->capturing && ctx->active_slots == 0u && (p.flags & 1u) != 0u) ||
                           (ctx->capturing && ctx->active_slots > 0u && ctx->slot_max_pos < 2048u);
        if (!force_dense && p.kv_heads > 0u &&
            (p.heads % p.kv_heads) == 0u && (p.heads / p.kv_heads) <= 8u &&
            (p.dim & 15u) == 0u && p.dim >= 32u && p.dim <= 256u && p.every == 128u) {
            uint32_t max_groups = (max_pos + 1u) >> 2;
            uint32_t score_stride = (ctx->capturing || p.rows <= 256u) ? p.m : max_groups;
            score_stride = (score_stride + 3u) & ~3u;
            if (score_stride == 0u) score_stride = 4u;
            size_t scores_bytes = ((size_t)p.rows * score_stride * sizeof(float) + 255ull) & ~255ull;
            size_t sel_bytes = ((size_t)p.rows * 512u * sizeof(uint32_t) + 255ull) & ~255ull;
            bool use_par_select = (p.rows <= 32u);
            size_t sel_ws_bytes = use_par_select ? (((size_t)p.rows * sizeof(QsaSelScratch) + 255ull) & ~255ull) : 0ull;
            if (!cuda_ensure_qsa_ws(ctx, scores_bytes + sel_bytes + sel_ws_bytes)) return 0;
            float* d_scores = (float*)ctx->d_qsa_ws;
            uint32_t* d_sel = reinterpret_cast<uint32_t*>((uint8_t*)ctx->d_qsa_ws + scores_bytes);

            const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
            const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
            uint32_t num_slots = (ctx->active_slots > 0u) ? ctx->active_slots : 1u;

            if (ctx->active_slots == 0u && !ctx->capturing && p.rows >= 16u) {
                dim3 tc_grid((max_groups + 63u) >> 6, (p.rows + 15u) >> 4);
                if (tc_grid.x > 0u && tc_grid.y > 0u) {
                    k_mk_qsa_score_tc<<<tc_grid, dim3(128u), 0, ctx->stream>>>(
                        (const float*)bufs[0]->dev, (const uint16_t*)bufs[3]->dev,
                        d_scores, p, score_stride);
                }
            } else {
                uint32_t g_cap = (p.rows <= 4u) ? 512u : 128u;
                uint32_t raw_tiles = ctx->capturing ? ((p.m + 63u) >> 6) : ((max_groups + 63u) >> 6);
                uint32_t num_tiles = (raw_tiles == 0u) ? 1u : ((raw_tiles > g_cap) ? g_cap : raw_tiles);
                k_mk_qsa_score<<<dim3(num_tiles, p.rows), dim3(256u), 0, ctx->stream>>>(
                    (const float*)bufs[0]->dev, (const uint16_t*)bufs[3]->dev,
                    d_scores, p, score_stride, d_pos, d_slot_pos);
            }
            if (use_par_select) {
                QsaSelScratch* d_sel_ws = reinterpret_cast<QsaSelScratch*>((uint8_t*)ctx->d_qsa_ws + scores_bytes + sel_bytes);
                uint32_t sel_p = (p.rows <= 8u) ? 64u : 16u;
                CUDA_OK(cudaMemsetAsync(d_sel_ws, 0, sel_ws_bytes, ctx->stream));
                k_mk_qsa_hist_p0<<<dim3(sel_p, p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel_ws, p, score_stride, d_pos, d_slot_pos);
                k_mk_qsa_pick_pass<0, 2048u><<<dim3(p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_sel_ws, p, d_pos, d_slot_pos);
                k_mk_qsa_hist_sub<1><<<dim3(sel_p, p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel_ws, p, score_stride, d_pos, d_slot_pos);
                k_mk_qsa_pick_pass<1, 1024u><<<dim3(p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_sel_ws, p, d_pos, d_slot_pos);
                k_mk_qsa_hist_sub<2><<<dim3(sel_p, p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel_ws, p, score_stride, d_pos, d_slot_pos);
                k_mk_qsa_pick_pass<2, 1024u><<<dim3(p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_sel_ws, p, d_pos, d_slot_pos);
                k_mk_qsa_chunk_counts<<<dim3(sel_p, p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel_ws, p, score_stride, d_pos, d_slot_pos);
                k_mk_qsa_chunk_prefix<<<dim3(p.rows), dim3(64u), 0, ctx->stream>>>(
                    d_sel_ws, p, sel_p, d_pos, d_slot_pos);
                k_mk_qsa_chunk_emit<<<dim3(sel_p, p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel_ws, d_sel, p, score_stride, d_pos, d_slot_pos);
                CUDA_OK(cudaGetLastError());
            } else {
                k_mk_qsa_select<<<dim3(p.rows), dim3(256u), 0, ctx->stream>>>(
                    d_scores, d_sel, p, score_stride, d_pos, d_slot_pos);
            }

            uint32_t splits = (p.rows == 1u) ? 64u : (p.rows <= 8u) ? 16u : (p.rows <= 32u) ? 4u : 1u;
            auto launch_qsa = [&](auto splits_tag) -> bool {
                constexpr uint32_t S = decltype(splits_tag)::value;
                if constexpr (S > 1u) {
                    size_t need_f = (size_t)p.rows * p.heads * S * (p.dim + 2u);
                    if (!ctx->capturing && need_f > ctx->attn_part_cap) {
                        if (!cuda_ensure_attn_part(ctx, need_f)) return false;
                    }
                    if (!ctx->d_attn_part || need_f > ctx->attn_part_cap) {
                        cuda_set_error("qsa d_attn_part too small (%zu > %zu)", need_f, ctx->attn_part_cap);
                        return false;
                    }
                }
                uint32_t gqa = p.heads / p.kv_heads;
                cudaError_t err = cudaSuccess;
                if (kv_dt == 0u) {
                    err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                        k_mk_qsa_attn_splitk<S, 0u>, (float*)bufs[0]->dev,
                        (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        d_sel, ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos);
                } else if (kv_dt == 1u) {
                    err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                        k_mk_qsa_attn_splitk<S, 1u>, (float*)bufs[0]->dev,
                        (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        d_sel, ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos);
                } else if (kv_dt == 2u) {
                    err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                        k_mk_qsa_attn_splitk<S, 2u>, (float*)bufs[0]->dev,
                        (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        d_sel, ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos);
                } else {
                    err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                        k_mk_qsa_attn_splitk<S, 3u>, (float*)bufs[0]->dev,
                        (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        d_sel, ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos);
                }
                if (err != cudaSuccess) {
                    cuda_set_error("qsa_attn_splitk: %s", cudaGetErrorString(err));
                    return false;
                }
                if constexpr (S > 1u) {
                    uint32_t mgrid = p.rows * p.heads;
                    err = pdl_launch(ctx, dim3(mgrid), dim3(p.dim), 0,
                        k_mk_attention_gqa_merge_v2<S>, (float*)bufs[0]->dev, ctx->d_attn_part, p);
                    if (err != cudaSuccess) {
                        cuda_set_error("qsa_attn_merge: %s", cudaGetErrorString(err));
                        return false;
                    }
                }
                return true;
            };
            bool ok = false;
            if (splits == 1u) ok = launch_qsa(MkSplitTag<1u>{});
            else if (splits == 4u) ok = launch_qsa(MkSplitTag<4u>{});
            else if (splits == 16u) ok = launch_qsa(MkSplitTag<16u>{});
            else ok = launch_qsa(MkSplitTag<64u>{});
            return ok ? 1 : 0;
        }
        // Dense fallback when pos < 2051 or captured inside <= 2048 bucket
        name = "mk_attention";
    }
    if (strcmp(name, "mk_attention") == 0 && nbufs >= 3) {
        if (p.rows == 0u) return 1;
        uint32_t kv_dt = (p.dtype > 0u) ? p.dtype : ctx->kv_dtype;
        if (kv_dt > 3u) kv_dt = 0u;
        const uint32_t* d_swa_skip = (p.window != 0u && p.pad_r != 0u && ctx->d_swa_skip_pos != nullptr && p.pad_r < ctx->swa_skip_cap)
            ? (ctx->d_swa_skip_pos + p.pad_r)
            : nullptr;
        if (ctx->active_slots == 0u && !ctx->capturing && p.rows >= 16u &&
            p.kv_heads > 0u && (p.heads % p.kv_heads) == 0u &&
            (p.heads / p.kv_heads) == 8u && p.dim == 256u) {
            uint32_t q_tiles = (p.rows + 15u) >> 4;
            uint32_t base_ctas = p.kv_heads * q_tiles;
            uint32_t max_pos = p.pos + p.row0 + p.rows - 1u;
            uint32_t splits = 1u;
            if (max_pos < 512u || base_ctas >= 160u) splits = 1u;
            else if (base_ctas >= 96u) splits = (max_pos >= 1024u) ? 2u : 1u;
            else if (base_ctas >= 48u) splits = (max_pos >= 1024u) ? 3u : 1u;
            else if (base_ctas >= 24u) splits = (max_pos >= 1024u) ? 4u : 2u;
            else if (base_ctas >= 12u) splits = (max_pos >= 2048u) ? 8u : 4u;
            else splits = (max_pos >= 2048u) ? 16u : 4u;

            auto launch_flash = [&](auto splits_tag) -> bool {
                constexpr uint32_t S = decltype(splits_tag)::value;
                if constexpr (S > 1u) {
                    size_t need_f = (size_t)p.rows * p.heads * S * (p.dim + 2u);
                    if (need_f > ctx->attn_part_cap) {
                        if (!cuda_ensure_attn_part(ctx, need_f)) return false;
                    }
                }
                dim3 gdim(p.kv_heads, q_tiles, S);
                cudaError_t err = cudaSuccess;
                if (kv_dt == 0u) {
                    err = pdl_launch(ctx, gdim, dim3(256u), 0,
                        k_mk_attention_gqa_flash_prefill<S, 0u>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        ctx->d_attn_part, p, 1u, (const uint32_t*)nullptr, d_swa_skip);
                } else if (kv_dt == 1u) {
                    err = pdl_launch(ctx, gdim, dim3(256u), 0,
                        k_mk_attention_gqa_flash_prefill<S, 1u>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        ctx->d_attn_part, p, 1u, (const uint32_t*)nullptr, d_swa_skip);
                } else if (kv_dt == 2u) {
                    err = pdl_launch(ctx, gdim, dim3(256u), 0,
                        k_mk_attention_gqa_flash_prefill<S, 2u>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        ctx->d_attn_part, p, 1u, (const uint32_t*)nullptr, d_swa_skip);
                } else {
                    err = pdl_launch(ctx, gdim, dim3(256u), 0,
                        k_mk_attention_gqa_flash_prefill<S, 3u>,
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                        ctx->d_attn_part, p, 1u, (const uint32_t*)nullptr, d_swa_skip);
                }
                if (err != cudaSuccess) {
                    cuda_set_error("gqa_flash_prefill: %s", cudaGetErrorString(err));
                    return false;
                }
                if constexpr (S > 1u) {
                    uint32_t mgrid = p.rows * p.heads;
                    err = pdl_launch(ctx, dim3(mgrid), dim3(p.dim), 0,
                        k_mk_attention_gqa_merge_v2<S>, (float*)bufs[0]->dev, ctx->d_attn_part, p);
                    if (err != cudaSuccess) {
                        cuda_set_error("gqa_flash_merge: %s", cudaGetErrorString(err));
                        return false;
                    }
                }
                return true;
            };
            bool ok = false;
            if (splits == 1u) ok = launch_flash(MkSplitTag<1u>{});
            else if (splits == 2u) ok = launch_flash(MkSplitTag<2u>{});
            else if (splits == 3u) ok = launch_flash(MkSplitTag<3u>{});
            else if (splits == 4u) ok = launch_flash(MkSplitTag<4u>{});
            else if (splits == 8u) ok = launch_flash(MkSplitTag<8u>{});
            else ok = launch_flash(MkSplitTag<16u>{});
            return ok ? 1 : 0;
        }
        bool use_v2 = (ctx->active_slots > 0u) || (kv_dt > 0u) || (p.rows <= 8u && p.pos >= 4096u);
        if (use_v2 && p.kv_heads > 0u &&
            (p.heads % p.kv_heads) == 0u && (p.heads / p.kv_heads) <= 8u &&
            (p.dim & 15u) == 0u && p.dim >= 32u && p.dim <= 256u) {
            uint32_t max_pos = (ctx->active_slots > 0u) ? ctx->slot_max_pos : (p.pos + p.row0 + p.rows - 1u);
            uint32_t splits = 16u;
            if (p.rows > 128u) splits = 1u;
            else if (p.rows > 16u) splits = 4u;
            else if (p.rows > 4u) splits = 16u;
            else if (p.rows == 1u && max_pos >= 65536u) splits = 256u;
            else if (max_pos >= 65536u) splits = 128u;
            else if (max_pos >= 4096u) splits = 64u;
            else splits = 16u;

            auto launch_gqa_v2 = [&](auto splits_tag) -> bool {
                constexpr uint32_t S = decltype(splits_tag)::value;
                size_t need_f = (size_t)p.rows * p.heads * S * (p.dim + 2u);
                if (!ctx->capturing && need_f > ctx->attn_part_cap) {
                    if (!cuda_ensure_attn_part(ctx, need_f)) return false;
                }
                if (!ctx->d_attn_part || need_f > ctx->attn_part_cap) {
                    cuda_set_error("d_attn_part too small (%zu > %zu)", need_f, ctx->attn_part_cap);
                    return false;
                }
                uint32_t gqa = p.heads / p.kv_heads;
                uint32_t mgrid = p.rows * p.heads;
                if (mgrid > 0u) {
                    uint32_t num_slots = (ctx->active_slots > 0u) ? ctx->active_slots : 1u;
                    const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
                    const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
                    cudaError_t err = cudaSuccess;
                    if (kv_dt == 0u) {
                        err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                            k_mk_attention_gqa_splitk_v2<S, 0u>, (float*)bufs[0]->dev,
                            (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos, d_swa_skip);
                    } else if (kv_dt == 1u) {
                        err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                            k_mk_attention_gqa_splitk_v2<S, 1u>, (float*)bufs[0]->dev,
                            (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos, d_swa_skip);
                    } else if (kv_dt == 2u) {
                        err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                            k_mk_attention_gqa_splitk_v2<S, 2u>, (float*)bufs[0]->dev,
                            (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos, d_swa_skip);
                    } else {
                        err = pdl_launch(ctx, dim3(p.kv_heads, p.rows, S), dim3(gqa * 32u), 0,
                            k_mk_attention_gqa_splitk_v2<S, 3u>, (float*)bufs[0]->dev,
                            (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev,
                            ctx->d_attn_part, p, num_slots, d_pos, d_slot_pos, d_swa_skip);
                    }
                    if (err != cudaSuccess) {
                        cuda_set_error("gqa_splitk_v2: %s", cudaGetErrorString(err));
                        return false;
                    }
                    err = pdl_launch(ctx, dim3(mgrid), dim3(p.dim), 0,
                        k_mk_attention_gqa_merge_v2<S>, (float*)bufs[0]->dev, ctx->d_attn_part, p);
                    if (err != cudaSuccess) {
                        cuda_set_error("gqa_merge_v2: %s", cudaGetErrorString(err));
                        return false;
                    }
                }
                return true;
            };
            bool ok = false;
            if (splits == 1u) ok = launch_gqa_v2(MkSplitTag<1u>{});
            else if (splits == 4u) ok = launch_gqa_v2(MkSplitTag<4u>{});
            else if (splits == 16u) ok = launch_gqa_v2(MkSplitTag<16u>{});
            else if (splits == 64u) ok = launch_gqa_v2(MkSplitTag<64u>{});
            else if (splits == 128u) ok = launch_gqa_v2(MkSplitTag<128u>{});
            else ok = launch_gqa_v2(MkSplitTag<256u>{});
            return ok ? 1 : 0;
        }
        if (kv_dt == 0u && p.rows >= 1u && p.rows <= 8u && p.kv_heads > 0u &&
            (p.heads % p.kv_heads) == 0u && (p.heads / p.kv_heads) <= 8u &&
            (p.dim & 3u) == 0u && p.dim >= 32u && p.dim <= 256u) {
            constexpr uint32_t SPLITS = 16u;
            size_t need_f = (size_t)p.rows * p.heads * SPLITS * (p.dim + 2u);
            if (!ctx->capturing && need_f > ctx->attn_part_cap) {
                if (!cuda_ensure_attn_part(ctx, need_f)) return 0;
            }
            if (ctx->d_attn_part && need_f <= ctx->attn_part_cap) {
                uint32_t gqa = p.heads / p.kv_heads;
                uint32_t mgrid = p.rows * p.heads;
                if (mgrid > 0u) {
                    const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
                    CUDA_OK(pdl_launch(ctx, dim3(p.kv_heads, p.rows, SPLITS), dim3(gqa * 32u), 0,
                        k_mk_attention_gqa_splitk, (float*)bufs[0]->dev, (const float*)bufs[1]->dev,
                        (const float*)bufs[2]->dev, ctx->d_attn_part, p, d_pos, d_swa_skip));
                    CUDA_OK(pdl_launch(ctx, dim3(mgrid), dim3(p.dim), 0,
                        k_mk_attention_gqa_merge, (float*)bufs[0]->dev, ctx->d_attn_part, p));
                }
                return 1;
            }
        }
        uint32_t grid = p.rows * p.heads;
        if (grid > 0u) {
            const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
            if (p.dim > 512u || kv_dt > 1u) {
                cuda_set_error("mk_attention unsupported dim=%u kv_dt=%u", p.dim, kv_dt);
                return 0;
            }
            if (p.dim <= 256u) {
                if (kv_dt == 1u) {
                    k_mk_attention_impl<256u, 1u><<<grid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p, d_pos, d_swa_skip);
                } else {
                    k_mk_attention_impl<256u, 0u><<<grid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p, d_pos, d_swa_skip);
                }
            } else {
                if (kv_dt == 1u) {
                    k_mk_attention_impl<512u, 1u><<<grid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p, d_pos, d_swa_skip);
                } else {
                    k_mk_attention_impl<512u, 0u><<<grid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, (const uint8_t*)bufs[2]->dev, p, d_pos, d_swa_skip);
                }
            }
        }
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_relative_attention") == 0 && nbufs >= 3) {
        if (p.rows == 0u) return 1;
        if (p.dim == 128u) {
            constexpr uint32_t ATTN_CHUNK = 512u;
            for (uint32_t off = 0u; off < p.rows; off += ATTN_CHUNK) {
                MK cp = p;
                cp.row0 = p.row0 + off;
                uint32_t rem = p.rows - off;
                cp.rows = rem > ATTN_CHUNK ? ATTN_CHUNK : rem;
                uint32_t max_pos = cp.pos + cp.row0 + cp.rows - 1u;
                uint32_t max_vis = (cp.window != 0u && max_pos + 1u > cp.window) ? cp.window : (max_pos + 1u);
                uint32_t max_S = ctx->capturing ? 16u : rel_attn_splits(max_vis);
                const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
                if (!ctx->capturing && max_S <= 1u) {
                    uint32_t grid = cp.rows * cp.heads;
                    k_mk_rel_attn_256<<<grid, 256, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, (const float*)bufs[1]->dev, (const float*)bufs[2]->dev, cp, d_pos);
                    CUDA_OK(cudaGetLastError());
                } else {
                    size_t need_f = (size_t)cp.rows * cp.heads * max_S * 130ull;
                    if (!cuda_ensure_attn_part(ctx, need_f)) return 0;
                    uint32_t sgrid = cp.rows * cp.heads * max_S;
                    k_mk_rel_attn_splitk<<<sgrid, 256, 0, ctx->stream>>>(
                        (const float*)bufs[0]->dev, (const float*)bufs[1]->dev, (const float*)bufs[2]->dev,
                        ctx->d_attn_part, cp, max_S, d_pos);
                    CUDA_OK(cudaGetLastError());
                    uint32_t mgrid = cp.rows * cp.heads;
                    k_mk_rel_attn_merge<<<mgrid, 32, 0, ctx->stream>>>(
                        (float*)bufs[0]->dev, ctx->d_attn_part, cp, max_S, d_pos);
                    CUDA_OK(cudaGetLastError());
                }
            }
            return 1;
        }
        uint32_t grid = p.rows * p.heads;
        k_mk_relative_attention<<<grid, 32, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, (const float*)bufs[2]->dev, p, ctx->capturing ? ctx->d_step_pos : nullptr);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_l2_clip") == 0 && nbufs >= 2) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0u) k_mk_l2_clip<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_route_topk") == 0 && nbufs >= 2) {
        ctx->moe_cache_valid = false;
        if (p.rows > 0u) CUDA_OK(pdl_launch(ctx, dim3(p.rows), dim3(32), 0, k_mk_route_topk, (float*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev, p));
        return 1;
    }
    if (strcmp(name, "mk_dec_argmax_part") == 0 && nbufs >= 2) {
        uint32_t grid = p.rows * p.every;
        if (grid > 0u) k_mk_dec_argmax_part<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_dec_argmax_final") == 0 && nbufs >= 2) {
        if (p.rows > 0u) k_mk_dec_argmax_final<<<p.rows, 64, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_argmax") == 0 && nbufs >= 1) {
        if (p.rows > 0u) k_mk_argmax<<<p.rows, 1024, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_select_halves") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_select_halves<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_copy_slot") == 0 && nbufs >= 2) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_copy_slot<<<grid, 256, 0, ctx->stream>>>((const float*)bufs[0]->dev, (float*)bufs[1]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_loopcd_contrast_fixed") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_loopcd_contrast_fixed<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_loopcd_contrast_adaptive") == 0 && nbufs >= 1) {
        if (p.rows > 0u) k_mk_loopcd_contrast_adaptive<<<p.rows, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_scatter_embeds") == 0 && nbufs >= 3) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_scatter_embeds<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, (const float*)bufs[1]->dev, (const int32_t*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_gated_delta_net") == 0 && nbufs >= 4) {
        uint32_t total_simds = p.heads * p.m;
        uint32_t blk = (total_simds * 32u < 128u) ? total_simds * 32u : 128u;
        uint32_t grid_x = (blk > 0u) ? ((total_simds * 32u + blk - 1u) / blk) : 0u;
        if (ctx->active_slots > 0u) {
            if (grid_x > 0u && p.rows > 0u) {
                dim3 gdim(grid_x, p.rows);
                bool fp16_state = ((p.flags & 2u) != 0u) || (ctx->gdn_dtype == 1u);
                if (fp16_state) {
                    k_mk_gated_delta_net_slots<true><<<gdim, blk, 0, ctx->stream>>>(
                        (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
                        (float*)bufs[2]->dev, (float*)bufs[3]->dev, p);
                } else {
                    k_mk_gated_delta_net_slots<false><<<gdim, blk, 0, ctx->stream>>>(
                        (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
                        (float*)bufs[2]->dev, (float*)bufs[3]->dev, p);
                }
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        float* snap = (nbufs >= 5 && (p.flags & 1u) != 0u && p.rows <= 8u) ? (float*)bufs[4]->dev : nullptr;
        if (snap == nullptr && !ctx->capturing && p.rows >= 64u && p.dim == 128u && p.m == 128u &&
            p.kv_heads > 0u && (p.heads % p.kv_heads) == 0u) {
            uint32_t num_chunks = (p.rows + 31u) >> 5;
            size_t ws_bytes = (size_t)p.heads * num_chunks * sizeof(GdnWyChunkRecord);
            if (!cuda_ensure_gdn_ws(ctx, ws_bytes)) return 0;
            GdnWyChunkRecord* ws = (GdnWyChunkRecord*)ctx->d_gdn_ws;
            k_mk_gdn_wy_prep<<<dim3(num_chunks, p.heads), 128, 0, ctx->stream>>>(
                (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
                (const float*)bufs[2]->dev, ws, p);
            bool fp16_state = ((p.flags & 2u) != 0u) || (ctx->gdn_dtype == 1u);
            if (fp16_state) {
                k_mk_gdn_wy_scan<true><<<dim3(4u, p.heads), 128, 0, ctx->stream>>>(
                    (float*)bufs[2]->dev, (float*)bufs[3]->dev, ws, p);
            } else {
                k_mk_gdn_wy_scan<false><<<dim3(4u, p.heads), 128, 0, ctx->stream>>>(
                    (float*)bufs[2]->dev, (float*)bufs[3]->dev, ws, p);
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        if (grid_x > 0u) k_mk_gated_delta_net<<<grid_x, blk, 0, ctx->stream>>>(
            (const uint8_t*)bufs[0]->dev, (const uint8_t*)bufs[1]->dev,
            (float*)bufs[2]->dev, (float*)bufs[3]->dev, snap, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_hc_broadcast") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.heads * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_hc_broadcast<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_hc_mix") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_hc_mix<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_hc_write") == 0 && nbufs >= 1) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.heads * p.n + 255ull) >> 8);
        if (grid > 0u) k_mk_hc_write<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_ple_gather") == 0 && nbufs >= 3) {
        uint32_t grid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
        const uint32_t* d_pos = ctx->capturing ? ctx->d_step_pos : nullptr;
        const uint32_t* d_slot_pos = (ctx->active_slots > 0u) ? ctx->d_slot_pos : nullptr;
        if (grid > 0u) k_mk_ple_gather<<<grid, 256, 0, ctx->stream>>>(
            (const PleDeviceDesc*)bufs[0]->dev, (const uint32_t*)bufs[1]->dev, (float*)bufs[2]->dev,
            p, d_pos, d_slot_pos);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_ple_gate_broadcast") == 0 && nbufs >= 1) {
        uint32_t grid = p.rows * p.heads;
        if (grid > 0u) k_mk_ple_gate_broadcast<<<grid, 256, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_route_softmax_topk") == 0 && nbufs >= 1) {
        uint32_t grid = (p.rows + 3u) >> 2;
        if (grid > 0u) k_mk_route_softmax_topk<<<grid, 128, 0, ctx->stream>>>((float*)bufs[0]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_moe_modelopt_gate_up") == 0 && nbufs >= 3) {
        if (p.rows >= 2u && p.rows <= 8u && p.dim <= 8u && (p.n & 31u) == 0u && (p.m & 31u) == 0u) {
            if (!cuda_ensure_moe_scratch(ctx, sizeof(ModelOptGroupTable))) return 0;
            ModelOptGroupTable* tbl = (ModelOptGroupTable*)ctx->d_moe_scratch;
            k_mk_moe_modelopt_group<<<1, 256, 0, ctx->stream>>>((const float*)bufs[1]->dev, tbl, p);
            dim3 grid((p.m + 15u) >> 4, p.rows * p.dim);
            if (grid.x > 0u && grid.y > 0u) {
                k_mk_moe_modelopt_gate_up_grouped<<<grid, 256, 0, ctx->stream>>>(
                    (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[1]->dev, tbl, (float*)bufs[2]->dev, p);
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        if (p.rows > 8u && p.rows <= 2048u && p.dim <= 8u && (p.n & 31u) == 0u && (p.m & 31u) == 0u) {
            if (!cuda_ensure_moe_scratch(ctx, sizeof(ModelOptBigGroupTable))) return 0;
            ModelOptBigGroupTable* tbl = (ModelOptBigGroupTable*)ctx->d_moe_scratch;
            k_mk_moe_modelopt_group_big<<<1, 256, 0, ctx->stream>>>((const float*)bufs[1]->dev, tbl, p);
            uint32_t total_rk = p.rows * p.dim;
            uint32_t cap = 256u + ((total_rk + 7u) >> 3);
            uint32_t ygrid = (total_rk < cap) ? total_rk : cap;
            if (ygrid > MOE_BIG_MAX_TILES) ygrid = MOE_BIG_MAX_TILES;
            if ((p.n & 127u) == 0u) {
                dim3 grid((p.m + 63u) >> 6, ygrid);
                if (grid.x > 0u && grid.y > 0u) {
                    k_mk_moe_modelopt_gate_up_mma_big<<<grid, 128, 0, ctx->stream>>>(
                        (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[1]->dev, tbl, (float*)bufs[2]->dev, p);
                }
            } else {
                dim3 grid((p.m + 15u) >> 4, ygrid);
                if (grid.x > 0u && grid.y > 0u) {
                    k_mk_moe_modelopt_gate_up_grouped_big<<<grid, 256, 0, ctx->stream>>>(
                        (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[1]->dev, tbl, (float*)bufs[2]->dev, p);
                }
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        uint64_t warps = (uint64_t)p.rows * p.dim * p.m;
        uint32_t grid = (uint32_t)((warps + 3ull) >> 2);
        if (grid > 0u) k_mk_moe_modelopt_gate_up<<<grid, 128, 0, ctx->stream>>>(
            (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[1]->dev, (float*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    if (strcmp(name, "mk_moe_modelopt_down") == 0 && nbufs >= 3) {
        if (p.rows >= 2u && p.rows <= 8u && p.dim <= 8u && (p.n & 31u) == 0u && (p.m & 31u) == 0u && ctx->d_moe_scratch) {
            size_t part_floats = (size_t)p.rows * p.dim * p.n;
            if (!cuda_ensure_moe_part(ctx, part_floats)) return 0;
            const ModelOptGroupTable* tbl = (const ModelOptGroupTable*)ctx->d_moe_scratch;
            float* part = (float*)ctx->d_moe_part;
            dim3 grid((p.n + 7u) >> 3, p.rows * p.dim);
            if (grid.x > 0u && grid.y > 0u) {
                k_mk_moe_modelopt_down_grouped<<<grid, 256, 0, ctx->stream>>>(
                    (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[2]->dev, tbl, part, p);
            }
            uint32_t rgrid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
            if (rgrid > 0u) {
                k_mk_moe_modelopt_down_reduce<<<rgrid, 256, 0, ctx->stream>>>((float*)bufs[1]->dev, part, p);
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        if (p.rows > 8u && p.rows <= 2048u && p.dim <= 8u && (p.n & 31u) == 0u && (p.m & 31u) == 0u && ctx->d_moe_scratch) {
            size_t part_floats = (size_t)p.rows * p.dim * p.n;
            if (!cuda_ensure_moe_part(ctx, part_floats)) return 0;
            const ModelOptBigGroupTable* tbl = (const ModelOptBigGroupTable*)ctx->d_moe_scratch;
            float* part = (float*)ctx->d_moe_part;
            uint32_t total_rk = p.rows * p.dim;
            uint32_t cap = 256u + ((total_rk + 7u) >> 3);
            uint32_t ygrid = (total_rk < cap) ? total_rk : cap;
            if (ygrid > MOE_BIG_MAX_TILES) ygrid = MOE_BIG_MAX_TILES;
            if (p.m == 512u) {
                dim3 grid((p.n + 63u) >> 6, ygrid);
                if (grid.x > 0u && grid.y > 0u) {
                    k_mk_moe_modelopt_down_mma_big<<<grid, 128, 0, ctx->stream>>>(
                        (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[2]->dev, tbl, part, p);
                }
            } else {
                dim3 grid((p.n + 7u) >> 3, ygrid);
                if (grid.x > 0u && grid.y > 0u) {
                    k_mk_moe_modelopt_down_grouped_big<<<grid, 256, 0, ctx->stream>>>(
                        (const ModelOptExpertDesc*)bufs[0]->dev, (const float*)bufs[2]->dev, tbl, part, p);
                }
            }
            uint32_t rgrid = (uint32_t)(((uint64_t)p.rows * p.n + 255ull) >> 8);
            if (rgrid > 0u) {
                k_mk_moe_modelopt_down_reduce<<<rgrid, 256, 0, ctx->stream>>>((float*)bufs[1]->dev, part, p);
            }
            CUDA_OK(cudaGetLastError());
            return 1;
        }
        uint64_t warps = (uint64_t)p.rows * p.n;
        uint32_t grid = (uint32_t)((warps + 3ull) >> 2);
        if (grid > 0u) k_mk_moe_modelopt_down<<<grid, 128, 0, ctx->stream>>>(
            (const ModelOptExpertDesc*)bufs[0]->dev, (float*)bufs[1]->dev, (const float*)bufs[2]->dev, p);
        CUDA_OK(cudaGetLastError());
        return 1;
    }
    return -1;
}

int cuda_warmup_attention_kernels(CudaCtx* ctx) {
    (void)ctx;
    cudaFuncAttributes attr{};
    const void* funcs[] = {
        (const void*)k_mk_attention_impl<256u, 0u>,
        (const void*)k_mk_attention_impl<256u, 1u>,
        (const void*)k_mk_attention_impl<512u, 0u>,
        (const void*)k_mk_attention_impl<512u, 1u>,
        (const void*)k_mk_attention_gqa_splitk,
        (const void*)k_mk_attention_gqa_merge,
        (const void*)k_mk_attention_gqa_splitk_v2<16u, 0u>,
        (const void*)k_mk_attention_gqa_splitk_v2<16u, 1u>,
        (const void*)k_mk_attention_gqa_merge_v2<16u>,
        (const void*)k_mk_attention_gqa_flash_prefill<1u, 0u>,
        (const void*)k_mk_attention_gqa_flash_prefill<1u, 1u>,
    };
    for (size_t i = 0; i < sizeof(funcs) / sizeof(funcs[0]); ++i) {
        CUDA_OK(cudaFuncGetAttributes(&attr, funcs[i]));
    }
    return 1;
}
