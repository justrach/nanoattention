// Metal 4 (MSL 4.0 / Apple10 NAX MPP) Karstadt-Schwartz Alternative-Basis Strassen
// (<2,2,2;7> 1-level & <4,4,4;49> 2-level) + Diff4Diff INT8 NAX kernels for Ideogram 4.6 DiT.
// Concatenated after kernels_m4.metal by gpu.zig.
// Reuses IdParams, ID_GEMM_*, id_bf16_to_f32, id_f32_to_bf16, id_e4m3_to_f32, id_m4_u64,
// id_m4_pack_bf16_pair, id_m4_silu, id_m4_swizzle_mn, and mpp::tensor_ops::* without redeclaring them.

#if __METAL_VERSION__ >= 400

constant uint ID_KS_M_F32 = 256u;

static inline void id_m4_ks_unpack8(uint4 v, thread float out[8]) {
    out[0] = id_bf16_to_f32(ushort(v.x & 0xFFFFu));
    out[1] = id_bf16_to_f32(ushort(v.x >> 16u));
    out[2] = id_bf16_to_f32(ushort(v.y & 0xFFFFu));
    out[3] = id_bf16_to_f32(ushort(v.y >> 16u));
    out[4] = id_bf16_to_f32(ushort(v.z & 0xFFFFu));
    out[5] = id_bf16_to_f32(ushort(v.z >> 16u));
    out[6] = id_bf16_to_f32(ushort(v.w & 0xFFFFu));
    out[7] = id_bf16_to_f32(ushort(v.w >> 16u));
}

static inline uint4 id_m4_ks_pack8(const thread float in[8]) {
    return uint4(
        id_m4_pack_bf16_pair(id_f32_to_bf16(in[0]), id_f32_to_bf16(in[1])),
        id_m4_pack_bf16_pair(id_f32_to_bf16(in[2]), id_f32_to_bf16(in[3])),
        id_m4_pack_bf16_pair(id_f32_to_bf16(in[4]), id_f32_to_bf16(in[5])),
        id_m4_pack_bf16_pair(id_f32_to_bf16(in[6]), id_f32_to_bf16(in[7])));
}

static inline float4 id_m4_ks_unpack4(uint2 v) {
    return float4(
        id_bf16_to_f32(ushort(v.x & 0xFFFFu)),
        id_bf16_to_f32(ushort(v.x >> 16u)),
        id_bf16_to_f32(ushort(v.y & 0xFFFFu)),
        id_bf16_to_f32(ushort(v.y >> 16u)));
}

static inline uint2 id_m4_ks_pack4(float4 v) {
    return uint2(
        id_m4_pack_bf16_pair(id_f32_to_bf16(v.x), id_f32_to_bf16(v.y)),
        id_m4_pack_bf16_pair(id_f32_to_bf16(v.z), id_f32_to_bf16(v.w)));
}

static inline uint id_m4_ks_pack_i8_4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return uint(uchar(a)) |
           (uint(uchar(b)) << 8u) |
           (uint(uchar(c)) << 16u) |
           (uint(uchar(d)) << 24u);
}

static inline int8_t id_m4_ks_quant_i8(float v, float inv_sc) {
    if (inv_sc == 0.0f || !isfinite(v)) return int8_t(0);
    return int8_t(int(clamp(rint(v * inv_sc), -127.0f, 127.0f)));
}

static inline float id_m4_ks_tg_max_256(float v, uint tid, threadgroup float *smem) {
    float s = simd_max(v);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 8u) ? smem[lane] : 0.0f;
        float m = simd_max(x);
        if (lane == 0u) smem[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

static inline float id_m4_ks_apply_epilogue(
    float v,
    device ushort *dst_u16,
    device float *dst_f32,
    ulong out_idx,
    bool out_bf16,
    bool add_dst,
    bool swiglu_dst)
{
    if (add_dst) {
        const float d = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        return v + d;
    }
    if (swiglu_dst) {
        const float g = out_bf16 ? id_bf16_to_f32(dst_u16[out_idx]) : dst_f32[out_idx];
        return id_m4_silu(g) * v;
    }
    return v;
}

// ============================================================================
// 1. KS-1 Load-Time Weight Packing (FP8+scale -> BF16 phi_W(W) or 7-block W7)
//    Bakes per-row w_scale[n] into every weight BEFORE forming quadrant sums!
//    0=w_fp8 ([N, K] u8), 1=w_scale ([N] f32), 2=dst_bf16 (4 or 7 x [N/2, K/2] bf16), 8=IdParams
//    a_off=w_off, b_off=scale_off, c_off=dst_off, m=N (even), n=K (even)
//    flags: bit 0 = materialize_7 (0 => 4-block W_tilde, 1 => 7-block W7)
//    Grid: ((((N/2) * ((K/2 + 7)/8)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks_pack_w_fp8_to_bf16(
    const device uchar *w_fp8_buf [[buffer(0)]],
    const device uchar *w_scale_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n2 = p.m >> 1u;
    const uint k2 = p.n >> 1u;
    if (n2 == 0u || k2 == 0u) return;
    const uint cols8 = (k2 + 7u) >> 3u;
    const ulong total = ulong(n2) * ulong(cols8);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols8));
    const uint c8 = uint(ulong(gid) % ulong(cols8));
    const uint c0 = c8 << 3u;
    const bool mat7 = (p.flags & 1u) != 0u;

    const device uchar *w_base = w_fp8_buf + p.a_off;
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.b_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.c_off);

    const float s0 = w_scale[r];
    const float s1 = w_scale[r + n2];
    const ulong row0 = ulong(r) * ulong(p.n);
    const ulong row1 = ulong(r + n2) * ulong(p.n);
    const ulong blk_elems = ulong(n2) * ulong(k2);
    const ulong out_off = ulong(r) * ulong(k2) + ulong(c0);

    const bool vec_ok =
        (c0 + 8u <= k2) &&
        ((k2 & 7u) == 0u) &&
        ((ulong(w_base) & 7ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    float w00[8], w01[8], w10[8], w11[8];
    if (vec_ok) {
        const uint2 b00 = *reinterpret_cast<const device uint2 *>(w_base + row0 + ulong(c0));
        const uint2 b01 = *reinterpret_cast<const device uint2 *>(w_base + row0 + ulong(k2 + c0));
        const uint2 b10 = *reinterpret_cast<const device uint2 *>(w_base + row1 + ulong(c0));
        const uint2 b11 = *reinterpret_cast<const device uint2 *>(w_base + row1 + ulong(k2 + c0));

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint sh = j * 8u;
            w00[j]      = id_e4m3_to_f32(uchar((b00.x >> sh) & 0xFFu)) * s0;
            w00[j + 4u] = id_e4m3_to_f32(uchar((b00.y >> sh) & 0xFFu)) * s0;
            w01[j]      = id_e4m3_to_f32(uchar((b01.x >> sh) & 0xFFu)) * s0;
            w01[j + 4u] = id_e4m3_to_f32(uchar((b01.y >> sh) & 0xFFu)) * s0;
            w10[j]      = id_e4m3_to_f32(uchar((b10.x >> sh) & 0xFFu)) * s1;
            w10[j + 4u] = id_e4m3_to_f32(uchar((b10.y >> sh) & 0xFFu)) * s1;
            w11[j]      = id_e4m3_to_f32(uchar((b11.x >> sh) & 0xFFu)) * s1;
            w11[j + 4u] = id_e4m3_to_f32(uchar((b11.y >> sh) & 0xFFu)) * s1;
        }

        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong blk_v = blk_elems >> 3u;
        const ulong out_v = out_off >> 3u;

        float wt2[8], wt3[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            wt2[j] = w10[j] - w11[j];
            wt3[j] = w01[j] - w00[j];
        }
        if (!mat7) {
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(w00);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(w11);
            dst_v[2ul * blk_v + out_v] = id_m4_ks_pack8(wt2);
            dst_v[3ul * blk_v + out_v] = id_m4_ks_pack8(wt3);
        } else {
            float u2[8], u5[8], u6[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                u2[j] = w00[j] + w11[j];
                u5[j] = w00[j] + w10[j];
                u6[j] = w01[j] + w11[j];
            }
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(u2);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(w00);
            dst_v[2ul * blk_v + out_v] = id_m4_ks_pack8(wt2);
            dst_v[3ul * blk_v + out_v] = id_m4_ks_pack8(wt3);
            dst_v[4ul * blk_v + out_v] = id_m4_ks_pack8(w11);
            dst_v[5ul * blk_v + out_v] = id_m4_ks_pack8(u5);
            dst_v[6ul * blk_v + out_v] = id_m4_ks_pack8(u6);
        }
        return;
    }

    for (uint j = 0u; j < 8u && (c0 + j) < k2; ++j) {
        const ulong c = ulong(c0 + j);
        const float a00 = id_e4m3_to_f32(w_base[row0 + c]) * s0;
        const float a01 = id_e4m3_to_f32(w_base[row0 + ulong(k2) + c]) * s0;
        const float a10 = id_e4m3_to_f32(w_base[row1 + c]) * s1;
        const float a11 = id_e4m3_to_f32(w_base[row1 + ulong(k2) + c]) * s1;
        const ulong idx = out_off + ulong(j);
        if (!mat7) {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(a00);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(a11);
            dst_u16[2ul * blk_elems + idx] = id_f32_to_bf16(a10 - a11);
            dst_u16[3ul * blk_elems + idx] = id_f32_to_bf16(a01 - a00);
        } else {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(a00 + a11);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(a00);
            dst_u16[2ul * blk_elems + idx] = id_f32_to_bf16(a10 - a11);
            dst_u16[3ul * blk_elems + idx] = id_f32_to_bf16(a01 - a00);
            dst_u16[4ul * blk_elems + idx] = id_f32_to_bf16(a11);
            dst_u16[5ul * blk_elems + idx] = id_f32_to_bf16(a00 + a10);
            dst_u16[6ul * blk_elems + idx] = id_f32_to_bf16(a01 + a11);
        }
    }
}

// ============================================================================
// 2. KS-1 Load-Time Weight Packing (BF16 + optional per-row scale -> BF16 phi_W or W7)
//    0=w_bf16 ([N, K] u16), 1=w_scale ([N] f32, optional via flags & 2), 2=dst_bf16, 8=IdParams
//    flags: bit 0 = materialize_7, bit 1 = has_scale
// ============================================================================
kernel void id_m4_ks_pack_w_bf16(
    const device uchar *w_bf16_buf [[buffer(0)]],
    const device uchar *w_scale_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n2 = p.m >> 1u;
    const uint k2 = p.n >> 1u;
    if (n2 == 0u || k2 == 0u) return;
    const uint cols8 = (k2 + 7u) >> 3u;
    const ulong total = ulong(n2) * ulong(cols8);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols8));
    const uint c8 = uint(ulong(gid) % ulong(cols8));
    const uint c0 = c8 << 3u;
    const bool mat7 = (p.flags & 1u) != 0u;
    const bool has_scale = (p.flags & 2u) != 0u;

    const device ushort *w_u16 = reinterpret_cast<const device ushort *>(w_bf16_buf + p.a_off);
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.b_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.c_off);

    const float s0 = has_scale ? w_scale[r] : 1.0f;
    const float s1 = has_scale ? w_scale[r + n2] : 1.0f;
    const ulong row0 = ulong(r) * ulong(p.n);
    const ulong row1 = ulong(r + n2) * ulong(p.n);
    const ulong blk_elems = ulong(n2) * ulong(k2);
    const ulong out_off = ulong(r) * ulong(k2) + ulong(c0);

    const bool vec_ok =
        (c0 + 8u <= k2) &&
        ((k2 & 7u) == 0u) &&
        ((ulong(w_u16) & 15ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    if (vec_ok) {
        const device uint4 *w_v = reinterpret_cast<const device uint4 *>(w_u16);
        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong row0_v = row0 >> 3u;
        const ulong row1_v = row1 >> 3u;
        const ulong k2_v = ulong(k2) >> 3u;
        const ulong c_v = ulong(c8);
        const ulong blk_v = blk_elems >> 3u;
        const ulong out_v = out_off >> 3u;

        float w00[8], w01[8], w10[8], w11[8];
        id_m4_ks_unpack8(w_v[row0_v + c_v], w00);
        id_m4_ks_unpack8(w_v[row0_v + k2_v + c_v], w01);
        id_m4_ks_unpack8(w_v[row1_v + c_v], w10);
        id_m4_ks_unpack8(w_v[row1_v + k2_v + c_v], w11);

        if (has_scale) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                w00[j] *= s0;
                w01[j] *= s0;
                w10[j] *= s1;
                w11[j] *= s1;
            }
        }

        float wt2[8], wt3[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            wt2[j] = w10[j] - w11[j];
            wt3[j] = w01[j] - w00[j];
        }
        if (!mat7) {
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(w00);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(w11);
            dst_v[2ul * blk_v + out_v] = id_m4_ks_pack8(wt2);
            dst_v[3ul * blk_v + out_v] = id_m4_ks_pack8(wt3);
        } else {
            float u2[8], u5[8], u6[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                u2[j] = w00[j] + w11[j];
                u5[j] = w00[j] + w10[j];
                u6[j] = w01[j] + w11[j];
            }
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(u2);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(w00);
            dst_v[2ul * blk_v + out_v] = id_m4_ks_pack8(wt2);
            dst_v[3ul * blk_v + out_v] = id_m4_ks_pack8(wt3);
            dst_v[4ul * blk_v + out_v] = id_m4_ks_pack8(w11);
            dst_v[5ul * blk_v + out_v] = id_m4_ks_pack8(u5);
            dst_v[6ul * blk_v + out_v] = id_m4_ks_pack8(u6);
        }
        return;
    }

    for (uint j = 0u; j < 8u && (c0 + j) < k2; ++j) {
        const ulong c = ulong(c0 + j);
        const float a00 = id_bf16_to_f32(w_u16[row0 + c]) * s0;
        const float a01 = id_bf16_to_f32(w_u16[row0 + ulong(k2) + c]) * s0;
        const float a10 = id_bf16_to_f32(w_u16[row1 + c]) * s1;
        const float a11 = id_bf16_to_f32(w_u16[row1 + ulong(k2) + c]) * s1;
        const ulong idx = out_off + ulong(j);
        if (!mat7) {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(a00);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(a11);
            dst_u16[2ul * blk_elems + idx] = id_f32_to_bf16(a10 - a11);
            dst_u16[3ul * blk_elems + idx] = id_f32_to_bf16(a01 - a00);
        } else {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(a00 + a11);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(a00);
            dst_u16[2ul * blk_elems + idx] = id_f32_to_bf16(a10 - a11);
            dst_u16[3ul * blk_elems + idx] = id_f32_to_bf16(a01 - a00);
            dst_u16[4ul * blk_elems + idx] = id_f32_to_bf16(a11);
            dst_u16[5ul * blk_elems + idx] = id_f32_to_bf16(a00 + a10);
            dst_u16[6ul * blk_elems + idx] = id_f32_to_bf16(a01 + a11);
        }
    }
}

// ============================================================================
// 3. KS-1 Runtime Fused Pre-A Transform (Single Pass, Shared across w1 & w3!)
//    Reads X[M, K] BF16 once and writes either:
//      flags & 1 == 0 (fast 5-sum mode): 5 blocks [X00+X11, X10+X11, X00+X01, X10-X00, X01-X11]
//        (A2=X00 and A3=X11 are read directly from X with stride x_stride — zero copy!)
//      flags & 1 != 0 (full 7-block mode): 7 blocks [X00+X11, X10+X11, X00, X11, X00+X01, X10-X00, X01-X11]
//    0=x_bf16, 1=dst_a_bf16, 8=IdParams
//    a_off=x_off, b_off=dst_a_off, m=M (even), n=K (even), extra0=x_stride (0=>K)
//    Grid: ((((M/2) * ((K/2 + 7)/8)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks_pre_a(
    const device uchar *x_buf [[buffer(0)]],
    device uchar *dst_a_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint m2 = p.m >> 1u;
    const uint k2 = p.n >> 1u;
    if (m2 == 0u || k2 == 0u) return;
    const uint cols8 = (k2 + 7u) >> 3u;
    const ulong total = ulong(m2) * ulong(cols8);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols8));
    const uint c8 = uint(ulong(gid) % ulong(cols8));
    const uint c0 = c8 << 3u;
    const uint x_stride = p.extra0 ? p.extra0 : p.n;
    const bool write7 = (p.flags & 1u) != 0u;

    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_a_buf + p.b_off);

    const ulong row0 = ulong(r) * ulong(x_stride);
    const ulong row1 = ulong(r + m2) * ulong(x_stride);
    const ulong blk_elems = ulong(m2) * ulong(k2);
    const ulong out_off = ulong(r) * ulong(k2) + ulong(c0);

    const bool vec_ok =
        (c0 + 8u <= k2) &&
        ((k2 & 7u) == 0u) &&
        ((x_stride & 7u) == 0u) &&
        ((ulong(x_u16) & 15ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    if (vec_ok) {
        const device uint4 *x_v = reinterpret_cast<const device uint4 *>(x_u16);
        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong row0_v = row0 >> 3u;
        const ulong row1_v = row1 >> 3u;
        const ulong k2_v = ulong(k2) >> 3u;
        const ulong c_v = ulong(c8);
        const ulong blk_v = blk_elems >> 3u;
        const ulong out_v = out_off >> 3u;

        float x00[8], x01[8], x10[8], x11[8];
        const uint4 v00 = x_v[row0_v + c_v];
        const uint4 v01 = x_v[row0_v + k2_v + c_v];
        const uint4 v10 = x_v[row1_v + c_v];
        const uint4 v11 = x_v[row1_v + k2_v + c_v];
        id_m4_ks_unpack8(v00, x00);
        id_m4_ks_unpack8(v01, x01);
        id_m4_ks_unpack8(v10, x10);
        id_m4_ks_unpack8(v11, x11);

        float a0[8], a1[8], a4[8], a5[8], a6[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            a0[j] = x00[j] + x11[j];
            a1[j] = x10[j] + x11[j];
            a4[j] = x00[j] + x01[j];
            a5[j] = x10[j] - x00[j];
            a6[j] = x01[j] - x11[j];
        }
        if (!write7) {
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(a0);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(a1);
            dst_v[2ul * blk_v + out_v] = id_m4_ks_pack8(a4);
            dst_v[3ul * blk_v + out_v] = id_m4_ks_pack8(a5);
            dst_v[4ul * blk_v + out_v] = id_m4_ks_pack8(a6);
        } else {
            dst_v[0ul * blk_v + out_v] = id_m4_ks_pack8(a0);
            dst_v[1ul * blk_v + out_v] = id_m4_ks_pack8(a1);
            dst_v[2ul * blk_v + out_v] = v00;
            dst_v[3ul * blk_v + out_v] = v11;
            dst_v[4ul * blk_v + out_v] = id_m4_ks_pack8(a4);
            dst_v[5ul * blk_v + out_v] = id_m4_ks_pack8(a5);
            dst_v[6ul * blk_v + out_v] = id_m4_ks_pack8(a6);
        }
        return;
    }

    for (uint j = 0u; j < 8u && (c0 + j) < k2; ++j) {
        const ulong c = ulong(c0 + j);
        const ushort u00 = x_u16[row0 + c];
        const ushort u01 = x_u16[row0 + ulong(k2) + c];
        const ushort u10 = x_u16[row1 + c];
        const ushort u11 = x_u16[row1 + ulong(k2) + c];
        const float f00 = id_bf16_to_f32(u00);
        const float f01 = id_bf16_to_f32(u01);
        const float f10 = id_bf16_to_f32(u10);
        const float f11 = id_bf16_to_f32(u11);
        const ulong idx = out_off + ulong(j);
        if (!write7) {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(f00 + f11);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(f10 + f11);
            dst_u16[2ul * blk_elems + idx] = id_f32_to_bf16(f00 + f01);
            dst_u16[3ul * blk_elems + idx] = id_f32_to_bf16(f10 - f00);
            dst_u16[4ul * blk_elems + idx] = id_f32_to_bf16(f01 - f11);
        } else {
            dst_u16[0ul * blk_elems + idx] = id_f32_to_bf16(f00 + f11);
            dst_u16[1ul * blk_elems + idx] = id_f32_to_bf16(f10 + f11);
            dst_u16[2ul * blk_elems + idx] = u00;
            dst_u16[3ul * blk_elems + idx] = u11;
            dst_u16[4ul * blk_elems + idx] = id_f32_to_bf16(f00 + f01);
            dst_u16[5ul * blk_elems + idx] = id_f32_to_bf16(f10 - f00);
            dst_u16[6ul * blk_elems + idx] = id_f32_to_bf16(f01 - f11);
        }
    }
}

// ============================================================================
// 4. KS-1 Runtime 3-Sum Weight Materializer (for 1.00x-RAM ks1 mode)
//    Reads W_tilde[0..3] = [W00, W11, W10-W11, W01-W00] and writes 3 sums into scratch:
//      dst[0] = u2 = wt0 + wt1 (= W00 + W11)
//      dst[1] = u5 = u2 + wt2  (= W00 + W10)
//      dst[2] = u6 = u2 + wt3  (= W01 + W11)
//    0=w_tilde (4 * m * n bf16), 1=dst_b3 (3 * m * n bf16), 8=IdParams
//    a_off=w_tilde_off, b_off=dst_b3_off, m=N/2, n=K/2
//    Grid: ((((m * n + 7)/8) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks_pre_b_3sums(
    const device uchar *w_tilde_buf [[buffer(0)]],
    device uchar *dst_b3_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong blk_elems = ulong(p.m) * ulong(p.n);
    const ulong idx0 = ulong(gid) * 8ul;
    if (idx0 >= blk_elems) return;

    const device ushort *wt_u16 = reinterpret_cast<const device ushort *>(w_tilde_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_b3_buf + p.b_off);

    const bool vec_ok =
        (idx0 + 8ul <= blk_elems) &&
        ((blk_elems & 7ul) == 0ul) &&
        ((ulong(wt_u16) & 15ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    if (vec_ok) {
        const device uint4 *wt_v = reinterpret_cast<const device uint4 *>(wt_u16);
        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong blk_v = blk_elems >> 3u;
        const ulong g = ulong(gid);

        float t0[8], t1[8], t2[8], t3[8];
        id_m4_ks_unpack8(wt_v[0ul * blk_v + g], t0);
        id_m4_ks_unpack8(wt_v[1ul * blk_v + g], t1);
        id_m4_ks_unpack8(wt_v[2ul * blk_v + g], t2);
        id_m4_ks_unpack8(wt_v[3ul * blk_v + g], t3);

        float u2[8], u5[8], u6[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float s = t0[j] + t1[j];
            u2[j] = s;
            u5[j] = s + t2[j];
            u6[j] = s + t3[j];
        }
        dst_v[0ul * blk_v + g] = id_m4_ks_pack8(u2);
        dst_v[1ul * blk_v + g] = id_m4_ks_pack8(u5);
        dst_v[2ul * blk_v + g] = id_m4_ks_pack8(u6);
        return;
    }

    for (ulong j = 0ul; j < 8ul && (idx0 + j) < blk_elems; ++j) {
        const ulong i = idx0 + j;
        const float f0 = id_bf16_to_f32(wt_u16[0ul * blk_elems + i]);
        const float f1 = id_bf16_to_f32(wt_u16[1ul * blk_elems + i]);
        const float f2 = id_bf16_to_f32(wt_u16[2ul * blk_elems + i]);
        const float f3 = id_bf16_to_f32(wt_u16[3ul * blk_elems + i]);
        const float u2 = f0 + f1;
        dst_u16[0ul * blk_elems + i] = id_f32_to_bf16(u2);
        dst_u16[1ul * blk_elems + i] = id_f32_to_bf16(u2 + f2);
        dst_u16[2ul * blk_elems + i] = id_f32_to_bf16(u2 + f3);
    }
}

// ============================================================================
// 5. KS-1 Runtime Fused Post-C Combine + psi_C^{-1} + Optional SwiGLU / AddDst
//    Reads M_0..M_6 ([M/2, N/2] BF16 or F32), applies 6 KS inner adds + 2 psi_C^{-1} adds
//    in FP32 registers, and writes C[M, N] (BF16 or F32).
//    0=m_buf (7 blocks), 1=dst_buf ([M, N]), 8=IdParams
//    a_off=m_off, b_off=dst_off, m=M (even), n=N (even), extra0=dst_stride (0=>N)
//    flags: ID_GEMM_ADD_DST, ID_GEMM_OUT_BF16, ID_GEMM_SWIGLU_DST, ID_KS_M_F32
//    Grid: ((((M/2) * ((N/2 + 7)/8)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks_post_c(
    const device uchar *m_buf [[buffer(0)]],
    device uchar *dst_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint m2 = p.m >> 1u;
    const uint n2 = p.n >> 1u;
    if (m2 == 0u || n2 == 0u) return;
    const uint cols8 = (n2 + 7u) >> 3u;
    const ulong total = ulong(m2) * ulong(cols8);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols8));
    const uint c8 = uint(ulong(gid) % ulong(cols8));
    const uint c0 = c8 << 3u;
    const uint dst_stride = p.extra0 ? p.extra0 : p.n;

    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    const bool m_f32 = (p.flags & ID_KS_M_F32) != 0u;

    const device ushort *m_u16 = reinterpret_cast<const device ushort *>(m_buf + p.a_off);
    const device float *m_fp = reinterpret_cast<const device float *>(m_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.b_off);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_buf + p.b_off);

    const ulong blk_elems = ulong(m2) * ulong(n2);
    const ulong in_off = ulong(r) * ulong(n2) + ulong(c0);
    const ulong row0 = ulong(r) * ulong(dst_stride);
    const ulong row1 = ulong(r + m2) * ulong(dst_stride);

    const bool vec_ok =
        out_bf16 && !m_f32 &&
        (c0 + 8u <= n2) &&
        ((n2 & 7u) == 0u) &&
        ((dst_stride & 7u) == 0u) &&
        ((ulong(m_u16) & 15ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    if (vec_ok) {
        const device uint4 *m_v = reinterpret_cast<const device uint4 *>(m_u16);
        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong blk_v = blk_elems >> 3u;
        const ulong in_v = in_off >> 3u;
        const ulong r0_v = row0 >> 3u;
        const ulong r1_v = row1 >> 3u;
        const ulong n2_v = ulong(n2) >> 3u;
        const ulong c_v = ulong(c8);

        float v0[8], v1[8], v2[8], v3[8], v4[8], v5[8], v6[8];
        id_m4_ks_unpack8(m_v[0ul * blk_v + in_v], v0);
        id_m4_ks_unpack8(m_v[1ul * blk_v + in_v], v1);
        id_m4_ks_unpack8(m_v[2ul * blk_v + in_v], v2);
        id_m4_ks_unpack8(m_v[3ul * blk_v + in_v], v3);
        id_m4_ks_unpack8(m_v[4ul * blk_v + in_v], v4);
        id_m4_ks_unpack8(m_v[5ul * blk_v + in_v], v5);
        id_m4_ks_unpack8(m_v[6ul * blk_v + in_v], v6);

        float c00[8], c01[8], c10[8], c11[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float ct1 = v2[j] + v4[j];
            const float ct2 = v1[j] + v3[j];
            const float s2 = (v0[j] + v2[j]) + v3[j];
            c00[j] = (s2 + v6[j]) - ct1;
            c01[j] = ct1;
            c10[j] = ct2;
            c11[j] = (s2 + v5[j]) - ct2;
        }

        const ulong o00 = r0_v + c_v;
        const ulong o01 = r0_v + n2_v + c_v;
        const ulong o10 = r1_v + c_v;
        const ulong o11 = r1_v + n2_v + c_v;

        if (swiglu_dst) {
            float g00[8], g01[8], g10[8], g11[8];
            id_m4_ks_unpack8(dst_v[o00], g00);
            id_m4_ks_unpack8(dst_v[o01], g01);
            id_m4_ks_unpack8(dst_v[o10], g10);
            id_m4_ks_unpack8(dst_v[o11], g11);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                c00[j] = id_m4_silu(g00[j]) * c00[j];
                c01[j] = id_m4_silu(g01[j]) * c01[j];
                c10[j] = id_m4_silu(g10[j]) * c10[j];
                c11[j] = id_m4_silu(g11[j]) * c11[j];
            }
        } else if (add_dst) {
            float d00[8], d01[8], d10[8], d11[8];
            id_m4_ks_unpack8(dst_v[o00], d00);
            id_m4_ks_unpack8(dst_v[o01], d01);
            id_m4_ks_unpack8(dst_v[o10], d10);
            id_m4_ks_unpack8(dst_v[o11], d11);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                c00[j] += d00[j];
                c01[j] += d01[j];
                c10[j] += d10[j];
                c11[j] += d11[j];
            }
        }

        dst_v[o00] = id_m4_ks_pack8(c00);
        dst_v[o01] = id_m4_ks_pack8(c01);
        dst_v[o10] = id_m4_ks_pack8(c10);
        dst_v[o11] = id_m4_ks_pack8(c11);
        return;
    }

    for (uint j = 0u; j < 8u && (c0 + j) < n2; ++j) {
        const ulong idx = in_off + ulong(j);
        const float v0 = m_f32 ? m_fp[0ul * blk_elems + idx] : id_bf16_to_f32(m_u16[0ul * blk_elems + idx]);
        const float v1 = m_f32 ? m_fp[1ul * blk_elems + idx] : id_bf16_to_f32(m_u16[1ul * blk_elems + idx]);
        const float v2 = m_f32 ? m_fp[2ul * blk_elems + idx] : id_bf16_to_f32(m_u16[2ul * blk_elems + idx]);
        const float v3 = m_f32 ? m_fp[3ul * blk_elems + idx] : id_bf16_to_f32(m_u16[3ul * blk_elems + idx]);
        const float v4 = m_f32 ? m_fp[4ul * blk_elems + idx] : id_bf16_to_f32(m_u16[4ul * blk_elems + idx]);
        const float v5 = m_f32 ? m_fp[5ul * blk_elems + idx] : id_bf16_to_f32(m_u16[5ul * blk_elems + idx]);
        const float v6 = m_f32 ? m_fp[6ul * blk_elems + idx] : id_bf16_to_f32(m_u16[6ul * blk_elems + idx]);

        const float ct1 = v2 + v4;
        const float ct2 = v1 + v3;
        const float s2 = (v0 + v2) + v3;
        const ulong c = ulong(c0 + j);
        const ulong o00 = row0 + c;
        const ulong o01 = row0 + ulong(n2) + c;
        const ulong o10 = row1 + c;
        const ulong o11 = row1 + ulong(n2) + c;

        const float r00 = id_m4_ks_apply_epilogue((s2 + v6) - ct1, dst_u16, dst_f32, o00, out_bf16, add_dst, swiglu_dst);
        const float r01 = id_m4_ks_apply_epilogue(ct1,             dst_u16, dst_f32, o01, out_bf16, add_dst, swiglu_dst);
        const float r10 = id_m4_ks_apply_epilogue(ct2,             dst_u16, dst_f32, o10, out_bf16, add_dst, swiglu_dst);
        const float r11 = id_m4_ks_apply_epilogue((s2 + v5) - ct2, dst_u16, dst_f32, o11, out_bf16, add_dst, swiglu_dst);

        if (out_bf16) {
            dst_u16[o00] = id_f32_to_bf16(r00);
            dst_u16[o01] = id_f32_to_bf16(r01);
            dst_u16[o10] = id_f32_to_bf16(r10);
            dst_u16[o11] = id_f32_to_bf16(r11);
        } else {
            dst_f32[o00] = r00;
            dst_f32[o01] = r01;
            dst_f32[o10] = r10;
            dst_f32[o11] = r11;
        }
    }
}

// ============================================================================
// 6. KS-2 (<4,4,4;49>) Load-Time Weight Packing (FP8+scale -> 49 x [N/4, K/4] BF16)
//    Bakes per-row w_scale[n] into every weight BEFORE forming 2-level sums in FP32!
//    0=w_fp8 ([N, K] u8), 1=w_scale ([N] f32), 2=dst_w49 (49 * [N/4, K/4] bf16), 8=IdParams
//    a_off=w_off, b_off=scale_off, c_off=dst_off, m=N (div by 4), n=K (div by 4)
//    Grid: ((((N/4) * ((K/4 + 3)/4)) + 255)/256) * 256, tg 256
// ============================================================================
static inline void id_m4_ks2_emit_w49_vec4(
    const thread float4 q[4][4],
    device uint2 *dst_v,
    ulong blk_v,
    ulong out_v)
{
    // Inner phi_W on each of the 4 outer 2x2 quadrants:
    //   P[0]=q00, P[1]=q11, P[2]=q10-q11, P[3]=q01-q00
    float4 P[4][4];
    #pragma unroll
    for (uint or_ = 0u; or_ < 2u; ++or_) {
        #pragma unroll
        for (uint oc = 0u; oc < 2u; ++oc) {
            const uint oq = (or_ << 1u) | oc;
            const float4 a00 = q[or_ * 2u + 0u][oc * 2u + 0u];
            const float4 a01 = q[or_ * 2u + 0u][oc * 2u + 1u];
            const float4 a10 = q[or_ * 2u + 1u][oc * 2u + 0u];
            const float4 a11 = q[or_ * 2u + 1u][oc * 2u + 1u];
            P[oq][0] = a00;
            P[oq][1] = a11;
            P[oq][2] = a10 - a11;
            P[oq][3] = a01 - a00;
        }
    }

    // Outer phi_W: W_hat = [P00, P11, P10 - P11, P01 - P00]
    float4 wh[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        wh[0][i] = P[0][i];
        wh[1][i] = P[3][i];
        wh[2][i] = P[2][i] - P[3][i];
        wh[3][i] = P[1][i] - P[0][i];
    }

    // Stream 7 outer x 7 inner = 49 operands
    for (uint o = 0u; o < 7u; ++o) {
        float4 wt[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float4 u2_o = wh[0][i] + wh[1][i];
            if (o == 0u)      wt[i] = u2_o;
            else if (o == 1u) wt[i] = wh[0][i];
            else if (o == 2u) wt[i] = wh[2][i];
            else if (o == 3u) wt[i] = wh[3][i];
            else if (o == 4u) wt[i] = wh[1][i];
            else if (o == 5u) wt[i] = u2_o + wh[2][i];
            else              wt[i] = u2_o + wh[3][i];
        }
        const float4 iu2 = wt[0] + wt[1];
        const ulong base_blk = ulong(o) * 7ul;
        dst_v[(base_blk + 0ul) * blk_v + out_v] = id_m4_ks_pack4(iu2);
        dst_v[(base_blk + 1ul) * blk_v + out_v] = id_m4_ks_pack4(wt[0]);
        dst_v[(base_blk + 2ul) * blk_v + out_v] = id_m4_ks_pack4(wt[2]);
        dst_v[(base_blk + 3ul) * blk_v + out_v] = id_m4_ks_pack4(wt[3]);
        dst_v[(base_blk + 4ul) * blk_v + out_v] = id_m4_ks_pack4(wt[1]);
        dst_v[(base_blk + 5ul) * blk_v + out_v] = id_m4_ks_pack4(iu2 + wt[2]);
        dst_v[(base_blk + 6ul) * blk_v + out_v] = id_m4_ks_pack4(iu2 + wt[3]);
    }
}

static inline void id_m4_ks2_emit_w49_scalar(
    const thread float q[4][4],
    device ushort *dst_u16,
    ulong blk_elems,
    ulong out_off)
{
    float P[4][4];
    #pragma unroll
    for (uint or_ = 0u; or_ < 2u; ++or_) {
        #pragma unroll
        for (uint oc = 0u; oc < 2u; ++oc) {
            const uint oq = (or_ << 1u) | oc;
            const float a00 = q[or_ * 2u + 0u][oc * 2u + 0u];
            const float a01 = q[or_ * 2u + 0u][oc * 2u + 1u];
            const float a10 = q[or_ * 2u + 1u][oc * 2u + 0u];
            const float a11 = q[or_ * 2u + 1u][oc * 2u + 1u];
            P[oq][0] = a00;
            P[oq][1] = a11;
            P[oq][2] = a10 - a11;
            P[oq][3] = a01 - a00;
        }
    }
    float wh[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        wh[0][i] = P[0][i];
        wh[1][i] = P[3][i];
        wh[2][i] = P[2][i] - P[3][i];
        wh[3][i] = P[1][i] - P[0][i];
    }
    for (uint o = 0u; o < 7u; ++o) {
        float wt[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float u2_o = wh[0][i] + wh[1][i];
            if (o == 0u)      wt[i] = u2_o;
            else if (o == 1u) wt[i] = wh[0][i];
            else if (o == 2u) wt[i] = wh[2][i];
            else if (o == 3u) wt[i] = wh[3][i];
            else if (o == 4u) wt[i] = wh[1][i];
            else if (o == 5u) wt[i] = u2_o + wh[2][i];
            else              wt[i] = u2_o + wh[3][i];
        }
        const float iu2 = wt[0] + wt[1];
        const ulong base_blk = ulong(o) * 7ul;
        dst_u16[(base_blk + 0ul) * blk_elems + out_off] = id_f32_to_bf16(iu2);
        dst_u16[(base_blk + 1ul) * blk_elems + out_off] = id_f32_to_bf16(wt[0]);
        dst_u16[(base_blk + 2ul) * blk_elems + out_off] = id_f32_to_bf16(wt[2]);
        dst_u16[(base_blk + 3ul) * blk_elems + out_off] = id_f32_to_bf16(wt[3]);
        dst_u16[(base_blk + 4ul) * blk_elems + out_off] = id_f32_to_bf16(wt[1]);
        dst_u16[(base_blk + 5ul) * blk_elems + out_off] = id_f32_to_bf16(iu2 + wt[2]);
        dst_u16[(base_blk + 6ul) * blk_elems + out_off] = id_f32_to_bf16(iu2 + wt[3]);
    }
}

kernel void id_m4_ks2_pack_w_fp8_to_bf16(
    const device uchar *w_fp8_buf [[buffer(0)]],
    const device uchar *w_scale_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n4 = p.m >> 2u;
    const uint k4 = p.n >> 2u;
    if (n4 == 0u || k4 == 0u) return;
    const uint cols4 = (k4 + 3u) >> 2u;
    const ulong total = ulong(n4) * ulong(cols4);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols4));
    const uint c4 = uint(ulong(gid) % ulong(cols4));
    const uint c0 = c4 << 2u;

    const device uchar *w_base = w_fp8_buf + p.a_off;
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.b_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.c_off);

    const ulong blk_elems = ulong(n4) * ulong(k4);
    const ulong out_off = ulong(r) * ulong(k4) + ulong(c0);

    const bool vec_ok =
        (c0 + 4u <= k4) &&
        ((k4 & 3u) == 0u) &&
        ((ulong(w_base) & 3ul) == 0ul) &&
        ((ulong(dst_u16) & 7ul) == 0ul);

    if (vec_ok) {
        float4 q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint gr = rr * n4 + r;
            const float sc = w_scale[gr];
            const ulong row_off = ulong(gr) * ulong(p.n);
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                const uint w4 = *reinterpret_cast<const device uint *>(
                    w_base + row_off + ulong(cc * k4 + c0));
                q[rr][cc] = float4(
                    id_e4m3_to_f32(uchar(w4 & 0xFFu)),
                    id_e4m3_to_f32(uchar((w4 >> 8u) & 0xFFu)),
                    id_e4m3_to_f32(uchar((w4 >> 16u) & 0xFFu)),
                    id_e4m3_to_f32(uchar(w4 >> 24u))) * sc;
            }
        }
        id_m4_ks2_emit_w49_vec4(
            q,
            reinterpret_cast<device uint2 *>(dst_u16),
            blk_elems >> 2u,
            out_off >> 2u);
        return;
    }

    for (uint j = 0u; j < 4u && (c0 + j) < k4; ++j) {
        float q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint gr = rr * n4 + r;
            const float sc = w_scale[gr];
            const ulong row_off = ulong(gr) * ulong(p.n);
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                q[rr][cc] = id_e4m3_to_f32(w_base[row_off + ulong(cc * k4 + c0 + j)]) * sc;
            }
        }
        id_m4_ks2_emit_w49_scalar(q, dst_u16, blk_elems, out_off + ulong(j));
    }
}

// ============================================================================
// 6b. KS-2 (<4,4,4;49>) Load-Time Weight Packing (BF16 + optional scale -> 49 x [N/4, K/4] BF16)
//     0=w_bf16, 1=w_scale (optional via flags & 2), 2=dst_w49, 8=IdParams
// ============================================================================
kernel void id_m4_ks2_pack_w_bf16(
    const device uchar *w_bf16_buf [[buffer(0)]],
    const device uchar *w_scale_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n4 = p.m >> 2u;
    const uint k4 = p.n >> 2u;
    if (n4 == 0u || k4 == 0u) return;
    const uint cols4 = (k4 + 3u) >> 2u;
    const ulong total = ulong(n4) * ulong(cols4);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols4));
    const uint c4 = uint(ulong(gid) % ulong(cols4));
    const uint c0 = c4 << 2u;
    const bool has_scale = (p.flags & 2u) != 0u;

    const device ushort *w_u16 = reinterpret_cast<const device ushort *>(w_bf16_buf + p.a_off);
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + p.b_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.c_off);

    const ulong blk_elems = ulong(n4) * ulong(k4);
    const ulong out_off = ulong(r) * ulong(k4) + ulong(c0);

    const bool vec_ok =
        (c0 + 4u <= k4) &&
        ((k4 & 3u) == 0u) &&
        ((ulong(w_u16) & 7ul) == 0ul) &&
        ((ulong(dst_u16) & 7ul) == 0ul);

    if (vec_ok) {
        const device uint2 *w_v = reinterpret_cast<const device uint2 *>(w_u16);
        const ulong n_v = ulong(p.n) >> 2u;
        const ulong k4_v = ulong(k4) >> 2u;
        float4 q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint gr = rr * n4 + r;
            const float sc = has_scale ? w_scale[gr] : 1.0f;
            const ulong row_v = ulong(gr) * n_v;
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                float4 v = id_m4_ks_unpack4(w_v[row_v + ulong(cc) * k4_v + ulong(c4)]);
                q[rr][cc] = has_scale ? (v * sc) : v;
            }
        }
        id_m4_ks2_emit_w49_vec4(
            q,
            reinterpret_cast<device uint2 *>(dst_u16),
            blk_elems >> 2u,
            out_off >> 2u);
        return;
    }

    for (uint j = 0u; j < 4u && (c0 + j) < k4; ++j) {
        float q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint gr = rr * n4 + r;
            const float sc = has_scale ? w_scale[gr] : 1.0f;
            const ulong row_off = ulong(gr) * ulong(p.n);
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                q[rr][cc] = id_bf16_to_f32(w_u16[row_off + ulong(cc * k4 + c0 + j)]) * sc;
            }
        }
        id_m4_ks2_emit_w49_scalar(q, dst_u16, blk_elems, out_off + ulong(j));
    }
}

// ============================================================================
// 7. KS-2 (<4,4,4;49>) Runtime Fused Pre-A Transform (Single Pass, Shared across w1 & w3!)
//    Reads X[M, K] BF16 once and streams out 49 contiguous [M/4, K/4] BF16 A-operands.
//    0=x_bf16, 1=dst_a49_bf16, 8=IdParams
//    a_off=x_off, b_off=dst_a_off, m=M (div by 4), n=K (div by 4), extra0=x_stride (0=>K)
//    Grid: ((((M/4) * ((K/4 + 3)/4)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks2_pre_a(
    const device uchar *x_buf [[buffer(0)]],
    device uchar *dst_a_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint m4 = p.m >> 2u;
    const uint k4 = p.n >> 2u;
    if (m4 == 0u || k4 == 0u) return;
    const uint cols4 = (k4 + 3u) >> 2u;
    const ulong total = ulong(m4) * ulong(cols4);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols4));
    const uint c4 = uint(ulong(gid) % ulong(cols4));
    const uint c0 = c4 << 2u;
    const uint x_stride = p.extra0 ? p.extra0 : p.n;

    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_a_buf + p.b_off);

    const ulong blk_elems = ulong(m4) * ulong(k4);
    const ulong out_off = ulong(r) * ulong(k4) + ulong(c0);

    const bool vec_ok =
        (c0 + 4u <= k4) &&
        ((k4 & 3u) == 0u) &&
        ((x_stride & 3u) == 0u) &&
        ((ulong(x_u16) & 7ul) == 0ul) &&
        ((ulong(dst_u16) & 7ul) == 0ul);

    if (vec_ok) {
        const device uint2 *x_v = reinterpret_cast<const device uint2 *>(x_u16);
        device uint2 *dst_v = reinterpret_cast<device uint2 *>(dst_u16);
        const ulong xs_v = ulong(x_stride) >> 2u;
        const ulong k4_v = ulong(k4) >> 2u;
        const ulong blk_v = blk_elems >> 2u;
        const ulong out_v = out_off >> 2u;

        float4 q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const ulong row_v = ulong(rr * m4 + r) * xs_v;
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                q[rr][cc] = id_m4_ks_unpack4(x_v[row_v + ulong(cc) * k4_v + ulong(c4)]);
            }
        }

        // Inner phi_A: P[0]=a00, P[1]=a11, P[2]=a10+a11, P[3]=a00+a01
        float4 P[4][4];
        #pragma unroll
        for (uint or_ = 0u; or_ < 2u; ++or_) {
            #pragma unroll
            for (uint oc = 0u; oc < 2u; ++oc) {
                const uint oq = (or_ << 1u) | oc;
                const float4 a00 = q[or_ * 2u + 0u][oc * 2u + 0u];
                const float4 a01 = q[or_ * 2u + 0u][oc * 2u + 1u];
                const float4 a10 = q[or_ * 2u + 1u][oc * 2u + 0u];
                const float4 a11 = q[or_ * 2u + 1u][oc * 2u + 1u];
                P[oq][0] = a00;
                P[oq][1] = a11;
                P[oq][2] = a10 + a11;
                P[oq][3] = a00 + a01;
            }
        }

        // Outer phi_A: X_hat = [P00, P11, P10+P11, P00+P01]
        float4 xh[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            xh[0][i] = P[0][i];
            xh[1][i] = P[3][i];
            xh[2][i] = P[2][i] + P[3][i];
            xh[3][i] = P[0][i] + P[1][i];
        }

        for (uint o = 0u; o < 7u; ++o) {
            float4 at[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float4 v2_o = xh[0][i] + xh[1][i];
                if (o == 0u)      at[i] = v2_o;
                else if (o == 1u) at[i] = xh[2][i];
                else if (o == 2u) at[i] = xh[0][i];
                else if (o == 3u) at[i] = xh[1][i];
                else if (o == 4u) at[i] = xh[3][i];
                else if (o == 5u) at[i] = xh[2][i] - v2_o;
                else              at[i] = xh[3][i] - v2_o;
            }
            const float4 iv2 = at[0] + at[1];
            const ulong base_blk = ulong(o) * 7ul;
            dst_v[(base_blk + 0ul) * blk_v + out_v] = id_m4_ks_pack4(iv2);
            dst_v[(base_blk + 1ul) * blk_v + out_v] = id_m4_ks_pack4(at[2]);
            dst_v[(base_blk + 2ul) * blk_v + out_v] = id_m4_ks_pack4(at[0]);
            dst_v[(base_blk + 3ul) * blk_v + out_v] = id_m4_ks_pack4(at[1]);
            dst_v[(base_blk + 4ul) * blk_v + out_v] = id_m4_ks_pack4(at[3]);
            dst_v[(base_blk + 5ul) * blk_v + out_v] = id_m4_ks_pack4(at[2] - iv2);
            dst_v[(base_blk + 6ul) * blk_v + out_v] = id_m4_ks_pack4(at[3] - iv2);
        }
        return;
    }

    for (uint j = 0u; j < 4u && (c0 + j) < k4; ++j) {
        float q[4][4];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const ulong row_off = ulong(rr * m4 + r) * ulong(x_stride);
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                q[rr][cc] = id_bf16_to_f32(x_u16[row_off + ulong(cc * k4 + c0 + j)]);
            }
        }
        float P[4][4];
        #pragma unroll
        for (uint or_ = 0u; or_ < 2u; ++or_) {
            #pragma unroll
            for (uint oc = 0u; oc < 2u; ++oc) {
                const uint oq = (or_ << 1u) | oc;
                const float a00 = q[or_ * 2u + 0u][oc * 2u + 0u];
                const float a01 = q[or_ * 2u + 0u][oc * 2u + 1u];
                const float a10 = q[or_ * 2u + 1u][oc * 2u + 0u];
                const float a11 = q[or_ * 2u + 1u][oc * 2u + 1u];
                P[oq][0] = a00;
                P[oq][1] = a11;
                P[oq][2] = a10 + a11;
                P[oq][3] = a00 + a01;
            }
        }
        float xh[4][4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            xh[0][i] = P[0][i];
            xh[1][i] = P[3][i];
            xh[2][i] = P[2][i] + P[3][i];
            xh[3][i] = P[0][i] + P[1][i];
        }
        const ulong idx = out_off + ulong(j);
        for (uint o = 0u; o < 7u; ++o) {
            float at[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float v2_o = xh[0][i] + xh[1][i];
                if (o == 0u)      at[i] = v2_o;
                else if (o == 1u) at[i] = xh[2][i];
                else if (o == 2u) at[i] = xh[0][i];
                else if (o == 3u) at[i] = xh[1][i];
                else if (o == 4u) at[i] = xh[3][i];
                else if (o == 5u) at[i] = xh[2][i] - v2_o;
                else              at[i] = xh[3][i] - v2_o;
            }
            const float iv2 = at[0] + at[1];
            const ulong base_blk = ulong(o) * 7ul;
            dst_u16[(base_blk + 0ul) * blk_elems + idx] = id_f32_to_bf16(iv2);
            dst_u16[(base_blk + 1ul) * blk_elems + idx] = id_f32_to_bf16(at[2]);
            dst_u16[(base_blk + 2ul) * blk_elems + idx] = id_f32_to_bf16(at[0]);
            dst_u16[(base_blk + 3ul) * blk_elems + idx] = id_f32_to_bf16(at[1]);
            dst_u16[(base_blk + 4ul) * blk_elems + idx] = id_f32_to_bf16(at[3]);
            dst_u16[(base_blk + 5ul) * blk_elems + idx] = id_f32_to_bf16(at[2] - iv2);
            dst_u16[(base_blk + 6ul) * blk_elems + idx] = id_f32_to_bf16(at[3] - iv2);
        }
    }
}

// ============================================================================
// 8. KS-2 (<4,4,4;49>) Runtime Fused Post-C Combine + Optional SwiGLU / AddDst
//    Streams over o=0..6 (reading 7 blocks per iteration -> low register pressure!)
//    and folds directly into the 16 [M/4, N/4] output quadrants in FP32 registers.
//    0=m49_buf (49 blocks [M/4, N/4]), 1=dst_buf ([M, N]), 8=IdParams
//    a_off=m_off, b_off=dst_off, m=M (div by 4), n=N (div by 4), extra0=dst_stride (0=>N)
//    flags: ID_GEMM_ADD_DST, ID_GEMM_OUT_BF16, ID_GEMM_SWIGLU_DST, ID_KS_M_F32
//    Grid: ((((M/4) * ((N/4 + 3)/4)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_ks2_post_c(
    const device uchar *m_buf [[buffer(0)]],
    device uchar *dst_buf [[buffer(1)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint m4 = p.m >> 2u;
    const uint n4 = p.n >> 2u;
    if (m4 == 0u || n4 == 0u) return;
    const uint cols4 = (n4 + 3u) >> 2u;
    const ulong total = ulong(m4) * ulong(cols4);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols4));
    const uint c4 = uint(ulong(gid) % ulong(cols4));
    const uint c0 = c4 << 2u;
    const uint dst_stride = p.extra0 ? p.extra0 : p.n;

    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;
    const bool m_f32 = (p.flags & ID_KS_M_F32) != 0u;

    const device ushort *m_u16 = reinterpret_cast<const device ushort *>(m_buf + p.a_off);
    const device float *m_fp = reinterpret_cast<const device float *>(m_buf + p.a_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.b_off);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_buf + p.b_off);

    const ulong blk_elems = ulong(m4) * ulong(n4);
    const ulong in_off = ulong(r) * ulong(n4) + ulong(c0);

    const bool vec_ok =
        out_bf16 && !m_f32 &&
        (c0 + 4u <= n4) &&
        ((n4 & 3u) == 0u) &&
        ((dst_stride & 3u) == 0u) &&
        ((ulong(m_u16) & 7ul) == 0ul) &&
        ((ulong(dst_u16) & 7ul) == 0ul);

    if (vec_ok) {
        const device uint2 *m_v = reinterpret_cast<const device uint2 *>(m_u16);
        device uint2 *dst_v = reinterpret_cast<device uint2 *>(dst_u16);
        const ulong blk_v = blk_elems >> 2u;
        const ulong in_v = in_off >> 2u;
        const ulong ds_v = ulong(dst_stride) >> 2u;
        const ulong n4_v = ulong(n4) >> 2u;

        float4 Q[4][4];
        #pragma unroll
        for (uint oq = 0u; oq < 4u; ++oq) {
            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                Q[oq][iq] = float4(0.0f);
            }
        }

        for (uint o = 0u; o < 7u; ++o) {
            const ulong base_blk = ulong(o) * 7ul;
            const float4 v0 = id_m4_ks_unpack4(m_v[(base_blk + 0ul) * blk_v + in_v]);
            const float4 v1 = id_m4_ks_unpack4(m_v[(base_blk + 1ul) * blk_v + in_v]);
            const float4 v2 = id_m4_ks_unpack4(m_v[(base_blk + 2ul) * blk_v + in_v]);
            const float4 v3 = id_m4_ks_unpack4(m_v[(base_blk + 3ul) * blk_v + in_v]);
            const float4 v4 = id_m4_ks_unpack4(m_v[(base_blk + 4ul) * blk_v + in_v]);
            const float4 v5 = id_m4_ks_unpack4(m_v[(base_blk + 5ul) * blk_v + in_v]);
            const float4 v6 = id_m4_ks_unpack4(m_v[(base_blk + 6ul) * blk_v + in_v]);

            const float4 ct1 = v2 + v4;
            const float4 ct2 = v1 + v3;
            const float4 s2 = (v0 + v2) + v3;
            float4 c[4];
            c[0] = (s2 + v6) - ct1;
            c[1] = ct1;
            c[2] = ct2;
            c[3] = (s2 + v5) - ct2;

            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                if (o == 0u)      { Q[0][iq] += c[iq]; Q[3][iq] += c[iq]; }
                else if (o == 1u) { Q[2][iq] += c[iq]; Q[3][iq] -= c[iq]; }
                else if (o == 2u) { Q[1][iq] += c[iq]; Q[3][iq] += c[iq]; }
                else if (o == 3u) { Q[0][iq] += c[iq]; Q[2][iq] += c[iq]; }
                else if (o == 4u) { Q[0][iq] -= c[iq]; Q[1][iq] += c[iq]; }
                else if (o == 5u) { Q[3][iq] += c[iq]; }
                else              { Q[0][iq] += c[iq]; }
            }
        }

        #pragma unroll
        for (uint oq = 0u; oq < 4u; ++oq) {
            const uint or_ = oq >> 1u;
            const uint oc = oq & 1u;
            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                const uint ir = iq >> 1u;
                const uint ic = iq & 1u;
                const ulong gr = ulong((or_ * 2u + ir) * m4 + r);
                const ulong gc_v = ulong(oc * 2u + ic) * n4_v + ulong(c4);
                const ulong out_v = gr * ds_v + gc_v;
                float4 val = Q[oq][iq];
                if (swiglu_dst) {
                    const float4 g = id_m4_ks_unpack4(dst_v[out_v]);
                    val = float4(
                        id_m4_silu(g.x) * val.x,
                        id_m4_silu(g.y) * val.y,
                        id_m4_silu(g.z) * val.z,
                        id_m4_silu(g.w) * val.w);
                } else if (add_dst) {
                    val += id_m4_ks_unpack4(dst_v[out_v]);
                }
                dst_v[out_v] = id_m4_ks_pack4(val);
            }
        }
        return;
    }

    for (uint j = 0u; j < 4u && (c0 + j) < n4; ++j) {
        const ulong idx = in_off + ulong(j);
        float Q[4][4];
        #pragma unroll
        for (uint oq = 0u; oq < 4u; ++oq) {
            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                Q[oq][iq] = 0.0f;
            }
        }

        for (uint o = 0u; o < 7u; ++o) {
            const ulong base_blk = ulong(o) * 7ul;
            const float v0 = m_f32 ? m_fp[(base_blk + 0ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 0ul) * blk_elems + idx]);
            const float v1 = m_f32 ? m_fp[(base_blk + 1ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 1ul) * blk_elems + idx]);
            const float v2 = m_f32 ? m_fp[(base_blk + 2ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 2ul) * blk_elems + idx]);
            const float v3 = m_f32 ? m_fp[(base_blk + 3ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 3ul) * blk_elems + idx]);
            const float v4 = m_f32 ? m_fp[(base_blk + 4ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 4ul) * blk_elems + idx]);
            const float v5 = m_f32 ? m_fp[(base_blk + 5ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 5ul) * blk_elems + idx]);
            const float v6 = m_f32 ? m_fp[(base_blk + 6ul) * blk_elems + idx] : id_bf16_to_f32(m_u16[(base_blk + 6ul) * blk_elems + idx]);

            const float ct1 = v2 + v4;
            const float ct2 = v1 + v3;
            const float s2 = (v0 + v2) + v3;
            float c[4] = { (s2 + v6) - ct1, ct1, ct2, (s2 + v5) - ct2 };
            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                if (o == 0u)      { Q[0][iq] += c[iq]; Q[3][iq] += c[iq]; }
                else if (o == 1u) { Q[2][iq] += c[iq]; Q[3][iq] -= c[iq]; }
                else if (o == 2u) { Q[1][iq] += c[iq]; Q[3][iq] += c[iq]; }
                else if (o == 3u) { Q[0][iq] += c[iq]; Q[2][iq] += c[iq]; }
                else if (o == 4u) { Q[0][iq] -= c[iq]; Q[1][iq] += c[iq]; }
                else if (o == 5u) { Q[3][iq] += c[iq]; }
                else              { Q[0][iq] += c[iq]; }
            }
        }

        #pragma unroll
        for (uint oq = 0u; oq < 4u; ++oq) {
            const uint or_ = oq >> 1u;
            const uint oc = oq & 1u;
            #pragma unroll
            for (uint iq = 0u; iq < 4u; ++iq) {
                const uint ir = iq >> 1u;
                const uint ic = iq & 1u;
                const ulong gr = ulong((or_ * 2u + ir) * m4 + r);
                const ulong gc = ulong((oc * 2u + ic) * n4 + c0 + j);
                const ulong oidx = gr * ulong(dst_stride) + gc;
                const float val = id_m4_ks_apply_epilogue(Q[oq][iq], dst_u16, dst_f32, oidx, out_bf16, add_dst, swiglu_dst);
                if (out_bf16) dst_u16[oidx] = id_f32_to_bf16(val);
                else dst_f32[oidx] = val;
            }
        }
    }
}

// ============================================================================
// 9. Diff4Diff Offline Symmetric Per-Row INT8 Weight Quantization
//    0=w_src (fp8 or bf16), 1=w_src_scale (optional f32[N]), 2=w_q8 (int8_t[N,K]),
//    3=w_i8_scale (f32[N]), 8=IdParams
//    a_off=w_off, b_off=src_scale_off, c_off=w_q8_off, d_off=i8_scale_off
//    m=N, n=K, flags: bit 0 = src_is_fp8, bit 1 = has_src_scale
//    Grid: N TGs, 256 threads/TG
// ============================================================================
kernel void id_m4_quant_w_to_i8(
    const device uchar *w_src_buf [[buffer(0)]],
    const device uchar *w_src_scale_buf [[buffer(1)]],
    device uchar *w_q8_buf [[buffer(2)]],
    device uchar *w_i8_scale_buf [[buffer(3)]],
    constant IdParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.m || p.n == 0u) return;
    threadgroup float smem[8];

    const bool src_fp8 = (p.flags & 1u) != 0u;
    const bool has_src_scale = (p.flags & 2u) != 0u;
    const device uchar *w_fp8 = w_src_buf + p.a_off;
    const device ushort *w_bf16 = reinterpret_cast<const device ushort *>(w_src_buf + p.a_off);
    const device float *src_sc = reinterpret_cast<const device float *>(w_src_scale_buf + p.b_off);
    device int8_t *w_q8 = reinterpret_cast<device int8_t *>(w_q8_buf + p.c_off);
    device float *i8_sc = reinterpret_cast<device float *>(w_i8_scale_buf + p.d_off);

    const float row_sc = has_src_scale ? src_sc[row] : 1.0f;
    const ulong row_base = ulong(row) * ulong(p.n);

    float local_max = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        const float raw = src_fp8 ? id_e4m3_to_f32(w_fp8[row_base + ulong(c)])
                                  : id_bf16_to_f32(w_bf16[row_base + ulong(c)]);
        local_max = max(local_max, fabs(raw * row_sc));
    }
    const float amax = id_m4_ks_tg_max_256(local_max, tid, smem);
    const bool ok = isfinite(amax) && (amax > 1e-30f);
    const float sc = ok ? (amax / 127.0f) : 0.0f;
    const float inv_sc = ok ? (127.0f / amax) : 0.0f;
    if (tid == 0u) {
        i8_sc[row] = sc;
    }

    for (uint c = tid; c < p.n; c += 256u) {
        const float raw = src_fp8 ? id_e4m3_to_f32(w_fp8[row_base + ulong(c)])
                                  : id_bf16_to_f32(w_bf16[row_base + ulong(c)]);
        w_q8[row_base + ulong(c)] = id_m4_ks_quant_i8(raw * row_sc, inv_sc);
    }
}

// ============================================================================
// 10. Diff4Diff Fused Split + Per-Row Dynamic Symmetric INT8 Quantization
//     X_top = X[0..M/2], X_bot = X[M/2..M]
//     X_+ = 0.5 * (X_top + X_bot) -> BF16 [M/2, K]
//     X_- = 0.5 * (X_top - X_bot) -> per-row symmetric INT8 [M/2, K] + x_scale [M/2] f32
//     0=x_bf16, 1=x_plus_bf16, 2=x_q8, 3=x_scale, 8=IdParams
//     a_off=x_off, b_off=x_plus_off, c_off=x_q8_off, d_off=x_scale_off
//     m=M (even), n=K, extra0=x_stride (0=>K)
//     Grid: (M/2) TGs, 256 threads/TG
// ============================================================================
kernel void id_m4_diff4diff_split_q8(
    const device uchar *x_buf [[buffer(0)]],
    device uchar *x_plus_buf [[buffer(1)]],
    device uchar *x_q8_buf [[buffer(2)]],
    device uchar *x_scale_buf [[buffer(3)]],
    constant IdParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m2 = p.m >> 1u;
    if (row >= m2 || p.n == 0u) return;
    threadgroup float smem[8];

    const uint x_stride = p.extra0 ? p.extra0 : p.n;
    const device ushort *x_u16 = reinterpret_cast<const device ushort *>(x_buf + p.a_off);
    device ushort *xp_u16 = reinterpret_cast<device ushort *>(x_plus_buf + p.b_off);
    device int8_t *xq_i8 = reinterpret_cast<device int8_t *>(x_q8_buf + p.c_off);
    device float *x_sc = reinterpret_cast<device float *>(x_scale_buf + p.d_off);

    const ulong top_row = ulong(row) * ulong(x_stride);
    const ulong bot_row = ulong(row + m2) * ulong(x_stride);
    const ulong out_row = ulong(row) * ulong(p.n);

    const bool vec_ok =
        ((p.n & 7u) == 0u) &&
        ((x_stride & 7u) == 0u) &&
        ((ulong(x_u16) & 15ul) == 0ul) &&
        ((ulong(xp_u16) & 15ul) == 0ul) &&
        ((ulong(xq_i8) & 7ul) == 0ul);

    if (vec_ok && p.n <= 6144u) {
        // Zero-re-read register-cached fast path (handles H=4608 in 3 vector iterations = 24 floats/thread).
        const device uint4 *x_v = reinterpret_cast<const device uint4 *>(x_u16);
        device uint4 *xp_v = reinterpret_cast<device uint4 *>(xp_u16);
        device uint2 *xq_v = reinterpret_cast<device uint2 *>(xq_i8);
        const ulong top_v = top_row >> 3u;
        const ulong bot_v = bot_row >> 3u;
        const ulong out_v = out_row >> 3u;
        const uint k8 = p.n >> 3u;

        float xm_cache[24];
        float local_max = 0.0f;
        uint slot = 0u;
        for (uint c8 = tid; c8 < k8; c8 += 256u, ++slot) {
            float t[8], b[8], xp[8];
            id_m4_ks_unpack8(x_v[top_v + ulong(c8)], t);
            id_m4_ks_unpack8(x_v[bot_v + ulong(c8)], b);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                xp[j] = 0.5f * (t[j] + b[j]);
                const float dm = 0.5f * (t[j] - b[j]);
                xm_cache[slot * 8u + j] = dm;
                local_max = max(local_max, fabs(dm));
            }
            xp_v[out_v + ulong(c8)] = id_m4_ks_pack8(xp);
        }

        const float amax = id_m4_ks_tg_max_256(local_max, tid, smem);
        const bool ok = isfinite(amax) && (amax > 1e-30f);
        const float sc = ok ? (amax / 127.0f) : 0.0f;
        const float inv_sc = ok ? (127.0f / amax) : 0.0f;
        if (tid == 0u) x_sc[row] = sc;

        slot = 0u;
        for (uint c8 = tid; c8 < k8; c8 += 256u, ++slot) {
            const uint base = slot * 8u;
            const uint lo = id_m4_ks_pack_i8_4(
                id_m4_ks_quant_i8(xm_cache[base + 0u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 1u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 2u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 3u], inv_sc));
            const uint hi = id_m4_ks_pack_i8_4(
                id_m4_ks_quant_i8(xm_cache[base + 4u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 5u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 6u], inv_sc),
                id_m4_ks_quant_i8(xm_cache[base + 7u], inv_sc));
            xq_v[out_v + ulong(c8)] = uint2(lo, hi);
        }
        return;
    }

    if (vec_ok) {
        // Two-pass L1-cached vectorized path for wide K (e.g. w2 K=12288).
        const device uint4 *x_v = reinterpret_cast<const device uint4 *>(x_u16);
        device uint4 *xp_v = reinterpret_cast<device uint4 *>(xp_u16);
        device uint2 *xq_v = reinterpret_cast<device uint2 *>(xq_i8);
        const ulong top_v = top_row >> 3u;
        const ulong bot_v = bot_row >> 3u;
        const ulong out_v = out_row >> 3u;
        const uint k8 = p.n >> 3u;

        float local_max = 0.0f;
        for (uint c8 = tid; c8 < k8; c8 += 256u) {
            float t[8], b[8], xp[8];
            id_m4_ks_unpack8(x_v[top_v + ulong(c8)], t);
            id_m4_ks_unpack8(x_v[bot_v + ulong(c8)], b);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                xp[j] = 0.5f * (t[j] + b[j]);
                local_max = max(local_max, fabs(0.5f * (t[j] - b[j])));
            }
            xp_v[out_v + ulong(c8)] = id_m4_ks_pack8(xp);
        }

        const float amax = id_m4_ks_tg_max_256(local_max, tid, smem);
        const bool ok = isfinite(amax) && (amax > 1e-30f);
        const float sc = ok ? (amax / 127.0f) : 0.0f;
        const float inv_sc = ok ? (127.0f / amax) : 0.0f;
        if (tid == 0u) x_sc[row] = sc;

        for (uint c8 = tid; c8 < k8; c8 += 256u) {
            float t[8], b[8];
            id_m4_ks_unpack8(x_v[top_v + ulong(c8)], t);
            id_m4_ks_unpack8(x_v[bot_v + ulong(c8)], b);
            const uint lo = id_m4_ks_pack_i8_4(
                id_m4_ks_quant_i8(0.5f * (t[0] - b[0]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[1] - b[1]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[2] - b[2]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[3] - b[3]), inv_sc));
            const uint hi = id_m4_ks_pack_i8_4(
                id_m4_ks_quant_i8(0.5f * (t[4] - b[4]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[5] - b[5]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[6] - b[6]), inv_sc),
                id_m4_ks_quant_i8(0.5f * (t[7] - b[7]), inv_sc));
            xq_v[out_v + ulong(c8)] = uint2(lo, hi);
        }
        return;
    }

    // Generic scalar path
    float local_max = 0.0f;
    for (uint c = tid; c < p.n; c += 256u) {
        const float tv = id_bf16_to_f32(x_u16[top_row + ulong(c)]);
        const float bv = id_bf16_to_f32(x_u16[bot_row + ulong(c)]);
        xp_u16[out_row + ulong(c)] = id_f32_to_bf16(0.5f * (tv + bv));
        local_max = max(local_max, fabs(0.5f * (tv - bv)));
    }
    const float amax = id_m4_ks_tg_max_256(local_max, tid, smem);
    const bool ok = isfinite(amax) && (amax > 1e-30f);
    const float sc = ok ? (amax / 127.0f) : 0.0f;
    const float inv_sc = ok ? (127.0f / amax) : 0.0f;
    if (tid == 0u) x_sc[row] = sc;

    for (uint c = tid; c < p.n; c += 256u) {
        const float tv = id_bf16_to_f32(x_u16[top_row + ulong(c)]);
        const float bv = id_bf16_to_f32(x_u16[bot_row + ulong(c)]);
        xq_i8[out_row + ulong(c)] = id_m4_ks_quant_i8(0.5f * (tv - bv), inv_sc);
    }
}

// ============================================================================
// 11. Zero-TG Native Metal 4 INT8 NAX GEMM (int8_t x int8_t -> int32_t acc -> rescaled BF16/F32)
//     C[m, n] = float(dot(X_q8[m, :], W_q8[n, :])) * (x_scale[m] * w_scale[n])
//     Bindings: 0=x_q8, 1=w_q8, 2=x_scale (f32[M]), 3=w_scale (f32[N]), 4=dst, 8=IdParams
//     Params:   a_off=x_q8_off, b_off=w_q8_off, c_off=x_scale_off, d_off=dst_off
//               extra0=x_stride (0=>k), extra1=w_stride (0=>k), extra2=dst_stride (0=>n)
//               extra3/extra4=w_scale_off (lo, hi)
//               flags: ID_GEMM_OUT_BF16
//     Grid: ((N + BN - 1)/BN) * ((M + BM - 1)/BM), tg = NSG * 32
// ============================================================================
template <int BM, int BN, int NSG>
kernel void id_m4_gemm_i8_nax_impl(
    const device uchar *x_q8_buf [[buffer(0)]],
    const device uchar *w_q8_buf [[buffer(1)]],
    const device uchar *x_scale_buf [[buffer(2)]],
    const device uchar *w_scale_buf [[buffer(3)]],
    device uchar *dst_buf [[buffer(4)]],
    constant IdParams &p [[buffer(8)]],
    uint tg_lin [[threadgroup_position_in_grid]])
{
    if (p.m == 0u || p.n == 0u || p.k == 0u) return;

    const uint m_tiles = (p.m + uint(BM) - 1u) / uint(BM);
    const uint n_tiles = (p.n + uint(BN) - 1u) / uint(BN);
    const uint2 mn_t = id_m4_swizzle_mn(tg_lin, m_tiles, n_tiles);
    const uint m0 = mn_t.x * uint(BM);
    const uint n0 = mn_t.y * uint(BN);
    if (m0 >= p.m || n0 >= p.n) return;

    const uint M_rem = min(uint(BM), p.m - m0);
    const uint N_rem = min(uint(BN), p.n - n0);
    const uint x_stride = p.extra0 ? p.extra0 : p.k;
    const uint w_stride = p.extra1 ? p.extra1 : p.k;
    const uint dst_stride = p.extra2 ? p.extra2 : p.n;
    const ulong w_scale_off = id_m4_u64(p.extra3, p.extra4);
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;

    const device uchar *x_base = x_q8_buf + p.a_off;
    const device uchar *w_base = w_q8_buf + p.b_off;
    const device float *x_scale = reinterpret_cast<const device float *>(x_scale_buf + p.c_off);
    const device float *w_scale = reinterpret_cast<const device float *>(w_scale_buf + w_scale_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.d_off);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_buf + p.d_off);

    auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)(x_base + ulong(m0) * ulong(x_stride)),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(M_rem)),
        array<int32_t, 2>{1, int32_t(x_stride)});
    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)(w_base + ulong(n0) * ulong(w_stride)),
        dextents<int32_t, 2>(int32_t(p.k), int32_t(N_rem)),
        array<int32_t, 2>{1, int32_t(w_stride)});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), int32_t>();
    op.run(tX, tW, acc);

    const bool inside = (m0 + uint(BM) <= p.m) && (n0 + uint(BN) <= p.n);
    const uint16_t cap = acc.get_capacity();
    if (inside && out_bf16) {
        #pragma unroll
        for (uint16_t i = 0; i < cap; ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(idx[0]);
            const uint m = m0 + uint(idx[1]);
            const float v = float(acc[i]) * (x_scale[m] * w_scale[n]);
            dst_u16[ulong(m) * ulong(dst_stride) + ulong(n)] = id_f32_to_bf16(v);
        }
        return;
    }

    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(idx[0]);
        const uint m = m0 + uint(idx[1]);
        if (!inside && (m >= p.m || n >= p.n)) continue;
        const float v = float(acc[i]) * (x_scale[m] * w_scale[n]);
        const ulong out_idx = ulong(m) * ulong(dst_stride) + ulong(n);
        if (out_bf16) dst_u16[out_idx] = id_f32_to_bf16(v);
        else dst_f32[out_idx] = v;
    }
}

template [[host_name("id_m4_gemm_i8_nax_32x64")]]
kernel void id_m4_gemm_i8_nax_impl<32, 64, 4>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_i8_nax_64x128")]]
kernel void id_m4_gemm_i8_nax_impl<64, 128, 4>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint);

template [[host_name("id_m4_gemm_i8_nax_128x128")]]
kernel void id_m4_gemm_i8_nax_impl<128, 128, 8>(
    const device uchar *, const device uchar *, const device uchar *, const device uchar *,
    device uchar *, constant IdParams &, uint);

// ============================================================================
// 12. Diff4Diff Fused Merge + Optional SwiGLU / AddDst
//     Y_top = Y_+ + Y_-, Y_bot = Y_+ - Y_-
//     0=y_plus ([M/2, N] bf16), 1=y_minus ([M/2, N] bf16), 2=dst ([M, N]), 8=IdParams
//     a_off=y_plus_off, b_off=y_minus_off, c_off=dst_off
//     m=M (even), n=N, extra0=dst_stride (0=>N)
//     flags: ID_GEMM_ADD_DST, ID_GEMM_OUT_BF16, ID_GEMM_SWIGLU_DST
//     Grid: ((((M/2) * ((N + 7)/8)) + 255)/256) * 256, tg 256
// ============================================================================
kernel void id_m4_diff4diff_merge(
    const device uchar *y_plus_buf [[buffer(0)]],
    const device uchar *y_minus_buf [[buffer(1)]],
    device uchar *dst_buf [[buffer(2)]],
    constant IdParams &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint m2 = p.m >> 1u;
    if (m2 == 0u || p.n == 0u) return;
    const uint cols8 = (p.n + 7u) >> 3u;
    const ulong total = ulong(m2) * ulong(cols8);
    if (ulong(gid) >= total) return;

    const uint r = uint(ulong(gid) / ulong(cols8));
    const uint c8 = uint(ulong(gid) % ulong(cols8));
    const uint c0 = c8 << 3u;
    const uint dst_stride = p.extra0 ? p.extra0 : p.n;

    const bool add_dst = (p.flags & ID_GEMM_ADD_DST) != 0u;
    const bool out_bf16 = (p.flags & ID_GEMM_OUT_BF16) != 0u;
    const bool swiglu_dst = (p.flags & ID_GEMM_SWIGLU_DST) != 0u;

    const device ushort *yp_u16 = reinterpret_cast<const device ushort *>(y_plus_buf + p.a_off);
    const device ushort *ym_u16 = reinterpret_cast<const device ushort *>(y_minus_buf + p.b_off);
    device ushort *dst_u16 = reinterpret_cast<device ushort *>(dst_buf + p.c_off);
    device float *dst_f32 = reinterpret_cast<device float *>(dst_buf + p.c_off);

    const ulong in_off = ulong(r) * ulong(p.n) + ulong(c0);
    const ulong top_off = ulong(r) * ulong(dst_stride) + ulong(c0);
    const ulong bot_off = ulong(r + m2) * ulong(dst_stride) + ulong(c0);

    const bool vec_ok =
        out_bf16 &&
        (c0 + 8u <= p.n) &&
        ((p.n & 7u) == 0u) &&
        ((dst_stride & 7u) == 0u) &&
        ((ulong(yp_u16) & 15ul) == 0ul) &&
        ((ulong(ym_u16) & 15ul) == 0ul) &&
        ((ulong(dst_u16) & 15ul) == 0ul);

    if (vec_ok) {
        const device uint4 *yp_v = reinterpret_cast<const device uint4 *>(yp_u16);
        const device uint4 *ym_v = reinterpret_cast<const device uint4 *>(ym_u16);
        device uint4 *dst_v = reinterpret_cast<device uint4 *>(dst_u16);
        const ulong in_v = in_off >> 3u;
        const ulong top_v = top_off >> 3u;
        const ulong bot_v = bot_off >> 3u;

        float yp[8], ym[8], yt[8], yb[8];
        id_m4_ks_unpack8(yp_v[in_v], yp);
        id_m4_ks_unpack8(ym_v[in_v], ym);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            yt[j] = yp[j] + ym[j];
            yb[j] = yp[j] - ym[j];
        }
        if (swiglu_dst) {
            float gt[8], gb[8];
            id_m4_ks_unpack8(dst_v[top_v], gt);
            id_m4_ks_unpack8(dst_v[bot_v], gb);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                yt[j] = id_m4_silu(gt[j]) * yt[j];
                yb[j] = id_m4_silu(gb[j]) * yb[j];
            }
        } else if (add_dst) {
            float dt[8], db[8];
            id_m4_ks_unpack8(dst_v[top_v], dt);
            id_m4_ks_unpack8(dst_v[bot_v], db);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                yt[j] += dt[j];
                yb[j] += db[j];
            }
        }
        dst_v[top_v] = id_m4_ks_pack8(yt);
        dst_v[bot_v] = id_m4_ks_pack8(yb);
        return;
    }

    for (uint j = 0u; j < 8u && (c0 + j) < p.n; ++j) {
        const float yp = id_bf16_to_f32(yp_u16[in_off + ulong(j)]);
        const float ym = id_bf16_to_f32(ym_u16[in_off + ulong(j)]);
        const ulong ot = top_off + ulong(j);
        const ulong ob = bot_off + ulong(j);
        const float rt = id_m4_ks_apply_epilogue(yp + ym, dst_u16, dst_f32, ot, out_bf16, add_dst, swiglu_dst);
        const float rb = id_m4_ks_apply_epilogue(yp - ym, dst_u16, dst_f32, ob, out_bf16, add_dst, swiglu_dst);
        if (out_bf16) {
            dst_u16[ot] = id_f32_to_bf16(rt);
            dst_u16[ob] = id_f32_to_bf16(rb);
        } else {
            dst_f32[ot] = rt;
            dst_f32[ob] = rb;
        }
    }
}

#endif // __METAL_VERSION__ >= 400
