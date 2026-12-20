// Mistral 5 / NemoChonk Metal decode kernels.
// Compiled appended after kernels.metal and fused.metal (reuses MK, MKX,
// mk_load, mk_bf16, mk_sigmoid, MK_ROUND_BF16, MK_ROUND_OUT).
//
// Alignment: real Mistral 5 safetensors checkpoints place 2D BF16 linears and
// MXFP4 expert U8 tensors at 2-byte-aligned (addr % 4 == 2) offsets. All 16B
// loads go through nemo_load16_va / nemo_load16_exact with zero over-read.

// Host mirror: NemoParams in src/mega/gpu.zig (160 bytes).
struct MKNemo {
    ulong addr0, addr1, addr2, addr3, addr4, addr5;
    uint rows, row0, pos, n, m, k;
    uint heads, kv_heads, dim, v_dim, idx_heads, topk, capacity;
    uint x_off, x_stride, y_off, y_stride, z_off, z_stride, w_off, w_stride;
    uint u_off, v_off, flags;
    float eps, scale, aux0, aux1;
};

// Binary-identical to an 8-byte GPUVA entry in nemo_packed.ExpertTable.
struct NemoPtr {
    device const uchar *p;
};

// Binary-identical to GdpPtr in src/mega/nemo_exec.zig (16 bytes).
struct NemoGdpPtr {
    device const uchar *p;
    ulong off;
};

// ---- Shared helpers ---------------------------------------------------------

inline uint4 nemo_load16_ptr(device const uchar *p, uint align_mod16) {
    if ((align_mod16 & 15u) == 0u) return *reinterpret_cast<device const uint4 *>(p);
    if ((align_mod16 & 3u) == 0u) {
        device const uint *p32 = reinterpret_cast<device const uint *>(p);
        return uint4(p32[0], p32[1], p32[2], p32[3]);
    }
    if ((align_mod16 & 1u) == 0u) {
        device const ushort *p16 = reinterpret_cast<device const ushort *>(p);
        device const uint *p32 = reinterpret_cast<device const uint *>(p + 2);
        const uint h0 = uint(p16[0]), w0 = p32[0], w1 = p32[1], w2 = p32[2], h7 = uint(p16[7]);
        return uint4(h0 | (w0 << 16u), (w0 >> 16u) | (w1 << 16u),
                     (w1 >> 16u) | (w2 << 16u), (w2 >> 16u) | (h7 << 16u));
    }
    return uint4(
        uint(p[0])  | (uint(p[1])  << 8u) | (uint(p[2])  << 16u) | (uint(p[3])  << 24u),
        uint(p[4])  | (uint(p[5])  << 8u) | (uint(p[6])  << 16u) | (uint(p[7])  << 24u),
        uint(p[8])  | (uint(p[9])  << 8u) | (uint(p[10]) << 16u) | (uint(p[11]) << 24u),
        uint(p[12]) | (uint(p[13]) << 8u) | (uint(p[14]) << 16u) | (uint(p[15]) << 24u));
}

inline uint4 nemo_load16_exact(device const uchar *base, ulong off) {
    return nemo_load16_ptr(base + off, uint(off & 15ul));
}

// Strictly in-bounds for interior chunks k + 1 < k_steps (even off, row_end >= off + 32 > (off & ~7) + 23).
inline uint4 nemo_load16_fast(device const uchar *base, ulong off, uint rem, uint sh, uint rsh) {
    device const ulong *p64 = reinterpret_cast<device const ulong *>(base);
    const ulong idx = off >> 3ul;
    if (rem == 0u) return as_type<uint4>(ulong2(p64[idx], p64[idx + 1ul]));
    const ulong a0 = p64[idx], a1 = p64[idx + 1ul], a2 = p64[idx + 2ul];
    return as_type<uint4>(ulong2((a0 >> sh) | (a1 << rsh), (a1 >> sh) | (a2 << rsh)));
}

inline uint nemo_load4_ptr(device const uchar *p, uint w_al) {
    if (w_al == 0u) return *reinterpret_cast<device const uint *>(p);
    if (w_al == 2u) {
        device const ushort *p16 = reinterpret_cast<device const ushort *>(p);
        return uint(p16[0]) | (uint(p16[1]) << 16u);
    }
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float nemo_e8m0_scale(uint e) {
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23u)));
}

inline float nemo_e2m1(uint nib) {
    const ushort h = ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u));
    return float(as_type<half>(h) * half(16384.0h));
}

inline float nemo_clamped_relu2_val(float v, float limit, bool round_bf16) {
    float z = round_bf16 ? mk_bf16(v) : v;
    if (limit > 0.0f) {
        const float t = z / limit;
        const float tv = (t > 10.0f) ? 1.0f : ((t < -10.0f) ? -1.0f : tanh(t));
        z = limit * tv;
        if (round_bf16) z = mk_bf16(z);
    }
    z = z > 0.0f ? z : 0.0f;
    const float y = z * z;
    return round_bf16 ? mk_bf16(y) : y;
}

// Inverted IEEE-754 descending uint key: NaN -> -inf, -0.0f -> +0.0f.
inline uint nemo_f32_desc_key(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    const uint bits = as_type<uint>(v);
    return ~((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
}

// 1-barrier TG sum across tg <= 1024 threads (red must hold >= 32 floats).
// Callers reusing `red` consecutively must separate with a barrier or use two arrays.
inline float nemo_tg_sum(float v, uint simd, uint lane, uint tg, threadgroup float *red) {
    v = simd_sum(v);
    const uint n_simd = (tg + 31u) / 32u;
    if (lane == 0u) red[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum((lane < n_simd) ? red[lane] : 0.0f);
}

inline void nemo_bf16_accum8(uint4 raw, float4 a0, float4 a1, thread float &acc) {
    const float4 b0 = as_type<float4>(uint4(raw.x << 16u, raw.x & 0xffff0000u, raw.y << 16u, raw.y & 0xffff0000u));
    const float4 b1 = as_type<float4>(uint4(raw.z << 16u, raw.z & 0xffff0000u, raw.w << 16u, raw.w & 0xffff0000u));
    acc = fma(a0.x, b0.x, fma(a0.y, b0.y, fma(a0.z, b0.z, fma(a0.w, b0.w, acc))));
    acc = fma(a1.x, b1.x, fma(a1.y, b1.y, fma(a1.z, b1.z, fma(a1.w, b1.w, acc))));
}

// Direct BF16 FMA for 2-byte-shifted aligned 32-bit words covering [wb-2, wb+18):
// v0 high=bf[0], v1=bf[1..2], v2=bf[3..4], v3=bf[5..6], v4 low=bf[7]. ZERO 64-bit ops, ZERO repack!
inline void nemo_bf16_accum8_off2(uint v0, uint v1, uint v2, uint v3, uint v4,
                                  float4 a0, float4 a1, thread float &acc) {
    const float4 b0 = as_type<float4>(uint4(v0 & 0xffff0000u, v1 << 16u, v1 & 0xffff0000u, v2 << 16u));
    const float4 b1 = as_type<float4>(uint4(v2 & 0xffff0000u, v3 << 16u, v3 & 0xffff0000u, v4 << 16u));
    acc = fma(a0.x, b0.x, fma(a0.y, b0.y, fma(a0.z, b0.z, fma(a0.w, b0.w, acc))));
    acc = fma(a1.x, b1.x, fma(a1.y, b1.y, fma(a1.z, b1.z, fma(a1.w, b1.w, acc))));
}

inline float nemo_mxfp4_dot8_vec(uint cw, float4 a0, float4 a1) {
    const uint4 n0(cw & 15u, (cw >> 4u) & 15u, (cw >> 8u) & 15u, (cw >> 12u) & 15u);
    const uint4 n1((cw >> 16u) & 15u, (cw >> 20u) & 15u, (cw >> 24u) & 15u, (cw >> 28u) & 15u);
    const ushort4 h0 = ushort4(((n0 & 7u) << 9u) | ((n0 & 8u) << 12u));
    const ushort4 h1 = ushort4(((n1 & 7u) << 9u) | ((n1 & 8u) << 12u));
    const float4 d0 = float4(as_type<half4>(h0) * half(16384.0h));
    const float4 d1 = float4(as_type<half4>(h1) * half(16384.0h));
    return dot(a0, d0) + dot(a1, d1);
}

inline float nemo_mxfp4_scale_dot(float d, uint e) {
    if (e == 0u) return (d * 0x1p-64f) * 0x1p-63f;
    return d * nemo_e8m0_scale(e);
}

inline float4 nemo_load_f4_arena(device const float *arena, ulong elem_idx) {
    if ((elem_idx & 3ul) == 0ul)
        return *reinterpret_cast<device const float4 *>(arena + elem_idx);
    return float4(arena[elem_idx], arena[elem_idx + 1ul], arena[elem_idx + 2ul], arena[elem_idx + 3ul]);
}

inline float4 nemo_load_w4(device const uchar *base, ulong off, uint dt, uint c0) {
    if (dt == 2u && (off & 1ul) == 0ul) {
        device const ushort *p16 = reinterpret_cast<device const ushort *>(base + off) + c0;
        return as_type<float4>(uint4(uint(p16[0]), uint(p16[1]), uint(p16[2]), uint(p16[3])) << 16u);
    }
    return float4(mk_load(base, off, dt, c0), mk_load(base, off, dt, c0 + 1u),
                  mk_load(base, off, dt, c0 + 2u), mk_load(base, off, dt, c0 + 3u));
}

inline float4 nemo_bf16_round4(float4 v) {
    return float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
}

inline void nemo_bf16_dot8_acc(float4 b0, float4 b1, float4 a0, float4 a1, thread float &acc) {
    acc = fma(a0.x, b0.x, fma(a0.y, b0.y, fma(a0.z, b0.z, fma(a0.w, b0.w, acc))));
    acc = fma(a1.x, b1.x, fma(a1.y, b1.y, fma(a1.z, b1.z, fma(a1.w, b1.w, acc))));
}

// Lean 2-byte-aligned multi-row BF16 linear using packed_ushort4 (zero alignment branching, low reg pressure).
template <uint R, uint Rows>
inline void nemo_bf16_rx1_rows_multi(device const uchar *w, device float *arena,
                                     ulong w_off, uint m, uint n, uint row0,
                                     uint x_off, uint xs, uint y_off, uint ys,
                                     uint col0, bool round_bf16, bool round_out, uint lane) {
    const uint k_steps = n / 8u;
    const ulong wstride_bytes = ulong(n) * 2ul;
    const bool x_al4 = ((x_off | xs) & 3u) == 0u;
    device const packed_ushort4 *pw[R];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < R; ++j) {
        const ulong roff = w_off + ulong(min(col0 + j, m - 1u)) * wstride_bytes;
        pw[j] = reinterpret_cast<device const packed_ushort4 *>(w + roff);
    }
    ulong x_row_off[Rows];
    float partial[Rows][R];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        x_row_off[t] = ulong(x_off) + ulong(row0 + t) * xs;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < R; ++j) partial[t][j] = 0.0f;
    }

    if (x_al4 && !round_bf16) {
        device const float4 *xp4[Rows];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < Rows; ++t) xp4[t] = reinterpret_cast<device const float4 *>(arena + x_row_off[t]);
        for (uint k = lane; k < k_steps; k += 32u) {
            const uint k2 = 2u * k;
            float4 a0[Rows], a1[Rows];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                a0[t] = xp4[t][k2];
                a1[t] = xp4[t][k2 + 1u];
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < R; ++j) {
                const ushort4 h0 = ushort4(pw[j][k2]);
                const ushort4 h1 = ushort4(pw[j][k2 + 1u]);
                const float4 b0 = as_type<float4>(uint4(h0) << 16u);
                const float4 b1 = as_type<float4>(uint4(h1) << 16u);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < Rows; ++t) nemo_bf16_dot8_acc(b0, b1, a0[t], a1[t], partial[t][j]);
            }
        }
    } else {
        for (uint k = lane; k < k_steps; k += 32u) {
            const uint k2 = 2u * k;
            const ulong k8 = ulong(k) * 8ul;
            float4 a0[Rows], a1[Rows];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < Rows; ++t) {
                a0[t] = nemo_load_f4_arena(arena, x_row_off[t] + k8);
                a1[t] = nemo_load_f4_arena(arena, x_row_off[t] + k8 + 4ul);
                if (round_bf16) { a0[t] = nemo_bf16_round4(a0[t]); a1[t] = nemo_bf16_round4(a1[t]); }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < R; ++j) {
                const ushort4 h0 = ushort4(pw[j][k2]);
                const ushort4 h1 = ushort4(pw[j][k2 + 1u]);
                const float4 b0 = as_type<float4>(uint4(h0) << 16u);
                const float4 b1 = as_type<float4>(uint4(h1) << 16u);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < Rows; ++t) nemo_bf16_dot8_acc(b0, b1, a0[t], a1[t], partial[t][j]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < Rows; ++t) {
        device float *yp = arena + y_off + ulong(row0 + t) * ys;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < R; ++j) {
            const float sum = simd_sum(partial[t][j]);
            if (lane == 0u && col0 + j < m) yp[col0 + j] = round_out ? mk_bf16(sum) : sum;
        }
    }
}

template <uint R>
inline void nemo_bf16_rx1_rows(device const uchar *w, device float *arena,
                               ulong w_off, uint m, uint n, uint rows, uint row0,
                               uint x_off, uint xs, uint y_off, uint ys,
                               uint col0, bool round_bf16, bool round_out, uint lane) {
    if ((w_off & 1ul) != 0ul || (n & 7u) != 0u) return;
    const uint k_steps = n / 8u;
    const ulong wstride_bytes = ulong(n) * 2ul;
    // n % 8 == 0 => wstride_bytes % 16 == 0, so alignment mod 8 is identical across all R rows and k.
    const uint rem = uint(w_off & 7ul);
    const bool x_al4 = ((x_off | xs) & 3u) == 0u;
    ulong w_row[R];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < R; ++j) w_row[j] = w_off + ulong(min(col0 + j, m - 1u)) * wstride_bytes;
    for (uint t = 0u; t < rows; ++t) {
        const uint row = row0 + t;
        const ulong x_row_off = ulong(x_off) + ulong(row) * xs;
        float partial[R];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < R; ++j) partial[j] = 0.0f;
        if (x_al4 && !round_bf16) {
            device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
            if (rem == 0u) {
                device const uint2 *p64[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p64[j] = reinterpret_cast<device const uint2 *>(w + w_row[j]);
                for (uint k = lane; k < k_steps; k += 32u) {
                    const float4 a0 = xp4[2u * k];
                    const float4 a1 = xp4[2u * k + 1u];
                    const uint k2 = 2u * k;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < R; ++j) {
                        const uint2 q0 = p64[j][k2], q1 = p64[j][k2 + 1u];
                        nemo_bf16_accum8(uint4(q0.x, q0.y, q1.x, q1.y), a0, a1, partial[j]);
                    }
                }
            } else if (rem == 4u) {
                device const uint *p32[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p32[j] = reinterpret_cast<device const uint *>(w + w_row[j]);
                for (uint k = lane; k < k_steps; k += 32u) {
                    const float4 a0 = xp4[2u * k];
                    const float4 a1 = xp4[2u * k + 1u];
                    const uint k4 = 4u * k;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < R; ++j) {
                        const uint4 raw(p32[j][k4], p32[j][k4 + 1u], p32[j][k4 + 2u], p32[j][k4 + 3u]);
                        nemo_bf16_accum8(raw, a0, a1, partial[j]);
                    }
                }
            } else {
                // rem == 2u or 6u => w_row[j] >= 2ul, so w + w_row[j] - 2ul is 4B-aligned (8B when rem == 2u).
                device const uint *p32[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p32[j] = reinterpret_cast<device const uint *>(w + w_row[j] - 2ul);
                if (k_steps > 0u) {
                    const uint k_fast = k_steps - 1u;
                    if (rem == 2u) {
                        device const uint2 *p64[R];
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < R; ++j) p64[j] = reinterpret_cast<device const uint2 *>(w + w_row[j] - 2ul);
                        for (uint k = lane; k < k_fast; k += 32u) {
                            const float4 a0 = xp4[2u * k];
                            const float4 a1 = xp4[2u * k + 1u];
                            const uint k2 = 2u * k;
                            const uint k4 = 4u * k;
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < R; ++j) {
                                const uint2 q0 = p64[j][k2], q1 = p64[j][k2 + 1u];
                                const uint v4 = p32[j][k4 + 4u];
                                nemo_bf16_accum8_off2(q0.x, q0.y, q1.x, q1.y, v4, a0, a1, partial[j]);
                            }
                        }
                    } else {
                        for (uint k = lane; k < k_fast; k += 32u) {
                            const float4 a0 = xp4[2u * k];
                            const float4 a1 = xp4[2u * k + 1u];
                            const uint k4 = 4u * k;
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < R; ++j) {
                                nemo_bf16_accum8_off2(p32[j][k4], p32[j][k4 + 1u], p32[j][k4 + 2u], p32[j][k4 + 3u], p32[j][k4 + 4u], a0, a1, partial[j]);
                            }
                        }
                    }
                    if ((k_fast & 31u) == lane) {
                        const float4 a0 = xp4[2u * k_fast];
                        const float4 a1 = xp4[2u * k_fast + 1u];
                        const uint k4 = 4u * k_fast;
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < R; ++j) {
                            const uint v0 = p32[j][k4], v1 = p32[j][k4 + 1u], v2 = p32[j][k4 + 2u], v3 = p32[j][k4 + 3u];
                            const uint v4 = uint(*reinterpret_cast<device const ushort *>(w + w_row[j] + ulong(k_fast) * 16ul + 14ul));
                            nemo_bf16_accum8_off2(v0, v1, v2, v3, v4, a0, a1, partial[j]);
                        }
                    }
                }
            }
        } else {
            if (rem == 0u) {
                device const uint2 *p64[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p64[j] = reinterpret_cast<device const uint2 *>(w + w_row[j]);
                for (uint k = lane; k < k_steps; k += 32u) {
                    const ulong k8 = ulong(k) * 8ul;
                    float4 a0 = nemo_load_f4_arena(arena, x_row_off + k8), a1 = nemo_load_f4_arena(arena, x_row_off + k8 + 4ul);
                    if (round_bf16) { a0 = nemo_bf16_round4(a0); a1 = nemo_bf16_round4(a1); }
                    const uint k2 = 2u * k;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < R; ++j) {
                        const uint2 q0 = p64[j][k2], q1 = p64[j][k2 + 1u];
                        nemo_bf16_accum8(uint4(q0.x, q0.y, q1.x, q1.y), a0, a1, partial[j]);
                    }
                }
            } else if (rem == 4u) {
                device const uint *p32[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p32[j] = reinterpret_cast<device const uint *>(w + w_row[j]);
                for (uint k = lane; k < k_steps; k += 32u) {
                    const ulong k8 = ulong(k) * 8ul;
                    float4 a0 = nemo_load_f4_arena(arena, x_row_off + k8), a1 = nemo_load_f4_arena(arena, x_row_off + k8 + 4ul);
                    if (round_bf16) { a0 = nemo_bf16_round4(a0); a1 = nemo_bf16_round4(a1); }
                    const uint k4 = 4u * k;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < R; ++j) {
                        const uint4 raw(p32[j][k4], p32[j][k4 + 1u], p32[j][k4 + 2u], p32[j][k4 + 3u]);
                        nemo_bf16_accum8(raw, a0, a1, partial[j]);
                    }
                }
            } else {
                device const uint *p32[R];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < R; ++j) p32[j] = reinterpret_cast<device const uint *>(w + w_row[j] - 2ul);
                if (k_steps > 0u) {
                    const uint k_fast = k_steps - 1u;
                    for (uint k = lane; k < k_fast; k += 32u) {
                        const ulong k8 = ulong(k) * 8ul;
                        float4 a0 = nemo_load_f4_arena(arena, x_row_off + k8), a1 = nemo_load_f4_arena(arena, x_row_off + k8 + 4ul);
                        if (round_bf16) { a0 = nemo_bf16_round4(a0); a1 = nemo_bf16_round4(a1); }
                        const uint k4 = 4u * k;
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < R; ++j) {
                            nemo_bf16_accum8_off2(p32[j][k4], p32[j][k4 + 1u], p32[j][k4 + 2u], p32[j][k4 + 3u], p32[j][k4 + 4u], a0, a1, partial[j]);
                        }
                    }
                    if ((k_fast & 31u) == lane) {
                        const ulong k8 = ulong(k_fast) * 8ul;
                        float4 a0 = nemo_load_f4_arena(arena, x_row_off + k8), a1 = nemo_load_f4_arena(arena, x_row_off + k8 + 4ul);
                        if (round_bf16) { a0 = nemo_bf16_round4(a0); a1 = nemo_bf16_round4(a1); }
                        const uint k4 = 4u * k_fast;
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < R; ++j) {
                            const uint v0 = p32[j][k4], v1 = p32[j][k4 + 1u], v2 = p32[j][k4 + 2u], v3 = p32[j][k4 + 3u];
                            const uint v4 = uint(*reinterpret_cast<device const ushort *>(w + w_row[j] + ulong(k_fast) * 16ul + 14ul));
                            nemo_bf16_accum8_off2(v0, v1, v2, v3, v4, a0, a1, partial[j]);
                        }
                    }
                }
            }
        }
        device float *yp = arena + y_off + ulong(row) * ys;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < R; ++j) {
            const float sum = simd_sum(partial[j]);
            if (lane == 0u && col0 + j < m) yp[col0 + j] = round_out ? mk_bf16(sum) : sum;
        }
    }
}

// ---- 1. LayerNorm -----------------------------------------------------------
// Grid: rows * (n / m) * tg, group: tg = normThreads(m) (multiple of 32, 32..1024).
kernel void mk_nemo_layernorm(device float *arena [[buffer(0)]], device const uchar *w [[buffer(1)]],
                              device const uchar *bias [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                              uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                              uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red0[32], red1[32];
    if (p.m == 0u || p.n < p.m) return;
    const uint groups = p.n / p.m, r = tgid / groups, g = tgid % groups;
    if (r >= p.rows) return;
    const uint row = p.row0 + r, w_dt = p.flags & 3u, b_dt = (p.flags >> 2u) & 3u;
    device const float *x = arena + p.x_off + ulong(row) * p.x_stride + ulong(g) * p.m;
    device float *y = arena + p.y_off + ulong(row) * p.y_stride + ulong(g) * p.m;
    float sum = 0.0f;
    for (uint c = lid; c < p.m; c += tg) sum += x[c];
    const float mean = nemo_tg_sum(sum, simd, lane, tg, red0) / float(p.m);
    float vsum = 0.0f;
    for (uint c = lid; c < p.m; c += tg) { const float d = x[c] - mean; vsum = fma(d, d, vsum); }
    const float inv = metal::precise::rsqrt(nemo_tg_sum(vsum, simd, lane, tg, red1) / float(p.m) + p.eps);
    for (uint c = lid; c < p.m; c += tg)
        y[c] = fma((x[c] - mean) * inv, mk_load(w, p.addr0, w_dt, c), mk_load(bias, p.addr1, b_dt, c));
}

// ---- 2. Wide residual read --------------------------------------------------
// Grid: rows * n, group: min(rows * n, 256).
kernel void mk_nemo_wide_read(device float *arena [[buffer(0)]], device const uchar *rl [[buffer(1)]],
                              constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (p.n == 0u || gid >= p.rows * p.n) return;
    const uint r = gid / p.n, c = gid % p.n, row = p.row0 + r;
    const uint rl_dt = p.flags & 3u, sc = min(p.k, 8u);
    device const float *x = arena + p.x_off + ulong(row) * p.x_stride;
    float acc = 0.0f;
    for (uint s = 0u; s < sc; ++s) acc = fma(mk_sigmoid(mk_load(rl, p.addr0, rl_dt, s)), x[ulong(s) * p.n + c], acc);
    arena[p.y_off + ulong(row) * p.y_stride + c] = acc;
}

// ---- 3. Wide residual read + RMSNorm ----------------------------------------
// Grid: rows * tg, group: tg (<= 1024). 1-pass vec4 when (n/4) <= tg, 2-pass else.
kernel void mk_nemo_wide_read_norm(device float *arena [[buffer(0)]], device const uchar *rl [[buffer(1)]],
                                   device const uchar *norm_w [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                   uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32], tg_g[8];
    if (tgid >= p.rows || p.n == 0u) return;
    const uint row = p.row0 + tgid, rl_dt = p.flags & 3u, nw_dt = (p.flags >> 2u) & 3u, sc = min(p.k, 8u);
    device const float *x = arena + p.x_off + ulong(row) * p.x_stride;
    device float *y = arena + p.y_off + ulong(row) * p.y_stride;
    const bool vec4_ok = ((p.n & 3u) == 0u) && ((p.n >> 2u) <= tg) &&
                         (((p.x_off | p.x_stride | p.y_off | p.y_stride) & 3u) == 0u);
    if (sc == 3u) {
        const float g0 = mk_sigmoid(mk_load(rl, p.addr0, rl_dt, 0u));
        const float g1 = mk_sigmoid(mk_load(rl, p.addr0, rl_dt, 1u));
        const float g2 = mk_sigmoid(mk_load(rl, p.addr0, rl_dt, 2u));
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc = float4(0.0f);
            float sq = 0.0f;
            if (active) {
                const float4 s0 = *reinterpret_cast<device const float4 *>(x + c0);
                const float4 s1 = *reinterpret_cast<device const float4 *>(x + ulong(p.n) + c0);
                const float4 s2 = *reinterpret_cast<device const float4 *>(x + ulong(p.n) * 2ul + c0);
                acc = fma(g2, s2, fma(g1, s1, g0 * s0));
                sq = dot(acc, acc);
            }
            const float inv = metal::precise::rsqrt(nemo_tg_sum(sq, simd, lane, tg, red) / float(p.n) + p.eps);
            if (active) {
                const float4 nw = nemo_load_w4(norm_w, p.addr1, nw_dt, c0);
                *reinterpret_cast<device float4 *>(y + c0) = acc * inv * nw;
            }
        } else {
            float sq = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                const float acc = fma(g2, x[ulong(p.n) * 2ul + col], fma(g1, x[ulong(p.n) + col], g0 * x[col]));
                sq = fma(acc, acc, sq);
            }
            const float inv = metal::precise::rsqrt(nemo_tg_sum(sq, simd, lane, tg, red) / float(p.n) + p.eps);
            for (uint col = lid; col < p.n; col += tg) {
                const float acc = fma(g2, x[ulong(p.n) * 2ul + col], fma(g1, x[ulong(p.n) + col], g0 * x[col]));
                y[col] = acc * inv * mk_load(norm_w, p.addr1, nw_dt, col);
            }
        }
    } else {
        if (lid < sc) tg_g[lid] = mk_sigmoid(mk_load(rl, p.addr0, rl_dt, lid));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc = float4(0.0f);
            float sq = 0.0f;
            if (active) {
                for (uint s = 0u; s < sc; ++s) {
                    const float4 sv = *reinterpret_cast<device const float4 *>(x + ulong(s) * p.n + c0);
                    acc = fma(tg_g[s], sv, acc);
                }
                sq = dot(acc, acc);
            }
            const float inv = metal::precise::rsqrt(nemo_tg_sum(sq, simd, lane, tg, red) / float(p.n) + p.eps);
            if (active) {
                const float4 nw = nemo_load_w4(norm_w, p.addr1, nw_dt, c0);
                *reinterpret_cast<device float4 *>(y + c0) = acc * inv * nw;
            }
        } else {
            float sq = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float acc = 0.0f;
                for (uint s = 0u; s < sc; ++s) acc = fma(tg_g[s], x[ulong(s) * p.n + col], acc);
                sq = fma(acc, acc, sq);
            }
            const float inv = metal::precise::rsqrt(nemo_tg_sum(sq, simd, lane, tg, red) / float(p.n) + p.eps);
            for (uint col = lid; col < p.n; col += tg) {
                float acc = 0.0f;
                for (uint s = 0u; s < sc; ++s) acc = fma(tg_g[s], x[ulong(s) * p.n + col], acc);
                y[col] = acc * inv * mk_load(norm_w, p.addr1, nw_dt, col);
            }
        }
    }
}

// ---- 4. Dual wide residual read + RMSNorm -----------------------------------
// Grid: rows * tg, group: tg (<= 1024). Reads streams ONCE per element in vec4 fast path.
kernel void mk_nemo_wide_read2_norm(device float *arena [[buffer(0)]], device const uchar *rl1 [[buffer(1)]],
                                    device const uchar *nw1 [[buffer(2)]], device const uchar *rl2 [[buffer(3)]],
                                    device const uchar *nw2 [[buffer(4)]], constant MKNemo &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                    uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red1[32], red2[32], tg_g1[8], tg_g2[8];
    if (tgid >= p.rows || p.n == 0u) return;
    const uint row = p.row0 + tgid, sc = min(p.k, 8u), n_simd = (tg + 31u) / 32u;
    const uint rl1_dt = p.flags & 3u, nw1_dt = (p.flags >> 2u) & 3u;
    const uint rl2_dt = (p.flags >> 4u) & 3u, nw2_dt = (p.flags >> 6u) & 3u;
    device const float *x = arena + p.x_off + ulong(row) * p.x_stride;
    device float *y1 = arena + p.y_off + ulong(row) * p.y_stride;
    device float *y2 = arena + p.z_off + ulong(row) * p.z_stride;
    const bool vec4_ok = ((p.n & 3u) == 0u) && ((p.n >> 2u) <= tg) &&
                         (((p.x_off | p.x_stride | p.y_off | p.y_stride | p.z_off | p.z_stride) & 3u) == 0u);
    if (sc == 3u) {
        const float g10 = mk_sigmoid(mk_load(rl1, p.addr0, rl1_dt, 0u));
        const float g11 = mk_sigmoid(mk_load(rl1, p.addr0, rl1_dt, 1u));
        const float g12 = mk_sigmoid(mk_load(rl1, p.addr0, rl1_dt, 2u));
        const float g20 = mk_sigmoid(mk_load(rl2, p.addr2, rl2_dt, 0u));
        const float g21 = mk_sigmoid(mk_load(rl2, p.addr2, rl2_dt, 1u));
        const float g22 = mk_sigmoid(mk_load(rl2, p.addr2, rl2_dt, 2u));
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 a1 = float4(0.0f), a2 = float4(0.0f);
            float sq1 = 0.0f, sq2 = 0.0f;
            if (active) {
                const float4 s0 = *reinterpret_cast<device const float4 *>(x + c0);
                const float4 s1 = *reinterpret_cast<device const float4 *>(x + ulong(p.n) + c0);
                const float4 s2 = *reinterpret_cast<device const float4 *>(x + ulong(p.n) * 2ul + c0);
                a1 = fma(g12, s2, fma(g11, s1, g10 * s0));
                a2 = fma(g22, s2, fma(g21, s1, g20 * s0));
                sq1 = dot(a1, a1);
                sq2 = dot(a2, a2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux0);
            if (active) {
                const float4 w1 = nemo_load_w4(nw1, p.addr1, nw1_dt, c0);
                const float4 w2 = nemo_load_w4(nw2, p.addr3, nw2_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = a1 * inv1 * w1;
                *reinterpret_cast<device float4 *>(y2 + c0) = a2 * inv2 * w2;
            }
        } else {
            float sq1 = 0.0f, sq2 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                const float s0 = x[col], s1 = x[ulong(p.n) + col], s2 = x[ulong(p.n) * 2ul + col];
                const float a1 = fma(g12, s2, fma(g11, s1, g10 * s0));
                const float a2 = fma(g22, s2, fma(g21, s1, g20 * s0));
                sq1 = fma(a1, a1, sq1); sq2 = fma(a2, a2, sq2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux0);
            for (uint col = lid; col < p.n; col += tg) {
                const float s0 = x[col], s1 = x[ulong(p.n) + col], s2 = x[ulong(p.n) * 2ul + col];
                const float a1 = fma(g12, s2, fma(g11, s1, g10 * s0));
                const float a2 = fma(g22, s2, fma(g21, s1, g20 * s0));
                y1[col] = a1 * inv1 * mk_load(nw1, p.addr1, nw1_dt, col);
                y2[col] = a2 * inv2 * mk_load(nw2, p.addr3, nw2_dt, col);
            }
        }
    } else {
        if (lid < sc) {
            tg_g1[lid] = mk_sigmoid(mk_load(rl1, p.addr0, rl1_dt, lid));
            tg_g2[lid] = mk_sigmoid(mk_load(rl2, p.addr2, rl2_dt, lid));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 a1 = float4(0.0f), a2 = float4(0.0f);
            float sq1 = 0.0f, sq2 = 0.0f;
            if (active) {
                for (uint s = 0u; s < sc; ++s) {
                    const float4 sv = *reinterpret_cast<device const float4 *>(x + ulong(s) * p.n + c0);
                    a1 = fma(tg_g1[s], sv, a1); a2 = fma(tg_g2[s], sv, a2);
                }
                sq1 = dot(a1, a1);
                sq2 = dot(a2, a2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux0);
            if (active) {
                const float4 w1 = nemo_load_w4(nw1, p.addr1, nw1_dt, c0);
                const float4 w2 = nemo_load_w4(nw2, p.addr3, nw2_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = a1 * inv1 * w1;
                *reinterpret_cast<device float4 *>(y2 + c0) = a2 * inv2 * w2;
            }
        } else {
            float sq1 = 0.0f, sq2 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float a1 = 0.0f, a2 = 0.0f;
                for (uint s = 0u; s < sc; ++s) {
                    const float sv = x[ulong(s) * p.n + col];
                    a1 = fma(tg_g1[s], sv, a1); a2 = fma(tg_g2[s], sv, a2);
                }
                sq1 = fma(a1, a1, sq1); sq2 = fma(a2, a2, sq2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux0);
            for (uint col = lid; col < p.n; col += tg) {
                float a1 = 0.0f, a2 = 0.0f;
                for (uint s = 0u; s < sc; ++s) {
                    const float sv = x[ulong(s) * p.n + col];
                    a1 = fma(tg_g1[s], sv, a1); a2 = fma(tg_g2[s], sv, a2);
                }
                y1[col] = a1 * inv1 * mk_load(nw1, p.addr1, nw1_dt, col);
                y2[col] = a2 * inv2 * mk_load(nw2, p.addr3, nw2_dt, col);
            }
        }
    }
}

// ---- 5. Wide residual write -------------------------------------------------
// Grid: rows * n, group: min(rows * n, 256).
kernel void mk_nemo_wide_write(device float *arena [[buffer(0)]], device const uchar *wl [[buffer(1)]],
                               device const uchar *ret [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                               uint gid [[thread_position_in_grid]]) {
    if (p.n == 0u || gid >= p.rows * p.n) return;
    const uint r = gid / p.n, c = gid % p.n, row = p.row0 + r;
    const uint wl_dt = p.flags & 3u, ret_dt = (p.flags >> 2u) & 3u, sc = min(p.k, 8u);
    float d = arena[p.y_off + ulong(row) * p.y_stride + c];
    if ((p.flags & 16u) != 0u) d += arena[p.z_off + ulong(row) * p.z_stride + c];
    device float *streams = arena + p.x_off + ulong(row) * p.x_stride;
    for (uint s = 0u; s < sc; ++s) {
        const float w_f = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, s));
        const float r_f = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, s));
        const ulong off = ulong(s) * p.n + c;
        streams[off] = fma(w_f, d, r_f * streams[off]);
    }
}

// Grid: rows * (n / 4), group: min(rows * (n / 4), 256). Requires n and all view offs/strides % 4 == 0.
kernel void mk_nemo_wide_write_vec4(device float *arena [[buffer(0)]], device const uchar *wl [[buffer(1)]],
                                    device const uchar *ret [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]]) {
    const uint n4 = p.n >> 2u;
    if (n4 == 0u || gid >= p.rows * n4) return;
    const uint r = gid / n4, c4 = gid % n4, row = p.row0 + r, c0 = c4 * 4u;
    const uint wl_dt = p.flags & 3u, ret_dt = (p.flags >> 2u) & 3u, sc = min(p.k, 8u);
    float4 d = *reinterpret_cast<device const float4 *>(arena + p.y_off + ulong(row) * p.y_stride + c0);
    if ((p.flags & 16u) != 0u) d += *reinterpret_cast<device const float4 *>(arena + p.z_off + ulong(row) * p.z_stride + c0);
    device float *streams = arena + p.x_off + ulong(row) * p.x_stride;
    for (uint s = 0u; s < sc; ++s) {
        const float w_f = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, s));
        const float r_f = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, s));
        device float4 *sp = reinterpret_cast<device float4 *>(streams + ulong(s) * p.n + c0);
        *sp = fma(w_f, d, r_f * (*sp));
    }
}

// ---- 5b. Fused wide residual write + read + RMSNorm -------------------------
// Buffers: [0=arena, 1=wl, 2=ret, 3=rl, 4=nw, 8=MKNemo]. Grid: rows * tg, group: tg (<= 1024).
kernel void mk_nemo_wide_write_read_norm(device float *arena [[buffer(0)]], device const uchar *wl [[buffer(1)]],
                                         device const uchar *ret [[buffer(2)]], device const uchar *rl [[buffer(3)]],
                                         device const uchar *nw [[buffer(4)]], constant MKNemo &p [[buffer(8)]],
                                         uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                         uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32], tg_wf[8], tg_rf[8], tg_r1f[8];
    if (tgid >= p.rows || p.n == 0u) return;
    const uint row = p.row0 + tgid, sc = min(p.k, 8u);
    const uint wl_dt = p.flags & 3u, ret_dt = (p.flags >> 2u) & 3u;
    const uint rl_dt = (p.flags >> 4u) & 3u, nw_dt = (p.flags >> 6u) & 3u;
    const bool has_d2 = (p.flags & 0x10000u) != 0u;
    device float *streams = arena + p.x_off + ulong(row) * p.x_stride;
    device const float *d1 = arena + p.y_off + ulong(row) * p.y_stride;
    device const float *d2 = arena + p.z_off + ulong(row) * p.z_stride;
    device float *y1 = arena + p.w_off + ulong(row) * p.w_stride;
    const bool vec4_ok = ((p.n & 3u) == 0u) && ((p.n >> 2u) <= tg) &&
                         (((p.x_off | p.x_stride | p.y_off | p.y_stride | p.w_off | p.w_stride) & 3u) == 0u) &&
                         (!has_d2 || (((p.z_off | p.z_stride) & 3u) == 0u));
    if (sc == 3u) {
        const float wf0 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 0u));
        const float wf1 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 1u));
        const float wf2 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 2u));
        const float rf0 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 0u));
        const float rf1 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 1u));
        const float rf2 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 2u));
        const float r1f0 = mk_sigmoid(mk_load(rl, p.addr2, rl_dt, 0u));
        const float r1f1 = mk_sigmoid(mk_load(rl, p.addr2, rl_dt, 1u));
        const float r1f2 = mk_sigmoid(mk_load(rl, p.addr2, rl_dt, 2u));
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc1 = float4(0.0f);
            float sq1 = 0.0f;
            if (active) {
                float4 d = *reinterpret_cast<device const float4 *>(d1 + c0);
                if (has_d2) d += *reinterpret_cast<device const float4 *>(d2 + c0);
                device float4 *sp0 = reinterpret_cast<device float4 *>(streams + c0);
                device float4 *sp1 = reinterpret_cast<device float4 *>(streams + ulong(p.n) + c0);
                device float4 *sp2 = reinterpret_cast<device float4 *>(streams + ulong(p.n) * 2ul + c0);
                const float4 sv0 = fma(wf0, d, rf0 * (*sp0)); *sp0 = sv0;
                acc1 = r1f0 * sv0;
                const float4 sv1 = fma(wf1, d, rf1 * (*sp1)); *sp1 = sv1;
                acc1 = fma(r1f1, sv1, acc1);
                const float4 sv2 = fma(wf2, d, rf2 * (*sp2)); *sp2 = sv2;
                acc1 = fma(r1f2, sv2, acc1);
                sq1 = dot(acc1, acc1);
            }
            const float inv1 = metal::precise::rsqrt(nemo_tg_sum(sq1, simd, lane, tg, red) / float(p.n) + p.eps);
            if (active) {
                const float4 nw4 = nemo_load_w4(nw, p.addr3, nw_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = acc1 * inv1 * nw4;
            }
        } else {
            float sq1 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float d = d1[col];
                if (has_d2) d += d2[col];
                const ulong o1 = ulong(p.n) + col, o2 = ulong(p.n) * 2ul + col;
                const float sv0 = fma(wf0, d, rf0 * streams[col]); streams[col] = sv0;
                const float sv1 = fma(wf1, d, rf1 * streams[o1]); streams[o1] = sv1;
                const float sv2 = fma(wf2, d, rf2 * streams[o2]); streams[o2] = sv2;
                const float acc1 = fma(r1f2, sv2, fma(r1f1, sv1, r1f0 * sv0));
                sq1 = fma(acc1, acc1, sq1);
            }
            const float inv1 = metal::precise::rsqrt(nemo_tg_sum(sq1, simd, lane, tg, red) / float(p.n) + p.eps);
            for (uint col = lid; col < p.n; col += tg) {
                const float acc1 = fma(r1f2, streams[ulong(p.n) * 2ul + col],
                                       fma(r1f1, streams[ulong(p.n) + col], r1f0 * streams[col]));
                y1[col] = acc1 * inv1 * mk_load(nw, p.addr3, nw_dt, col);
            }
        }
    } else {
        if (lid < sc) {
            tg_wf[lid] = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, lid));
            tg_rf[lid] = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, lid));
            tg_r1f[lid] = mk_sigmoid(mk_load(rl, p.addr2, rl_dt, lid));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc1 = float4(0.0f);
            float sq1 = 0.0f;
            if (active) {
                float4 d = *reinterpret_cast<device const float4 *>(d1 + c0);
                if (has_d2) d += *reinterpret_cast<device const float4 *>(d2 + c0);
                for (uint s = 0u; s < sc; ++s) {
                    device float4 *sp = reinterpret_cast<device float4 *>(streams + ulong(s) * p.n + c0);
                    const float4 sv = fma(tg_wf[s], d, tg_rf[s] * (*sp));
                    *sp = sv;
                    acc1 = fma(tg_r1f[s], sv, acc1);
                }
                sq1 = dot(acc1, acc1);
            }
            const float inv1 = metal::precise::rsqrt(nemo_tg_sum(sq1, simd, lane, tg, red) / float(p.n) + p.eps);
            if (active) {
                const float4 nw4 = nemo_load_w4(nw, p.addr3, nw_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = acc1 * inv1 * nw4;
            }
        } else {
            float sq1 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float d = d1[col];
                if (has_d2) d += d2[col];
                float acc1 = 0.0f;
                for (uint s = 0u; s < sc; ++s) {
                    const ulong off = ulong(s) * p.n + col;
                    const float sv = fma(tg_wf[s], d, tg_rf[s] * streams[off]);
                    streams[off] = sv;
                    acc1 = fma(tg_r1f[s], sv, acc1);
                }
                sq1 = fma(acc1, acc1, sq1);
            }
            const float inv1 = metal::precise::rsqrt(nemo_tg_sum(sq1, simd, lane, tg, red) / float(p.n) + p.eps);
            for (uint col = lid; col < p.n; col += tg) {
                float acc1 = 0.0f;
                for (uint s = 0u; s < sc; ++s) acc1 = fma(tg_r1f[s], streams[ulong(s) * p.n + col], acc1);
                y1[col] = acc1 * inv1 * mk_load(nw, p.addr3, nw_dt, col);
            }
        }
    }
}

// ---- 5c. Fused wide residual write + dual read + RMSNorm --------------------
// Buffers: [0=arena, 1=wl, 2=ret, 3=rl1, 4=nw1, 5=rl2, 6=nw2, 8=MKNemo]. Grid: rows * tg, group: tg (<= 1024).
kernel void mk_nemo_wide_write_read2_norm(device float *arena [[buffer(0)]], device const uchar *wl [[buffer(1)]],
                                          device const uchar *ret [[buffer(2)]], device const uchar *rl1 [[buffer(3)]],
                                          device const uchar *nw1 [[buffer(4)]], device const uchar *rl2 [[buffer(5)]],
                                          device const uchar *nw2 [[buffer(6)]], constant MKNemo &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                          uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red1[32], red2[32], tg_wf[8], tg_rf[8], tg_r1f[8], tg_r2f[8];
    if (tgid >= p.rows || p.n == 0u) return;
    const uint row = p.row0 + tgid, sc = min(p.k, 8u), n_simd = (tg + 31u) / 32u;
    const uint wl_dt = p.flags & 3u, ret_dt = (p.flags >> 2u) & 3u;
    const uint rl1_dt = (p.flags >> 4u) & 3u, nw1_dt = (p.flags >> 6u) & 3u;
    const uint rl2_dt = (p.flags >> 8u) & 3u, nw2_dt = (p.flags >> 10u) & 3u;
    const bool has_d2 = (p.flags & 0x10000u) != 0u;
    device float *streams = arena + p.x_off + ulong(row) * p.x_stride;
    device const float *d1 = arena + p.y_off + ulong(row) * p.y_stride;
    device const float *d2 = arena + p.z_off + ulong(row) * p.z_stride;
    device float *y1 = arena + p.w_off + ulong(row) * p.w_stride;
    device float *y2 = arena + p.u_off + ulong(row) * p.v_off;
    const bool vec4_ok = ((p.n & 3u) == 0u) && ((p.n >> 2u) <= tg) &&
                         (((p.x_off | p.x_stride | p.y_off | p.y_stride | p.w_off | p.w_stride | p.u_off | p.v_off) & 3u) == 0u) &&
                         (!has_d2 || (((p.z_off | p.z_stride) & 3u) == 0u));
    if (sc == 3u) {
        const float wf0 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 0u));
        const float wf1 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 1u));
        const float wf2 = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, 2u));
        const float rf0 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 0u));
        const float rf1 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 1u));
        const float rf2 = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, 2u));
        const float r1f0 = mk_sigmoid(mk_load(rl1, p.addr2, rl1_dt, 0u));
        const float r1f1 = mk_sigmoid(mk_load(rl1, p.addr2, rl1_dt, 1u));
        const float r1f2 = mk_sigmoid(mk_load(rl1, p.addr2, rl1_dt, 2u));
        const float r2f0 = mk_sigmoid(mk_load(rl2, p.addr4, rl2_dt, 0u));
        const float r2f1 = mk_sigmoid(mk_load(rl2, p.addr4, rl2_dt, 1u));
        const float r2f2 = mk_sigmoid(mk_load(rl2, p.addr4, rl2_dt, 2u));
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc1 = float4(0.0f), acc2 = float4(0.0f);
            float sq1 = 0.0f, sq2 = 0.0f;
            if (active) {
                float4 d = *reinterpret_cast<device const float4 *>(d1 + c0);
                if (has_d2) d += *reinterpret_cast<device const float4 *>(d2 + c0);
                device float4 *sp0 = reinterpret_cast<device float4 *>(streams + c0);
                device float4 *sp1 = reinterpret_cast<device float4 *>(streams + ulong(p.n) + c0);
                device float4 *sp2 = reinterpret_cast<device float4 *>(streams + ulong(p.n) * 2ul + c0);
                const float4 sv0 = fma(wf0, d, rf0 * (*sp0)); *sp0 = sv0;
                acc1 = r1f0 * sv0; acc2 = r2f0 * sv0;
                const float4 sv1 = fma(wf1, d, rf1 * (*sp1)); *sp1 = sv1;
                acc1 = fma(r1f1, sv1, acc1); acc2 = fma(r2f1, sv1, acc2);
                const float4 sv2 = fma(wf2, d, rf2 * (*sp2)); *sp2 = sv2;
                acc1 = fma(r1f2, sv2, acc1); acc2 = fma(r2f2, sv2, acc2);
                sq1 = dot(acc1, acc1);
                sq2 = dot(acc2, acc2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux1);
            if (active) {
                const float4 w1 = nemo_load_w4(nw1, p.addr3, nw1_dt, c0);
                const float4 w2 = nemo_load_w4(nw2, p.addr5, nw2_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = acc1 * inv1 * w1;
                *reinterpret_cast<device float4 *>(y2 + c0) = acc2 * inv2 * w2;
            }
        } else {
            float sq1 = 0.0f, sq2 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float d = d1[col];
                if (has_d2) d += d2[col];
                const ulong o1 = ulong(p.n) + col, o2 = ulong(p.n) * 2ul + col;
                const float sv0 = fma(wf0, d, rf0 * streams[col]); streams[col] = sv0;
                const float sv1 = fma(wf1, d, rf1 * streams[o1]); streams[o1] = sv1;
                const float sv2 = fma(wf2, d, rf2 * streams[o2]); streams[o2] = sv2;
                const float acc1 = fma(r1f2, sv2, fma(r1f1, sv1, r1f0 * sv0));
                const float acc2 = fma(r2f2, sv2, fma(r2f1, sv1, r2f0 * sv0));
                sq1 = fma(acc1, acc1, sq1); sq2 = fma(acc2, acc2, sq2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux1);
            for (uint col = lid; col < p.n; col += tg) {
                const float sv0 = streams[col], sv1 = streams[ulong(p.n) + col], sv2 = streams[ulong(p.n) * 2ul + col];
                const float acc1 = fma(r1f2, sv2, fma(r1f1, sv1, r1f0 * sv0));
                const float acc2 = fma(r2f2, sv2, fma(r2f1, sv1, r2f0 * sv0));
                y1[col] = acc1 * inv1 * mk_load(nw1, p.addr3, nw1_dt, col);
                y2[col] = acc2 * inv2 * mk_load(nw2, p.addr5, nw2_dt, col);
            }
        }
    } else {
        if (lid < sc) {
            tg_wf[lid] = 2.0f * mk_sigmoid(mk_load(wl, p.addr0, wl_dt, lid));
            tg_rf[lid] = 1.0f - p.aux0 * mk_sigmoid(-mk_load(ret, p.addr1, ret_dt, lid));
            tg_r1f[lid] = mk_sigmoid(mk_load(rl1, p.addr2, rl1_dt, lid));
            tg_r2f[lid] = mk_sigmoid(mk_load(rl2, p.addr4, rl2_dt, lid));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec4_ok) {
            const uint n4 = p.n >> 2u;
            const bool active = (lid < n4);
            const uint c0 = lid * 4u;
            float4 acc1 = float4(0.0f), acc2 = float4(0.0f);
            float sq1 = 0.0f, sq2 = 0.0f;
            if (active) {
                float4 d = *reinterpret_cast<device const float4 *>(d1 + c0);
                if (has_d2) d += *reinterpret_cast<device const float4 *>(d2 + c0);
                for (uint s = 0u; s < sc; ++s) {
                    device float4 *sp = reinterpret_cast<device float4 *>(streams + ulong(s) * p.n + c0);
                    const float4 sv = fma(tg_wf[s], d, tg_rf[s] * (*sp));
                    *sp = sv;
                    acc1 = fma(tg_r1f[s], sv, acc1);
                    acc2 = fma(tg_r2f[s], sv, acc2);
                }
                sq1 = dot(acc1, acc1);
                sq2 = dot(acc2, acc2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux1);
            if (active) {
                const float4 w1 = nemo_load_w4(nw1, p.addr3, nw1_dt, c0);
                const float4 w2 = nemo_load_w4(nw2, p.addr5, nw2_dt, c0);
                *reinterpret_cast<device float4 *>(y1 + c0) = acc1 * inv1 * w1;
                *reinterpret_cast<device float4 *>(y2 + c0) = acc2 * inv2 * w2;
            }
        } else {
            float sq1 = 0.0f, sq2 = 0.0f;
            for (uint col = lid; col < p.n; col += tg) {
                float d = d1[col];
                if (has_d2) d += d2[col];
                float acc1 = 0.0f, acc2 = 0.0f;
                for (uint s = 0u; s < sc; ++s) {
                    const ulong off = ulong(s) * p.n + col;
                    const float sv = fma(tg_wf[s], d, tg_rf[s] * streams[off]);
                    streams[off] = sv;
                    acc1 = fma(tg_r1f[s], sv, acc1);
                    acc2 = fma(tg_r2f[s], sv, acc2);
                }
                sq1 = fma(acc1, acc1, sq1); sq2 = fma(acc2, acc2, sq2);
            }
            const float s1 = simd_sum(sq1), s2 = simd_sum(sq2);
            if (lane == 0u) { red1[simd] = s1; red2[simd] = s2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv1 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red1[lane] : 0.0f) / float(p.n) + p.eps);
            const float inv2 = metal::precise::rsqrt(simd_sum((lane < n_simd) ? red2[lane] : 0.0f) / float(p.n) + p.aux1);
            for (uint col = lid; col < p.n; col += tg) {
                float acc1 = 0.0f, acc2 = 0.0f;
                for (uint s = 0u; s < sc; ++s) {
                    const float sv = streams[ulong(s) * p.n + col];
                    acc1 = fma(tg_r1f[s], sv, acc1);
                    acc2 = fma(tg_r2f[s], sv, acc2);
                }
                y1[col] = acc1 * inv1 * mk_load(nw1, p.addr3, nw1_dt, col);
                y2[col] = acc2 * inv2 * mk_load(nw2, p.addr5, nw2_dt, col);
            }
        }
    }
}

// ---- 6. Clamped ReLU^2 ------------------------------------------------------
// Grid: rows * n, group: min(rows * n, 256).
kernel void mk_nemo_clamped_relu2(device float *arena [[buffer(0)]], constant MKNemo &p [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (p.n == 0u || gid >= p.rows * p.n) return;
    const uint r = gid / p.n, c = gid % p.n, row = p.row0 + r;
    arena[p.y_off + ulong(row) * p.y_stride + c] =
        nemo_clamped_relu2_val(arena[p.x_off + ulong(row) * p.x_stride + c], p.aux0, (p.flags & 1u) != 0u);
}

// ---- 7. MoE router top-k ----------------------------------------------------
// Grid: rows * 256, group: 256 (1 TG/row, up to 8 experts/thread, n <= 2048, topk <= 32).
kernel void mk_nemo_route_topk(device float *arena [[buffer(0)]], device const uchar *correction [[buffer(1)]],
                               constant MKNemo &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_bv[8], tg_win_raw, tg_chosen[32];
    threadgroup uint tg_bid[8], tg_win_id, tg_winners[32];
    if (tgid >= p.rows || p.n == 0u) return;
    const uint row = p.row0 + tgid, corr_dt = p.flags & 3u, tk = min(p.topk, min(p.n, 32u));
    if (tk == 0u) return;
    device const float *logits = arena + p.x_off + ulong(row) * p.x_stride;
    device float *out = arena + p.y_off + ulong(row) * p.y_stride;

    float b_val[8], r_val[8];
    bool alive[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = lid + i * 256u;
        if (idx < p.n) {
            float raw = mk_sigmoid(logits[idx]);
            float biased = raw + mk_load(correction, p.addr0, corr_dt, idx);
            if (!isfinite(biased) || !isfinite(raw)) { biased = -INFINITY; raw = 0.0f; }
            b_val[i] = biased; r_val[i] = raw; alive[i] = true;
        } else { b_val[i] = -INFINITY; r_val[i] = 0.0f; alive[i] = false; }
    }
    for (uint slot = 0u; slot < tk; ++slot) {
        float best_v = -INFINITY;
        uint best_id = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = lid + i * 256u;
            if (alive[i] && (b_val[i] > best_v || (b_val[i] == best_v && idx < best_id))) {
                best_v = b_val[i]; best_id = idx;
            }
        }
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, ushort(off));
            const uint oid = simd_shuffle_xor(best_id, ushort(off));
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        if (lane == 0u) { tg_bv[simd] = best_v; tg_bid[simd] = best_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float sv = (lane < 8u) ? tg_bv[lane] : -INFINITY;
            uint sid = (lane < 8u) ? tg_bid[lane] : 0xffffffffu;
            #pragma clang loop unroll(full)
            for (uint off = 4u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(sv, ushort(off));
                const uint oid = simd_shuffle_xor(sid, ushort(off));
                if (ov > sv || (ov == sv && oid < sid)) { sv = ov; sid = oid; }
            }
            if (lane == 0u) tg_win_id = sid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint win_id = tg_win_id;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i)
            if (alive[i] && (lid + i * 256u) == win_id) { tg_win_raw = r_val[i]; alive[i] = false; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) { tg_winners[slot] = win_id; tg_chosen[slot] = tg_win_raw; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < tk; ++s) total += tg_chosen[s];
        const float denom = total + p.eps;
        const bool valid = (denom > 0.0f) && isfinite(denom);
        for (uint s = 0u; s < tk; ++s) {
            out[s] = float(tg_winners[s]);
            out[tk + s] = valid ? (tg_chosen[s] / denom * p.scale) : 0.0f;
        }
    }
}

// 2-stage 8-SIMD zero-spill router top-k for n <= 512 && topk <= 16.
// Grid: rows * 256, group: 256 (1 TG barrier total, zero dynamic register arrays).
kernel void mk_nemo_route_topk_fast(device float *arena [[buffer(0)]], device const uchar *correction [[buffer(1)]],
                                    constant MKNemo &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_cb[128], tg_cr[128], tg_out_raw[16];
    threadgroup uint tg_cid[128], tg_out_id[16];
    if (tgid >= p.rows || p.n == 0u || p.n > 512u) return;
    const uint row = p.row0 + tgid, corr_dt = p.flags & 3u, tk = min(p.topk, min(p.n, 16u));
    if (tk == 0u) return;
    device const float *logits = arena + p.x_off + ulong(row) * p.x_stride;
    device float *out = arena + p.y_off + ulong(row) * p.y_stride;

    const uint idx0 = lid, idx1 = lid + 256u;
    float b0 = -INFINITY, r0 = 0.0f; bool a0 = false;
    if (idx0 < p.n) {
        float raw = mk_sigmoid(logits[idx0]);
        float biased = raw + mk_load(correction, p.addr0, corr_dt, idx0);
        if (!isfinite(biased) || !isfinite(raw)) { biased = -INFINITY; raw = 0.0f; }
        b0 = biased; r0 = raw; a0 = true;
    }
    float b1 = -INFINITY, r1 = 0.0f; bool a1 = false;
    if (idx1 < p.n) {
        float raw = mk_sigmoid(logits[idx1]);
        float biased = raw + mk_load(correction, p.addr0, corr_dt, idx1);
        if (!isfinite(biased) || !isfinite(raw)) { biased = -INFINITY; raw = 0.0f; }
        b1 = biased; r1 = raw; a1 = true;
    }
    for (uint s = 0u; s < tk; ++s) {
        float best_v = -INFINITY;
        uint best_id = 0xffffffffu;
        if (a0 && (b0 > best_v || (b0 == best_v && idx0 < best_id))) { best_v = b0; best_id = idx0; }
        if (a1 && (b1 > best_v || (b1 == best_v && idx1 < best_id))) { best_v = b1; best_id = idx1; }
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, ushort(off));
            const uint oid = simd_shuffle_xor(best_id, ushort(off));
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        if (best_id != 0xffffffffu) {
            float my_raw = 0.0f;
            if (a0 && idx0 == best_id) { my_raw = r0; a0 = false; }
            else if (a1 && idx1 == best_id) { my_raw = r1; a1 = false; }
            const float win_raw = simd_broadcast(my_raw, ushort(best_id & 31u));
            if (lane == 0u) {
                tg_cb[simd * tk + s] = best_v;
                tg_cr[simd * tk + s] = win_raw;
                tg_cid[simd * tk + s] = best_id;
            }
        } else {
            if (lane == 0u) {
                tg_cb[simd * tk + s] = -INFINITY;
                tg_cr[simd * tk + s] = 0.0f;
                tg_cid[simd * tk + s] = 0xffffffffu;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const uint total_cands = 8u * tk;
        const uint p0 = lane, p1 = lane + 32u, p2 = lane + 64u, p3 = lane + 96u;
        float c0 = -INFINITY, cr0 = 0.0f; uint ci0 = 0xffffffffu; bool ca0 = false;
        float c1 = -INFINITY, cr1 = 0.0f; uint ci1 = 0xffffffffu; bool ca1 = false;
        float c2 = -INFINITY, cr2 = 0.0f; uint ci2 = 0xffffffffu; bool ca2 = false;
        float c3 = -INFINITY, cr3 = 0.0f; uint ci3 = 0xffffffffu; bool ca3 = false;
        if (p0 < total_cands) { ci0 = tg_cid[p0]; if (ci0 != 0xffffffffu) { c0 = tg_cb[p0]; cr0 = tg_cr[p0]; ca0 = true; } }
        if (p1 < total_cands) { ci1 = tg_cid[p1]; if (ci1 != 0xffffffffu) { c1 = tg_cb[p1]; cr1 = tg_cr[p1]; ca1 = true; } }
        if (p2 < total_cands) { ci2 = tg_cid[p2]; if (ci2 != 0xffffffffu) { c2 = tg_cb[p2]; cr2 = tg_cr[p2]; ca2 = true; } }
        if (p3 < total_cands) { ci3 = tg_cid[p3]; if (ci3 != 0xffffffffu) { c3 = tg_cb[p3]; cr3 = tg_cr[p3]; ca3 = true; } }
        for (uint s = 0u; s < tk; ++s) {
            float best_v = -INFINITY;
            uint best_id = 0xffffffffu, best_slot = 0xffffffffu;
            if (ca0 && (c0 > best_v || (c0 == best_v && ci0 < best_id))) { best_v = c0; best_id = ci0; best_slot = p0; }
            if (ca1 && (c1 > best_v || (c1 == best_v && ci1 < best_id))) { best_v = c1; best_id = ci1; best_slot = p1; }
            if (ca2 && (c2 > best_v || (c2 == best_v && ci2 < best_id))) { best_v = c2; best_id = ci2; best_slot = p2; }
            if (ca3 && (c3 > best_v || (c3 == best_v && ci3 < best_id))) { best_v = c3; best_id = ci3; best_slot = p3; }
            #pragma clang loop unroll(full)
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(best_v, ushort(off));
                const uint oid = simd_shuffle_xor(best_id, ushort(off));
                const uint oslot = simd_shuffle_xor(best_slot, ushort(off));
                if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; best_slot = oslot; }
            }
            if (best_id != 0xffffffffu) {
                float my_raw = 0.0f;
                if (ca0 && best_slot == p0) { my_raw = cr0; ca0 = false; }
                else if (ca1 && best_slot == p1) { my_raw = cr1; ca1 = false; }
                else if (ca2 && best_slot == p2) { my_raw = cr2; ca2 = false; }
                else if (ca3 && best_slot == p3) { my_raw = cr3; ca3 = false; }
                const float win_raw = simd_broadcast(my_raw, ushort(best_slot & 31u));
                if (lane == 0u) { tg_out_id[s] = best_id; tg_out_raw[s] = win_raw; }
            }
        }
        if (lane == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < tk; ++s) total += tg_out_raw[s];
            const float denom = total + p.eps;
            const bool valid = (denom > 0.0f) && isfinite(denom);
            for (uint s = 0u; s < tk; ++s) {
                out[s] = float(tg_out_id[s]);
                out[tk + s] = valid ? (tg_out_raw[s] / denom * p.scale) : 0.0f;
            }
        }
    }
}

// ---- 8. MXFP4 routed expert up + clamped ReLU^2 -----------------------------
// Grid: rows * topk * ((m + 3) / 4) * 32, group: min(grid, 64) (4 rows/simdgroup).
kernel void mk_nemo_mxfp4_up(device float *arena [[buffer(0)]], device const NemoPtr *weight_ptrs [[buffer(1)]],
                             device const NemoPtr *scale_ptrs [[buffer(2)]], device const ulong *weight_vas [[buffer(3)]],
                             constant MKNemo &p [[buffer(8)]],
                             uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u) return;
    const uint m_tiles = (p.m + 3u) / 4u, sg_id = gid / 32u;
    if (sg_id >= p.rows * p.topk * m_tiles) return;
    const uint tile = sg_id % m_tiles, rt = sg_id / m_tiles;
    const uint route_idx = rt % p.topk, r = rt / p.topk, row = p.row0 + r, out_row0 = tile * 4u;
    device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(route_idx) * p.m;
    const float rid = arena[p.z_off + ulong(row) * p.z_stride + route_idx];
    const uint eid = (rid >= 0.0f && rid < float(p.k)) ? uint(rid) : p.k;
    if (eid >= p.k) {
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (out_row0 + j < p.m) yp[out_row0 + j] = 0.0f;
        }
        return;
    }

    const uint n_words = p.n / 8u;
    const ulong row_w_stride = ulong(p.n / 2u), row_s_stride = ulong(p.n / 32u);
    device const uchar *w_base = weight_ptrs[eid].p;
    device const uchar *s_base = scale_ptrs[eid].p;
    const ulong va = weight_vas[eid];
    const uint w_al = uint(va & 3ul);
    device const uchar *w_row[4];
    device const uchar *s_row[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const ulong rr = ulong(min(out_row0 + j, p.m - 1u));
        w_row[j] = w_base + rr * row_w_stride; s_row[j] = s_base + rr * row_s_stride;
    }
    const ulong x_row_off = ulong(p.x_off) + ulong(row) * p.x_stride;
    const bool x_al4 = ((x_row_off & 3ul) == 0ul);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (w_al == 0u && x_al4) {
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const float4 a0 = xp4[2u * w_i];
            const float4 a1 = xp4[2u * w_i + 1u];
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint cw = reinterpret_cast<device const uint *>(w_row[j])[w_i];
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    } else if (w_al == 2u && x_al4) {
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const float4 a0 = xp4[2u * w_i];
            const float4 a1 = xp4[2u * w_i + 1u];
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                device const ushort *p16 = reinterpret_cast<device const ushort *>(w_row[j]) + ulong(w_i) * 2ul;
                const uint cw = uint(p16[0]) | (uint(p16[1]) << 16u);
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    } else {
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const ulong x_off = ulong(w_i) * 8ul;
            const float4 a0 = nemo_load_f4_arena(arena, x_row_off + x_off);
            const float4 a1 = nemo_load_f4_arena(arena, x_row_off + x_off + 4ul);
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint cw = nemo_load4_ptr(w_row[j] + ulong(w_i) * 4ul, w_al);
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    }
    const bool round_bf16 = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(acc[j]);
        if (lane == 0u && out_row0 + j < p.m) yp[out_row0 + j] = nemo_clamped_relu2_val(sum, p.aux0, round_bf16);
    }
}

// Large-K (hidden >= 1024) split of mk_nemo_mxfp4_up so the uint4 a0..a7 path
// doesn't inflate live registers in Nano's zero-spill p.n == 768 decode kernel.
// Grid: rows * topk * ((m + 3) / 4) * 32, group: min(grid, 64) (4 rows/simdgroup).
kernel void mk_nemo_mxfp4_up_k1024_al16(device float *arena [[buffer(0)]], device const NemoPtr *weight_ptrs [[buffer(1)]],
                                        device const NemoPtr *scale_ptrs [[buffer(2)]], device const ulong *weight_vas [[buffer(3)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.n == 0u || p.m == 0u || p.topk == 0u) return;
    const uint m_tiles = (p.m + 3u) / 4u, sg_id = gid / 32u;
    if (sg_id >= p.rows * p.topk * m_tiles) return;
    const uint tile = sg_id % m_tiles, rt = sg_id / m_tiles;
    const uint route_idx = rt % p.topk, r = rt / p.topk, row = p.row0 + r, out_row0 = tile * 4u;
    device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(route_idx) * p.m;
    const float rid = arena[p.z_off + ulong(row) * p.z_stride + route_idx];
    const uint eid = (rid >= 0.0f && rid < float(p.k)) ? uint(rid) : p.k;
    if (eid >= p.k) {
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (out_row0 + j < p.m) yp[out_row0 + j] = 0.0f;
        }
        return;
    }

    const uint n_words = p.n / 8u;
    const ulong row_w_stride = ulong(p.n / 2u), row_s_stride = ulong(p.n / 32u);
    device const uchar *w_base = weight_ptrs[eid].p;
    device const uchar *s_base = scale_ptrs[eid].p;
    const ulong va = weight_vas[eid];
    const uint w_al = uint(va & 3ul), w_al16 = uint(va & 15ul);
    device const uchar *w_row[4];
    device const uchar *s_row[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const ulong rr = ulong(min(out_row0 + j, p.m - 1u));
        w_row[j] = w_base + rr * row_w_stride; s_row[j] = s_base + rr * row_s_stride;
    }
    const ulong x_row_off = ulong(p.x_off) + ulong(row) * p.x_stride;
    const bool x_al4 = ((x_row_off & 3ul) == 0ul);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (w_al16 == 0u && x_al4 && p.n >= 1024u && (p.n & 31u) == 0u) {
        const uint n_blocks = p.n / 32u;
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
        device const uint4 *wp4[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) wp4[j] = reinterpret_cast<device const uint4 *>(w_row[j]);
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            device const float4 *ax = xp4 + ulong(blk) * 8ul;
            const float4 a0 = ax[0], a1 = ax[1], a2 = ax[2], a3 = ax[3];
            const float4 a4 = ax[4], a5 = ax[5], a6 = ax[6], a7 = ax[7];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint4 cw = wp4[j][blk];
                const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                acc[j] += nemo_mxfp4_scale_dot(d, uint(s_row[j][blk]));
            }
        }
    } else if (w_al == 0u && x_al4) {
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const float4 a0 = xp4[2u * w_i];
            const float4 a1 = xp4[2u * w_i + 1u];
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint cw = reinterpret_cast<device const uint *>(w_row[j])[w_i];
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    } else if (w_al == 2u && x_al4) {
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_row_off);
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const float4 a0 = xp4[2u * w_i];
            const float4 a1 = xp4[2u * w_i + 1u];
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                device const ushort *p16 = reinterpret_cast<device const ushort *>(w_row[j]) + ulong(w_i) * 2ul;
                const uint cw = uint(p16[0]) | (uint(p16[1]) << 16u);
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    } else {
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const ulong x_off = ulong(w_i) * 8ul;
            const float4 a0 = nemo_load_f4_arena(arena, x_row_off + x_off);
            const float4 a1 = nemo_load_f4_arena(arena, x_row_off + x_off + 4ul);
            const uint s_i = w_i >> 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint cw = nemo_load4_ptr(w_row[j] + ulong(w_i) * 4ul, w_al);
                acc[j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw, a0, a1), uint(s_row[j][s_i]));
            }
        }
    }
    const bool round_bf16 = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(acc[j]);
        if (lane == 0u && out_row0 + j < p.m) yp[out_row0 + j] = nemo_clamped_relu2_val(sum, p.aux0, round_bf16);
    }
}

// ---- 9. MXFP4 routed expert down + weighted reduce --------------------------
// Grid: rows * m * (topk * 32), group: topk * 32 (1 output row/TG, 1 simdgroup per route).
kernel void mk_nemo_mxfp4_down_reduce(device float *arena [[buffer(0)]], device const NemoPtr *weight_ptrs [[buffer(1)]],
                                      device const NemoPtr *scale_ptrs [[buffer(2)]], device const ulong *weight_vas [[buffer(3)]],
                                      constant MKNemo &p [[buffer(8)]],
                                      uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_route[32];
    if (p.n == 0u || p.m == 0u || p.topk == 0u || p.topk > 32u || tgid >= p.rows * p.m) return;
    const uint out_row = tgid % p.m, r = tgid / p.m;
    const uint row = p.row0 + r, n_blocks = p.n / 32u;
    const ulong row_w_stride = ulong(p.n / 2u), row_s_stride = ulong(p.n / 32u);
    device const float *routes = arena + p.z_off + ulong(row) * p.z_stride;
    const ulong x_base_off = ulong(p.x_off) + ulong(row) * p.x_stride;
    const bool x_al4_base = ((x_base_off & 3ul) == 0ul) && ((p.n & 31u) == 0u);
    const uint route_idx = simd;
    if (route_idx < p.topk) {
        const float rid = routes[route_idx];
        float route_val = 0.0f;
        if (rid >= 0.0f && rid < float(p.k)) {
            const uint eid = uint(rid);
            if (eid < p.k) {
                const float rw = routes[p.topk + route_idx];
                device const uchar *w_row = weight_ptrs[eid].p + ulong(out_row) * row_w_stride;
                device const uchar *s_row = scale_ptrs[eid].p + ulong(out_row) * row_s_stride;
                const ulong va = weight_vas[eid];
                const uint w_al = uint(va & 3ul), w_al16 = uint(va & 15ul);
                const ulong xr_off = x_base_off + ulong(route_idx) * p.n;
                float acc = 0.0f;
                if (w_al == 0u && x_al4_base) {
                    device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + xr_off);
                    if (w_al16 == 0u) {
                        device const uint4 *wp4 = reinterpret_cast<device const uint4 *>(w_row);
                        for (uint blk = lane; blk < n_blocks; blk += 32u) {
                            device const float4 *ax = xp4 + ulong(blk) * 8ul;
                            const float4 a0 = ax[0], a1 = ax[1], a2 = ax[2], a3 = ax[3];
                            const float4 a4 = ax[4], a5 = ax[5], a6 = ax[6], a7 = ax[7];
                            const uint4 cw = wp4[blk];
                            const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                            nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                            nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                            nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                            acc += nemo_mxfp4_scale_dot(d, uint(s_row[blk]));
                        }
                    } else {
                        device const uint *wp = reinterpret_cast<device const uint *>(w_row);
                        for (uint blk = lane; blk < n_blocks; blk += 32u) {
                            device const float4 *ax = xp4 + ulong(blk) * 8ul;
                            const float4 a0 = ax[0], a1 = ax[1], a2 = ax[2], a3 = ax[3];
                            const float4 a4 = ax[4], a5 = ax[5], a6 = ax[6], a7 = ax[7];
                            const ulong w_i = ulong(blk) * 4ul;
                            const uint4 cw(wp[w_i], wp[w_i + 1ul], wp[w_i + 2ul], wp[w_i + 3ul]);
                            const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                            nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                            nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                            nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                            acc += nemo_mxfp4_scale_dot(d, uint(s_row[blk]));
                        }
                    }
                } else if (w_al == 2u && x_al4_base) {
                    device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + xr_off);
                    device const uint *p32 = reinterpret_cast<device const uint *>(w_row - 2ul);
                    for (uint blk = lane; blk < n_blocks; blk += 32u) {
                        device const float4 *ax = xp4 + ulong(blk) * 8ul;
                        const float4 a0 = ax[0], a1 = ax[1], a2 = ax[2], a3 = ax[3];
                        const float4 a4 = ax[4], a5 = ax[5], a6 = ax[6], a7 = ax[7];
                        const uint b4 = blk * 4u;
                        const uint v0 = p32[b4], v1 = p32[b4 + 1u], v2 = p32[b4 + 2u], v3 = p32[b4 + 3u];
                        const uint v4 = (blk + 1u < n_blocks)
                                            ? p32[b4 + 4u]
                                            : uint(*reinterpret_cast<device const ushort *>(w_row + ulong(blk) * 16ul + 14ul));
                        const uint4 cw((v0 >> 16u) | (v1 << 16u), (v1 >> 16u) | (v2 << 16u),
                                       (v2 >> 16u) | (v3 << 16u), (v3 >> 16u) | (v4 << 16u));
                        const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                        nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                        nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                        nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                        acc += nemo_mxfp4_scale_dot(d, uint(s_row[blk]));
                    }
                } else {
                    for (uint blk = lane; blk < n_blocks; blk += 32u) {
                        const ulong w_off_b = ulong(blk) * 16ul;
                        const ulong xb = xr_off + ulong(blk) * 32ul;
                        const float4 a0 = nemo_load_f4_arena(arena, xb), a1 = nemo_load_f4_arena(arena, xb + 4ul);
                        const float4 a2 = nemo_load_f4_arena(arena, xb + 8ul), a3 = nemo_load_f4_arena(arena, xb + 12ul);
                        const float4 a4 = nemo_load_f4_arena(arena, xb + 16ul), a5 = nemo_load_f4_arena(arena, xb + 20ul);
                        const float4 a6 = nemo_load_f4_arena(arena, xb + 24ul), a7 = nemo_load_f4_arena(arena, xb + 28ul);
                        const uint4 cw = nemo_load16_ptr(w_row + w_off_b, w_al16);
                        const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                        nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                        nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                        nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                        acc += nemo_mxfp4_scale_dot(d, uint(s_row[blk]));
                    }
                }
                route_val = rw * simd_sum(acc);
            }
        }
        if (lane == 0u) tg_route[route_idx] = route_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float total = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) total += tg_route[k];
        arena[p.y_off + ulong(row) * p.y_stride + out_row] = total;
    }
}

// ---- 9b. Deduplicated MXFP4 routed expert verify (T = 1..8, rows * topk <= 80) ----

inline float nemo_clamped_relu2_fast(float v, float limit, bool round_bf16) {
    float z = round_bf16 ? mk_bf16(v) : v;
    if (!(z > 0.0f)) return 0.0f;
    if (limit > 0.0f) {
        const float t = z / limit;
        const float tv = (t > 10.0f) ? 1.0f : tanh(t);
        z = limit * tv;
        if (round_bf16) z = mk_bf16(z);
    }
    const float y = z * z;
    return round_bf16 ? mk_bf16(y) : y;
}

// Build compact unique-expert table + indirect dispatch args for up/down verify.
// dedup_meta layout (244 uints):
//   [0]            = U (0 <= U <= rows * topk <= 80)
//   [1 .. 80]      = uniq_eid[u]
//   [84 + u*2 + 0] = signed byte slots for tokens r = 0..3 (-1 = 0xff if absent)
//   [84 + u*2 + 1] = signed byte slots for tokens r = 4..7 (-1 = 0xff if absent)
// indirect layout (8 uints):
//   [0..2] (off 0)  = { U * ((p.m + 3) / 4), 1, 1 } for up   (p.m = inter,  group = 32)
//   [4..6] (off 16) = { U * p.n,             1, 1 } for down (p.n = hidden, group = 32)
// Launch: 1 TG x 128 threads. Preconditions: rows in 1..8, topk in 1..16, rows * topk <= 80.
kernel void mk_nemo_moe_dedup_small(device float *arena [[buffer(0)]],
                                    device uint *dedup_meta [[buffer(1)]],
                                    device uint *indirect [[buffer(2)]],
                                    constant MKNemo &p [[buffer(8)]],
                                    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint tg_eid[80], tg_ueid[80], tg_slots_x[80], tg_slots_y[80], tg_u_cnt;
    threadgroup int tg_first_u[512];

    if (p.rows == 0u || p.rows > 8u || p.topk == 0u || p.topk > 16u ||
        p.rows * p.topk > 80u || p.k == 0u) {
        if (lid == 0u) {
            dedup_meta[0] = 0u;
            indirect[0] = 0u; indirect[1] = 1u; indirect[2] = 1u; indirect[3] = 0u;
            indirect[4] = 0u; indirect[5] = 1u; indirect[6] = 1u; indirect[7] = 0u;
        }
        return;
    }

    const uint m_r = p.rows * p.topk;
    const bool use_lut = (p.k <= 512u);
    if (use_lut) {
        for (uint i = lid; i < p.k; i += 128u) tg_first_u[i] = -1;
    }
    if (lid < m_r) {
        const uint r = lid / p.topk;
        const uint slot = lid % p.topk;
        const float rid = arena[p.z_off + ulong(p.row0 + r) * p.z_stride + slot];
        const uint eid = (rid >= 0.0f && rid < float(p.k)) ? uint(rid) : 0xffffffffu;
        tg_eid[lid] = (eid < p.k) ? eid : 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint u_cnt = 0u;
        for (uint r = 0u; r < p.rows; ++r) {
            const uint word_i = r >> 2u;
            const uint sh = (r & 3u) << 3u;
            const uint clr = ~(0xffu << sh);
            const uint base = r * p.topk;
            for (uint slot = 0u; slot < p.topk; ++slot) {
                const uint eid = tg_eid[base + slot];
                if (eid >= p.k) continue;
                int found = -1;
                if (use_lut) {
                    const int cand = tg_first_u[eid];
                    if (cand >= 0) {
                        const uint cur_w = (word_i == 0u) ? tg_slots_x[cand] : tg_slots_y[cand];
                        if (((cur_w >> sh) & 0xffu) == 0xffu) found = cand;
                    }
                } else {
                    for (uint u = 0u; u < u_cnt; ++u) {
                        if (tg_ueid[u] == eid) {
                            const uint cur_w = (word_i == 0u) ? tg_slots_x[u] : tg_slots_y[u];
                            if (((cur_w >> sh) & 0xffu) == 0xffu) {
                                found = int(u);
                                break;
                            }
                        }
                    }
                }
                if (found < 0) {
                    // Duplicate expert IDs within the same token allocate a fresh entry so all routes stay exact.
                    if (u_cnt < 80u) {
                        const uint u = u_cnt++;
                        tg_ueid[u] = eid;
                        uint sx = 0xffffffffu, sy = 0xffffffffu;
                        if (word_i == 0u) sx = (sx & clr) | (slot << sh);
                        else              sy = (sy & clr) | (slot << sh);
                        tg_slots_x[u] = sx;
                        tg_slots_y[u] = sy;
                        if (use_lut) tg_first_u[eid] = int(u);
                    }
                } else {
                    const uint u = uint(found);
                    if (word_i == 0u) tg_slots_x[u] = (tg_slots_x[u] & clr) | (slot << sh);
                    else              tg_slots_y[u] = (tg_slots_y[u] & clr) | (slot << sh);
                }
            }
        }
        tg_u_cnt = u_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint u_cnt = tg_u_cnt;
    for (uint u = lid; u < u_cnt; u += 128u) {
        dedup_meta[1u + u] = tg_ueid[u];
        dedup_meta[84u + u * 2u] = tg_slots_x[u];
        dedup_meta[84u + u * 2u + 1u] = tg_slots_y[u];
    }
    if (lid == 0u) {
        dedup_meta[0] = u_cnt;
        const uint m_tiles = (p.m + 3u) / 4u;
        const uint up_tgs = (u_cnt != 0u && p.m != 0u) ? (u_cnt * m_tiles) : 0u;
        const uint dn_tgs = (u_cnt != 0u && p.n != 0u) ? (u_cnt * p.n) : 0u;
        indirect[0] = up_tgs; indirect[1] = 1u; indirect[2] = 1u; indirect[3] = 0u;
        indirect[4] = dn_tgs; indirect[5] = 1u; indirect[6] = 1u; indirect[7] = 0u;
    }
}

template <uint MaxHit>
inline void nemo_mxfp4_up_dedup_impl(device float *arena,
                                     device const uchar *w_base, device const uchar *s_base,
                                     uint w_al, uint w_al16, constant MKNemo &p,
                                     uint out_row0, thread const uchar (&hit_r)[8],
                                     thread const uchar (&hit_s)[8], uint n_hit, uint lane) {
    const uint n_words = p.n / 8u;
    const ulong row_w_stride = ulong(p.n / 2u), row_s_stride = ulong(p.n / 32u);
    device const uchar *w_row[4];
    device const uchar *s_row[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const ulong rr = ulong(min(out_row0 + j, p.m - 1u));
        w_row[j] = w_base + rr * row_w_stride;
        s_row[j] = s_base + rr * row_s_stride;
    }

    ulong x_off_h[MaxHit];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < MaxHit; ++h) {
        x_off_h[h] = (h < n_hit) ? (ulong(p.x_off) + ulong(p.row0 + uint(hit_r[h])) * p.x_stride) : 0ul;
    }
    const bool x_al4 = (((p.x_off | p.x_stride) & 3u) == 0u);

    float acc[MaxHit][4];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < MaxHit; ++h) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) acc[h][j] = 0.0f;
    }

    if (w_al16 == 0u && x_al4 && p.n >= 1024u && (p.n & 31u) == 0u) {
        const uint n_blocks = p.n / 32u;
        device const uint4 *wp4[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) wp4[j] = reinterpret_cast<device const uint4 *>(w_row[j]);
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            if (MaxHit == 1u) {
                device const float4 *ax = reinterpret_cast<device const float4 *>(arena + x_off_h[0]) + ulong(blk) * 8ul;
                const float4 a0 = ax[0], a1 = ax[1], a2 = ax[2], a3 = ax[3];
                const float4 a4 = ax[4], a5 = ax[5], a6 = ax[6], a7 = ax[7];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint4 cw = wp4[j][blk];
                    const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                    nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                    nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                    nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                    acc[0][j] += nemo_mxfp4_scale_dot(d, uint(s_row[j][blk]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint4 cw = wp4[j][blk];
                    const uint e = uint(s_row[j][blk]);
                    #pragma clang loop unroll(full)
                    for (uint h = 0u; h < MaxHit; ++h) {
                        if (h < n_hit) {
                            device const float4 *ax = reinterpret_cast<device const float4 *>(arena + x_off_h[h]) + ulong(blk) * 8ul;
                            const float d = nemo_mxfp4_dot8_vec(cw.x, ax[0], ax[1]) +
                                            nemo_mxfp4_dot8_vec(cw.y, ax[2], ax[3]) +
                                            nemo_mxfp4_dot8_vec(cw.z, ax[4], ax[5]) +
                                            nemo_mxfp4_dot8_vec(cw.w, ax[6], ax[7]);
                            acc[h][j] += nemo_mxfp4_scale_dot(d, e);
                        }
                    }
                }
            }
        }
    } else if (w_al == 0u && x_al4) {
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const uint s_i = w_i >> 2u;
            uint cw[4], sc[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                cw[j] = reinterpret_cast<device const uint *>(w_row[j])[w_i];
                sc[j] = uint(s_row[j][s_i]);
            }
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_off_h[h]);
                    const float4 a0 = xp4[2u * w_i];
                    const float4 a1 = xp4[2u * w_i + 1u];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        acc[h][j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw[j], a0, a1), sc[j]);
                    }
                }
            }
        }
    } else if (w_al == 2u && x_al4) {
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const uint s_i = w_i >> 2u;
            uint cw[4], sc[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                device const ushort *p16 = reinterpret_cast<device const ushort *>(w_row[j]) + ulong(w_i) * 2ul;
                cw[j] = uint(p16[0]) | (uint(p16[1]) << 16u);
                sc[j] = uint(s_row[j][s_i]);
            }
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    device const float4 *xp4 = reinterpret_cast<device const float4 *>(arena + x_off_h[h]);
                    const float4 a0 = xp4[2u * w_i];
                    const float4 a1 = xp4[2u * w_i + 1u];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        acc[h][j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw[j], a0, a1), sc[j]);
                    }
                }
            }
        }
    } else {
        for (uint w_i = lane; w_i < n_words; w_i += 32u) {
            const ulong x_off = ulong(w_i) * 8ul;
            const uint s_i = w_i >> 2u;
            uint cw[4], sc[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                cw[j] = nemo_load4_ptr(w_row[j] + ulong(w_i) * 4ul, w_al);
                sc[j] = uint(s_row[j][s_i]);
            }
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    const float4 a0 = nemo_load_f4_arena(arena, x_off_h[h] + x_off);
                    const float4 a1 = nemo_load_f4_arena(arena, x_off_h[h] + x_off + 4ul);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        acc[h][j] += nemo_mxfp4_scale_dot(nemo_mxfp4_dot8_vec(cw[j], a0, a1), sc[j]);
                    }
                }
            }
        }
    }

    const bool round_bf16 = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < MaxHit; ++h) {
        if (h < n_hit) {
            device float *yp = arena + p.y_off + ulong(p.row0 + uint(hit_r[h])) * p.y_stride + ulong(hit_s[h]) * p.m;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float sum = simd_sum(acc[h][j]);
                if (lane == 0u && out_row0 + j < p.m) {
                    yp[out_row0 + j] = nemo_clamped_relu2_fast(sum, p.aux0, round_bf16);
                }
            }
        }
    }
}

// Indirect TG launch from indirect[0..2] ({ U * ((m + 3) / 4), 1, 1 }), group: 32 (4 rows/SIMD).
kernel void mk_nemo_mxfp4_up_dedup_t8(device float *arena [[buffer(0)]],
                                      device const NemoPtr *weight_ptrs [[buffer(1)]],
                                      device const NemoPtr *scale_ptrs [[buffer(2)]],
                                      device const ulong *weight_vas [[buffer(3)]],
                                      device const uint *dedup_meta [[buffer(4)]],
                                      constant MKNemo &p [[buffer(8)]],
                                      uint tgid [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (p.n == 0u || (p.n & 31u) != 0u || p.m == 0u || p.topk == 0u || p.rows == 0u || p.rows > 8u) return;
    const uint u_cnt = dedup_meta[0];
    const uint m_tiles = (p.m + 3u) / 4u;
    if (tgid >= u_cnt * m_tiles) return;
    const uint u = tgid / m_tiles;
    const uint out_row0 = (tgid % m_tiles) * 4u;
    const uint eid = dedup_meta[1u + u];
    if (eid >= p.k) return;

    const uint s0 = dedup_meta[84u + u * 2u];
    const uint s1 = dedup_meta[84u + u * 2u + 1u];
    uchar hit_r[8], hit_s[8];
    uint n_hit = 0u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        const uint b = ((((r >> 2u) == 0u) ? s0 : s1) >> ((r & 3u) << 3u)) & 0xffu;
        if (b != 0xffu && r < p.rows && b < p.topk) {
            hit_r[n_hit] = uchar(r);
            hit_s[n_hit] = uchar(b);
            ++n_hit;
        }
    }
    if (n_hit == 0u) return;

    device const uchar *w_base = weight_ptrs[eid].p;
    device const uchar *s_base = scale_ptrs[eid].p;
    const ulong va = weight_vas[eid];
    const uint w_al = uint(va & 3ul), w_al16 = uint(va & 15ul);

    if (n_hit == 1u) {
        nemo_mxfp4_up_dedup_impl<1u>(arena, w_base, s_base, w_al, w_al16, p, out_row0, hit_r, hit_s, n_hit, lane);
    } else if (n_hit <= 4u) {
        nemo_mxfp4_up_dedup_impl<4u>(arena, w_base, s_base, w_al, w_al16, p, out_row0, hit_r, hit_s, n_hit, lane);
    } else {
        nemo_mxfp4_up_dedup_impl<8u>(arena, w_base, s_base, w_al, w_al16, p, out_row0, hit_r, hit_s, n_hit, lane);
    }
}

template <uint MaxHit>
inline void nemo_mxfp4_down_dedup_impl(device float *arena,
                                       device const uchar *w_row, device const uchar *s_row,
                                       uint w_al, uint w_al16, device float *y_part,
                                       constant MKNemo &p, uint out_row,
                                       thread const uchar (&hit_r)[8], thread const uchar (&hit_s)[8],
                                       uint n_hit, uint lane) {
    const uint n_blocks = p.n / 32u;
    const bool x_al4_base = (((p.x_off | p.x_stride) & 3u) == 0u) && ((p.n & 31u) == 0u);
    ulong xr_off[MaxHit];
    float acc[MaxHit];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < MaxHit; ++h) {
        xr_off[h] = (h < n_hit)
                        ? (ulong(p.x_off) + ulong(p.row0 + uint(hit_r[h])) * p.x_stride + ulong(hit_s[h]) * p.n)
                        : 0ul;
        acc[h] = 0.0f;
    }

    if (w_al16 == 0u && x_al4_base) {
        device const uint4 *wp4 = reinterpret_cast<device const uint4 *>(w_row);
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            const uint4 cw = wp4[blk];
            const uint e = uint(s_row[blk]);
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    device const float4 *ax = reinterpret_cast<device const float4 *>(arena + xr_off[h]) + ulong(blk) * 8ul;
                    const float d = nemo_mxfp4_dot8_vec(cw.x, ax[0], ax[1]) +
                                    nemo_mxfp4_dot8_vec(cw.y, ax[2], ax[3]) +
                                    nemo_mxfp4_dot8_vec(cw.z, ax[4], ax[5]) +
                                    nemo_mxfp4_dot8_vec(cw.w, ax[6], ax[7]);
                    acc[h] += nemo_mxfp4_scale_dot(d, e);
                }
            }
        }
    } else if (w_al == 0u && x_al4_base) {
        device const uint *wp = reinterpret_cast<device const uint *>(w_row);
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            const ulong w_i = ulong(blk) * 4ul;
            const uint4 cw(wp[w_i], wp[w_i + 1ul], wp[w_i + 2ul], wp[w_i + 3ul]);
            const uint e = uint(s_row[blk]);
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    device const float4 *ax = reinterpret_cast<device const float4 *>(arena + xr_off[h]) + ulong(blk) * 8ul;
                    const float d = nemo_mxfp4_dot8_vec(cw.x, ax[0], ax[1]) +
                                    nemo_mxfp4_dot8_vec(cw.y, ax[2], ax[3]) +
                                    nemo_mxfp4_dot8_vec(cw.z, ax[4], ax[5]) +
                                    nemo_mxfp4_dot8_vec(cw.w, ax[6], ax[7]);
                    acc[h] += nemo_mxfp4_scale_dot(d, e);
                }
            }
        }
    } else if (w_al == 2u && x_al4_base) {
        device const uint *p32 = reinterpret_cast<device const uint *>(w_row - 2ul);
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            const uint b4 = blk * 4u;
            const uint v0 = p32[b4], v1 = p32[b4 + 1u], v2 = p32[b4 + 2u], v3 = p32[b4 + 3u];
            const uint v4 = (blk + 1u < n_blocks)
                                ? p32[b4 + 4u]
                                : uint(*reinterpret_cast<device const ushort *>(w_row + ulong(blk) * 16ul + 14ul));
            const uint4 cw((v0 >> 16u) | (v1 << 16u), (v1 >> 16u) | (v2 << 16u),
                           (v2 >> 16u) | (v3 << 16u), (v3 >> 16u) | (v4 << 16u));
            const uint e = uint(s_row[blk]);
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    device const float4 *ax = reinterpret_cast<device const float4 *>(arena + xr_off[h]) + ulong(blk) * 8ul;
                    const float d = nemo_mxfp4_dot8_vec(cw.x, ax[0], ax[1]) +
                                    nemo_mxfp4_dot8_vec(cw.y, ax[2], ax[3]) +
                                    nemo_mxfp4_dot8_vec(cw.z, ax[4], ax[5]) +
                                    nemo_mxfp4_dot8_vec(cw.w, ax[6], ax[7]);
                    acc[h] += nemo_mxfp4_scale_dot(d, e);
                }
            }
        }
    } else {
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            const uint4 cw = nemo_load16_ptr(w_row + ulong(blk) * 16ul, w_al16);
            const uint e = uint(s_row[blk]);
            const ulong blk32 = ulong(blk) * 32ul;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < MaxHit; ++h) {
                if (h < n_hit) {
                    const ulong xb = xr_off[h] + blk32;
                    const float4 a0 = nemo_load_f4_arena(arena, xb), a1 = nemo_load_f4_arena(arena, xb + 4ul);
                    const float4 a2 = nemo_load_f4_arena(arena, xb + 8ul), a3 = nemo_load_f4_arena(arena, xb + 12ul);
                    const float4 a4 = nemo_load_f4_arena(arena, xb + 16ul), a5 = nemo_load_f4_arena(arena, xb + 20ul);
                    const float4 a6 = nemo_load_f4_arena(arena, xb + 24ul), a7 = nemo_load_f4_arena(arena, xb + 28ul);
                    const float d = nemo_mxfp4_dot8_vec(cw.x, a0, a1) +
                                    nemo_mxfp4_dot8_vec(cw.y, a2, a3) +
                                    nemo_mxfp4_dot8_vec(cw.z, a4, a5) +
                                    nemo_mxfp4_dot8_vec(cw.w, a6, a7);
                    acc[h] += nemo_mxfp4_scale_dot(d, e);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint h = 0u; h < MaxHit; ++h) {
        if (h < n_hit) {
            const float v = simd_sum(acc[h]);
            if (lane == 0u) {
                y_part[ulong(uint(hit_r[h]) * p.topk + uint(hit_s[h])) * ulong(p.m) + out_row] = v;
            }
        }
    }
}

// Indirect TG launch from indirect[4..6] ({ U * p.m, 1, 1 }), group: 32 (1 output row/SIMD).
kernel void mk_nemo_mxfp4_down_dedup_t8(device float *arena [[buffer(0)]],
                                        device const NemoPtr *weight_ptrs [[buffer(1)]],
                                        device const NemoPtr *scale_ptrs [[buffer(2)]],
                                        device const ulong *weight_vas [[buffer(3)]],
                                        device const uint *dedup_meta [[buffer(4)]],
                                        device float *y_part [[buffer(5)]],
                                        constant MKNemo &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (p.n == 0u || (p.n & 31u) != 0u || p.m == 0u || p.topk == 0u || p.rows == 0u || p.rows > 8u) return;
    const uint u_cnt = dedup_meta[0];
    if (tgid >= u_cnt * p.m) return;
    const uint u = tgid / p.m;
    const uint out_row = tgid % p.m;
    const uint eid = dedup_meta[1u + u];
    if (eid >= p.k) return;

    const uint s0 = dedup_meta[84u + u * 2u];
    const uint s1 = dedup_meta[84u + u * 2u + 1u];
    uchar hit_r[8], hit_s[8];
    uint n_hit = 0u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        const uint b = ((((r >> 2u) == 0u) ? s0 : s1) >> ((r & 3u) << 3u)) & 0xffu;
        if (b != 0xffu && r < p.rows && b < p.topk) {
            hit_r[n_hit] = uchar(r);
            hit_s[n_hit] = uchar(b);
            ++n_hit;
        }
    }
    if (n_hit == 0u) return;

    const ulong row_w_stride = ulong(p.n / 2u), row_s_stride = ulong(p.n / 32u);
    device const uchar *w_row = weight_ptrs[eid].p + ulong(out_row) * row_w_stride;
    device const uchar *s_row = scale_ptrs[eid].p + ulong(out_row) * row_s_stride;
    const ulong va = weight_vas[eid];
    const uint w_al = uint(va & 3ul), w_al16 = uint(va & 15ul);

    if (n_hit == 1u) {
        nemo_mxfp4_down_dedup_impl<1u>(arena, w_row, s_row, w_al, w_al16, y_part, p, out_row, hit_r, hit_s, n_hit, lane);
    } else if (n_hit <= 4u) {
        nemo_mxfp4_down_dedup_impl<4u>(arena, w_row, s_row, w_al, w_al16, y_part, p, out_row, hit_r, hit_s, n_hit, lane);
    } else {
        nemo_mxfp4_down_dedup_impl<8u>(arena, w_row, s_row, w_al, w_al16, y_part, p, out_row, hit_r, hit_s, n_hit, lane);
    }
}

// Deterministic ascending-slot weighted sum over y_part ([rows, topk, p.m]).
// Grid: rows * p.m, group: min(grid, 256).
kernel void mk_nemo_moe_sum_small(device float *arena [[buffer(0)]],
                                  device const float *y_part [[buffer(1)]],
                                  constant MKNemo &p [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (p.m == 0u || p.topk == 0u || p.rows == 0u || gid >= p.rows * p.m) return;
    const uint r = gid / p.m;
    const uint out_row = gid % p.m;
    const uint row = p.row0 + r;
    device const float *routes = arena + p.z_off + ulong(row) * p.z_stride;
    device const float *yp_r = y_part + ulong(r) * ulong(p.topk) * ulong(p.m) + out_row;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        const float rid = routes[slot];
        if (rid >= 0.0f && rid < float(p.k)) {
            const uint eid = uint(rid);
            if (eid < p.k) {
                const float rv = routes[p.topk + slot] * yp_r[ulong(slot) * ulong(p.m)];
                total += rv;
            }
        }
    }
    arena[p.y_off + ulong(row) * p.y_stride + out_row] = total;
}

// ---- 10. GDP causal depthwise conv1d + SiLU (in-place safe) -----------------
// Grid: n, group: min(n, 256) (1 thread per channel across all rows).
kernel void mk_nemo_gdp_conv_silu(device float *arena [[buffer(0)]], device float *ring [[buffer(1)]],
                                  device const uchar *conv_w [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n || p.k == 0u || p.capacity == 0u) return;
    const uint ch = gid, taps = min(p.k, 8u), w_dt = p.flags & 3u, base_pos = p.pos + p.row0;
    float wt[8], hist[8];
    for (uint t = 0u; t < taps; ++t) wt[t] = mk_load(conv_w, p.addr0, w_dt, ulong(ch) * p.k + t);
    for (uint t = 0u; t + 1u < taps; ++t) {
        const uint back = taps - 1u - t;
        hist[t] = (base_pos < back) ? 0.0f : ring[ulong((base_pos - back) % p.capacity) * p.n + ch];
    }
    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r;
        const float cur = arena[p.x_off + ulong(row) * p.x_stride + ch];
        ring[ulong((p.pos + row) % p.capacity) * p.n + ch] = cur;
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) sum = fma(wt[t], hist[t], sum);
        sum = fma(wt[taps - 1u], cur, sum);
        for (uint t = 0u; t + 2u < taps; ++t) hist[t] = hist[t + 1u];
        if (taps >= 2u) hist[taps - 2u] = cur;
        arena[p.y_off + ulong(row) * p.y_stride + ch] = sum * mk_sigmoid(sum);
    }
}

// Fused 3-ring GDP conv1d + SiLU (q/k/v in one launch, in-place safe).
// Buffers: [0=arena, 1=q_ring, 2=k_ring, 3=v_ring, 4=q_w, 5=k_w, 6=v_w].
// Grid: q_dim + k_dim + v_dim, group: min(grid, 256).
kernel void mk_nemo_gdp_conv3_silu(device float *arena [[buffer(0)]],
                                   device float *q_ring [[buffer(1)]], device float *k_ring [[buffer(2)]], device float *v_ring [[buffer(3)]],
                                   device const uchar *q_w [[buffer(4)]], device const uchar *k_w [[buffer(5)]], device const uchar *v_w [[buffer(6)]],
                                   constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint q_dim = p.n, k_dim = p.m, v_dim = p.dim;
    if (gid >= q_dim + k_dim + v_dim || p.k == 0u) return;
    uint ch, dim, off, stride, cap, w_dt;
    ulong w_off;
    device float *ring;
    device const uchar *conv_w;
    if (gid < q_dim) {
        ch = gid; dim = q_dim; off = p.x_off; stride = p.x_stride;
        cap = uint(p.addr3 >> 32u); w_off = p.addr0; w_dt = p.flags & 3u;
        ring = q_ring; conv_w = q_w;
    } else if (gid < q_dim + k_dim) {
        ch = gid - q_dim; dim = k_dim; off = p.y_off; stride = p.y_stride;
        cap = uint(p.addr3 & 0xfffffffful); w_off = p.addr1; w_dt = (p.flags >> 2u) & 3u;
        ring = k_ring; conv_w = k_w;
    } else {
        ch = gid - q_dim - k_dim; dim = v_dim; off = p.z_off; stride = p.z_stride;
        cap = uint(p.addr4 & 0xfffffffful); w_off = p.addr2; w_dt = (p.flags >> 4u) & 3u;
        ring = v_ring; conv_w = v_w;
    }
    if (cap == 0u) return;
    const uint taps = min(p.k, 8u), base_pos = p.pos + p.row0;
    float wt[8], hist[8];
    for (uint t = 0u; t < taps; ++t) wt[t] = mk_load(conv_w, w_off, w_dt, ulong(ch) * p.k + t);
    for (uint t = 0u; t + 1u < taps; ++t) {
        const uint back = taps - 1u - t;
        hist[t] = (base_pos < back) ? 0.0f : ring[ulong((base_pos - back) % cap) * dim + ch];
    }
    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r;
        const float cur = arena[off + ulong(row) * stride + ch];
        ring[ulong((p.pos + row) % cap) * dim + ch] = cur;
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) sum = fma(wt[t], hist[t], sum);
        sum = fma(wt[taps - 1u], cur, sum);
        for (uint t = 0u; t + 2u < taps; ++t) hist[t] = hist[t + 1u];
        if (taps >= 2u) hist[taps - 2u] = cur;
        arena[off + ulong(row) * stride + ch] = sum * mk_sigmoid(sum);
    }
}

// ---- 11. GDP recurrence step + Mamba2 SiLU-gated RMSNorm --------------------
// Grid: v_heads * (v_dim * 8), group: v_dim * 8 (1 TG per v_head, 8 lanes per v_row).
kernel void mk_nemo_gdp_step(device float *arena [[buffer(0)]], device float *state [[buffer(1)]],
                             device const uchar *a_log_buf [[buffer(2)]], device const uchar *dt_bias_buf [[buffer(3)]],
                             device const uchar *norm_w_buf [[buffer(4)]], constant MKNemo &p [[buffer(8)]],
                             uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                             uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_y[128], tg_sums[32];
    if (tgid >= p.kv_heads || p.heads == 0u || p.kv_heads < p.heads || (p.kv_heads % p.heads) != 0u ||
        p.dim == 0u || (p.dim & 31u) != 0u || p.dim > 256u || p.v_dim == 0u || p.v_dim > 128u || p.k == 0u) return;

    const uint vh = tgid, kh = vh / (p.kv_heads / p.heads);
    const uint vi = lid / 8u, sub_lane = lid & 7u, n_chunks = p.dim / 32u;
    const uint a_dt = p.flags & 3u, dt_dt = (p.flags >> 2u) & 3u, nw_dt = (p.flags >> 4u) & 3u;
    const uint beta_off = uint(p.addr3 & 0xfffffffful), beta_stride = uint(p.addr3 >> 32u);
    const uint decay_off = uint(p.addr4 & 0xfffffffful), decay_stride = uint(p.addr4 >> 32u);
    const uint gate_off = uint(p.addr5 & 0xfffffffful), gate_stride = uint(p.addr5 >> 32u);

    const float neg_exp_a = -metal::precise::exp(mk_load(a_log_buf, p.addr0, a_dt, vh));
    const float dt_b = mk_load(dt_bias_buf, p.addr1, dt_dt, vh);
    const float nw = mk_load(norm_w_buf, p.addr2, nw_dt, ulong(vh) * p.v_dim + vi);
    const float q_dim_scale = metal::precise::rsqrt(float(p.dim));

    device float4 *st_row4 = reinterpret_cast<device float4 *>(state + (ulong(vh) * p.v_dim + vi) * p.dim);
    if (p.dim == 128u) {
        float4 s0 = st_row4[sub_lane], s1 = st_row4[8u + sub_lane], s2 = st_row4[16u + sub_lane], s3 = st_row4[24u + sub_lane];
        for (uint r = 0u; r < p.rows; ++r) {
            const uint row = p.row0 + r;
            const float xd = arena[decay_off + ulong(row) * decay_stride + vh] + dt_b;
            const float sp = (xd > 20.0f) ? xd : ((xd < -20.0f) ? metal::precise::exp(xd) : log(1.0f + metal::precise::exp(xd)));
            float log_g = neg_exp_a * sp;
            if (p.aux0 > -1e8f && log_g < p.aux0) log_g = p.aux0;
            const float g = metal::precise::exp(log_g);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;

            for (uint hh = 0u; hh < p.k; ++hh) {
                const ulong k_base = p.y_off + ulong(row) * p.y_stride + ulong(kh * p.k + hh) * 128ul + sub_lane * 4u;
                float4 k0 = nemo_load_f4_arena(arena, k_base);
                float4 k1 = nemo_load_f4_arena(arena, k_base + 32ul);
                float4 k2 = nemo_load_f4_arena(arena, k_base + 64ul);
                float4 k3 = nemo_load_f4_arena(arena, k_base + 96ul);
                float k_sq = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
                k_sq += simd_shuffle_xor(k_sq, ushort(4u));
                k_sq += simd_shuffle_xor(k_sq, ushort(2u));
                k_sq += simd_shuffle_xor(k_sq, ushort(1u));
                const float k_inv = metal::precise::rsqrt(k_sq + p.eps);
                k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
                float proj = dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3);
                proj += simd_shuffle_xor(proj, ushort(4u));
                proj += simd_shuffle_xor(proj, ushort(2u));
                proj += simd_shuffle_xor(proj, ushort(1u));
                const float beta_h = mk_sigmoid(arena[beta_off + ulong(row) * beta_stride + vh * p.k + hh]);
                const float v_h = arena[p.z_off + ulong(row) * p.z_stride + ulong(vh * p.k + hh) * p.v_dim + vi];
                const float delta = beta_h * (v_h - proj);
                s0 = fma(delta, k0, s0); s1 = fma(delta, k1, s1); s2 = fma(delta, k2, s2); s3 = fma(delta, k3, s3);
            }

            const ulong q_base = p.x_off + ulong(row) * p.x_stride + ulong(kh) * 128ul + sub_lane * 4u;
            const float4 q0 = nemo_load_f4_arena(arena, q_base);
            const float4 q1 = nemo_load_f4_arena(arena, q_base + 32ul);
            const float4 q2 = nemo_load_f4_arena(arena, q_base + 64ul);
            const float4 q3 = nemo_load_f4_arena(arena, q_base + 96ul);
            float q_sq = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
            q_sq += simd_shuffle_xor(q_sq, ushort(4u));
            q_sq += simd_shuffle_xor(q_sq, ushort(2u));
            q_sq += simd_shuffle_xor(q_sq, ushort(1u));
            const float q_scale = metal::precise::rsqrt(q_sq + p.eps) * q_dim_scale;
            float acc = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3)) * q_scale;
            acc += simd_shuffle_xor(acc, ushort(4u));
            acc += simd_shuffle_xor(acc, ushort(2u));
            acc += simd_shuffle_xor(acc, ushort(1u));

            float gated = 0.0f;
            if (sub_lane == 0u) {
                const float gv = arena[gate_off + ulong(row) * gate_stride + ulong(vh) * p.v_dim + vi];
                gated = acc * (gv * mk_sigmoid(gv));
                tg_y[vi] = gated;
            }
            const float inv_rms = metal::precise::rsqrt(nemo_tg_sum(gated * gated, simd, lane, tg, tg_sums) / float(p.v_dim) + p.scale);
            if (sub_lane == 0u) arena[p.w_off + ulong(row) * p.w_stride + ulong(vh) * p.v_dim + vi] = tg_y[vi] * inv_rms * nw;
            if (r + 1u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        st_row4[sub_lane] = s0; st_row4[8u + sub_lane] = s1; st_row4[16u + sub_lane] = s2; st_row4[24u + sub_lane] = s3;
        return;
    }

    float4 s[8];
    for (uint c = 0u; c < n_chunks; ++c) s[c] = st_row4[c * 8u + sub_lane];

    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r;
        const float xd = arena[decay_off + ulong(row) * decay_stride + vh] + dt_b;
        const float sp = (xd > 20.0f) ? xd : ((xd < -20.0f) ? metal::precise::exp(xd) : log(1.0f + metal::precise::exp(xd)));
        float log_g = neg_exp_a * sp;
        if (p.aux0 > -1e8f && log_g < p.aux0) log_g = p.aux0;
        const float g = metal::precise::exp(log_g);
        for (uint c = 0u; c < n_chunks; ++c) s[c] *= g;

        for (uint hh = 0u; hh < p.k; ++hh) {
            const ulong k_base = p.y_off + ulong(row) * p.y_stride + ulong(kh * p.k + hh) * p.dim;
            float k_sq = 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                const float4 kc = nemo_load_f4_arena(arena, k_base + c * 32u + sub_lane * 4u);
                k_sq += dot(kc, kc);
            }
            k_sq += simd_shuffle_xor(k_sq, ushort(4u));
            k_sq += simd_shuffle_xor(k_sq, ushort(2u));
            k_sq += simd_shuffle_xor(k_sq, ushort(1u));
            const float k_inv = metal::precise::rsqrt(k_sq + p.eps);
            float proj = 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                const float4 kc = nemo_load_f4_arena(arena, k_base + c * 32u + sub_lane * 4u) * k_inv;
                proj += dot(s[c], kc);
            }
            proj += simd_shuffle_xor(proj, ushort(4u));
            proj += simd_shuffle_xor(proj, ushort(2u));
            proj += simd_shuffle_xor(proj, ushort(1u));
            const float beta_h = mk_sigmoid(arena[beta_off + ulong(row) * beta_stride + vh * p.k + hh]);
            const float v_h = arena[p.z_off + ulong(row) * p.z_stride + ulong(vh * p.k + hh) * p.v_dim + vi];
            const float delta = beta_h * (v_h - proj) * k_inv;
            for (uint c = 0u; c < n_chunks; ++c) {
                const float4 kc = nemo_load_f4_arena(arena, k_base + c * 32u + sub_lane * 4u);
                s[c] = fma(delta, kc, s[c]);
            }
        }

        const ulong q_base = p.x_off + ulong(row) * p.x_stride + ulong(kh) * p.dim;
        float q_sq = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const float4 qc = nemo_load_f4_arena(arena, q_base + c * 32u + sub_lane * 4u);
            q_sq += dot(qc, qc);
        }
        q_sq += simd_shuffle_xor(q_sq, ushort(4u));
        q_sq += simd_shuffle_xor(q_sq, ushort(2u));
        q_sq += simd_shuffle_xor(q_sq, ushort(1u));
        const float q_scale = metal::precise::rsqrt(q_sq + p.eps) * q_dim_scale;
        float acc = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const float4 qc = nemo_load_f4_arena(arena, q_base + c * 32u + sub_lane * 4u);
            acc += dot(s[c], qc);
        }
        acc *= q_scale;
        acc += simd_shuffle_xor(acc, ushort(4u));
        acc += simd_shuffle_xor(acc, ushort(2u));
        acc += simd_shuffle_xor(acc, ushort(1u));

        float gated = 0.0f;
        if (sub_lane == 0u) {
            const float gv = arena[gate_off + ulong(row) * gate_stride + ulong(vh) * p.v_dim + vi];
            gated = acc * (gv * mk_sigmoid(gv));
            tg_y[vi] = gated;
        }
        const float inv_rms = metal::precise::rsqrt(nemo_tg_sum(gated * gated, simd, lane, tg, tg_sums) / float(p.v_dim) + p.scale);
        if (sub_lane == 0u) arena[p.w_off + ulong(row) * p.w_stride + ulong(vh) * p.v_dim + vi] = tg_y[vi] * inv_rms * nw;
        if (r + 1u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint c = 0u; c < n_chunks; ++c) st_row4[c * 8u + sub_lane] = s[c];
}

// ---- 11b. Fused T=1 GDP conv1d + SiLU + recurrence + gated RMSNorm ----------
// Grid: v_heads * (v_dim * 8), group: v_dim * 8 (1 TG per v_head, rows == 1).
// Keeps SiLU(conv(q/k/v)) in TG SRAM without overwriting arena (safe: g_qkvg is dead after gdp_recurrence).
kernel void mk_nemo_gdp_conv_step(device float *arena [[buffer(0)]], device float *state [[buffer(1)]],
                                  device float *q_ring [[buffer(2)]], device float *k_ring [[buffer(3)]],
                                  device float *v_ring [[buffer(4)]], device const NemoGdpPtr *w_ptrs [[buffer(5)]],
                                  constant MKNemo &p [[buffer(8)]],
                                  uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                  uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float tg_q[128], tg_k[512];
    threadgroup float tg_v[256], tg_y[64], tg_sums[32];
    if (tgid >= p.kv_heads || p.heads == 0u || p.kv_heads < p.heads || (p.kv_heads % p.heads) != 0u ||
        p.dim != 128u || p.v_dim == 0u || p.v_dim > 64u || p.k == 0u || p.k > 4u ||
        p.u_off == 0u || p.u_off > 8u || p.addr0 < p.u_off || p.addr1 < p.u_off || p.addr2 < p.u_off ||
        p.k * p.v_dim > 256u) return;

    const uint row = p.row0, cur_pos = p.pos + row;
    const uint gqa = p.kv_heads / p.heads, vh = tgid, kh = vh / gqa;
    const bool is_kh_owner = (vh % gqa) == 0u;
    const uint taps = p.u_off, base = p.v_off;
    const uint q_tot = p.heads * 128u, k_tot = p.heads * p.k * 128u, v_tot = p.kv_heads * p.k * p.v_dim;
    const uint q_cap = uint(p.addr0), k_cap = uint(p.addr1), v_cap = uint(p.addr2);
    const uint a_dt = p.flags & 3u, dt_dt = (p.flags >> 2u) & 3u, nw_dt = (p.flags >> 4u) & 3u;
    const uint qw_dt = (p.flags >> 6u) & 3u, kw_dt = (p.flags >> 8u) & 3u, vw_dt = (p.flags >> 10u) & 3u;
    const NemoGdpPtr qw = w_ptrs[base + 0u];
    const NemoGdpPtr kw = w_ptrs[base + 1u];
    const NemoGdpPtr vw = w_ptrs[base + 2u];
    const NemoGdpPtr aw = w_ptrs[base + 3u];
    const NemoGdpPtr dtw = w_ptrs[base + 4u];
    const NemoGdpPtr nww = w_ptrs[base + 5u];

    // Phase 1: causal depthwise conv1d + SiLU into TG SRAM (strided for tg < 512).
    for (uint i = lid; i < 128u; i += tg) {
        const uint ch_q = kh * 128u + i;
        const float cur = arena[p.x_off + ulong(row) * p.x_stride + ch_q];
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) {
            const uint back = taps - 1u - t;
            const float h = (cur_pos < back) ? 0.0f : q_ring[ulong((cur_pos - back) % q_cap) * q_tot + ch_q];
            sum = fma(mk_load(qw.p, qw.off, qw_dt, ulong(ch_q) * taps + t), h, sum);
        }
        sum = fma(mk_load(qw.p, qw.off, qw_dt, ulong(ch_q) * taps + (taps - 1u)), cur, sum);
        if (is_kh_owner) q_ring[ulong(cur_pos % q_cap) * q_tot + ch_q] = cur;
        tg_q[i] = sum * mk_sigmoid(sum);
    }
    const uint k_elems = p.k * 128u;
    for (uint i = lid; i < k_elems; i += tg) {
        const uint ch_k = kh * k_elems + i;
        const float cur = arena[p.y_off + ulong(row) * p.y_stride + ch_k];
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) {
            const uint back = taps - 1u - t;
            const float h = (cur_pos < back) ? 0.0f : k_ring[ulong((cur_pos - back) % k_cap) * k_tot + ch_k];
            sum = fma(mk_load(kw.p, kw.off, kw_dt, ulong(ch_k) * taps + t), h, sum);
        }
        sum = fma(mk_load(kw.p, kw.off, kw_dt, ulong(ch_k) * taps + (taps - 1u)), cur, sum);
        if (is_kh_owner) k_ring[ulong(cur_pos % k_cap) * k_tot + ch_k] = cur;
        tg_k[i] = sum * mk_sigmoid(sum);
    }
    const uint v_elems = p.k * p.v_dim;
    for (uint i = lid; i < v_elems; i += tg) {
        const uint ch_v = vh * v_elems + i;
        const float cur = arena[p.z_off + ulong(row) * p.z_stride + ch_v];
        float sum = 0.0f;
        for (uint t = 0u; t + 1u < taps; ++t) {
            const uint back = taps - 1u - t;
            const float h = (cur_pos < back) ? 0.0f : v_ring[ulong((cur_pos - back) % v_cap) * v_tot + ch_v];
            sum = fma(mk_load(vw.p, vw.off, vw_dt, ulong(ch_v) * taps + t), h, sum);
        }
        sum = fma(mk_load(vw.p, vw.off, vw_dt, ulong(ch_v) * taps + (taps - 1u)), cur, sum);
        v_ring[ulong(cur_pos % v_cap) * v_tot + ch_v] = cur;
        tg_v[i] = sum * mk_sigmoid(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: GDP recurrence step (dim == 128) + Mamba2 SiLU-gated RMSNorm.
    const uint vi = lid / 8u, sub_lane = lid & 7u;
    const uint beta_off = uint(p.addr3 & 0xfffffffful), beta_stride = uint(p.addr3 >> 32u);
    const uint decay_off = uint(p.addr4 & 0xfffffffful), decay_stride = uint(p.addr4 >> 32u);
    const uint gate_off = uint(p.addr5 & 0xfffffffful), gate_stride = uint(p.addr5 >> 32u);

    const float neg_exp_a = -metal::precise::exp(mk_load(aw.p, aw.off, a_dt, vh));
    const float dt_b = mk_load(dtw.p, dtw.off, dt_dt, vh);
    const float nw = mk_load(nww.p, nww.off, nw_dt, ulong(vh) * p.v_dim + vi);
    const float q_dim_scale = metal::precise::rsqrt(128.0f);

    device float4 *st_row4 = reinterpret_cast<device float4 *>(state + (ulong(vh) * p.v_dim + vi) * 128ul);
    float4 s0 = st_row4[sub_lane], s1 = st_row4[8u + sub_lane], s2 = st_row4[16u + sub_lane], s3 = st_row4[24u + sub_lane];

    const float xd = arena[decay_off + ulong(row) * decay_stride + vh] + dt_b;
    const float sp = (xd > 20.0f) ? xd : ((xd < -20.0f) ? metal::precise::exp(xd) : log(1.0f + metal::precise::exp(xd)));
    float log_g = neg_exp_a * sp;
    if (p.aux0 > -1e8f && log_g < p.aux0) log_g = p.aux0;
    const float g = metal::precise::exp(log_g);
    s0 *= g; s1 *= g; s2 *= g; s3 *= g;

    for (uint hh = 0u; hh < p.k; ++hh) {
        threadgroup const float4 *k_h4 = reinterpret_cast<threadgroup const float4 *>(tg_k + hh * 128u + sub_lane * 4u);
        float4 k0 = k_h4[0], k1 = k_h4[8], k2 = k_h4[16], k3 = k_h4[24];
        float k_sq = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
        k_sq += simd_shuffle_xor(k_sq, ushort(4u));
        k_sq += simd_shuffle_xor(k_sq, ushort(2u));
        k_sq += simd_shuffle_xor(k_sq, ushort(1u));
        const float k_inv = metal::precise::rsqrt(k_sq + p.eps);
        k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
        float proj = dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3);
        proj += simd_shuffle_xor(proj, ushort(4u));
        proj += simd_shuffle_xor(proj, ushort(2u));
        proj += simd_shuffle_xor(proj, ushort(1u));
        const float beta_h = mk_sigmoid(arena[beta_off + ulong(row) * beta_stride + vh * p.k + hh]);
        const float v_h = tg_v[hh * p.v_dim + vi];
        const float delta = beta_h * (v_h - proj);
        s0 = fma(delta, k0, s0); s1 = fma(delta, k1, s1); s2 = fma(delta, k2, s2); s3 = fma(delta, k3, s3);
    }

    threadgroup const float4 *q_h4 = reinterpret_cast<threadgroup const float4 *>(tg_q + sub_lane * 4u);
    const float4 q0 = q_h4[0], q1 = q_h4[8], q2 = q_h4[16], q3 = q_h4[24];
    float q_sq = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
    q_sq += simd_shuffle_xor(q_sq, ushort(4u));
    q_sq += simd_shuffle_xor(q_sq, ushort(2u));
    q_sq += simd_shuffle_xor(q_sq, ushort(1u));
    const float q_scale = metal::precise::rsqrt(q_sq + p.eps) * q_dim_scale;
    float acc = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3)) * q_scale;
    acc += simd_shuffle_xor(acc, ushort(4u));
    acc += simd_shuffle_xor(acc, ushort(2u));
    acc += simd_shuffle_xor(acc, ushort(1u));

    float gated = 0.0f;
    if (sub_lane == 0u) {
        const float gv = arena[gate_off + ulong(row) * gate_stride + ulong(vh) * p.v_dim + vi];
        gated = acc * (gv * mk_sigmoid(gv));
        tg_y[vi] = gated;
    }
    const float inv_rms = metal::precise::rsqrt(nemo_tg_sum(gated * gated, simd, lane, tg, tg_sums) / float(p.v_dim) + p.scale);
    if (sub_lane == 0u) arena[p.w_off + ulong(row) * p.w_stride + ulong(vh) * p.v_dim + vi] = tg_y[vi] * inv_rms * nw;
    st_row4[sub_lane] = s0; st_row4[8u + sub_lane] = s1; st_row4[16u + sub_lane] = s2; st_row4[24u + sub_lane] = s3;
}

// ---- 11c. 1-launch FP32-conv GDP verify (T = 1..16, heads == kv_heads) ------
// Grid: kv_heads * (v_dim * 8), group: v_dim * 8 (1 TG per head; state held in registers across rows).
// Buffers: [0=arena, 1=state, 2=q_ring, 3=k_ring, 4=v_ring, 5=w_ptrs, 6=state_hist, 8=MKNemo].
// flags: bits 0..1=a_dt, 2..3=dt_dt, 4..5=nw_dt, 6..7=qw_dt, 8..9=kw_dt, 10..11=vw_dt,
//        bit 12 (4096u)=snapshot to state_hist ([rows - 1, kv_heads, v_dim, 128] f32).
//        NOTE: intentionally uses bit 12 (4096u) instead of bit 6 (64u) to avoid colliding with qw_dt!
kernel void mk_nemo_gdp_conv_wy_verify(device float *arena [[buffer(0)]], device float *state [[buffer(1)]],
                                       device float *q_ring [[buffer(2)]], device float *k_ring [[buffer(3)]],
                                       device float *v_ring [[buffer(4)]], device const NemoGdpPtr *w_ptrs [[buffer(5)]],
                                       device float *state_hist [[buffer(6)]], constant MKNemo &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                       uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float tg_q[128], tg_k[512];
    threadgroup float tg_v[256], tg_sums[32];
    if (tgid >= p.kv_heads || p.rows == 0u || p.rows > 16u ||
        p.heads == 0u || p.heads != p.kv_heads ||
        p.dim != 128u || p.v_dim == 0u || p.v_dim > 64u || p.k == 0u || p.k > 4u ||
        p.u_off == 0u || p.u_off > 8u || p.addr0 < p.u_off || p.addr1 < p.u_off || p.addr2 < p.u_off ||
        p.k * p.v_dim > 256u) return;

    const uint h = tgid;
    const uint taps = p.u_off, base = p.v_off;
    const uint q_tot = p.heads * 128u, k_tot = p.heads * p.k * 128u, v_tot = p.kv_heads * p.k * p.v_dim;
    const uint q_cap = uint(p.addr0), k_cap = uint(p.addr1), v_cap = uint(p.addr2);
    const uint a_dt = p.flags & 3u, dt_dt = (p.flags >> 2u) & 3u, nw_dt = (p.flags >> 4u) & 3u;
    const uint qw_dt = (p.flags >> 6u) & 3u, kw_dt = (p.flags >> 8u) & 3u, vw_dt = (p.flags >> 10u) & 3u;
    const bool snapshot = (p.flags & 4096u) != 0u;

    const NemoGdpPtr qw = w_ptrs[base + 0u];
    const NemoGdpPtr kw = w_ptrs[base + 1u];
    const NemoGdpPtr vw = w_ptrs[base + 2u];
    const NemoGdpPtr aw = w_ptrs[base + 3u];
    const NemoGdpPtr dtw = w_ptrs[base + 4u];
    const NemoGdpPtr nww = w_ptrs[base + 5u];

    const uint vi = lid / 8u, sub_lane = lid & 7u;
    const uint beta_off = uint(p.addr3 & 0xfffffffful), beta_stride = uint(p.addr3 >> 32u);
    const uint decay_off = uint(p.addr4 & 0xfffffffful), decay_stride = uint(p.addr4 >> 32u);
    const uint gate_off = uint(p.addr5 & 0xfffffffful), gate_stride = uint(p.addr5 >> 32u);

    const float neg_exp_a = -metal::precise::exp(mk_load(aw.p, aw.off, a_dt, h));
    const float dt_b = mk_load(dtw.p, dtw.off, dt_dt, h);
    const float nw = mk_load(nww.p, nww.off, nw_dt, ulong(h) * p.v_dim + vi);
    const float q_dim_scale = metal::precise::rsqrt(128.0f);

    const uint k_elems = p.k * 128u;
    const uint v_elems = p.k * p.v_dim;

    // Load state[h] ONCE into registers across all verify tokens.
    device float4 *st_row4 = reinterpret_cast<device float4 *>(state + (ulong(h) * p.v_dim + vi) * 128ul);
    float4 s0 = st_row4[sub_lane], s1 = st_row4[8u + sub_lane], s2 = st_row4[16u + sub_lane], s3 = st_row4[24u + sub_lane];

    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r;
        const uint pos_r = p.pos + row;

        // Phase 1: exact FP32 causal depthwise conv1d + SiLU into TG SRAM; write raw q/k/v after reading taps.
        for (uint i = lid; i < 128u; i += tg) {
            const uint ch_q = h * 128u + i;
            const float cur = arena[p.x_off + ulong(row) * p.x_stride + ch_q];
            float sum = 0.0f;
            for (uint t = 0u; t + 1u < taps; ++t) {
                const uint back = taps - 1u - t;
                const float hv = (pos_r < back) ? 0.0f : q_ring[ulong((pos_r - back) % q_cap) * q_tot + ch_q];
                sum = fma(mk_load(qw.p, qw.off, qw_dt, ulong(ch_q) * taps + t), hv, sum);
            }
            sum = fma(mk_load(qw.p, qw.off, qw_dt, ulong(ch_q) * taps + (taps - 1u)), cur, sum);
            q_ring[ulong(pos_r % q_cap) * q_tot + ch_q] = cur;
            tg_q[i] = sum * mk_sigmoid(sum);
        }
        for (uint i = lid; i < k_elems; i += tg) {
            const uint ch_k = h * k_elems + i;
            const float cur = arena[p.y_off + ulong(row) * p.y_stride + ch_k];
            float sum = 0.0f;
            for (uint t = 0u; t + 1u < taps; ++t) {
                const uint back = taps - 1u - t;
                const float hv = (pos_r < back) ? 0.0f : k_ring[ulong((pos_r - back) % k_cap) * k_tot + ch_k];
                sum = fma(mk_load(kw.p, kw.off, kw_dt, ulong(ch_k) * taps + t), hv, sum);
            }
            sum = fma(mk_load(kw.p, kw.off, kw_dt, ulong(ch_k) * taps + (taps - 1u)), cur, sum);
            k_ring[ulong(pos_r % k_cap) * k_tot + ch_k] = cur;
            tg_k[i] = sum * mk_sigmoid(sum);
        }
        for (uint i = lid; i < v_elems; i += tg) {
            const uint ch_v = h * v_elems + i;
            const float cur = arena[p.z_off + ulong(row) * p.z_stride + ch_v];
            float sum = 0.0f;
            for (uint t = 0u; t + 1u < taps; ++t) {
                const uint back = taps - 1u - t;
                const float hv = (pos_r < back) ? 0.0f : v_ring[ulong((pos_r - back) % v_cap) * v_tot + ch_v];
                sum = fma(mk_load(vw.p, vw.off, vw_dt, ulong(ch_v) * taps + t), hv, sum);
            }
            sum = fma(mk_load(vw.p, vw.off, vw_dt, ulong(ch_v) * taps + (taps - 1u)), cur, sum);
            v_ring[ulong(pos_r % v_cap) * v_tot + ch_v] = cur;
            tg_v[i] = sum * mk_sigmoid(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: exact decay + H Householder updates on register-held state[h].
        const float xd = arena[decay_off + ulong(row) * decay_stride + h] + dt_b;
        const float sp = (xd > 20.0f) ? xd : ((xd < -20.0f) ? metal::precise::exp(xd) : log(1.0f + metal::precise::exp(xd)));
        float log_g = neg_exp_a * sp;
        if (p.aux0 > -1e8f && log_g < p.aux0) log_g = p.aux0;
        const float g = metal::precise::exp(log_g);
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        for (uint hh = 0u; hh < p.k; ++hh) {
            threadgroup const float4 *k_h4 = reinterpret_cast<threadgroup const float4 *>(tg_k + hh * 128u + sub_lane * 4u);
            float4 k0 = k_h4[0], k1 = k_h4[8], k2 = k_h4[16], k3 = k_h4[24];
            float k_sq = dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3);
            k_sq += simd_shuffle_xor(k_sq, ushort(4u));
            k_sq += simd_shuffle_xor(k_sq, ushort(2u));
            k_sq += simd_shuffle_xor(k_sq, ushort(1u));
            const float k_inv = metal::precise::rsqrt(k_sq + p.eps);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
            float proj = dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3);
            proj += simd_shuffle_xor(proj, ushort(4u));
            proj += simd_shuffle_xor(proj, ushort(2u));
            proj += simd_shuffle_xor(proj, ushort(1u));
            const float beta_h = mk_sigmoid(arena[beta_off + ulong(row) * beta_stride + h * p.k + hh]);
            const float v_h = tg_v[hh * p.v_dim + vi];
            const float delta = beta_h * (v_h - proj);
            s0 = fma(delta, k0, s0); s1 = fma(delta, k1, s1); s2 = fma(delta, k2, s2); s3 = fma(delta, k3, s3);
        }

        if (snapshot && r + 1u < p.rows) {
            device float4 *hist_row4 = reinterpret_cast<device float4 *>(
                state_hist + ((ulong(r) * ulong(p.kv_heads) + ulong(h)) * ulong(p.v_dim) + ulong(vi)) * 128ul);
            hist_row4[sub_lane] = s0;
            hist_row4[8u + sub_lane] = s1;
            hist_row4[16u + sub_lane] = s2;
            hist_row4[24u + sub_lane] = s3;
        }

        // Phase 3: Mamba2 SiLU-gated RMSNorm output.
        threadgroup const float4 *q_h4 = reinterpret_cast<threadgroup const float4 *>(tg_q + sub_lane * 4u);
        const float4 q0 = q_h4[0], q1 = q_h4[8], q2 = q_h4[16], q3 = q_h4[24];
        float q_sq = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
        q_sq += simd_shuffle_xor(q_sq, ushort(4u));
        q_sq += simd_shuffle_xor(q_sq, ushort(2u));
        q_sq += simd_shuffle_xor(q_sq, ushort(1u));
        const float q_scale = metal::precise::rsqrt(q_sq + p.eps) * q_dim_scale;
        float acc = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3)) * q_scale;
        acc += simd_shuffle_xor(acc, ushort(4u));
        acc += simd_shuffle_xor(acc, ushort(2u));
        acc += simd_shuffle_xor(acc, ushort(1u));

        float gated = 0.0f;
        if (sub_lane == 0u) {
            const float gv = arena[gate_off + ulong(row) * gate_stride + ulong(h) * p.v_dim + vi];
            gated = acc * (gv * mk_sigmoid(gv));
        }
        const float inv_rms = metal::precise::rsqrt(nemo_tg_sum(gated * gated, simd, lane, tg, tg_sums) / float(p.v_dim) + p.scale);
        if (sub_lane == 0u) arena[p.w_off + ulong(row) * p.w_stride + ulong(h) * p.v_dim + vi] = gated * inv_rms * nw;
        if (r + 1u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final state[h] back ONCE.
    st_row4[sub_lane] = s0; st_row4[8u + sub_lane] = s1; st_row4[16u + sub_lane] = s2; st_row4[24u + sub_lane] = s3;
}

// ---- 12. DSA KV + indexer-K cache append ------------------------------------
// Grid: rows * max(n, m), group: min(rows * max(n, m), 256).
kernel void mk_nemo_dsa_append(device float *arena [[buffer(0)]], device float *k_cache [[buffer(1)]],
                               device float *v_cache [[buffer(2)]], device float *idx_k_cache [[buffer(3)]],
                               constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint width = max(p.n, p.m);
    if (width == 0u || gid >= p.rows * width) return;
    const uint r = gid / width, c = gid % width, row = p.row0 + r, cache_row = p.pos + row;
    if (c < p.n) {
        const ulong dst = ulong(cache_row) * p.n + c;
        k_cache[dst] = arena[p.x_off + ulong(row) * p.x_stride + c];
        v_cache[dst] = arena[p.y_off + ulong(row) * p.y_stride + c];
    }
    if (c < p.m) idx_k_cache[ulong(cache_row) * p.m + c] = arena[p.z_off + ulong(row) * p.z_stride + c];
}

// ---- 13. DSA indexer score --------------------------------------------------
// Grid: kv_len * 32, group: 128 (1 simdgroup per key k_pos).
kernel void mk_nemo_dsa_score(device float *arena [[buffer(0)]], device const float *idx_k_cache [[buffer(1)]],
                              device float *scores [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                              uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint k_pos = gid / 32u;
    if (k_pos >= p.n || p.dim == 0u) return;
    const uint ih = min(p.idx_heads, 8u);
    device const float *k_row = idx_k_cache + ulong(k_pos) * p.dim;
    const bool cache_k = (p.dim <= 256u);
    float k_reg[8];
    if (cache_k) for (uint d = lane, i = 0u; d < p.dim; d += 32u, ++i) k_reg[i] = k_row[d];
    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r, q_pos = p.pos + row;
        if (k_pos > q_pos) { if (lane == 0u) scores[ulong(r) * p.capacity + k_pos] = -INFINITY; continue; }
        device const float *q_row = arena + p.x_off + ulong(row) * p.x_stride;
        device const float *w_row = arena + p.y_off + ulong(row) * p.y_stride;
        float total = 0.0f;
        for (uint h = 0u; h < ih; ++h) {
            float dot = 0.0f;
            for (uint d = lane, i = 0u; d < p.dim; d += 32u, ++i)
                dot = fma(q_row[ulong(h) * p.dim + d], cache_k ? k_reg[i] : k_row[d], dot);
            dot = simd_sum(dot);
            if (lane == 0u) {
                if (!isfinite(dot) || !isfinite(w_row[h])) total = NAN;
                else total = fma(dot > 0.0f ? dot : 0.0f, w_row[h] * p.scale, total);
            }
        }
        if (lane == 0u) {
            if (!isfinite(total)) total = -INFINITY;
            if (total == 0.0f) total = 0.0f;
            scores[ulong(r) * p.capacity + k_pos] = total;
        }
    }
}

// ---- 14. DSA deterministic radix top-k (ascending index order) --------------
// Grid: rows * 256, group: 256 (1 TG per query row).
kernel void mk_nemo_dsa_topk(device const float *scores [[buffer(0)]], device uint *selected [[buffer(1)]],
                             constant MKNemo &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                             uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint tg_prefix, tg_remain, tg_simd_eq[8], tg_simd_take[8];
    if (tgid >= p.rows || p.topk == 0u) return;
    const uint r = tgid, row = p.row0 + r, valid_len = min(p.pos + row + 1u, p.n);
    device const float *s_row = scores + ulong(r) * p.capacity;
    device uint *out = selected + ulong(r) * p.topk;
    if (valid_len <= p.topk) { for (uint idx = lid; idx < valid_len; idx += 256u) out[idx] = idx; return; }

    if (lid == 0u) { tg_prefix = 0u; tg_remain = p.topk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xffffffffu << (32u - pass * 8u));
        atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = tg_prefix;
        for (uint idx = lid; idx < valid_len; idx += 256u) {
            const uint key = nemo_f32_desc_key(s_row[idx]);
            if ((key & mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xffu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            uint rem = tg_remain, chosen_b = 255u;
            for (uint b = 0u; b < 256u; ++b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (c >= rem) { chosen_b = b; break; }
                rem -= c;
            }
            tg_remain = rem; tg_prefix = prefix | (chosen_b << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = tg_prefix, tie_budget = tg_remain;
    uint out_cursor = 0u, eq_cursor = 0u;
    for (uint base = 0u; base < valid_len && out_cursor < p.topk; base += 256u) {
        const uint idx = base + lid;
        const bool in_b = (idx < valid_len);
        const uint key = in_b ? nemo_f32_desc_key(s_row[idx]) : 0xffffffffu;
        const uint is_lt = (in_b && key < threshold) ? 1u : 0u;
        const uint is_eq = (in_b && key == threshold) ? 1u : 0u;
        const uint eq_in = simd_prefix_exclusive_sum(is_eq), eq_tot = simd_sum(is_eq);
        if (lane == 0u) tg_simd_eq[simd] = eq_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_base = 0u, eq_chunk = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) { if (s < simd) eq_base += tg_simd_eq[s]; eq_chunk += tg_simd_eq[s]; }
        const uint take = (is_lt != 0u || (is_eq != 0u && (eq_cursor + eq_base + eq_in) < tie_budget)) ? 1u : 0u;
        const uint tk_in = simd_prefix_exclusive_sum(take), tk_tot = simd_sum(take);
        if (lane == 0u) tg_simd_take[simd] = tk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tk_base = 0u, tk_chunk = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) { if (s < simd) tk_base += tg_simd_take[s]; tk_chunk += tg_simd_take[s]; }
        if (take != 0u) {
            const uint pos_out = out_cursor + tk_base + tk_in;
            if (pos_out < p.topk) out[pos_out] = idx;
        }
        eq_cursor += eq_chunk; out_cursor += tk_chunk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 15a. Sparse / dense MQA attention (split-KV, dim == 256 zero-TG-SRAM) ---
// Grid: rows * kv_heads * q_groups * splits * (q_tg * 32), group: q_tg * 32.
// tgid decode (innermost -> outermost): s, qg, kvh, r_local.
kernel void mk_nemo_sparse_mqa_d256(device float *arena [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                    device const float *v_cache [[buffer(2)]], device const uint *selected [[buffer(3)]],
                                    device float *partials [[buffer(4)]], constant MKNemo &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                    uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (p.dim != 256u || p.heads == 0u || p.kv_heads == 0u || p.heads < p.kv_heads || (p.heads % p.kv_heads) != 0u) return;
    const uint splits = max(min(p.k, 32u), 1u), q_per_kv = p.heads / p.kv_heads;
    const uint q_tg_req = (p.u_off > 0u) ? p.u_off : 16u;
    const uint q_tg = min(q_per_kv, min(q_tg_req, 16u)), q_groups = (q_per_kv + q_tg - 1u) / q_tg;
    uint tmp = tgid;
    const uint s = tmp % splits; tmp /= splits;
    const uint qg = tmp % q_groups; tmp /= q_groups;
    const uint kvh = tmp % p.kv_heads; tmp /= p.kv_heads;
    const uint r_local = tmp;
    if (r_local >= p.rows) return;

    const uint row = p.row0 + r_local, valid_len = p.pos + row + 1u;
    const bool use_sparse = ((p.flags & 1u) != 0u) && (valid_len > p.topk);
    const uint eff_len = use_sparse ? p.topk : valid_len;
    const uint chunk = (eff_len + splits - 1u) / splits;
    const uint s_lo = min(s * chunk, eff_len), s_hi = min(s_lo + chunk, eff_len);
    const uint q_in_kv = qg * q_tg + simd;
    const bool active_q = (q_in_kv < q_per_kv);
    const uint qh = kvh * q_per_kv + min(q_in_kv, q_per_kv - 1u);

    if (s_lo >= s_hi) {
        if (active_q) {
            if (splits == 1u) {
                device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(qh) * 256ul;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) yp[lane + i * 32u] = 0.0f;
            } else {
                device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * 258ul;
                if (lane == 0u) { pp[0] = -INFINITY; pp[1] = 0.0f; }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) pp[2u + lane + i * 32u] = 0.0f;
            }
        }
        return;
    }

    if (!active_q) return;
    const ulong q_row_off = ulong(p.x_off) + ulong(row) * p.x_stride + ulong(qh) * 256ul;
    const float4 q0 = nemo_load_f4_arena(arena, q_row_off + ulong(lane) * 4ul);
    const float4 q1 = nemo_load_f4_arena(arena, q_row_off + 128ul + ulong(lane) * 4ul);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    const ulong kv_stride = ulong(p.kv_heads) * 256ul;
    for (uint pos_idx = s_lo; pos_idx < s_hi; ++pos_idx) {
        const uint k_pos = use_sparse ? selected[ulong(r_local) * p.topk + pos_idx] : pos_idx;
        const ulong kv_off = ulong(k_pos) * kv_stride + ulong(kvh) * 256ul;
        device const float4 *kp4 = reinterpret_cast<device const float4 *>(k_cache + kv_off);
        device const float4 *vp4 = reinterpret_cast<device const float4 *>(v_cache + kv_off);
        const float dot_v = simd_sum(dot(q0, kp4[lane]) + dot(q1, kp4[32u + lane])) * p.scale;
        const float m_new = max(m_i, dot_v);
        if (m_new > -INFINITY) {
            const float alpha = isfinite(m_i) ? fast::exp2((m_i - m_new) * 1.4426950408889634f) : 0.0f;
            const float p_v = isfinite(dot_v) ? fast::exp2((dot_v - m_new) * 1.4426950408889634f) : 0.0f;
            l_i = fma(l_i, alpha, p_v);
            a0 = fma(a0, alpha, p_v * vp4[lane]);
            a1 = fma(a1, alpha, p_v * vp4[32u + lane]);
            m_i = m_new;
        }
    }
    if (splits == 1u) {
        const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;
        const float4 o0 = a0 * inv_l, o1 = a1 * inv_l;
        const ulong y_row_off = ulong(p.y_off) + ulong(row) * p.y_stride + ulong(qh) * 256ul;
        if ((y_row_off & 3ul) == 0ul) {
            *reinterpret_cast<device float4 *>(arena + y_row_off + ulong(lane) * 4ul) = o0;
            *reinterpret_cast<device float4 *>(arena + y_row_off + 128ul + ulong(lane) * 4ul) = o1;
        } else {
            device float *y0 = arena + y_row_off + ulong(lane) * 4ul;
            device float *y1 = y0 + 128ul;
            y0[0] = o0.x; y0[1] = o0.y; y0[2] = o0.z; y0[3] = o0.w;
            y1[0] = o1.x; y1[1] = o1.y; y1[2] = o1.z; y1[3] = o1.w;
        }
    } else {
        device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * 258ul;
        if (lane == 0u) { pp[0] = m_i; pp[1] = l_i; }
        device float *p0 = pp + 2u + ulong(lane) * 4ul;
        device float *p1 = pp + 130u + ulong(lane) * 4ul;
        p0[0] = a0.x; p0[1] = a0.y; p0[2] = a0.z; p0[3] = a0.w;
        p1[0] = a1.x; p1[1] = a1.y; p1[2] = a1.z; p1[3] = a1.w;
    }
}

// ---- 15a'. Sparse / dense MQA attention (split-KV, generic dim) -------------
// Grid: rows * kv_heads * q_groups * splits * (q_tg * 32), group: q_tg * 32.
// tgid decode (innermost -> outermost): s, qg, kvh, r_local.
kernel void mk_nemo_sparse_mqa(device float *arena [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                               device const float *v_cache [[buffer(2)]], device const uint *selected [[buffer(3)]],
                               device float *partials [[buffer(4)]], constant MKNemo &p [[buffer(8)]],
                               uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                               uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_k[4][256], tg_v[4][256];
    if (p.heads == 0u || p.kv_heads == 0u || p.heads < p.kv_heads || (p.heads % p.kv_heads) != 0u ||
        p.dim == 0u || p.dim > 256u) return;
    const uint splits = max(min(p.k, 32u), 1u), q_per_kv = p.heads / p.kv_heads;
    const uint q_tg_req = (p.u_off > 0u) ? p.u_off : 16u;
    const uint q_tg = min(q_per_kv, min(q_tg_req, 16u)), q_groups = (q_per_kv + q_tg - 1u) / q_tg;
    uint tmp = tgid;
    const uint s = tmp % splits; tmp /= splits;
    const uint qg = tmp % q_groups; tmp /= q_groups;
    const uint kvh = tmp % p.kv_heads; tmp /= p.kv_heads;
    const uint r_local = tmp;
    if (r_local >= p.rows) return;

    const uint row = p.row0 + r_local, valid_len = p.pos + row + 1u;
    const bool use_sparse = ((p.flags & 1u) != 0u) && (valid_len > p.topk);
    const uint eff_len = use_sparse ? p.topk : valid_len;
    const uint chunk = (eff_len + splits - 1u) / splits;
    const uint s_lo = min(s * chunk, eff_len), s_hi = min(s_lo + chunk, eff_len);
    const uint q_in_kv = qg * q_tg + simd, d_iters = (p.dim + 31u) / 32u;
    const bool active_q = (q_in_kv < q_per_kv);
    const uint qh = kvh * q_per_kv + min(q_in_kv, q_per_kv - 1u);

    if (s_lo >= s_hi) {
        if (active_q) {
            if (splits == 1u) {
                device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(qh) * p.dim;
                for (uint i = 0u; i < d_iters; ++i) { const uint d = lane + i * 32u; if (d < p.dim) yp[d] = 0.0f; }
            } else {
                device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * (p.dim + 2u);
                if (lane == 0u) { pp[0] = -INFINITY; pp[1] = 0.0f; }
                for (uint i = 0u; i < d_iters; ++i) { const uint d = lane + i * 32u; if (d < p.dim) pp[2u + d] = 0.0f; }
            }
        }
        return;
    }

    float q_reg[8], acc[8];
    device const float *qp = arena + p.x_off + ulong(row) * p.x_stride + ulong(qh) * p.dim;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        q_reg[i] = (active_q && d < p.dim) ? qp[d] : 0.0f; acc[i] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    const ulong kv_stride = ulong(p.kv_heads) * p.dim;
    for (uint tile_base = s_lo; tile_base < s_hi; tile_base += 4u) {
        const uint tile_n = min(4u, s_hi - tile_base), total_elems = tile_n * p.dim;
        for (uint e = lid; e < total_elems; e += tg) {
            const uint t_idx = e / p.dim, d = e % p.dim, pos_idx = tile_base + t_idx;
            const uint k_pos = use_sparse ? selected[ulong(r_local) * p.topk + pos_idx] : pos_idx;
            const ulong off = ulong(k_pos) * kv_stride + ulong(kvh) * p.dim + d;
            tg_k[t_idx][d] = k_cache[off]; tg_v[t_idx][d] = v_cache[off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_q) {
            for (uint t_idx = 0u; t_idx < tile_n; ++t_idx) {
                float dot = 0.0f;
                for (uint i = 0u; i < d_iters; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.dim) dot = fma(q_reg[i], tg_k[t_idx][d], dot);
                }
                dot = simd_sum(dot) * p.scale;
                const float m_new = max(m_i, dot);
                if (m_new > -INFINITY) {
                    const float alpha = isfinite(m_i) ? fast::exp2((m_i - m_new) * 1.4426950408889634f) : 0.0f;
                    const float p_v = isfinite(dot) ? fast::exp2((dot - m_new) * 1.4426950408889634f) : 0.0f;
                    l_i = fma(l_i, alpha, p_v);
                    for (uint i = 0u; i < d_iters; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < p.dim) acc[i] = fma(acc[i], alpha, p_v * tg_v[t_idx][d]);
                    }
                    m_i = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_q) {
        if (splits == 1u) {
            const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;
            device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(qh) * p.dim;
            for (uint i = 0u; i < d_iters; ++i) { const uint d = lane + i * 32u; if (d < p.dim) yp[d] = acc[i] * inv_l; }
        } else {
            device float *pp = partials + ulong((r_local * p.heads + qh) * splits + s) * (p.dim + 2u);
            if (lane == 0u) { pp[0] = m_i; pp[1] = l_i; }
            for (uint i = 0u; i < d_iters; ++i) { const uint d = lane + i * 32u; if (d < p.dim) pp[2u + d] = acc[i]; }
        }
    }
}

// ---- 15b. MQA split-KV merge ------------------------------------------------
// Grid: rows * heads * 32, group: 128 (1 simdgroup per (r_local, qh)).
kernel void mk_nemo_mqa_merge(device const float *partials [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint sg_id = gid / 32u;
    if (sg_id >= p.rows * p.heads || p.dim == 0u || p.dim > 256u || p.k == 0u) return;
    const uint qh = sg_id % p.heads, r_local = sg_id / p.heads, row = p.row0 + r_local;
    const uint splits = min(p.k, 32u), d_iters = (p.dim + 31u) / 32u;
    if (p.dim == 256u) {
        device const float *base = partials + ulong(sg_id) * splits * 258ul;
        float m_max = -INFINITY;
        for (uint s = 0u; s < splits; ++s) m_max = max(m_max, base[ulong(s) * 258ul]);
        float l_tot = 0.0f;
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        if (m_max > -INFINITY) {
            for (uint s = 0u; s < splits; ++s) {
                device const float *ps = base + ulong(s) * 258ul;
                if (!(ps[1] > 0.0f) || !(ps[0] > -INFINITY)) continue;
                const float w = metal::precise::exp(ps[0] - m_max);
                l_tot = fma(ps[1], w, l_tot);
                const float4 p0 = float4(*reinterpret_cast<device const packed_float4 *>(ps + 2u + ulong(lane) * 4ul));
                const float4 p1 = float4(*reinterpret_cast<device const packed_float4 *>(ps + 130u + ulong(lane) * 4ul));
                a0 = fma(p0, w, a0);
                a1 = fma(p1, w, a1);
            }
        }
        const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
        const float4 o0 = a0 * inv_l, o1 = a1 * inv_l;
        const ulong y_row_off = ulong(p.y_off) + ulong(row) * p.y_stride + ulong(qh) * 256ul;
        if ((y_row_off & 3ul) == 0ul) {
            *reinterpret_cast<device float4 *>(arena + y_row_off + ulong(lane) * 4ul) = o0;
            *reinterpret_cast<device float4 *>(arena + y_row_off + 128ul + ulong(lane) * 4ul) = o1;
        } else {
            device float *y0 = arena + y_row_off + ulong(lane) * 4ul;
            device float *y1 = y0 + 128ul;
            y0[0] = o0.x; y0[1] = o0.y; y0[2] = o0.z; y0[3] = o0.w;
            y1[0] = o1.x; y1[1] = o1.y; y1[2] = o1.z; y1[3] = o1.w;
        }
        return;
    }
    const ulong stride = ulong(p.dim + 2u);
    device const float *base = partials + ulong(sg_id) * splits * stride;
    float m_max = -INFINITY;
    for (uint s = 0u; s < splits; ++s) m_max = max(m_max, base[ulong(s) * stride]);
    float l_tot = 0.0f, acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < splits; ++s) {
            device const float *ps = base + ulong(s) * stride;
            if (!(ps[1] > 0.0f) || !(ps[0] > -INFINITY)) continue;
            const float w = metal::precise::exp(ps[0] - m_max);
            l_tot = fma(ps[1], w, l_tot);
            for (uint i = 0u; i < d_iters; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.dim) acc[i] = fma(ps[2u + d], w, acc[i]);
            }
        }
    }
    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    device float *yp = arena + p.y_off + ulong(row) * p.y_stride + ulong(qh) * p.dim;
    for (uint i = 0u; i < d_iters; ++i) { const uint d = lane + i * 32u; if (d < p.dim) yp[d] = acc[i] * inv_l; }
}

// ---- 16a/b/c/d/e. 2-byte-aligned BF16 decode linears ------------------------
// Grid: ((p.m + 3) / 4) * 32, group: min(grid, 128). Safe for ANY even p.w % 2 == 0.
kernel void mk_nemo_bf16_linear_4x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m || p.rows == 0u) return;
    nemo_bf16_rx1_rows<4u>(w, arena, p.w, p.m, p.n, p.rows, p.row0, p.x, p.xs, p.y, p.ys,
                           col0, (p.flags & MK_ROUND_BF16) != 0u, (p.flags & MK_ROUND_OUT) != 0u, lane);
}

// Grid: ((p.m + 1) / 2) * 32, group: min(grid, 128). Safe for ANY even p.w % 2 == 0.
kernel void mk_nemo_bf16_linear_2x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 2u;
    if (col0 >= p.m || p.rows == 0u) return;
    nemo_bf16_rx1_rows<2u>(w, arena, p.w, p.m, p.n, p.rows, p.row0, p.x, p.xs, p.y, p.ys,
                           col0, (p.flags & MK_ROUND_BF16) != 0u, (p.flags & MK_ROUND_OUT) != 0u, lane);
}

// Grid: p.m * 32, group: min(grid, 128). Safe for ANY even p.w % 2 == 0.
kernel void mk_nemo_bf16_linear_1x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = gid / 32u;
    if (col0 >= p.m || p.rows == 0u) return;
    nemo_bf16_rx1_rows<1u>(w, arena, p.w, p.m, p.n, p.rows, p.row0, p.x, p.xs, p.y, p.ys,
                           col0, (p.flags & MK_ROUND_BF16) != 0u, (p.flags & MK_ROUND_OUT) != 0u, lane);
}

// Lean separate multi-row BF16 al2 entry points (avoids bloating T=1 register count / icache).
template <uint R, uint Rows>
inline void nemo_bf16_linear_rxr_al2(device const uchar *w, device float *arena, constant MK &p, uint gid, uint lane) {
    const uint col0 = (gid / 32u) * R;
    if (col0 >= p.m || p.rows != Rows || (p.w & 1ul) != 0ul || (p.n & 7u) != 0u) return;
    nemo_bf16_rx1_rows_multi<R, Rows>(w, arena, p.w, p.m, p.n, p.row0, p.x, p.xs, p.y, p.ys,
                                      col0, (p.flags & MK_ROUND_BF16) != 0u, (p.flags & MK_ROUND_OUT) != 0u, lane);
}
kernel void mk_nemo_bf16_linear_1x2_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<1u, 2u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_1x3_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<1u, 3u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_1x4_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<1u, 4u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_2x2_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<2u, 2u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_2x3_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<2u, 3u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_2x4_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<2u, 4u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_4x2_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<4u, 2u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_4x3_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<4u, 3u>(w, arena, p, gid, lane); }
kernel void mk_nemo_bf16_linear_4x4_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { nemo_bf16_linear_rxr_al2<4u, 4u>(w, arena, p, gid, lane); }

// Grid: total_1row_tiles * 32, group: min(grid, 128). Safe for ANY even mat[k].w % 2 == 0.
kernel void mk_nemo_multi_bf16_1x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = x.mat[which].m;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    nemo_bf16_rx1_rows<1u>(w, arena, mat.w, mat.m, p.n, p.rows, p.row0, p.x, p.xs, mat.y, mat.ys,
                           local, (p.flags & MK_ROUND_BF16) != 0u, ((x.kind >> which) & 1u) != 0u, lane);
}

// Grid: total_4row_tiles * 32, group: min(grid, 128). Safe for ANY even mat[k].w % 2 == 0.
kernel void mk_nemo_multi_bf16_4x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 3u) / 4u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    nemo_bf16_rx1_rows<4u>(w, arena, mat.w, mat.m, p.n, p.rows, p.row0, p.x, p.xs, mat.y, mat.ys,
                           local * 4u, (p.flags & MK_ROUND_BF16) != 0u, ((x.kind >> which) & 1u) != 0u, lane);
}

// Grid: total_2row_tiles * 32, group: min(grid, 128). Safe for ANY even mat[k].w % 2 == 0.
kernel void mk_nemo_multi_bf16_2x1_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    if (p.rows == 0u) return;
    uint which = 0u, local = gid / 32u;
    for (; which < x.count; ++which) {
        const uint tiles = (x.mat[which].m + 1u) / 2u;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MKMat &mat = x.mat[which];
    nemo_bf16_rx1_rows<2u>(w, arena, mat.w, mat.m, p.n, p.rows, p.row0, p.x, p.xs, mat.y, mat.ys,
                           local * 2u, (p.flags & MK_ROUND_BF16) != 0u, ((x.kind >> which) & 1u) != 0u, lane);
}

// Grid: p.m * 256, group: 256 (8 simdgroups/row). Safe for ANY even p.w % 2 == 0.
kernel void mk_nemo_bf16_linear_splitk_al2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32];
    if (tgid >= p.m || p.rows == 0u) return;
    const uint k_steps = p.n / 8u;
    const ulong w_row = p.w + ulong(tgid) * ulong(p.n) * 2ul;
    const uint rem = uint(p.w & 7ul);
    const uint sh = rem << 3u;
    const uint rsh = 64u - sh;
    const bool round_bf16 = (p.flags & MK_ROUND_BF16) != 0u, round_out = (p.flags & MK_ROUND_OUT) != 0u;
    for (uint t = 0u; t < p.rows; ++t) {
        const uint row = p.row0 + t;
        const ulong x_row_off = ulong(p.x) + ulong(row) * p.xs;
        float partial = 0.0f;
        for (uint k = lid; k < k_steps; k += 256u) {
            const ulong k8 = ulong(k) * 8ul;
            float4 a0 = nemo_load_f4_arena(arena, x_row_off + k8), a1 = nemo_load_f4_arena(arena, x_row_off + k8 + 4ul);
            if (round_bf16) { a0 = nemo_bf16_round4(a0); a1 = nemo_bf16_round4(a1); }
            const ulong wb = w_row + ulong(k) * 16ul;
            nemo_bf16_accum8((k + 1u < k_steps) ? nemo_load16_fast(w, wb, rem, sh, rsh) : nemo_load16_exact(w, wb), a0, a1, partial);
        }
        const float sum = nemo_tg_sum(partial, simd, lane, 256u, red);
        if (lid == 0u) arena[p.y + ulong(row) * p.ys + tgid] = round_out ? mk_bf16(sum) : sum;
        if (t + 1u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 17. Single-CB GPU-chained MTP token/hidden copy helpers ----------------
kernel void mk_nemo_copy_f32(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                             constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    dst[ulong(p.y_off) + gid] = src[ulong(p.x_off) + gid];
}

kernel void mk_nemo_copy_u32(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                             constant MKNemo &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    const uint raw = src[ulong(p.x_off) + gid];
    dst[ulong(p.y_off) + ulong(gid) * p.y_stride] = (p.n > 0u && raw >= p.n) ? 0u : raw;
}

kernel void mk_nemo_store_tok_u32(device const uint *src [[buffer(0)]], device uint *dst_a [[buffer(1)]],
                                  device uint *dst_b [[buffer(2)]], constant MKNemo &p [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    const uint id = src[p.x_off];
    dst_a[p.y_off] = id;
    if ((p.flags & 1u) != 0u) dst_b[p.z_off] = id;
}
