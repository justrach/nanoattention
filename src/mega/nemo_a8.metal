// Pure MSL 3 dynamic per-group-64 symmetric INT8 activation quantizer (ACT_MODE=1).
// Appended into `gpu.source` after `nemo_decode.metal` (NO MPP headers, NO #include, NO using).
// Relies on `MK` from `kernels.metal`.
//
// Emits:
//   qa: [rows, K] row-major signed INT8 (natural K order; Stage B applies identical uint4 permutation)
//   sa: [K/64, sa_stride] group-major FP32 scale = amax / 127.0f (0.0f on zero/non-finite group)
//   ra: [K/64, sa_stride] group-major INT16 sum of quantized codes (|ra| <= 64*127 = 8128)
// where sa_stride is passed in p.capacity (>= p.rows; padded to a multiple of 32 for aligned vector loads).

// Buffers: [0=arena, 1=qa, 2=sa, 3=ra, 8=MK].
// Grid: rows * (K / 64) * 32, group: min(grid, 256) (1 simdgroup per (row, group), 0 TG SRAM, 0 barriers).
// Preconditions: rows > 0, n (K) > 0, n % 64 == 0, capacity >= rows.
kernel void mk_nemo_a8_quant_g64(device const float *arena [[buffer(0)]],
                                 device signed char *qa [[buffer(1)]],
                                 device float *sa [[buffer(2)]],
                                 device short *ra [[buffer(3)]],
                                 constant MK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (p.rows == 0u || p.n == 0u || (p.n & 63u) != 0u || p.capacity < p.rows) return;
    const uint groups = p.n >> 6u;
    const ulong sg_global = ulong(gid >> 5u);
    const ulong total_sg = ulong(p.rows) * ulong(groups);
    if (sg_global >= total_sg) return;

    const uint r = uint(sg_global / ulong(groups));
    const uint g = uint(sg_global - ulong(r) * ulong(groups));

    const ulong x_off = ulong(p.x) + ulong(p.row0 + r) * ulong(p.xs) + ulong(g) * 64ul + ulong(lane) * 2ul;
    float x0, x1;
    if (((p.x | p.xs) & 1u) == 0u) {
        const float2 xv = *reinterpret_cast<const device float2 *>(arena + x_off);
        x0 = xv.x;
        x1 = xv.y;
    } else {
        x0 = arena[x_off];
        x1 = arena[x_off + 1ul];
    }

    const float amax = simd_max(max(fabs(x0), fabs(x1)));
    const bool has_bad = simd_any(!isfinite(x0) || !isfinite(x1));
    const bool finite_nz = !has_bad && (amax > 0.0f) && isfinite(amax);
    const float inv_raw = finite_nz ? (127.0f / amax) : 0.0f;
    const bool ok = finite_nz && isfinite(inv_raw);
    const float scale = ok ? (amax / 127.0f) : 0.0f;
    const float inv_s = ok ? inv_raw : 0.0f;

    // rint() is roundTiesToEven (matches numpy.rint and oMLX oq_a8.metal ACT_MODE=1).
    const int q0 = ok ? int(clamp(rint(x0 * inv_s), -127.0f, 127.0f)) : 0;
    const int q1 = ok ? int(clamp(rint(x1 * inv_s), -127.0f, 127.0f)) : 0;

    // qa is page-aligned and q_off is always even (K % 64 == 0, lane * 2 even).
    const ulong q_off = ulong(r) * ulong(p.n) + ulong(g) * 64ul + ulong(lane) * 2ul;
    const ushort packed = ushort(uint(uchar(q0 & 0xff)) | (uint(uchar(q1 & 0xff)) << 8u));
    *reinterpret_cast<device ushort *>(qa + q_off) = packed;

    const int rsum = simd_sum(q0 + q1);
    if (lane == 0u) {
        const ulong m_idx = ulong(g) * ulong(p.capacity) + ulong(r);
        sa[m_idx] = scale;
        ra[m_idx] = short(rsum);
    }
}
