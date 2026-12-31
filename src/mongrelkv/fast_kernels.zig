//! Pure-Zig SIMD-vectorized, thread-parallel wire validation, dequantization, FP64 RoPE rebasing,
//! and direct `[T, H, D]` wire-to-BF16/FP32 staging kernels bit-exact with canonical `<mongrelkv.h>`.

const std = @import("std");
const builtin = @import("builtin");
const mk = @import("mongrelkv_c");

const max_workers: usize = 16;

const libm = struct {
    extern "c" fn pow(x: f64, y: f64) f64;
    extern "c" fn cos(x: f64) f64;
    extern "c" fn sin(x: f64) f64;
};

pub const KernelError = error{
    UnknownMagic,
    DecodeFailed,
    NonFiniteValue,
    UnsupportedArchitecture,
    UnsupportedPosOffset,
    UnsupportedRopeRebase,
    GeometryMismatch,
    HybridFingerprintMismatch,
    ContextOverflow,
    ToctouMismatch,
    OutOfMemory,
};

fn encodeError(err: KernelError) u16 {
    return switch (err) {
        error.UnknownMagic => 1,
        error.DecodeFailed => 2,
        error.NonFiniteValue => 3,
        error.UnsupportedArchitecture => 4,
        error.UnsupportedPosOffset => 5,
        error.UnsupportedRopeRebase => 6,
        error.GeometryMismatch => 7,
        error.HybridFingerprintMismatch => 8,
        error.ContextOverflow => 9,
        error.ToctouMismatch => 10,
        error.OutOfMemory => 11,
    };
}

fn decodeError(code: u16) KernelError {
    return switch (code) {
        1 => error.UnknownMagic,
        2 => error.DecodeFailed,
        3 => error.NonFiniteValue,
        4 => error.UnsupportedArchitecture,
        5 => error.UnsupportedPosOffset,
        6 => error.UnsupportedRopeRebase,
        7 => error.GeometryMismatch,
        8 => error.HybridFingerprintMismatch,
        9 => error.ContextOverflow,
        10 => error.ToctouMismatch,
        11 => error.OutOfMemory,
        else => error.DecodeFailed,
    };
}

/// Bounded parallel-for using `std.Thread` workers with guaranteed join-all and inline fallback on spawn failure.
pub fn parallelFor(
    n_tasks: usize,
    ctx: anytype,
    comptime worker_fn: fn (@TypeOf(ctx), usize) KernelError!void,
) KernelError!void {
    if (n_tasks == 0) return;
    if (n_tasks == 1 or builtin.single_threaded) {
        for (0..n_tasks) |i| try worker_fn(ctx, i);
        return;
    }

    const cpu_count = std.Thread.getCpuCount() catch 1;
    const n_workers = @min(n_tasks, @min(max_workers, @max(@as(usize, 1), cpu_count)));
    if (n_workers <= 1) {
        for (0..n_tasks) |i| try worker_fn(ctx, i);
        return;
    }

    const Ctx = @TypeOf(ctx);
    const Shared = struct {
        next: std.atomic.Value(usize),
        first_err: std.atomic.Value(u16),
        n_tasks: usize,
        ctx: Ctx,

        fn run(self: *@This()) void {
            while (true) {
                if (self.first_err.load(.acquire) != 0) return;
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.n_tasks) return;
                worker_fn(self.ctx, idx) catch |err| {
                    const code = encodeError(err);
                    _ = self.first_err.cmpxchgStrong(0, code, .acq_rel, .acquire);
                    return;
                };
            }
        }
    };

    var shared: Shared = .{
        .next = std.atomic.Value(usize).init(0),
        .first_err = std.atomic.Value(u16).init(0),
        .n_tasks = n_tasks,
        .ctx = ctx,
    };

    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();

    for (0..(n_workers - 1)) |_| {
        if (std.Thread.spawn(.{}, Shared.run, .{&shared})) |t| {
            threads[spawned] = t;
            spawned += 1;
        } else |_| {
            break;
        }
    }

    shared.run();

    for (threads[0..spawned]) |t| t.join();
    spawned = 0;

    const err_code = shared.first_err.load(.acquire);
    if (err_code != 0) return decodeError(err_code);
}

inline fn readU16Le(p: [*]const u8) u16 {
    return std.mem.readInt(u16, p[0..2], .little);
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Finite FP32 -> BF16 round-to-nearest-even matching `mk_f32_to_bf16_finite`.
pub inline fn f32ToBf16Finite(val: f32) KernelError!u16 {
    if (!std.math.isFinite(val)) return error.NonFiniteValue;
    const u: u32 = @bitCast(val);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF +% lsb);
    const bf: u16 = @truncate(rounded >> 16);
    if ((bf & 0x7F80) == 0x7F80) return error.NonFiniteValue;
    return bf;
}

/// Bit-exact IEEE-754 binary16 -> binary32 matching `mk_f16_to_f32_finite` across all 65,536 bit patterns.
pub inline fn f16BitsToF32Finite(bits: u16) KernelError!f32 {
    if ((bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Vectorized 8-wide FP32 -> BF16 round-to-nearest-even matching `mk_f32_to_bf16_finite`.
pub inline fn f32Vec8ToBf16Finite(v: @Vector(8, f32)) KernelError!@Vector(8, u16) {
    const u: @Vector(8, u32) = @bitCast(v);
    const exp_mask: @Vector(8, u32) = @splat(0x7F80_0000);
    if (@reduce(.Or, (u & exp_mask) == exp_mask)) return error.NonFiniteValue;
    const lsb: @Vector(8, u32) = (u >> @as(@Vector(8, u5), @splat(16))) & @as(@Vector(8, u32), @splat(1));
    const rounded: @Vector(8, u32) = u +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% lsb);
    const bf_u32: @Vector(8, u32) = rounded >> @as(@Vector(8, u5), @splat(16));
    const bf_exp: @Vector(8, u32) = @splat(0x7F80);
    if (@reduce(.Or, (bf_u32 & bf_exp) == bf_exp)) return error.NonFiniteValue;
    return @truncate(bf_u32);
}

pub fn f32SliceToBf16Slice(src: []const f32, dst: []u16) KernelError!void {
    if (src.len != dst.len) return error.GeometryMismatch;
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        dst[i..][0..8].* = try f32Vec8ToBf16Finite(v);
    }
    while (i < src.len) : (i += 1) {
        dst[i] = try f32ToBf16Finite(src[i]);
    }
}

pub fn bf16SliceToF32Slice(src: []const u16, dst: []f32) KernelError!void {
    if (src.len != dst.len) return error.GeometryMismatch;
    const exp_mask: @Vector(8, u16) = @splat(0x7F80);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const bf: @Vector(8, u16) = src[i..][0..8].*;
        if (@reduce(.Or, (bf & exp_mask) == exp_mask)) return error.NonFiniteValue;
        const u32v: @Vector(8, u32) = @as(@Vector(8, u32), bf) << @as(@Vector(8, u5), @splat(16));
        dst[i..][0..8].* = @bitCast(u32v);
    }
    while (i < src.len) : (i += 1) {
        if ((src[i] & 0x7F80) == 0x7F80) return error.NonFiniteValue;
        dst[i] = bf16ToF32(src[i]);
    }
}

pub fn checkFiniteF32Slice(src: []const f32) KernelError!void {
    const exp_mask: @Vector(8, u32) = @splat(0x7F80_0000);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        const u: @Vector(8, u32) = @bitCast(v);
        if (@reduce(.Or, (u & exp_mask) == exp_mask)) return error.NonFiniteValue;
    }
    while (i < src.len) : (i += 1) {
        if (!std.math.isFinite(src[i])) return error.NonFiniteValue;
    }
}

/// Direct BF16 wire -> BF16 slice (single-pass 16-wide SIMD finite check + store).
pub fn bf16WireToBf16Slice(wire: []const u8, dst: []u16) KernelError!void {
    if (wire.len != dst.len * 2) return error.DecodeFailed;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const exp_mask: @Vector(16, u16) = @splat(0x7F80);
        var i: usize = 0;
        while (i + 16 <= dst.len) : (i += 16) {
            const raw: [32]u8 = wire[i * 2 ..][0..32].*;
            const v: @Vector(16, u16) = @bitCast(raw);
            if (@reduce(.Or, (v & exp_mask) == exp_mask)) return error.NonFiniteValue;
            dst[i..][0..16].* = v;
        }
        while (i < dst.len) : (i += 1) {
            const bits = readU16Le(wire.ptr + i * 2);
            if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteValue;
            dst[i] = bits;
        }
    } else {
        for (0..dst.len) |i| {
            const bits = readU16Le(wire.ptr + i * 2);
            if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteValue;
            dst[i] = bits;
        }
    }
}

inline fn unpackInt4Nibbles8(packed4: [4]u8) @Vector(8, i8) {
    var out: [8]i8 = undefined;
    inline for (0..4) |b| {
        const p = packed4[b];
        const lo_u: u8 = p & 0x0F;
        const hi_u: u8 = p >> 4;
        out[b * 2] = @as(i8, @intCast(lo_u)) - (if ((lo_u & 0x08) != 0) @as(i8, 16) else @as(i8, 0));
        out[b * 2 + 1] = @as(i8, @intCast(hi_u)) - (if ((hi_u & 0x08) != 0) @as(i8, 16) else @as(i8, 0));
    }
    return out;
}

/// Direct MKKV INT8_G32 wire -> BF16 (8-wide SIMD, ZERO FP32 heap allocation).
pub fn mkkvInt8G32ToBf16(data: []const u8, scales_f16: []const u8, dst: []u16) KernelError!void {
    if ((dst.len % 32) != 0) return error.DecodeFailed;
    const n_groups = dst.len / 32;
    if (data.len != dst.len or scales_f16.len != n_groups * 2) return error.DecodeFailed;
    const min_i8: @Vector(8, i8) = @splat(-128);
    const zero_i8: @Vector(8, i8) = @splat(0);
    for (0..n_groups) |g| {
        const s_bits = readU16Le(scales_f16.ptr + g * 2);
        if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
        if ((s_bits & 0x8000) != 0) return error.DecodeFailed;
        const scale: f32 = @floatCast(@as(f16, @bitCast(s_bits)));
        const s_vec: @Vector(8, f32) = @splat(scale);
        const base = g * 32;
        inline for (0..4) |chunk| {
            const off = base + chunk * 8;
            const raw: [8]u8 = data[off..][0..8].*;
            const q: @Vector(8, i8) = @bitCast(raw);
            if (@reduce(.Or, q == min_i8)) return error.DecodeFailed;
            if (s_bits == 0 and @reduce(.Or, q != zero_i8)) return error.DecodeFailed;
            const vf: @Vector(8, f32) = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
            dst[off..][0..8].* = try f32Vec8ToBf16Finite(vf);
        }
    }
}

/// Direct MKKV INT4_G32 wire -> BF16 (8-wide SIMD, ZERO FP32 heap allocation).
pub fn mkkvInt4G32ToBf16(data: []const u8, scales_f16: []const u8, dst: []u16) KernelError!void {
    if ((dst.len % 32) != 0) return error.DecodeFailed;
    const n_groups = dst.len / 32;
    if (data.len != n_groups * 16 or scales_f16.len != n_groups * 2) return error.DecodeFailed;
    for (0..n_groups) |g| {
        const scale = try f16BitsToF32Finite(readU16Le(scales_f16.ptr + g * 2));
        const s_vec: @Vector(8, f32) = @splat(scale);
        const pbase = g * 16;
        const dbase = g * 32;
        inline for (0..4) |chunk| {
            const q = unpackInt4Nibbles8(data[pbase + chunk * 4 ..][0..4].*);
            const vf: @Vector(8, f32) = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
            dst[dbase + chunk * 8 ..][0..8].* = try f32Vec8ToBf16Finite(vf);
        }
    }
}

pub fn mkkvWireToBf16(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    dst: []u16,
) KernelError!void {
    return switch (quant) {
        mk.MK_MKKV_QUANT_BF16 => bf16WireToBf16Slice(data, dst),
        mk.MK_MKKV_QUANT_INT8_G32 => mkkvInt8G32ToBf16(data, scales_f16, dst),
        mk.MK_MKKV_QUANT_INT4_G32 => mkkvInt4G32ToBf16(data, scales_f16, dst),
        else => error.DecodeFailed,
    };
}

/// Direct MKKV wire -> `[T, H, D]` FP32 (8-wide SIMD, ZERO transpose).
pub fn mkkvWireToF32(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    dst: []f32,
) KernelError!void {
    switch (quant) {
        mk.MK_MKKV_QUANT_BF16 => {
            if (data.len != dst.len * 2 or scales_f16.len != 0) return error.DecodeFailed;
            var i: usize = 0;
            if (comptime builtin.cpu.arch.endian() == .little) {
                const exp_mask: @Vector(8, u16) = @splat(0x7F80);
                while (i + 8 <= dst.len) : (i += 8) {
                    const raw: [16]u8 = data[i * 2 ..][0..16].*;
                    const bf: @Vector(8, u16) = @bitCast(raw);
                    if (@reduce(.Or, (bf & exp_mask) == exp_mask)) return error.NonFiniteValue;
                    const u32v: @Vector(8, u32) = @as(@Vector(8, u32), bf) << @as(@Vector(8, u5), @splat(16));
                    dst[i..][0..8].* = @bitCast(u32v);
                }
            }
            while (i < dst.len) : (i += 1) {
                const bits = readU16Le(data.ptr + i * 2);
                if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteValue;
                dst[i] = bf16ToF32(bits);
            }
        },
        mk.MK_MKKV_QUANT_INT8_G32 => {
            if ((dst.len % 32) != 0) return error.DecodeFailed;
            const n_groups = dst.len / 32;
            if (data.len != dst.len or scales_f16.len != n_groups * 2) return error.DecodeFailed;
            const min_i8: @Vector(8, i8) = @splat(-128);
            const zero_i8: @Vector(8, i8) = @splat(0);
            for (0..n_groups) |g| {
                const s_bits = readU16Le(scales_f16.ptr + g * 2);
                if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
                if ((s_bits & 0x8000) != 0) return error.DecodeFailed;
                const scale: f32 = @floatCast(@as(f16, @bitCast(s_bits)));
                const s_vec: @Vector(8, f32) = @splat(scale);
                const base = g * 32;
                inline for (0..4) |chunk| {
                    const off = base + chunk * 8;
                    const raw: [8]u8 = data[off..][0..8].*;
                    const q: @Vector(8, i8) = @bitCast(raw);
                    if (@reduce(.Or, q == min_i8)) return error.DecodeFailed;
                    if (s_bits == 0 and @reduce(.Or, q != zero_i8)) return error.DecodeFailed;
                    dst[off..][0..8].* = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
                }
            }
        },
        mk.MK_MKKV_QUANT_INT4_G32 => {
            if ((dst.len % 32) != 0) return error.DecodeFailed;
            const n_groups = dst.len / 32;
            if (data.len != n_groups * 16 or scales_f16.len != n_groups * 2) return error.DecodeFailed;
            for (0..n_groups) |g| {
                const scale = try f16BitsToF32Finite(readU16Le(scales_f16.ptr + g * 2));
                const s_vec: @Vector(8, f32) = @splat(scale);
                const pbase = g * 16;
                const dbase = g * 32;
                inline for (0..4) |chunk| {
                    const q = unpackInt4Nibbles8(data[pbase + chunk * 4 ..][0..4].*);
                    dst[dbase + chunk * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
                }
            }
        },
        else => return error.DecodeFailed,
    }
}

pub const WireSlice = struct {
    data: []const u8,
    scales: []const u8,
};

pub fn sliceMkkvWireRange(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    elem_start: usize,
    elem_count: usize,
) KernelError!WireSlice {
    return sliceMkkvWireVec(data, scales_f16, quant, elem_start, elem_count);
}

/// Zero-allocation full numeric & canonical-encoding validation of an MKKV wire tensor slice
/// (used on out-of-slice wire regions during partial-overlap slice-injection so corrupt bytes
/// outside the active slice still fail closed per spec/SECURITY.md §3.3).
pub fn validateMkkvWire(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    n_elems: usize,
) KernelError!void {
    if (n_elems == 0) return;
    switch (quant) {
        mk.MK_MKKV_QUANT_BF16 => {
            if (data.len != n_elems * 2 or scales_f16.len != 0) return error.DecodeFailed;
            var i: usize = 0;
            if (comptime builtin.cpu.arch.endian() == .little) {
                const exp_mask: @Vector(16, u16) = @splat(0x7F80);
                while (i + 16 <= n_elems) : (i += 16) {
                    const raw: [32]u8 = data[i * 2 ..][0..32].*;
                    const v: @Vector(16, u16) = @bitCast(raw);
                    if (@reduce(.Or, (v & exp_mask) == exp_mask)) return error.NonFiniteValue;
                }
            }
            while (i < n_elems) : (i += 1) {
                const bits = readU16Le(data.ptr + i * 2);
                if ((bits & 0x7F80) == 0x7F80) return error.NonFiniteValue;
            }
        },
        mk.MK_MKKV_QUANT_INT8_G32 => {
            if ((n_elems % 32) != 0) return error.DecodeFailed;
            const n_groups = n_elems / 32;
            if (data.len != n_elems or scales_f16.len != n_groups * 2) return error.DecodeFailed;
            const min_i8: @Vector(8, i8) = @splat(-128);
            const zero_i8: @Vector(8, i8) = @splat(0);
            for (0..n_groups) |g| {
                const s_bits = readU16Le(scales_f16.ptr + g * 2);
                if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
                if ((s_bits & 0x8000) != 0) return error.DecodeFailed;
                const base = g * 32;
                inline for (0..4) |chunk| {
                    const off = base + chunk * 8;
                    const raw: [8]u8 = data[off..][0..8].*;
                    const q: @Vector(8, i8) = @bitCast(raw);
                    if (@reduce(.Or, q == min_i8)) return error.DecodeFailed;
                    if (s_bits == 0 and @reduce(.Or, q != zero_i8)) return error.DecodeFailed;
                }
            }
        },
        mk.MK_MKKV_QUANT_INT4_G32 => {
            if ((n_elems % 32) != 0) return error.DecodeFailed;
            const n_groups = n_elems / 32;
            if (data.len != n_groups * 16 or scales_f16.len != n_groups * 2) return error.DecodeFailed;
            for (0..n_groups) |g| {
                const s_bits = readU16Le(scales_f16.ptr + g * 2);
                if ((s_bits & 0x7C00) == 0x7C00) return error.NonFiniteValue;
            }
        },
        else => return error.DecodeFailed,
    }
}

fn sliceMkkvWireVec(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    elem_start: usize,
    elem_count: usize,
) KernelError!WireSlice {
    switch (quant) {
        mk.MK_MKKV_QUANT_BF16 => {
            const b0 = elem_start * 2;
            const blen = elem_count * 2;
            if (b0 > data.len or blen > data.len - b0) return error.DecodeFailed;
            return .{ .data = data[b0..][0..blen], .scales = &.{} };
        },
        mk.MK_MKKV_QUANT_INT8_G32 => {
            if ((elem_start % 32) != 0 or (elem_count % 32) != 0) return error.DecodeFailed;
            const s0 = (elem_start / 32) * 2;
            const slen = (elem_count / 32) * 2;
            if (elem_start > data.len or elem_count > data.len - elem_start or
                s0 > scales_f16.len or slen > scales_f16.len - s0) return error.DecodeFailed;
            return .{ .data = data[elem_start..][0..elem_count], .scales = scales_f16[s0..][0..slen] };
        },
        mk.MK_MKKV_QUANT_INT4_G32 => {
            if ((elem_start % 32) != 0 or (elem_count % 32) != 0) return error.DecodeFailed;
            const b0 = elem_start / 2;
            const blen = elem_count / 2;
            const s0 = (elem_start / 32) * 2;
            const slen = (elem_count / 32) * 2;
            if (b0 > data.len or blen > data.len - b0 or
                s0 > scales_f16.len or slen > scales_f16.len - s0) return error.DecodeFailed;
            return .{ .data = data[b0..][0..blen], .scales = scales_f16[s0..][0..slen] };
        },
        else => return error.DecodeFailed,
    }
}

pub const RopeTable = struct {
    style: mk.mk_rope_style_t,
    head_dim: usize,
    rope_dim: usize,
    pairs: usize,
    cos_stack: [1024]f64 = undefined,
    sin_stack: [1024]f64 = undefined,
    cos_heap: []f64 = &.{},
    sin_heap: []f64 = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        style: mk.mk_rope_style_t,
        head_dim: usize,
        rope_dim: usize,
        rope_base: f64,
        freq_scale: f64,
        delta_pos: i64,
        has_k_norm_after_rope: bool,
        yarn_ext_factor: f64,
    ) KernelError!RopeTable {
        if (head_dim == 0 or head_dim > mk.MK_ROPE_MAX_HEAD_DIM or (head_dim & 1) != 0) return error.DecodeFailed;
        if (delta_pos < -mk.MK_ROPE_MAX_DELTA_POS or delta_pos > mk.MK_ROPE_MAX_DELTA_POS) return error.DecodeFailed;
        if (!std.math.isFinite(rope_base) or rope_base <= 1.0) return error.DecodeFailed;
        if (!std.math.isFinite(freq_scale) or freq_scale <= 0.0) return error.DecodeFailed;
        if (!std.math.isFinite(yarn_ext_factor)) return error.DecodeFailed;
        if (style == mk.MK_ROPE_NONE) {
            if (rope_dim != 0) return error.DecodeFailed;
        } else {
            if ((rope_dim & 1) != 0 or rope_dim > head_dim) return error.DecodeFailed;
        }
        if (delta_pos != 0 and (has_k_norm_after_rope or yarn_ext_factor != 0.0)) {
            return error.UnsupportedRopeRebase;
        }
        const dp: f64 = @as(f64, @floatFromInt(delta_pos)) * freq_scale;
        if (!std.math.isFinite(dp)) return error.NonFiniteValue;

        var tbl: RopeTable = .{
            .style = style,
            .head_dim = head_dim,
            .rope_dim = rope_dim,
            .pairs = if (style == mk.MK_ROPE_NONE or delta_pos == 0) 0 else rope_dim / 2,
        };
        if (tbl.pairs == 0) return tbl;

        var cos_s: []f64 = tbl.cos_stack[0..0];
        var sin_s: []f64 = tbl.sin_stack[0..0];
        if (tbl.pairs > tbl.cos_stack.len) {
            tbl.cos_heap = allocator.alloc(f64, tbl.pairs) catch return error.OutOfMemory;
            errdefer allocator.free(tbl.cos_heap);
            tbl.sin_heap = allocator.alloc(f64, tbl.pairs) catch return error.OutOfMemory;
            cos_s = tbl.cos_heap;
            sin_s = tbl.sin_heap;
        } else {
            cos_s = tbl.cos_stack[0..tbl.pairs];
            sin_s = tbl.sin_stack[0..tbl.pairs];
        }

        const denom: f64 = if (style == mk.MK_ROPE_PROPORTIONAL)
            @floatFromInt(head_dim)
        else
            @floatFromInt(rope_dim);

        for (0..tbl.pairs) |j| {
            const exponent = -(2.0 * @as(f64, @floatFromInt(j))) / denom;
            const theta = dp * libm.pow(rope_base, exponent);
            const cv = libm.cos(theta);
            const sv = libm.sin(theta);
            if (!std.math.isFinite(theta) or !std.math.isFinite(cv) or !std.math.isFinite(sv)) {
                tbl.deinit(allocator);
                return error.NonFiniteValue;
            }
            cos_s[j] = cv;
            sin_s[j] = sv;
        }
        return tbl;
    }

    pub fn deinit(self: *RopeTable, allocator: std.mem.Allocator) void {
        if (self.cos_heap.len > 0) allocator.free(self.cos_heap);
        if (self.sin_heap.len > 0) allocator.free(self.sin_heap);
        self.cos_heap = &.{};
        self.sin_heap = &.{};
    }

    pub fn cosSlice(self: *const RopeTable) []const f64 {
        return if (self.cos_heap.len > 0) self.cos_heap else self.cos_stack[0..self.pairs];
    }

    pub fn sinSlice(self: *const RopeTable) []const f64 {
        return if (self.sin_heap.len > 0) self.sin_heap else self.sin_stack[0..self.pairs];
    }

    pub inline fn applyVecInPlace(self: *const RopeTable, vec: []f32) KernelError!void {
        if (self.pairs == 0) return;
        const cos_t = self.cosSlice();
        const sin_t = self.sinSlice();
        const flt_max: f64 = std.math.floatMax(f32);
        const half_hd = self.head_dim / 2;
        const half_rd = self.rope_dim / 2;
        for (0..self.pairs) |j| {
            const idx0: usize = switch (self.style) {
                mk.MK_ROPE_PROPORTIONAL, mk.MK_ROPE_NEOX => j,
                else => 2 * j,
            };
            const idx1: usize = switch (self.style) {
                mk.MK_ROPE_PROPORTIONAL => j + half_hd,
                mk.MK_ROPE_NEOX => j + half_rd,
                else => 2 * j + 1,
            };
            const x0: f64 = vec[idx0];
            const x1: f64 = vec[idx1];
            const y0: f64 = x0 * cos_t[j] - x1 * sin_t[j];
            const y1: f64 = x0 * sin_t[j] + x1 * cos_t[j];
            if (!std.math.isFinite(y0) or @abs(y0) > flt_max or !std.math.isFinite(y1) or @abs(y1) > flt_max) {
                return error.NonFiniteValue;
            }
            vec[idx0] = @floatCast(y0);
            vec[idx1] = @floatCast(y1);
        }
    }
};

/// Chunked stack-buffer MKKV wire -> FP64 RoPE -> `[T, H, D]` BF16 (ZERO full-layer FP32 heap allocation).
pub fn mkkvWireRopeToBf16(
    allocator: std.mem.Allocator,
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    n_vecs: usize,
    tbl: *const RopeTable,
    dst: []u16,
) KernelError!void {
    const hd = tbl.head_dim;
    if (dst.len != n_vecs * hd) return error.GeometryMismatch;
    if (tbl.pairs == 0) {
        return mkkvWireToBf16(data, scales_f16, quant, dst);
    }

    var stack_buf: [2048]f32 = undefined;
    var heap_buf: []f32 = &.{};
    defer if (heap_buf.len > 0) allocator.free(heap_buf);
    const vec_buf: []f32 = if (hd <= stack_buf.len) stack_buf[0..hd] else blk: {
        heap_buf = allocator.alloc(f32, hd) catch return error.OutOfMemory;
        break :blk heap_buf;
    };

    for (0..n_vecs) |v| {
        const sub = try sliceMkkvWireVec(data, scales_f16, quant, v * hd, hd);
        try mkkvWireToF32(sub.data, sub.scales, quant, vec_buf);
        try tbl.applyVecInPlace(vec_buf);
        try f32SliceToBf16Slice(vec_buf, dst[v * hd ..][0..hd]);
    }
}

/// Direct MKKV wire -> `[T, H, D]` FP32 with in-place FP64 RoPE when `delta_pos != 0` (ZERO transpose).
pub fn mkkvWireRopeToF32(
    data: []const u8,
    scales_f16: []const u8,
    quant: mk.mk_mkkv_quant_t,
    n_vecs: usize,
    tbl: *const RopeTable,
    dst: []f32,
) KernelError!void {
    const hd = tbl.head_dim;
    if (dst.len != n_vecs * hd) return error.GeometryMismatch;
    try mkkvWireToF32(data, scales_f16, quant, dst);
    if (tbl.pairs == 0) return;
    for (0..n_vecs) |v| {
        try tbl.applyVecInPlace(dst[v * hd ..][0..hd]);
    }
}

/// Direct MHSP/CHSP hybrid KV wire (`F16` or `Q8_0`) -> `[T, H, D]` BF16 (8-wide SIMD, ZERO FP32 heap buffer).
pub fn hybridKvWireToBf16(
    wire: []const u8,
    kv_type: u8,
    n_elems: usize,
    dst: []u16,
) KernelError!void {
    if (dst.len != n_elems) return error.GeometryMismatch;
    if (kv_type == mk.MK_HYBRID_KV_F16) {
        if (wire.len != n_elems * 2) return error.DecodeFailed;
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            const exp_mask: @Vector(8, u16) = @splat(0x7C00);
            while (i + 8 <= n_elems) : (i += 8) {
                const raw: [16]u8 = wire[i * 2 ..][0..16].*;
                const bits: @Vector(8, u16) = @bitCast(raw);
                if (@reduce(.Or, (bits & exp_mask) == exp_mask)) return error.NonFiniteValue;
                const fv16: @Vector(8, f16) = @bitCast(bits);
                const fv32: @Vector(8, f32) = @floatCast(fv16);
                dst[i..][0..8].* = try f32Vec8ToBf16Finite(fv32);
            }
        }
        while (i < n_elems) : (i += 1) {
            const f = try f16BitsToF32Finite(readU16Le(wire.ptr + i * 2));
            dst[i] = try f32ToBf16Finite(f);
        }
        return;
    }
    if (kv_type == mk.MK_HYBRID_KV_Q8_0) {
        if ((n_elems % 32) != 0) return error.DecodeFailed;
        const n_blocks = n_elems / 32;
        if (wire.len != n_blocks * 34) return error.DecodeFailed;
        for (0..n_blocks) |b| {
            const blk = wire.ptr + b * 34;
            const scale = try f16BitsToF32Finite(readU16Le(blk));
            const s_vec: @Vector(8, f32) = @splat(scale);
            const dbase = b * 32;
            inline for (0..4) |chunk| {
                const raw: [8]u8 = blk[2 + chunk * 8 ..][0..8].*;
                const q: @Vector(8, i8) = @bitCast(raw);
                const vf: @Vector(8, f32) = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
                dst[dbase + chunk * 8 ..][0..8].* = try f32Vec8ToBf16Finite(vf);
            }
        }
        return;
    }
    return error.DecodeFailed;
}

/// Direct MHSP/CHSP hybrid KV wire (`F16` or `Q8_0`) -> `[T, H, D]` FP32 (8-wide SIMD, ZERO transpose).
pub fn hybridKvWireToF32(
    wire: []const u8,
    kv_type: u8,
    n_elems: usize,
    dst: []f32,
) KernelError!void {
    if (dst.len != n_elems) return error.GeometryMismatch;
    if (kv_type == mk.MK_HYBRID_KV_F16) {
        if (wire.len != n_elems * 2) return error.DecodeFailed;
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            const exp_mask: @Vector(8, u16) = @splat(0x7C00);
            while (i + 8 <= n_elems) : (i += 8) {
                const raw: [16]u8 = wire[i * 2 ..][0..16].*;
                const bits: @Vector(8, u16) = @bitCast(raw);
                if (@reduce(.Or, (bits & exp_mask) == exp_mask)) return error.NonFiniteValue;
                const fv16: @Vector(8, f16) = @bitCast(bits);
                const fv32: @Vector(8, f32) = @floatCast(fv16);
                dst[i..][0..8].* = fv32;
            }
        }
        while (i < n_elems) : (i += 1) {
            dst[i] = try f16BitsToF32Finite(readU16Le(wire.ptr + i * 2));
        }
        return;
    }
    if (kv_type == mk.MK_HYBRID_KV_Q8_0) {
        if ((n_elems % 32) != 0) return error.DecodeFailed;
        const n_blocks = n_elems / 32;
        if (wire.len != n_blocks * 34) return error.DecodeFailed;
        for (0..n_blocks) |b| {
            const blk = wire.ptr + b * 34;
            const scale = try f16BitsToF32Finite(readU16Le(blk));
            const s_vec: @Vector(8, f32) = @splat(scale);
            const dbase = b * 32;
            inline for (0..4) |chunk| {
                const raw: [8]u8 = blk[2 + chunk * 8 ..][0..8].*;
                const q: @Vector(8, i8) = @bitCast(raw);
                dst[dbase + chunk * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(q)) * s_vec;
            }
        }
        return;
    }
    return error.DecodeFailed;
}
