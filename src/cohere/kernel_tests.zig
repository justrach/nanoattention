//! Headless Metal kernel unit tests for Cohere Transcribe 2.0 Nano
//! against plain CPU float32 arithmetic on non-tile-aligned dimensions.
const std = @import("std");
const metal = @import("weights").metal;
const gpu = @import("gpu.zig");
const host = @import("host.zig");
const config = @import("config.zig");
const mel_mod = @import("mel.zig");
const testing = std.testing;

fn bytesOf(buf: metal.Buffer) []u8 {
    const ptr: [*]u8 = @ptrCast(buf.floats().ptr);
    return ptr[0..buf.len];
}

fn fill(random: std.Random, out: []f32, amplitude: f32) void {
    for (out) |*v| v.* = (random.float(f32) - 0.5) * 2 * amplitude;
}

fn fillQ8Matrix(random: std.Random, wb: []u8, codes_at: usize, scales_at: usize, biases_at: usize, m: usize, n: usize, group_size: usize, out_w: []f32) void {
    const groups = n / group_size;
    for (0..m * groups) |g| {
        const sc: f16 = @floatCast(0.002 + 0.004 * random.float(f32));
        const bi: f16 = @floatCast(@as(f32, sc) * -128.0);
        std.mem.writeInt(u16, wb[scales_at + g * 2 ..][0..2], @bitCast(sc), .little);
        std.mem.writeInt(u16, wb[biases_at + g * 2 ..][0..2], @bitCast(bi), .little);
        for (0..group_size) |e| {
            const code = random.int(u8);
            wb[codes_at + g * group_size + e] = code;
            out_w[g * group_size + e] = @as(f32, sc) * @as(f32, @floatFromInt(code)) + @as(f32, bi);
        }
    }
}

const rows = 37;
const padded = 64;

test "affine Q8 32x32, 8x32, fused SwiGLU, and fused pw1+GLU match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 128;
    const m = 64;
    const group_size = 64;
    const groups = n / group_size;
    var prng: std.Random.DefaultPrng = .init(21);
    const random = prng.random();

    const mat_bytes = (2 * m) * n;
    const sb_bytes = (2 * m) * groups * 2;
    const w1_codes = 0;
    const w1_scales = w1_codes + mat_bytes;
    const w1_biases = w1_scales + sb_bytes;
    const w1_bias = w1_biases + sb_bytes;
    const w2_codes = w1_bias + 2 * m * 4;
    const w2_scales = w2_codes + m * n;
    const w2_biases = w2_scales + m * groups * 2;
    const w2_bias = w2_biases + m * groups * 2;
    const wbuf = try ctx.alloc((w2_bias + m * 4 + 3) / 4);
    defer wbuf.deinit();
    const wb = bytesOf(wbuf);

    const w1 = try gpa.alloc(f32, 2 * m * n);
    defer gpa.free(w1);
    const b1 = try gpa.alloc(f32, 2 * m);
    defer gpa.free(b1);
    const w2 = try gpa.alloc(f32, m * n);
    defer gpa.free(w2);
    const b2 = try gpa.alloc(f32, m);
    defer gpa.free(b2);

    fillQ8Matrix(random, wb, w1_codes, w1_scales, w1_biases, 2 * m, n, group_size, w1);
    fillQ8Matrix(random, wb, w2_codes, w2_scales, w2_biases, m, n, group_size, w2);
    fill(random, b1, 0.3);
    fill(random, b2, 0.3);
    for (b1, 0..) |v, i| std.mem.writeInt(u32, wb[w1_bias + i * 4 ..][0..4], @bitCast(v), .little);
    for (b2, 0..) |v, i| std.mem.writeInt(u32, wb[w2_bias + i * 4 ..][0..4], @bitCast(v), .little);

    const arena = try ctx.alloc(padded * n + padded * m * 2);
    defer arena.deinit();
    const x = arena.floats()[0 .. padded * n];
    const y = arena.floats()[padded * n ..][0 .. padded * m];
    @memset(arena.floats(), 0);
    fill(random, x[0 .. rows * n], 1);

    const want = try gpa.alloc(f32, rows * 2 * m);
    defer gpa.free(want);
    const want2 = try gpa.alloc(f32, rows * m);
    defer gpa.free(want2);

    try gpu.dispatch(ctx, "co_linear_q8", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1[0 .. m * n], b1[0..m], x, want[0 .. rows * m], rows, n, m);
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 3e-4);

    @memset(y[0 .. rows * m], 0.5);
    try gpu.dispatch(ctx, "co_linear_q8_8x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias | gpu.flag_add, .scale = 0.5,
    }, gpu.q8Tiles8x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(0.5 + 0.5 * a, b, 3e-4);

    try gpu.dispatch(ctx, "co_linear_q8_swiglu", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w2, b2, x, want2, rows, n, m);
    for (want[0 .. rows * m], want2, y[0 .. rows * m]) |g, u, b| {
        try testing.expectApproxEqAbs(host.silu(g) * u, b, 3e-4);
    }

    try gpu.dispatch(ctx, "co_linear_q8_glu", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1, b1, x, want, rows, n, 2 * m);
    for (0..rows) |r| for (0..m) |c| {
        const expected = want[r * 2 * m + c] * host.sigmoid(want[r * 2 * m + m + c]);
        try testing.expectApproxEqAbs(expected, y[r * m + c], 3e-4);
    };

    // Also test 32x64 shared-X kernels (linear, SwiGLU, pw1+GLU)
    try gpu.dispatch(ctx, "co_linear_q8_32x64", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x64(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1[0 .. m * n], b1[0..m], x, want[0 .. rows * m], rows, n, m);
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 3e-4);

    try gpu.dispatch(ctx, "co_linear_q8_swiglu_32x64", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x64(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    for (want[0 .. rows * m], want2, y[0 .. rows * m]) |g, u, b| {
        try testing.expectApproxEqAbs(host.silu(g) * u, b, 3e-4);
    }

    try gpu.dispatch(ctx, "co_linear_q8_glu_32x64", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size,
    }, gpu.q8Tiles32x64(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1, b1, x, want, rows, n, 2 * m);
    for (0..rows) |r| for (0..m) |c| {
        const expected = want[r * 2 * m + c] * host.sigmoid(want[r * 2 * m + m + c]);
        try testing.expectApproxEqAbs(expected, y[r * m + c], 3e-4);
    };

    // Also test 16x32 register-lean kernels (linear, SwiGLU, pw1+GLU)
    try gpu.dispatch(ctx, "co_linear_q8_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1[0 .. m * n], b1[0..m], x, want[0 .. rows * m], rows, n, m);
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 3e-4);

    try gpu.dispatch(ctx, "co_linear_q8_swiglu_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    for (want[0 .. rows * m], want2, y[0 .. rows * m]) |g, u, b| {
        try testing.expectApproxEqAbs(host.silu(g) * u, b, 3e-4);
    }

    try gpu.dispatch(ctx, "co_linear_q8_glu_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1, b1, x, want, rows, n, 2 * m);
    for (0..rows) |r| for (0..m) |c| {
        const expected = want[r * 2 * m + c] * host.sigmoid(want[r * 2 * m + m + c]);
        try testing.expectApproxEqAbs(expected, y[r * m + c], 3e-4);
    };

    // Also test half-staged simdgroup_half8x8 MMA kernels
    try gpu.dispatch(ctx, "co_linear_q8_half_32x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1[0 .. m * n], b1[0..m], x, want[0 .. rows * m], rows, n, m);
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 5e-3);

    try gpu.dispatch(ctx, "co_linear_q8_swiglu_half_32x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    for (want[0 .. rows * m], want2, y[0 .. rows * m]) |g, u, b| {
        const exp = host.silu(g) * u;
        try testing.expectApproxEqAbs(exp, b, 1e-2 + 2e-3 * @abs(exp));
    }

    try gpu.dispatch(ctx, "co_linear_q8_glu_half_32x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size,
    }, gpu.q8Tiles32x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1, b1, x, want, rows, n, 2 * m);
    for (0..rows) |r| for (0..m) |c| {
        const expected = want[r * 2 * m + c] * host.sigmoid(want[r * 2 * m + m + c]);
        try testing.expectApproxEqAbs(expected, y[r * m + c], 5e-3 + 1e-3 * @abs(expected));
    };

    try gpu.dispatch(ctx, "co_linear_q8_half_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1[0 .. m * n], b1[0..m], x, want[0 .. rows * m], rows, n, m);
    for (want[0 .. rows * m], y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 5e-3 + 1e-3 * @abs(a));

    try gpu.dispatch(ctx, "co_linear_q8_swiglu_half_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size, .flags = gpu.flag_bias,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    for (want[0 .. rows * m], want2, y[0 .. rows * m]) |g, u, b| {
        const exp = host.silu(g) * u;
        try testing.expectApproxEqAbs(exp, b, 1e-2 + 2e-3 * @abs(exp));
    }

    try gpu.dispatch(ctx, "co_linear_q8_glu_half_16x32", &.{ wbuf, arena }, &.{
        .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
        .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m,
        .group_size = group_size,
    }, gpu.q8Tiles16x32(rows, m) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w1, b1, x, want, rows, n, 2 * m);
    for (0..rows) |r| for (0..m) |c| {
        const expected = want[r * 2 * m + c] * host.sigmoid(want[r * 2 * m + m + c]);
        try testing.expectApproxEqAbs(expected, y[r * m + c], 5e-3 + 1e-3 * @abs(expected));
    };
}

test "co_rmsnorm matches CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const d = 288;
    const eps: f32 = 2.44140625e-10;
    var prng: std.Random.DefaultPrng = .init(101);
    const random = prng.random();
    const wbuf = try ctx.alloc(d);
    defer wbuf.deinit();
    fill(random, wbuf.floats(), 1.2);
    const arena = try ctx.alloc(T * d * 2);
    defer arena.deinit();
    fill(random, arena.floats()[0 .. T * d], 1.5);
    const cpu_x = try gpa.dupe(f32, arena.floats()[0 .. T * d]);
    defer gpa.free(cpu_x);
    host.rmsNorm(cpu_x, d, wbuf.floats(), eps);

    try gpu.dispatch(ctx, "co_rmsnorm", &.{ wbuf, arena }, &.{
        .bias = 0, .rows = T, .x = 0, .xs = d, .y = T * d, .ys = d, .n = d, .eps = eps,
    }, T * 32, 32);
    try ctx.finish();
    for (cpu_x, arena.floats()[T * d ..][0 .. T * d]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
}

test "co_qknorm_rope matches CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const heads = 3;
    const dim = 96;
    const d = heads * dim;
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    var prng: std.Random.DefaultPrng = .init(102);
    const random = prng.random();
    const wbuf = try ctx.alloc(2 * dim);
    defer wbuf.deinit();
    fill(random, wbuf.floats(), 1.2);
    const arena = try ctx.alloc(2 * T * d);
    defer arena.deinit();
    fill(random, arena.floats(), 1.5);
    const cpu_q = try gpa.dupe(f32, arena.floats()[0 .. T * d]);
    defer gpa.free(cpu_q);
    const cpu_k = try gpa.dupe(f32, arena.floats()[T * d ..][0 .. T * d]);
    defer gpa.free(cpu_k);

    try gpu.dispatch(ctx, "co_qknorm_rope", &.{ wbuf, arena }, &.{
        .bias = 0, .w = dim * 4, .rows = T,
        .x = 0, .xs = d, .z = T * d, .zs = d,
        .heads = heads, .dim = dim, .pos = 0, .eps = eps, .theta = theta,
    }, T * heads * 2 * 32, 32);
    try ctx.finish();

    host.rmsNorm(cpu_q, dim, wbuf.floats()[0..dim], eps);
    host.rmsNorm(cpu_k, dim, wbuf.floats()[dim..][0..dim], eps);
    for (0..T) |t| {
        host.ropeHalfSplit(cpu_q[t * d ..][0..d], heads, dim, t, theta);
        host.ropeHalfSplit(cpu_k[t * d ..][0..d], heads, dim, t, theta);
    }
    for (cpu_q, arena.floats()[0 .. T * d]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
    for (cpu_k, arena.floats()[T * d ..][0 .. T * d]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
}

test "co_flash_attn matches CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const Tp = 64;
    const heads = 3;
    const dim = 96;
    const d = heads * dim;
    var prng: std.Random.DefaultPrng = .init(103);
    const random = prng.random();
    const arena = try ctx.alloc(Tp * d * 4);
    defer arena.deinit();
    const Q = 0;
    const K = Tp * d;
    const V = 2 * Tp * d;
    const O = 3 * Tp * d;
    @memset(arena.floats(), 0);
    fill(random, arena.floats()[Q..][0 .. T * d], 1.5);
    fill(random, arena.floats()[K..][0 .. T * d], 1.5);
    fill(random, arena.floats()[V..][0 .. T * d], 1.5);
    const cpu_q = try gpa.dupe(f32, arena.floats()[Q..][0 .. T * d]);
    defer gpa.free(cpu_q);
    const cpu_k = try gpa.dupe(f32, arena.floats()[K..][0 .. T * d]);
    defer gpa.free(cpu_k);
    const cpu_v = try gpa.dupe(f32, arena.floats()[V..][0 .. T * d]);
    defer gpa.free(cpu_v);

    const scale = 1.0 / @sqrt(@as(f32, dim));
    try gpu.dispatch(ctx, "co_flash_attn", &.{arena}, &.{
        .rows = T, .x = Q, .xs = d, .z = K, .zs = d, .v = V, .vs = d, .y = O, .ys = d,
        .heads = heads, .dim = dim, .scale = scale,
    }, heads * ((T + 31) / 32) * 128, 128);
    try ctx.finish();

    var scores: [T]f32 = undefined;
    for (0..heads) |h| for (0..T) |i| {
        var top: f32 = -std.math.inf(f32);
        for (0..T) |j| {
            scores[j] = host.dot(cpu_q[i * d + h * dim ..][0..dim], cpu_k[j * d + h * dim ..][0..dim]) * scale;
            top = @max(top, scores[j]);
        }
        var sum_e: f32 = 0;
        for (&scores) |*s| {
            s.* = @exp(s.* - top);
            sum_e += s.*;
        }
        for (0..dim) |e| {
            var acc: f32 = 0;
            for (0..T) |j| acc += (scores[j] / sum_e) * cpu_v[j * d + h * dim + e];
            try testing.expectApproxEqAbs(acc, arena.floats()[O + i * d + h * dim + e], 5e-4);
        }
    };
}

test "native-half encoder kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const Tp = 64;
    const heads = 3;
    const dim = 96;
    const d = heads * dim; // 288
    const n = 128;
    const m = 64;
    const group_size = 64;
    const groups = n / group_size;
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    var prng: std.Random.DefaultPrng = .init(202);
    const random = prng.random();

    const nw_bytes = d * 4;
    const qkv_bytes = 2 * dim * 4;
    const dw_bytes = d * 9 * 4 + d * 4;
    const mat_bytes = (2 * m) * n;
    const sb_bytes = (2 * m) * groups * 2;
    const w_off_nw = 0;
    const w_off_qn = w_off_nw + nw_bytes;
    const w_off_kn = w_off_qn + dim * 4;
    const w_off_dw = w_off_qn + qkv_bytes;
    const w_off_db = w_off_dw + d * 9 * 4;
    const w1_codes = w_off_nw + nw_bytes + qkv_bytes + dw_bytes;
    const w1_scales = w1_codes + mat_bytes;
    const w1_biases = w1_scales + sb_bytes;
    const w1_bias = w1_biases + sb_bytes;
    const w2_codes = w1_bias + 2 * m * 4;
    const w2_scales = w2_codes + m * n;
    const w2_biases = w2_scales + m * groups * 2;
    const w2_bias = w2_biases + m * groups * 2;
    const w3_codes = w2_bias + m * 4;
    const w3_scales = w3_codes + m * n;
    const w3_biases = w3_scales + m * groups * 2;
    const w3_bias = w3_biases + m * groups * 2;
    const wbuf = try ctx.alloc((w3_bias + m * 4 + 3) / 4);
    defer wbuf.deinit();
    const wb = bytesOf(wbuf);
    const wf = wbuf.floats();

    fill(random, wf[0..d], 1.2);
    fill(random, wf[w_off_qn / 4 ..][0 .. 2 * dim], 1.2);
    fill(random, wf[w_off_dw / 4 ..][0 .. d * 9 + d], 0.5);

    const w1 = try gpa.alloc(f32, 2 * m * n);
    defer gpa.free(w1);
    const b1 = try gpa.alloc(f32, 2 * m);
    defer gpa.free(b1);
    const w2 = try gpa.alloc(f32, m * n);
    defer gpa.free(w2);
    const b2 = try gpa.alloc(f32, m);
    defer gpa.free(b2);
    const w3 = try gpa.alloc(f32, m * n);
    defer gpa.free(w3);
    const b3 = try gpa.alloc(f32, m);
    defer gpa.free(b3);

    fillQ8Matrix(random, wb, w1_codes, w1_scales, w1_biases, 2 * m, n, group_size, w1);
    fillQ8Matrix(random, wb, w2_codes, w2_scales, w2_biases, m, n, group_size, w2);
    fillQ8Matrix(random, wb, w3_codes, w3_scales, w3_biases, m, n, group_size, w3);
    fill(random, b1, 0.3);
    fill(random, b2, 0.3);
    fill(random, b3, 0.3);
    for (b1, 0..) |v, i| std.mem.writeInt(u32, wb[w1_bias + i * 4 ..][0..4], @bitCast(v), .little);
    for (b2, 0..) |v, i| std.mem.writeInt(u32, wb[w2_bias + i * 4 ..][0..4], @bitCast(v), .little);
    for (b3, 0..) |v, i| std.mem.writeInt(u32, wb[w3_bias + i * 4 ..][0..4], @bitCast(v), .little);

    const arena = try ctx.alloc(Tp * d * 6);
    defer arena.deinit();
    const mem = arena.floats();
    @memset(mem, 0);
    const X = 0;
    const Hn = Tp * d;
    const Q = 2 * Tp * d;
    const Kk = 3 * Tp * d;
    const Vv = 4 * Tp * d;
    const O = 5 * Tp * d;
    fill(random, mem[X..][0 .. T * d], 1.5);
    const cpu_x = try gpa.dupe(f32, mem[X..][0 .. T * d]);
    defer gpa.free(cpu_x);

    // 1. co_rmsnorm_half & co_dwconv_silu_half
    try gpu.dispatch(ctx, "co_rmsnorm_half", &.{ wbuf, arena }, &.{
        .bias = w_off_nw, .rows = T, .x = X, .xs = d, .y = Hn, .ys = d, .n = d, .eps = eps,
    }, T * 32, 32);
    try gpu.dispatch(ctx, "co_dwconv_silu_half", &.{ wbuf, arena }, &.{
        .w = w_off_dw, .bias = w_off_db, .rows = T, .x = Hn, .xs = d, .y = O, .ys = d, .n = d, .m = 9,
    }, T * d, 64);
    try ctx.finish();

    host.rmsNorm(cpu_x, d, wf[0..d], eps);
    const hn_h: [*]const f16 = @ptrCast(@alignCast(mem[Hn..].ptr));
    const o_h: [*]const f16 = @ptrCast(@alignCast(mem[O..].ptr));
    for (0 .. T * d) |i| try testing.expectApproxEqAbs(cpu_x[i], @as(f32, hn_h[i]), 3e-3);
    for (0..T) |t| for (0..d) |c| {
        var acc: f32 = wf[w_off_db / 4 + c];
        for (0..9) |k| {
            const sr = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 4;
            if (sr >= 0 and sr < T) acc += wf[w_off_dw / 4 + c * 9 + k] * @as(f32, hn_h[@as(usize, @intCast(sr)) * d + c]);
        }
        const want_dw = host.silu(acc);
        try testing.expectApproxEqAbs(want_dw, @as(f32, o_h[t * d + c]), 4e-3);
    };

    // 2. co_qknorm_rope_half & co_flash_attn_half
    @memset(mem, 0);
    const qh: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
    const kh: [*]f16 = @ptrCast(@alignCast(mem[Kk..].ptr));
    const vh: [*]f16 = @ptrCast(@alignCast(mem[Vv..].ptr));
    const cpu_q = try gpa.alloc(f32, T * d);
    defer gpa.free(cpu_q);
    const cpu_k = try gpa.alloc(f32, T * d);
    defer gpa.free(cpu_k);
    const cpu_v = try gpa.alloc(f32, T * d);
    defer gpa.free(cpu_v);
    fill(random, cpu_q, 1.5);
    fill(random, cpu_k, 1.5);
    fill(random, cpu_v, 1.5);
    for (0 .. T * d) |i| {
        qh[i] = @floatCast(cpu_q[i]);
        kh[i] = @floatCast(cpu_k[i]);
        vh[i] = @floatCast(cpu_v[i]);
    }
    try gpu.dispatch(ctx, "co_qknorm_rope_half", &.{ wbuf, arena }, &.{
        .bias = w_off_qn, .w = w_off_kn, .rows = T,
        .x = Q, .xs = d, .z = Kk, .zs = d,
        .heads = heads, .dim = dim, .pos = 0, .eps = eps, .theta = theta,
    }, T * heads * 2 * 32, 32);
    const scale = 1.0 / @sqrt(@as(f32, dim));
    try gpu.dispatch(ctx, "co_flash_attn_half", &.{arena}, &.{
        .rows = T, .x = Q, .xs = d, .z = Kk, .zs = d, .v = Vv, .vs = d, .y = O, .ys = d,
        .heads = heads, .dim = dim, .scale = scale,
    }, heads * ((T + 31) / 32) * 128, 128);
    try ctx.finish();

    host.rmsNorm(cpu_q, dim, wf[w_off_qn / 4 ..][0..dim], eps);
    host.rmsNorm(cpu_k, dim, wf[w_off_kn / 4 ..][0..dim], eps);
    for (0..T) |t| {
        host.ropeHalfSplit(cpu_q[t * d ..][0..d], heads, dim, t, theta);
        host.ropeHalfSplit(cpu_k[t * d ..][0..d], heads, dim, t, theta);
    }
    for (0 .. T * d) |i| {
        try testing.expectApproxEqAbs(cpu_q[i], @as(f32, qh[i]), 3e-3);
        try testing.expectApproxEqAbs(cpu_k[i], @as(f32, kh[i]), 3e-3);
    }
    var scores: [T]f32 = undefined;
    for (0..heads) |h| for (0..T) |i| {
        var top: f32 = -std.math.inf(f32);
        for (0..T) |j| {
            scores[j] = host.dot(cpu_q[i * d + h * dim ..][0..dim], cpu_k[j * d + h * dim ..][0..dim]) * scale;
            top = @max(top, scores[j]);
        }
        var sum_e: f32 = 0;
        for (&scores) |*s| { s.* = @exp(s.* - top); sum_e += s.*; }
        for (0..dim) |e| {
            var acc: f32 = 0;
            for (0..T) |j| acc += (scores[j] / sum_e) * cpu_v[j * d + h * dim + e];
            try testing.expectApproxEqAbs(acc, @as(f32, o_h[i * d + h * dim + e]), 4e-3);
        }
    };

    // 3. co_linear_q8_{hx,qkv_hx,swiglu_hx,glu_hx}_{8x32,16x32,32x32} (gs=64)
    try verifyQ8HxTiles(gpa, ctx, group_size, wbuf, arena, mem, qh, kh, vh, hn_h, X, Hn, Q, Kk, Vv, O, w1, b1, w2, b2, w3, b3, w1_codes, w1_scales, w1_biases, w1_bias, w2_codes, w2_scales, w2_biases, w2_bias, w3_codes, w3_scales, w3_biases, w3_bias, T, n, m);
}

fn verifyQ8HxTiles(
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    group_size: u32,
    wbuf: metal.Buffer,
    arena: metal.Buffer,
    mem: []f32,
    qh: [*]const f16,
    kh: [*]const f16,
    vh: [*]const f16,
    hn_h: [*]const f16,
    X: u32,
    Hn: u32,
    Q: u32,
    Kk: u32,
    Vv: u32,
    O: u32,
    w1: []const f32,
    b1: []const f32,
    w2: []const f32,
    b2: []const f32,
    w3: []const f32,
    b3: []const f32,
    w1_codes: u64,
    w1_scales: u64,
    w1_biases: u64,
    w1_bias: u64,
    w2_codes: u64,
    w2_scales: u64,
    w2_biases: u64,
    w2_bias: u64,
    w3_codes: u64,
    w3_scales: u64,
    w3_biases: u64,
    w3_bias: u64,
    T: u32,
    n: u32,
    m: u32,
) !void {
    @memset(mem, 0);
    var prng: std.Random.DefaultPrng = .init(202 + group_size);
    const random = prng.random();
    const x_f = try gpa.alloc(f32, T * n);
    defer gpa.free(x_f);
    fill(random, x_f, 1.0);
    const xh: [*]f16 = @ptrCast(@alignCast(mem[X..].ptr));
    for (0 .. T * n) |i| {
        const hv: f16 = @floatCast(x_f[i]);
        xh[i] = hv;
        x_f[i] = @floatCast(hv);
    }
    const want1 = try gpa.alloc(f32, T * 2 * m);
    defer gpa.free(want1);
    const want2 = try gpa.alloc(f32, T * m);
    defer gpa.free(want2);
    const want3 = try gpa.alloc(f32, T * m);
    defer gpa.free(want3);
    host.linear(w1[0 .. m * n], b1[0..m], x_f, want1[0 .. T * m], T, n, m);
    host.linear(w2, b2, x_f, want2, T, n, m);
    host.linear(w3, b3, x_f, want3, T, n, m);
    const want_glu = try gpa.alloc(f32, T * 2 * m);
    defer gpa.free(want_glu);
    host.linear(w1, b1, x_f, want_glu, T, n, 2 * m);

    const Variant = struct {
        hx: [:0]const u8,
        qkv: [:0]const u8,
        swiglu: [:0]const u8,
        glu: [:0]const u8,
        tiles: usize,
    };
    const variants = [_]Variant{
        .{ .hx = "co_linear_q8_hx_8x32", .qkv = "co_linear_q8_qkv_hx_8x32", .swiglu = "co_linear_q8_swiglu_hx_8x32", .glu = "co_linear_q8_glu_hx_8x32", .tiles = gpu.q8Tiles8x32(T, m) },
        .{ .hx = "co_linear_q8_hx_16x32", .qkv = "co_linear_q8_qkv_hx_16x32", .swiglu = "co_linear_q8_swiglu_hx_16x32", .glu = "co_linear_q8_glu_hx_16x32", .tiles = gpu.q8Tiles16x32(T, m) },
    };

    for (variants) |v| {
        @memset(mem[Hn..], 0);
        try gpu.dispatch(ctx, v.hx, &.{ wbuf, arena }, &.{
            .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
            .rows = T, .x = X, .xs = n, .y = O, .ys = m, .n = n, .m = m,
            .group_size = group_size, .flags = gpu.flag_bias,
        }, v.tiles * gpu.tile_threads, gpu.tile_threads);
        try gpu.dispatch(ctx, v.qkv, &.{ wbuf, arena }, &.{
            .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
            .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
            .w3 = w3_codes, .s3 = w3_scales, .b3 = w3_biases, .bias3 = w3_bias,
            .rows = T, .x = X, .xs = n, .y = Q, .y2 = Kk, .y3 = Vv, .ys = m, .n = n, .m = m,
            .group_size = group_size, .flags = 7,
        }, v.tiles * gpu.tile_threads, gpu.tile_threads);
        try gpu.dispatch(ctx, v.swiglu, &.{ wbuf, arena }, &.{
            .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
            .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
            .rows = T, .x = X, .xs = n, .y = Hn, .ys = m, .n = n, .m = m,
            .group_size = group_size, .flags = gpu.flag_bias,
        }, v.tiles * gpu.tile_threads, gpu.tile_threads);
        try ctx.finish();

        for (0 .. T * m) |i| {
            try testing.expectApproxEqAbs(want1[i], mem[O + i], 5e-3 + 1e-3 * @abs(want1[i]));
            try testing.expectApproxEqAbs(want1[i], @as(f32, qh[i]), 5e-3 + 2e-3 * @abs(want1[i]));
            try testing.expectApproxEqAbs(want2[i], @as(f32, kh[i]), 5e-3 + 2e-3 * @abs(want2[i]));
            try testing.expectApproxEqAbs(want3[i], @as(f32, vh[i]), 5e-3 + 2e-3 * @abs(want3[i]));
            const sw_exp = host.silu(want1[i]) * want2[i];
            try testing.expectApproxEqAbs(sw_exp, @as(f32, hn_h[i]), 1e-2 + 3e-3 * @abs(sw_exp));
        }

        @memset(mem[Hn..][0 .. T * m], 0);
        try gpu.dispatch(ctx, v.glu, &.{ wbuf, arena }, &.{
            .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
            .rows = T, .x = X, .xs = n, .y = Hn, .ys = m, .n = n, .m = m,
            .group_size = group_size,
        }, v.tiles * gpu.tile_threads, gpu.tile_threads);
        try ctx.finish();
        for (0..T) |r| for (0..m) |c| {
            const exp = want_glu[r * 2 * m + c] * host.sigmoid(want_glu[r * 2 * m + m + c]);
            try testing.expectApproxEqAbs(exp, @as(f32, hn_h[r * m + c]), 5e-3 + 2e-3 * @abs(exp));
        };
    }
}

test "native-half encoder Q8 hx tiles match CPU for gs=32" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const Tp = 64;
    const d = 288;
    const n = 128;
    const m = 64;
    const group_size = 32;
    const groups = n / group_size;
    var prng: std.Random.DefaultPrng = .init(303);
    const random = prng.random();

    const w1_codes = 0;
    const w1_scales = w1_codes + 2 * m * n;
    const w1_biases = w1_scales + 2 * m * groups * 2;
    const w1_bias = w1_biases + 2 * m * groups * 2;
    const w2_codes = w1_bias + 2 * m * 4;
    const w2_scales = w2_codes + m * n;
    const w2_biases = w2_scales + m * groups * 2;
    const w2_bias = w2_biases + m * groups * 2;
    const w3_codes = w2_bias + m * 4;
    const w3_scales = w3_codes + m * n;
    const w3_biases = w3_scales + m * groups * 2;
    const w3_bias = w3_biases + m * groups * 2;
    const wbuf = try ctx.alloc((w3_bias + m * 4 + 3) / 4);
    defer wbuf.deinit();
    const wb = bytesOf(wbuf);

    const w1 = try gpa.alloc(f32, 2 * m * n);
    defer gpa.free(w1);
    const b1 = try gpa.alloc(f32, 2 * m);
    defer gpa.free(b1);
    const w2 = try gpa.alloc(f32, m * n);
    defer gpa.free(w2);
    const b2 = try gpa.alloc(f32, m);
    defer gpa.free(b2);
    const w3 = try gpa.alloc(f32, m * n);
    defer gpa.free(w3);
    const b3 = try gpa.alloc(f32, m);
    defer gpa.free(b3);

    fillQ8Matrix(random, wb, w1_codes, w1_scales, w1_biases, 2 * m, n, group_size, w1);
    fillQ8Matrix(random, wb, w2_codes, w2_scales, w2_biases, m, n, group_size, w2);
    fillQ8Matrix(random, wb, w3_codes, w3_scales, w3_biases, m, n, group_size, w3);
    fill(random, b1, 0.3);
    fill(random, b2, 0.3);
    fill(random, b3, 0.3);
    for (b1, 0..) |v, i| std.mem.writeInt(u32, wb[w1_bias + i * 4 ..][0..4], @bitCast(v), .little);
    for (b2, 0..) |v, i| std.mem.writeInt(u32, wb[w2_bias + i * 4 ..][0..4], @bitCast(v), .little);
    for (b3, 0..) |v, i| std.mem.writeInt(u32, wb[w3_bias + i * 4 ..][0..4], @bitCast(v), .little);

    const arena = try ctx.alloc(Tp * d * 6);
    defer arena.deinit();
    const mem = arena.floats();
    const X = 0;
    const Hn = Tp * d;
    const Q = 2 * Tp * d;
    const Kk = 3 * Tp * d;
    const Vv = 4 * Tp * d;
    const O = 5 * Tp * d;
    const hn_h: [*]const f16 = @ptrCast(@alignCast(mem[Hn..].ptr));
    const qh: [*]const f16 = @ptrCast(@alignCast(mem[Q..].ptr));
    const kh: [*]const f16 = @ptrCast(@alignCast(mem[Kk..].ptr));
    const vh: [*]const f16 = @ptrCast(@alignCast(mem[Vv..].ptr));

    try verifyQ8HxTiles(gpa, ctx, group_size, wbuf, arena, mem, qh, kh, vh, hn_h, X, Hn, Q, Kk, Vv, O, w1, b1, w2, b2, w3, b3, w1_codes, w1_scales, w1_biases, w1_bias, w2_codes, w2_scales, w2_biases, w2_bias, w3_codes, w3_scales, w3_biases, w3_bias, T, n, m);
}

test "co_gemv_q8 matches CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 256;
    const m = 128;
    const group_size = 64;
    const groups = n / group_size;
    var prng: std.Random.DefaultPrng = .init(201);
    const random = prng.random();
    const codes_at = 0;
    const scales_at = m * n;
    const biases_at = scales_at + m * groups * 2;
    const wbuf = try ctx.alloc((biases_at + m * groups * 2 + 3) / 4);
    defer wbuf.deinit();
    const w = try gpa.alloc(f32, m * n);
    defer gpa.free(w);
    fillQ8Matrix(random, bytesOf(wbuf), codes_at, scales_at, biases_at, m, n, group_size, w);

    const arena = try ctx.alloc(n + m * 3);
    defer arena.deinit();
    fill(random, arena.floats()[0..n], 1.0);
    try gpu.dispatch(ctx, "co_gemv_q8", &.{ wbuf, arena }, &.{
        .w = codes_at, .s = scales_at, .b = biases_at, .x = 0, .y = n, .n = n, .m = m, .group_size = group_size,
    }, m * 32, 32);
    try ctx.finish();
    for (0..m) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + r], 2e-4);

    try gpu.dispatch(ctx, "co_gemv_q8_2r", &.{ wbuf, arena }, &.{
        .w = codes_at, .s = scales_at, .b = biases_at, .x = 0, .y = n, .n = n, .m = m, .group_size = group_size,
    }, (((m / 2) + 3) / 4) * 128, 128);
    try ctx.finish();
    for (0..m) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + r], 2e-4);

    try gpu.dispatch(ctx, "co_gemv_q8_4r", &.{ wbuf, arena }, &.{
        .w = codes_at, .s = scales_at, .b = biases_at, .x = 0, .y = n, .n = n, .m = m, .group_size = group_size,
    }, (((m / 4) + 3) / 4) * 128, 128);
    try ctx.finish();
    for (0..m) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + r], 2e-4);

    try gpu.dispatch(ctx, "co_gemv_q8_swiglu_2r", &.{ wbuf, arena }, &.{
        .w = codes_at, .s = scales_at, .b = biases_at,
        .w2 = codes_at, .s2 = scales_at, .b2 = biases_at,
        .x = 0, .y = n, .n = n, .m = m, .group_size = group_size,
    }, (((m / 2) + 3) / 4) * 128, 128);
    try ctx.finish();
    for (0..m) |r| {
        const d_v = host.dot(w[r * n ..][0..n], arena.floats()[0..n]);
        try testing.expectApproxEqAbs(host.silu(d_v) * d_v, arena.floats()[n + r], 3e-4);
    }

    // Fused QKV GEMV with m=64, m2=32, m3=32 sliced from same weight matrix
    const total_sg = (64 + 32 + 32) / 2;
    try gpu.dispatch(ctx, "co_dec_qkv_q8", &.{ wbuf, arena }, &.{
        .w = codes_at, .s = scales_at, .b = biases_at,
        .w2 = codes_at, .s2 = scales_at, .b2 = biases_at,
        .w3 = codes_at, .s3 = scales_at, .b3 = biases_at,
        .x = 0, .y = n, .y2 = n + 64, .y3 = n + 96,
        .n = n, .m = 64, .m2 = 32, .m3 = 32, .group_size = group_size,
    }, ((total_sg + 3) / 4) * 128, 128);
    try ctx.finish();
    for (0..64) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + r], 2e-4);
    for (0..32) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + 64 + r], 2e-4);
    for (0..32) |r| try testing.expectApproxEqAbs(host.dot(w[r * n ..][0..n], arena.floats()[0..n]), arena.floats()[n + 96 + r], 2e-4);
}

test "decoder KV prep, GQA attn, and argmax match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const H = 8;
    const Hkv = 4;
    const D = 128;
    const dh = H * D;
    const kv_w = Hkv * D;
    const pos = 5;
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    var prng: std.Random.DefaultPrng = .init(202);
    const random = prng.random();

    const wbuf = try ctx.alloc(2 * D);
    defer wbuf.deinit();
    fill(random, wbuf.floats(), 1.2);
    const qn_at = 0;
    const kn_at = D * 4;

    const max_pos = 16;
    const arena = try ctx.alloc(dh * 3 + kv_w * 2 + max_pos * kv_w * 2 + 256);
    defer arena.deinit();
    const mem = arena.floats();
    @memset(mem, 0);
    const Q = 0;
    const K = Q + dh;
    const V = K + kv_w;
    const KC = V + kv_w;
    const VC = KC + max_pos * kv_w;
    const ATT = VC + max_pos * kv_w;
    const TOK_SLOT = ATT + dh;
    const SCORES = TOK_SLOT + 8;

    fill(random, mem[KC..][0 .. pos * kv_w], 1.0);
    fill(random, mem[VC..][0 .. pos * kv_w], 1.0);
    fill(random, mem[Q..][0..dh], 1.0);
    fill(random, mem[K..][0..kv_w], 1.0);
    fill(random, mem[V..][0..kv_w], 1.0);
    const cpu_q = try gpa.dupe(f32, mem[Q..][0..dh]);
    defer gpa.free(cpu_q);
    const cpu_k = try gpa.dupe(f32, mem[K..][0..kv_w]);
    defer gpa.free(cpu_k);

    try gpu.dispatch(ctx, "co_dec_kv_prep", &.{ wbuf, arena }, &.{
        .bias = qn_at, .w = kn_at, .x = Q, .z = K, .v = V, .w2 = KC, .s2 = VC,
        .heads = H, .kv_heads = Hkv, .dim = D, .pos = pos, .eps = eps, .theta = theta,
    }, (H + Hkv) * 32, 32);
    const scale = 1.0 / @sqrt(@as(f32, D));
    try gpu.dispatch(ctx, "co_dec_attn", &.{ wbuf, arena }, &.{
        .x = Q, .z = KC, .zs = kv_w, .v = VC, .vs = kv_w, .y = ATT,
        .heads = H, .kv_heads = Hkv, .dim = D, .rows = pos + 1, .scale = scale,
    }, H * 32, 32);

    for (0..100) |i| mem[SCORES + i] = -5.0 + @as(f32, @floatFromInt(i)) * 0.1;
    mem[SCORES + 42] = 99.5;
    try gpu.dispatch(ctx, "co_argmax", &.{arena}, &.{ .x = SCORES, .y = TOK_SLOT, .n = 100 }, 256, 256);
    try ctx.finish();

    host.rmsNorm(cpu_q, D, wbuf.floats()[0..D], eps);
    host.rmsNorm(cpu_k, D, wbuf.floats()[D..][0..D], eps);
    host.ropeHalfSplit(cpu_q, H, D, pos, theta);
    host.ropeHalfSplit(cpu_k, Hkv, D, pos, theta);
    for (cpu_q, mem[Q..][0..dh]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
    for (cpu_k, mem[KC + pos * kv_w ..][0..kv_w]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);

    var s_arr: [pos + 1]f32 = undefined;
    for (0..H) |h| {
        const kvh = h / 2;
        var top: f32 = -std.math.inf(f32);
        for (0..pos + 1) |s| {
            s_arr[s] = host.dot(cpu_q[h * D ..][0..D], mem[KC + s * kv_w + kvh * D ..][0..D]) * scale;
            top = @max(top, s_arr[s]);
        }
        var sum_e: f32 = 0;
        for (&s_arr) |*v| {
            v.* = @exp(v.* - top);
            sum_e += v.*;
        }
        for (0..D) |d_i| {
            var acc: f32 = 0;
            for (0..pos + 1) |s| acc += (s_arr[s] / sum_e) * mem[VC + s * kv_w + kvh * D + d_i];
            try testing.expectApproxEqAbs(acc, mem[ATT + h * D + d_i], 2e-4);
        }
    }

    const mem_u32: [*]const u32 = @ptrCast(mem.ptr);
    try testing.expectEqual(@as(u32, 42), mem_u32[TOK_SLOT]);
}

test "co_rmsnorm_1d, co_dec_attn_4sg, co_dec_attn_split, and co_conv0_silu match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng: std.Random.DefaultPrng = .init(203);
    const random = prng.random();
    const eps: f32 = 2.44140625e-10;

    // 1. co_rmsnorm_1d (n = 1024)
    {
        const n = 1024;
        const wbuf = try ctx.alloc(n);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.2);
        const arena = try ctx.alloc(n * 2);
        defer arena.deinit();
        fill(random, arena.floats()[0..n], 1.5);
        const want = try gpa.dupe(f32, arena.floats()[0..n]);
        defer gpa.free(want);
        host.rmsNorm(want, n, wbuf.floats(), eps);
        try gpu.dispatch(ctx, "co_rmsnorm_1d", &.{ wbuf, arena }, &.{
            .bias = 0, .rows = 1, .x = 0, .xs = n, .y = n, .ys = n, .n = n, .eps = eps,
        }, 256, 256);
        try ctx.finish();
        for (want, arena.floats()[n .. 2 * n]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
    }

    // 2. co_dec_attn_4sg (nkeys = 17) & co_dec_attn_split + co_dec_attn_reduce (nkeys = 133, CO_BIAS)
    {
        const H = 8;
        const Hkv = 4;
        const D = 128;
        const dh = H * D;
        const kv_w = Hkv * D;
        const nkeys = 133;
        const splits = 8;
        const scale = 1.0 / @sqrt(@as(f32, D));

        const wbuf = try ctx.alloc(D);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.1);
        const arena = try ctx.alloc(dh + nkeys * kv_w * 2 + H * splits * 130 + dh * 2);
        defer arena.deinit();
        const mem = arena.floats();
        const Q = 0;
        const KC = dh;
        const VC = KC + nkeys * kv_w;
        const PARTIALS = VC + nkeys * kv_w;
        const OUT4 = PARTIALS + H * splits * 130;
        const OUTS = OUT4 + dh;
        fill(random, mem[Q..][0..dh], 1.1);
        fill(random, mem[KC..][0 .. nkeys * kv_w], 1.0);
        fill(random, mem[VC..][0 .. nkeys * kv_w], 1.0);

        const q_normed = try gpa.dupe(f32, mem[Q..][0..dh]);
        defer gpa.free(q_normed);
        host.rmsNorm(q_normed, D, wbuf.floats(), eps);

        // 4sg on short 17 keys (without CO_BIAS)
        try gpu.dispatch(ctx, "co_dec_attn_4sg", &.{ wbuf, arena }, &.{
            .x = Q, .z = KC, .zs = kv_w, .v = VC, .vs = kv_w, .y = OUT4,
            .heads = H, .kv_heads = Hkv, .dim = D, .rows = 17, .scale = scale,
        }, H * 128, 128);

        // split + reduce on 133 keys WITH CO_BIAS
        try gpu.dispatch(ctx, "co_dec_attn_split", &.{ wbuf, arena }, &.{
            .bias = 0, .x = Q, .z = KC, .zs = kv_w, .v = VC, .vs = kv_w, .y = PARTIALS,
            .heads = H, .kv_heads = Hkv, .dim = D, .rows = nkeys, .pos = splits,
            .scale = scale, .eps = eps, .flags = gpu.flag_bias,
        }, H * splits * 128, 128);
        try gpu.dispatch(ctx, "co_dec_attn_reduce", &.{arena}, &.{
            .x = PARTIALS, .y = OUTS, .heads = H, .dim = D, .pos = splits,
        }, H * 128, 128);
        try ctx.finish();

        var s_arr: [nkeys]f32 = undefined;
        // Check 4sg (17 keys, unnormed Q)
        for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..17) |s| {
                s_arr[s] = host.dot(mem[Q + h * D ..][0..D], mem[KC + s * kv_w + kvh * D ..][0..D]) * scale;
                top = @max(top, s_arr[s]);
            }
            var sum_e: f32 = 0;
            for (s_arr[0..17]) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |d_i| {
                var acc: f32 = 0;
                for (0..17) |s| acc += (s_arr[s] / sum_e) * mem[VC + s * kv_w + kvh * D + d_i];
                try testing.expectApproxEqAbs(acc, mem[OUT4 + h * D + d_i], 2e-4);
            }
        }
        // Check split + reduce (133 keys, normed Q)
        for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..nkeys) |s| {
                s_arr[s] = host.dot(q_normed[h * D ..][0..D], mem[KC + s * kv_w + kvh * D ..][0..D]) * scale;
                top = @max(top, s_arr[s]);
            }
            var sum_e: f32 = 0;
            for (&s_arr) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |d_i| {
                var acc: f32 = 0;
                for (0..nkeys) |s| acc += (s_arr[s] / sum_e) * mem[VC + s * kv_w + kvh * D + d_i];
                try testing.expectApproxEqAbs(acc, mem[OUTS + h * D + d_i], 2e-4);
            }
        }
    }

    // 3. co_conv0_silu matches CPU
    {
        const T0 = 25;
        const F0 = 16;
        const C = 8;
        const T1 = (T0 - 1) / 2 + 1;
        const F1 = (F0 - 1) / 2 + 1;
        const wbuf = try ctx.alloc(C * 9 + C);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 0.5);
        const arena = try ctx.alloc(T0 * F0 + T1 * F1 * C);
        defer arena.deinit();
        fill(random, arena.floats()[0 .. T0 * F0], 1.0);
        try gpu.dispatch(ctx, "co_conv0_silu", &.{ wbuf, arena }, &.{
            .w = 0, .bias = C * 9 * 4, .rows = T1, .n = F1, .m = C,
            .x = 0, .zs = T0, .vs = F0, .y = T0 * F0,
        }, T1 * F1 * C, 64);
        try ctx.finish();

        const w0 = wbuf.floats()[0 .. C * 9];
        const b0 = wbuf.floats()[C * 9 ..][0..C];
        const mel = arena.floats()[0 .. T0 * F0];
        const out = arena.floats()[T0 * F0 ..];
        for (0..T1) |t| for (0..F1) |f| for (0..C) |ch| {
            var sum = b0[ch];
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > T0 or sf < 1 or sf > F0) continue;
                sum += w0[ch * 9 + kh * 3 + kw] * mel[(st - 1) * F0 + (sf - 1)];
            };
            try testing.expectApproxEqAbs(host.silu(sum), out[(t * F1 + f) * C + ch], 2e-4);
        };
    }
}

test "GPU co_mel_frames, co_mel_stats, co_sub_conv0, and co_sub_dw match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng: std.Random.DefaultPrng = .init(301);
    const random = prng.random();

    // 1. GPU Mel spectrogram + stats vs CPU Frontend.compute (non-4-aligned frame count = 37)
    {
        var c = try config.Config.parse(gpa, config.test_json);
        defer c.deinit();
        var fe = try mel_mod.Frontend.init(gpa, &c);
        defer fe.deinit();
        try fe.initGpu(ctx);

        const pcm_len = 160 * 37 + 75;
        const frames = fe.frames(pcm_len);
        try testing.expectEqual(@as(usize, 37), frames);

        const pcm = try gpa.alloc(f32, pcm_len);
        defer gpa.free(pcm);
        for (pcm, 0..) |*s, i| {
            const t = @as(f64, @floatFromInt(i)) / 16000.0;
            s.* = @floatCast(0.25 * @sin(2.0 * std.math.pi * 440.0 * t) + 0.1 * @cos(2.0 * std.math.pi * 1100.0 * t));
        }

        const want_mel = try fe.compute(gpa, pcm);
        defer gpa.free(want_mel);

        const audio_off: usize = 0;
        const mel_off = pcm_len;
        const stats_off = (mel_off + frames * c.mels + 1) & ~@as(usize, 1);
        const arena = try ctx.alloc(stats_off + c.mels * 2);
        defer arena.deinit();
        @memcpy(arena.floats()[audio_off..][0..pcm_len], pcm);
        try fe.dispatchGpu(ctx, arena, audio_off, pcm_len, frames, mel_off, stats_off);
        try ctx.finish();

        const gpu_mel = arena.floats()[mel_off..][0 .. frames * c.mels];
        const gpu_stats = arena.floats()[stats_off..][0 .. c.mels * 2];
        for (0..frames) |t| {
            for (0..c.mels) |b| {
                const mean = gpu_stats[b * 2];
                const inv_std = gpu_stats[b * 2 + 1];
                const got = (gpu_mel[t * c.mels + b] - mean) * inv_std;
                try testing.expectApproxEqAbs(want_mel[t * c.mels + b], got, 5e-4);
            }
        }
    }

    // 2. co_sub_conv0 (with CO_MEL_NORM) and co_sub_dw vs CPU
    {
        const T0 = 25;
        const F0 = 16;
        const C = 256;
        const T1 = (T0 - 1) / 2 + 1;
        const F1 = (F0 - 1) / 2 + 1;
        const T2 = (T1 - 1) / 2 + 1;
        const F2 = (F1 - 1) / 2 + 1;

        const w_words = C * 9;
        const conv_w = try ctx.alloc(w_words * 2);
        defer conv_w.deinit();
        const wbuf = try ctx.alloc(C * 2);
        defer wbuf.deinit();

        const w0_orig = try gpa.alloc(f32, w_words);
        defer gpa.free(w0_orig);
        const w1_orig = try gpa.alloc(f32, w_words);
        defer gpa.free(w1_orig);
        fill(random, w0_orig, 0.4);
        fill(random, w1_orig, 0.4);
        fill(random, wbuf.floats(), 0.25);

        const cw = conv_w.floats();
        for (0..9) |k| for (0..C) |ch| {
            cw[k * C + ch] = w0_orig[ch * 9 + k];
            cw[w_words + k * C + ch] = w1_orig[ch * 9 + k];
        };

        const mel_off: usize = 0;
        const stats_off = (T0 * F0 + 1) & ~@as(usize, 1);
        const a0_off = stats_off + F0 * 2;
        const a1_off = a0_off + T1 * F1 * C;
        const arena = try ctx.alloc(a1_off + T2 * F2 * C);
        defer arena.deinit();
        const mem = arena.floats();
        fill(random, mem[mel_off..][0 .. T0 * F0], 1.5);
        for (0..F0) |b| {
            mem[stats_off + b * 2] = (random.float(f32) - 0.5) * 0.4;
            mem[stats_off + b * 2 + 1] = 0.8 + random.float(f32) * 0.6;
        }

        try gpu.dispatch(ctx, "co_sub_conv0", &.{ conv_w, wbuf, arena }, &.{
            .w = 0,
            .bias = 0,
            .rows = T1,
            .n = F1,
            .m = C,
            .x = mel_off,
            .z = stats_off,
            .zs = T0,
            .vs = F0,
            .y = a0_off,
            .flags = gpu.flag_mel_norm,
        }, T1 * ((F1 + 3) / 4) * 256, 256);

        try gpu.dispatch(ctx, "co_sub_dw", &.{ conv_w, wbuf, arena }, &.{
            .w = w_words * 4,
            .bias = C * 4,
            .rows = T2,
            .n = F2,
            .m = C,
            .x = a0_off,
            .zs = T1,
            .vs = F1,
            .y = a1_off,
        }, T2 * ((F2 + 3) / 4) * 256, 256);
        try ctx.finish();

        const b0 = wbuf.floats()[0..C];
        const b1 = wbuf.floats()[C .. 2 * C];
        const cpu_a0 = try gpa.alloc(f32, T1 * F1 * C);
        defer gpa.free(cpu_a0);
        for (0..T1) |t| for (0..F1) |f| for (0..C) |ch| {
            var sum = b0[ch];
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > T0 or sf < 1 or sf > F0) continue;
                const raw = mem[mel_off + (st - 1) * F0 + (sf - 1)];
                const norm = (raw - mem[stats_off + (sf - 1) * 2]) * mem[stats_off + (sf - 1) * 2 + 1];
                sum += w0_orig[ch * 9 + kh * 3 + kw] * norm;
            };
            const val = host.silu(sum);
            cpu_a0[(t * F1 + f) * C + ch] = val;
            try testing.expectApproxEqAbs(val, mem[a0_off + (t * F1 + f) * C + ch], 2e-4);
        };

        for (0..T2) |t| for (0..F2) |f| for (0..C) |ch| {
            var sum = b1[ch];
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > T1 or sf < 1 or sf > F1) continue;
                sum += w1_orig[ch * 9 + kh * 3 + kw] * cpu_a0[((st - 1) * F1 + (sf - 1)) * C + ch];
            };
            try testing.expectApproxEqAbs(sum, mem[a1_off + (t * F2 + f) * C + ch], 2e-4);
        };
    }
}

test "Stage 2 fused norm GEMVs, half KV attention, prompt batch, and dec_next match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng: std.Random.DefaultPrng = .init(404);
    const random = prng.random();
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;

    // 1. Fused norm GEMVs (M=1 and M=3 batch): qkv, norm_2r, swiglu, lm_head + co_dec_next
    {
        const n = 256;
        const m_q = 64;
        const m_k = 32;
        const m_v = 32;
        const m_ff = 96;
        const V = 100; // intentionally non-32-aligned vocab
        const group_size = 64;
        const groups = n / group_size;

        const max_m = V;
        const q_off = 0;
        const q_sc = q_off + max_m * n;
        const q_bi = q_sc + max_m * groups * 2;
        const u_off = q_bi + max_m * groups * 2;
        const u_sc = u_off + m_ff * n;
        const u_bi = u_sc + m_ff * groups * 2;
        const nw_off = (u_bi + m_ff * groups * 2 + 3) & ~@as(usize, 3);
        const wbuf = try ctx.alloc((nw_off + n * 4 + 3) / 4);
        defer wbuf.deinit();
        const wb = bytesOf(wbuf);

        const w_main = try gpa.alloc(f32, max_m * n);
        defer gpa.free(w_main);
        const w_up = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(w_up);
        const nw = try gpa.alloc(f32, n);
        defer gpa.free(nw);
        fillQ8Matrix(random, wb, q_off, q_sc, q_bi, max_m, n, group_size, w_main);
        fillQ8Matrix(random, wb, u_off, u_sc, u_bi, m_ff, n, group_size, w_up);
        fill(random, nw, 1.3);
        for (nw, 0..) |v, i| std.mem.writeInt(u32, wb[nw_off + i * 4 ..][0..4], @bitCast(v), .little);

        const M_b = 3;
        const X = 0;
        const YQ = M_b * n;
        const YK = YQ + M_b * m_q;
        const YV = YK + M_b * m_k;
        const YN = YV + M_b * m_v;
        const YS = YN + M_b * m_q;
        const LP = YS + M_b * m_ff;
        const X_NEXT = LP + 16;
        const arena = try ctx.alloc(X_NEXT + n);
        defer arena.deinit();
        const ctrl_st = 48;
        const ctrl_toks = 56;
        const ctrl_buf = try ctx.alloc(ctrl_toks + 16);
        defer ctrl_buf.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        fill(random, mem[X..][0 .. M_b * n], 1.2);
        const ctrl_u32: [*]u32 = @ptrCast(ctrl_buf.floats().ptr);
        for (0..10) |slot| {
            ctrl_u32[slot * 3 + 0] = 7;
            ctrl_u32[slot * 3 + 1] = 1;
            ctrl_u32[slot * 3 + 2] = 1;
        }

        const xn = try gpa.dupe(f32, mem[X..][0 .. M_b * n]);
        defer gpa.free(xn);
        host.rmsNorm(xn, n, nw, eps);

        // M=1 fused kernels on row 0
        try gpu.dispatch(ctx, "co_dec_qkv_norm_q8", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = q_off, .s2 = q_sc, .b2 = q_bi,
            .w3 = q_off, .s3 = q_sc, .b3 = q_bi,
            .bias = nw_off, .x = X, .y = YQ, .y2 = YK, .y3 = YV,
            .n = n, .m = m_q, .m2 = m_k, .m3 = m_v, .group_size = group_size, .eps = eps,
        }, (((m_q + m_k + m_v) / 2 + 3) / 4) * 128, 128);

        try gpu.dispatch(ctx, "co_gemv_q8_norm_2r", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
            .x = X, .y = YN, .n = n, .m = m_q, .group_size = group_size, .eps = eps,
        }, (((m_q / 2) + 3) / 4) * 128, 128);

        try gpu.dispatch(ctx, "co_gemv_q8_swiglu_norm_2r", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = u_off, .s2 = u_sc, .b2 = u_bi,
            .bias = nw_off, .x = X, .y = YS, .n = n, .m = m_ff, .group_size = group_size, .eps = eps,
        }, (((m_ff / 2) + 3) / 4) * 128, 128);
        try ctx.finish();
        for (0..m_ff) |r| {
            const g = host.dot(w_main[r * n ..][0..n], xn[0..n]);
            const u = host.dot(w_up[r * n ..][0..n], xn[0..n]);
            try testing.expectApproxEqAbs(host.silu(g) * u, mem[YS + r], 4e-4);
        }

        try gpu.dispatch(ctx, "co_gemv_q8_swiglu_norm_1r", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = u_off, .s2 = u_sc, .b2 = u_bi,
            .bias = nw_off, .x = X, .y = YS, .n = n, .m = m_ff, .group_size = group_size, .eps = eps,
        }, ((m_ff + 3) / 4) * 128, 128);

        try ctx.finish();
        for (0..m_q) |r| {
            const want = host.dot(w_main[r * n ..][0..n], xn[0..n]);
            try testing.expectApproxEqAbs(want, mem[YQ + r], 3e-4);
            try testing.expectApproxEqAbs(want, mem[YN + r], 3e-4);
        }
        for (0..m_k) |r| try testing.expectApproxEqAbs(host.dot(w_main[r * n ..][0..n], xn[0..n]), mem[YK + r], 3e-4);
        for (0..m_v) |r| try testing.expectApproxEqAbs(host.dot(w_main[r * n ..][0..n], xn[0..n]), mem[YV + r], 3e-4);
        for (0..m_ff) |r| {
            const g = host.dot(w_main[r * n ..][0..n], xn[0..n]);
            const u = host.dot(w_up[r * n ..][0..n], xn[0..n]);
            try testing.expectApproxEqAbs(host.silu(g) * u, mem[YS + r], 4e-4);
        }

        // Batched M=3 fused kernels
        try gpu.dispatch(ctx, "co_dec_qkv_norm_batch_q8", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = q_off, .s2 = q_sc, .b2 = q_bi,
            .w3 = q_off, .s3 = q_sc, .b3 = q_bi,
            .bias = nw_off, .rows = M_b, .x = X, .y = YQ, .y2 = YK, .y3 = YV,
            .n = n, .m = m_q, .m2 = m_k, .m3 = m_v, .group_size = group_size, .eps = eps,
        }, (m_q + m_k + m_v) * 32, 128);

        try gpu.dispatch(ctx, "co_gemv_q8_batch", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
            .rows = M_b, .x = X, .y = YN, .n = n, .m = m_q, .group_size = group_size, .eps = eps, .flags = gpu.flag_norm,
        }, m_q * 32, 128);

        try gpu.dispatch(ctx, "co_gemv_q8_swiglu_norm_batch", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = u_off, .s2 = u_sc, .b2 = u_bi,
            .bias = nw_off, .rows = M_b, .x = X, .y = YS, .n = n, .m = m_ff, .group_size = group_size, .eps = eps,
        }, m_ff * 32, 128);

        try ctx.finish();
        for (0..M_b) |row| {
            const x_row = xn[row * n ..][0..n];
            for (0..m_q) |r| {
                const want = host.dot(w_main[r * n ..][0..n], x_row);
                try testing.expectApproxEqAbs(want, mem[YQ + row * m_q + r], 3e-4);
                try testing.expectApproxEqAbs(want, mem[YN + row * m_q + r], 3e-4);
            }
            for (0..m_ff) |r| {
                const g = host.dot(w_main[r * n ..][0..n], x_row);
                const u = host.dot(w_up[r * n ..][0..n], x_row);
                try testing.expectApproxEqAbs(host.silu(g) * u, mem[YS + row * m_ff + r], 4e-4);
            }
        }

        // LM head + dec_next (non-EOS then EOS indirect-arg zeroing)
        const num_pairs: u32 = (V + 31) / 32;
        ctrl_u32[ctrl_st + 0] = 2; // pos
        ctrl_u32[ctrl_st + 1] = 0; // done
        ctrl_u32[ctrl_st + 2] = 64; // max_len
        var best_v: f32 = -std.math.inf(f32);
        var best_idx: u32 = 0;
        for (0..V) |vi| {
            const d_v = host.dot(w_main[vi * n ..][0..n], xn[0..n]);
            if (d_v > best_v) {
                best_v = d_v;
                best_idx = @intCast(vi);
            }
        }
        ctrl_u32[ctrl_st + 3] = (best_idx + 1) % V; // eos != best_idx first

        try gpu.dispatch(ctx, "co_dec_lm_head_argmax_q8", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
            .x = X, .y = LP, .n = n, .m = V, .group_size = group_size,
        }, num_pairs * 256, 256);
        try gpu.dispatch(ctx, "co_dec_next", &.{ wbuf, arena, ctrl_buf }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .x = LP, .y = ctrl_toks, .z = ctrl_st, .v = X_NEXT,
            .n = n, .m = num_pairs, .rows = 10, .dim = V, .group_size = group_size,
        }, 256, 256);
        try ctx.finish();

        try testing.expectEqual(best_idx, ctrl_u32[ctrl_toks + 3]);
        try testing.expectEqual(@as(u32, 3), ctrl_u32[ctrl_st + 0]);
        try testing.expectEqual(@as(u32, 0), ctrl_u32[ctrl_st + 1]);
        try testing.expectEqual(@as(u32, 7), ctrl_u32[0]);
        for (0..n) |i| try testing.expectApproxEqAbs(w_main[best_idx * n + i], mem[X_NEXT + i], 1e-5);

        // Now trigger EOS on next step
        ctrl_u32[ctrl_st + 3] = best_idx;
        try gpu.dispatch(ctx, "co_dec_next", &.{ wbuf, arena, ctrl_buf }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .x = LP, .y = ctrl_toks, .z = ctrl_st, .v = X_NEXT,
            .n = n, .m = num_pairs, .rows = 10, .dim = V, .group_size = group_size,
        }, 256, 256);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 1), ctrl_u32[ctrl_st + 1]);
        for (0..30) |i| try testing.expectEqual(@as(u32, 0), ctrl_u32[i]);
    }

    // 2. Half KV attention: co_cross_kv_norm_transpose, co_dec_cross_attn, co_dec_kv_prep_batch, co_dec_self_attn_batch, co_dec_self_attn_one
    {
        const H = 8;
        const Hkv = 4;
        const D = 128;
        const dh = H * D;
        const kv_w = Hkv * D;
        const enc_T = 37;
        const enc_Tp = 64;
        const max_steps = 16;
        const M_p = 3;

        const wbuf = try ctx.alloc(D * 4);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.1);
        const qn_at = 0;
        const kn_at = D * 4;
        const cqn_at = 2 * D * 4;
        const ckn_at = 3 * D * 4;

        const rope_cs = try ctx.alloc(max_steps * D);
        defer rope_cs.deinit();
        for (0..max_steps) |p_i| for (0..D / 2) |i| {
            const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
            const a = @as(f64, @floatFromInt(p_i)) * inv;
            rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
            rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
        };

        const tmp_ck = 0;
        const tmp_cv = tmp_ck + enc_Tp * dh;
        const cross_k = tmp_cv + enc_Tp * dh;
        const cross_v = cross_k + (enc_Tp * dh) / 2;
        const self_k = cross_v + (enc_Tp * dh) / 2;
        const self_v = self_k + (max_steps * kv_w) / 2;
        const Q = self_v + (max_steps * kv_w) / 2;
        const K = Q + M_p * dh;
        const V = K + M_p * kv_w;
        const ATT_S = V + M_p * kv_w;
        const ATT_C = ATT_S + M_p * dh;
        const arena = try ctx.alloc(ATT_C + M_p * dh);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);

        fill(random, mem[tmp_ck..][0 .. enc_T * dh], 1.0);
        fill(random, mem[tmp_cv..][0 .. enc_T * dh], 1.0);
        fill(random, mem[Q..][0 .. M_p * dh], 1.0);
        fill(random, mem[K..][0 .. M_p * kv_w], 1.0);
        fill(random, mem[V..][0 .. M_p * kv_w], 1.0);

        const cpu_ck = try gpa.dupe(f32, mem[tmp_ck..][0 .. enc_T * dh]);
        defer gpa.free(cpu_ck);
        const cpu_cv = try gpa.dupe(f32, mem[tmp_cv..][0 .. enc_T * dh]);
        defer gpa.free(cpu_cv);
        const cpu_q = try gpa.dupe(f32, mem[Q..][0 .. M_p * dh]);
        defer gpa.free(cpu_q);
        const cpu_k = try gpa.dupe(f32, mem[K..][0 .. M_p * kv_w]);
        defer gpa.free(cpu_k);
        const cpu_v = try gpa.dupe(f32, mem[V..][0 .. M_p * kv_w]);
        defer gpa.free(cpu_v);

        const scale = 1.0 / @sqrt(@as(f32, D));

        // Cross KV transpose + norm + batched cross attn
        try gpu.dispatch(ctx, "co_cross_kv_norm_transpose", &.{ wbuf, arena }, &.{
            .bias = ckn_at, .rows = enc_T, .x = tmp_ck, .xs = dh, .z = tmp_cv, .zs = dh,
            .y = cross_k, .v = cross_v, .ys = enc_Tp, .heads = H, .dim = D, .eps = eps,
        }, enc_T * H * 32, H * 32);

        try gpu.dispatch(ctx, "co_dec_cross_attn", &.{ wbuf, arena }, &.{
            .bias = cqn_at, .rows = enc_T, .x = Q, .xs = dh,
            .z = cross_k, .zs = enc_Tp, .v = cross_v, .vs = enc_Tp,
            .y = ATT_C, .ys = dh, .heads = H, .dim = D, .scale = scale, .eps = eps, .flags = gpu.flag_bias,
        }, M_p * H * 512, 512);

        // Prompt batch prep + self_attn_batch for positions 0..M_p-1
        try gpu.dispatch(ctx, "co_dec_kv_prep_batch", &.{ wbuf, arena, rope_cs }, &.{
            .bias = qn_at, .w = kn_at, .rows = M_p,
            .x = Q, .xs = dh, .z = K, .zs = kv_w, .v = V, .vs = kv_w,
            .w2 = self_k, .s2 = self_v, .ys = max_steps,
            .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .eps = eps,
        }, M_p * (H + Hkv) * 32, 32);

        try gpu.dispatch(ctx, "co_dec_self_attn_batch", &.{ wbuf, arena }, &.{
            .rows = M_p, .x = Q, .xs = dh,
            .z = self_k, .zs = max_steps, .v = self_v, .vs = max_steps,
            .y = ATT_S, .ys = dh, .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .scale = scale,
        }, M_p * H * 128, 128);
        try ctx.finish();

        // Check cross attention
        host.rmsNorm(cpu_ck, D, wbuf.floats()[3 * D ..][0..D], eps);
        const cpu_cq = try gpa.dupe(f32, cpu_q);
        defer gpa.free(cpu_cq);
        host.rmsNorm(cpu_cq, D, wbuf.floats()[2 * D ..][0..D], eps);
        var sc_c: [enc_T]f32 = undefined;
        for (0..M_p) |r| for (0..H) |h| {
            var top: f32 = -std.math.inf(f32);
            for (0..enc_T) |s| {
                sc_c[s] = host.dot(cpu_cq[r * dh + h * D ..][0..D], cpu_ck[s * dh + h * D ..][0..D]) * scale;
                top = @max(top, sc_c[s]);
            }
            var sum_e: f32 = 0;
            for (&sc_c) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..enc_T) |s| acc += (sc_c[s] / sum_e) * cpu_cv[s * dh + h * D + di];
                try testing.expectApproxEqAbs(acc, mem[ATT_C + r * dh + h * D + di], 2e-3);
            }
        };

        // Check self_attn_batch
        host.rmsNorm(cpu_q, D, wbuf.floats()[0..D], eps);
        host.rmsNorm(cpu_k, D, wbuf.floats()[D..][0..D], eps);
        for (0..M_p) |r| {
            host.ropeHalfSplit(cpu_q[r * dh ..][0..dh], H, D, r, theta);
            host.ropeHalfSplit(cpu_k[r * kv_w ..][0..kv_w], Hkv, D, r, theta);
        }
        var sc_s: [M_p + 1]f32 = undefined;
        for (0..M_p) |r| for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..r + 1) |s| {
                sc_s[s] = host.dot(cpu_q[r * dh + h * D ..][0..D], cpu_k[s * kv_w + kvh * D ..][0..D]) * scale;
                top = @max(top, sc_s[s]);
            }
            var sum_e: f32 = 0;
            for (sc_s[0 .. r + 1]) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..r + 1) |s| acc += (sc_s[s] / sum_e) * cpu_v[s * kv_w + kvh * D + di];
                try testing.expectApproxEqAbs(acc, mem[ATT_S + r * dh + h * D + di], 2e-3);
            }
        };

        // Now run co_dec_self_attn_one at pos = M_p
        const q1 = try gpa.alloc(f32, dh);
        defer gpa.free(q1);
        const k1 = try gpa.alloc(f32, kv_w);
        defer gpa.free(k1);
        const v1 = try gpa.alloc(f32, kv_w);
        defer gpa.free(v1);
        fill(random, q1, 1.0);
        fill(random, k1, 1.0);
        fill(random, v1, 1.0);
        @memcpy(mem[Q..][0..dh], q1);
        @memcpy(mem[K..][0..kv_w], k1);
        @memcpy(mem[V..][0..kv_w], v1);

        const ctrl_pos_buf = try ctx.alloc(4);
        defer ctrl_pos_buf.deinit();
        @as([*]u32, @ptrCast(ctrl_pos_buf.floats().ptr))[0] = M_p;

        try gpu.dispatch(ctx, "co_dec_self_attn_one", &.{ wbuf, arena, rope_cs, ctrl_pos_buf }, &.{
            .bias = qn_at, .w = kn_at, .x = Q, .z = K, .v = V,
            .w2 = self_k, .s2 = self_v, .y = ATT_S, .ys = max_steps,
            .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .scale = scale, .eps = eps,
            .flags = gpu.flag_indirect_tok,
        }, H * 256, 256);
        try ctx.finish();

        host.rmsNorm(q1, D, wbuf.floats()[0..D], eps);
        host.rmsNorm(k1, D, wbuf.floats()[D..][0..D], eps);
        host.ropeHalfSplit(q1, H, D, M_p, theta);
        host.ropeHalfSplit(k1, Hkv, D, M_p, theta);
        for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..M_p + 1) |s| {
                const kh = if (s < M_p) cpu_k[s * kv_w + kvh * D ..][0..D] else k1[kvh * D ..][0..D];
                sc_s[s] = host.dot(q1[h * D ..][0..D], kh) * scale;
                top = @max(top, sc_s[s]);
            }
            var sum_e: f32 = 0;
            for (sc_s[0 .. M_p + 1]) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..M_p + 1) |s| {
                    const vh = if (s < M_p) cpu_v[s * kv_w + kvh * D + di] else v1[kvh * D + di];
                    acc += (sc_s[s] / sum_e) * vh;
                }
                try testing.expectApproxEqAbs(acc, mem[ATT_S + h * D + di], 2e-3);
            }
        }
    }
}

test "Stage 4A serial non-barrier dispatch and dispatchIndirectWithBarrier stats" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const arena = try ctx.alloc(64);
    defer arena.deinit();
    const ib = try ctx.alloc(4);
    defer ib.deinit();
    @memset(arena.floats(), -1);
    const ib_u32: [*]u32 = @ptrCast(ib.floats().ptr);
    ib_u32[0] = 1;
    ib_u32[1] = 1;
    ib_u32[2] = 1;

    const before = ctx.stats();
    try gpu.dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 0, .scale = 0.5 }, 32, 32);
    try gpu.dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 16, .scale = 1.0 }, 32, 32);
    try gpu.dispatchIndirect(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 32, .scale = 2.0 }, ib, 0, 32);
    try gpu.dispatchIndirectWithBarrier(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 48, .scale = 4.0 }, ib, 0, 32);
    try ctx.finish();
    const after = ctx.stats();

    try testing.expectEqual(@as(u64, 4), after.dispatches - before.dispatches);
    try testing.expectEqual(if (gpu.isMetal4(ctx)) @as(u64, 3) else @as(u64, 1), after.barriers - before.barriers);
    try testing.expectEqual(@as(f32, 3.5), arena.floats()[7]);
    try testing.expectEqual(@as(f32, 7.0), arena.floats()[16 + 7]);
    try testing.expectEqual(@as(f32, 14.0), arena.floats()[32 + 7]);
    try testing.expectEqual(@as(f32, 28.0), arena.floats()[48 + 7]);
}

test "Stage 4B TG-staged Q8 GEMMs, 8KiB FlashAttn, rmsnorm64, rope96, dwconv_t, and half subsampling match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng: std.Random.DefaultPrng = .init(442);
    const random = prng.random();
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;

    // 1. All TG-staged Q8 GEMM variants (32x64, 64x32, 32x32, 16x64, 16x32; fx; qkv; swiglu; glu)
    {
        const T = 37;
        const Tp = 64;
        const n = 128;
        const m = 64;
        const group_size = 64;
        const groups = n / group_size;

        const mat_bytes = 2 * m * n;
        const sb_bytes = 2 * m * groups * 2;
        const w1_codes = 0;
        const w1_scales = w1_codes + mat_bytes;
        const w1_biases = w1_scales + sb_bytes;
        const w1_bias = w1_biases + sb_bytes;
        const w2_codes = (w1_bias + 2 * m * 4 + 15) & ~@as(usize, 15);
        const w2_scales = w2_codes + m * n;
        const w2_biases = w2_scales + m * groups * 2;
        const w2_bias = w2_biases + m * groups * 2;
        const w3_codes = (w2_bias + m * 4 + 15) & ~@as(usize, 15);
        const w3_scales = w3_codes + m * n;
        const w3_biases = w3_scales + m * groups * 2;
        const w3_bias = w3_biases + m * groups * 2;
        const f_w_off = (w3_bias + m * 4 + 15) & ~@as(usize, 15);
        const f_b_off = f_w_off + m * n * 4;
        const wbuf = try ctx.alloc((f_b_off + m * 4 + 3) / 4);
        defer wbuf.deinit();
        const wb = bytesOf(wbuf);
        const wf = wbuf.floats();

        const w1 = try gpa.alloc(f32, 2 * m * n);
        defer gpa.free(w1);
        const b1 = try gpa.alloc(f32, 2 * m);
        defer gpa.free(b1);
        const w2 = try gpa.alloc(f32, m * n);
        defer gpa.free(w2);
        const b2 = try gpa.alloc(f32, m);
        defer gpa.free(b2);
        const w3 = try gpa.alloc(f32, m * n);
        defer gpa.free(w3);
        const b3 = try gpa.alloc(f32, m);
        defer gpa.free(b3);
        const fw = try gpa.alloc(f32, m * n);
        defer gpa.free(fw);
        const fb = try gpa.alloc(f32, m);
        defer gpa.free(fb);

        fillQ8Matrix(random, wb, w1_codes, w1_scales, w1_biases, 2 * m, n, group_size, w1);
        fillQ8Matrix(random, wb, w2_codes, w2_scales, w2_biases, m, n, group_size, w2);
        fillQ8Matrix(random, wb, w3_codes, w3_scales, w3_biases, m, n, group_size, w3);
        fill(random, b1, 0.3);
        fill(random, b2, 0.3);
        fill(random, b3, 0.3);
        fill(random, fw, 0.4);
        fill(random, fb, 0.25);
        for (b1, 0..) |v, i| std.mem.writeInt(u32, wb[w1_bias + i * 4 ..][0..4], @bitCast(v), .little);
        for (b2, 0..) |v, i| std.mem.writeInt(u32, wb[w2_bias + i * 4 ..][0..4], @bitCast(v), .little);
        for (b3, 0..) |v, i| std.mem.writeInt(u32, wb[w3_bias + i * 4 ..][0..4], @bitCast(v), .little);
        @memcpy(wf[f_w_off / 4 ..][0 .. m * n], fw);
        @memcpy(wf[f_b_off / 4 ..][0..m], fb);

        const XH = 0;
        const XF = Tp * n;
        const Y = XF + Tp * n;
        const Y2 = Y + Tp * m;
        const Y3 = Y2 + Tp * m;
        const arena = try ctx.alloc(Y3 + Tp * m);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);

        const x_f = try gpa.alloc(f32, T * n);
        defer gpa.free(x_f);
        fill(random, x_f, 1.0);
        const xh: [*]f16 = @ptrCast(@alignCast(mem[XH..].ptr));
        for (0 .. T * n) |i| {
            const hv: f16 = @floatCast(x_f[i]);
            xh[i] = hv;
            x_f[i] = @floatCast(hv);
            mem[XF + i] = x_f[i];
        }

        const want1 = try gpa.alloc(f32, T * 2 * m);
        defer gpa.free(want1);
        const want2 = try gpa.alloc(f32, T * m);
        defer gpa.free(want2);
        const want3 = try gpa.alloc(f32, T * m);
        defer gpa.free(want3);
        const want_f = try gpa.alloc(f32, T * m);
        defer gpa.free(want_f);
        host.linear(w1, b1, x_f, want1, T, n, 2 * m);
        host.linear(w2, b2, x_f, want2, T, n, m);
        host.linear(w3, b3, x_f, want3, T, n, m);
        host.linear(fw, fb, x_f, want_f, T, n, m);

        const TileSpec = struct { lin: [:0]const u8, swi: [:0]const u8, glu: [:0]const u8, tiles: usize };
        const specs = [_]TileSpec{
            .{ .lin = "co_linear_q8_xs_16x32_64", .swi = "co_linear_q8_xs_swiglu_16x32_64", .glu = "co_linear_q8_xs_glu_16x32_64", .tiles = gpu.q8Tiles16x32(T, m) },
            .{ .lin = "co_linear_q8_xs_16x32_32", .swi = "co_linear_q8_xs_swiglu_16x32_32", .glu = "co_linear_q8_xs_glu_16x32_32", .tiles = gpu.q8Tiles16x32(T, m) },
            .{ .lin = "co_linear_q8_hx_8x32", .swi = "co_linear_q8_swiglu_hx_8x32", .glu = "co_linear_q8_glu_hx_8x32", .tiles = gpu.q8Tiles8x32(T, m) },
        };
        const yh: [*]const f16 = @ptrCast(@alignCast(mem[Y..].ptr));
        for (specs) |sp| {
            @memset(mem[Y..][0 .. T * m], 0.25);
            try gpu.dispatch(ctx, sp.lin, &.{ wbuf, arena }, &.{
                .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
                .rows = T, .x = XH, .xs = n, .y = Y, .ys = m, .n = n, .m = m,
                .group_size = group_size, .flags = gpu.flag_bias | gpu.flag_add, .scale = 0.5,
            }, sp.tiles * 128, 128);
            try ctx.finish();
            for (0..T) |r| for (0..m) |c| {
                const exp = 0.25 + 0.5 * want1[r * 2 * m + c];
                try testing.expectApproxEqAbs(exp, mem[Y + r * m + c], 5e-3 + 1e-3 * @abs(exp));
            };

            try gpu.dispatch(ctx, sp.lin, &.{ wbuf, arena }, &.{
                .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
                .rows = T, .x = XH, .xs = n, .y = Y, .ys = m, .n = n, .m = m,
                .group_size = group_size, .flags = gpu.flag_bias | gpu.flag_half_out,
            }, sp.tiles * 128, 128);
            try ctx.finish();
            for (0..T) |r| for (0..m) |c| {
                try testing.expectApproxEqAbs(want1[r * 2 * m + c], @as(f32, yh[r * m + c]), 5e-3 + 1e-3 * @abs(want1[r * 2 * m + c]));
            };

            try gpu.dispatch(ctx, sp.swi, &.{ wbuf, arena }, &.{
                .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
                .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
                .rows = T, .x = XH, .xs = n, .y = Y, .ys = m, .n = n, .m = m,
                .group_size = group_size, .flags = gpu.flag_bias,
            }, sp.tiles * 128, 128);
            try ctx.finish();
            for (0..T) |r| for (0..m) |c| {
                const exp = host.silu(want1[r * 2 * m + c]) * want2[r * m + c];
                try testing.expectApproxEqAbs(exp, @as(f32, yh[r * m + c]), 1e-2 + 2e-3 * @abs(exp));
            };

            try gpu.dispatch(ctx, sp.glu, &.{ wbuf, arena }, &.{
                .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
                .rows = T, .x = XH, .xs = n, .y = Y, .ys = m, .n = n, .m = m,
                .group_size = group_size,
            }, sp.tiles * 128, 128);
            try ctx.finish();
            for (0..T) |r| for (0..m) |c| {
                const exp = want1[r * 2 * m + c] * host.sigmoid(want1[r * 2 * m + m + c]);
                try testing.expectApproxEqAbs(exp, @as(f32, yh[r * m + c]), 6e-3 + 2e-3 * @abs(exp));
            };
        }

        // Fused QKV xs variants
        const QkvSpec = struct { name: [:0]const u8, tiles: usize };
        const qkv_specs = [_]QkvSpec{
            .{ .name = "co_linear_q8_xs_qkv_16x32_64", .tiles = gpu.q8Tiles16x32(T, m) },
            .{ .name = "co_linear_q8_xs_qkv_16x32_32", .tiles = gpu.q8Tiles16x32(T, m) },
        };
        const y2h: [*]const f16 = @ptrCast(@alignCast(mem[Y2..].ptr));
        const y3h: [*]const f16 = @ptrCast(@alignCast(mem[Y3..].ptr));
        for (qkv_specs) |qs| {
            try gpu.dispatch(ctx, qs.name, &.{ wbuf, arena }, &.{
                .w = w1_codes, .s = w1_scales, .b = w1_biases, .bias = w1_bias,
                .w2 = w2_codes, .s2 = w2_scales, .b2 = w2_biases, .bias2 = w2_bias,
                .w3 = w3_codes, .s3 = w3_scales, .b3 = w3_biases, .bias3 = w3_bias,
                .rows = T, .x = XH, .xs = n, .y = Y, .y2 = Y2, .y3 = Y3, .ys = m, .n = n, .m = m,
                .group_size = group_size, .flags = 7,
            }, qs.tiles * 128, 128);
            try ctx.finish();
            for (0..T) |r| for (0..m) |c| {
                try testing.expectApproxEqAbs(want1[r * 2 * m + c], @as(f32, yh[r * m + c]), 5e-3 + 2e-3 * @abs(want1[r * 2 * m + c]));
                try testing.expectApproxEqAbs(want2[r * m + c], @as(f32, y2h[r * m + c]), 5e-3 + 2e-3 * @abs(want2[r * m + c]));
                try testing.expectApproxEqAbs(want3[r * m + c], @as(f32, y3h[r * m + c]), 5e-3 + 2e-3 * @abs(want3[r * m + c]));
            };
        }

        // co_linear_f32_half
        try gpu.dispatch(ctx, "co_linear_f32_half", &.{ wbuf, arena }, &.{
            .w = f_w_off, .bias = f_b_off, .rows = T, .x = XH, .xs = n, .y = Y, .ys = m,
            .n = n, .m = m, .flags = gpu.flag_bias | gpu.flag_silu,
        }, gpu.q8Tiles32x64(T, m) * 128, 128);
        try ctx.finish();
        for (0..T) |r| for (0..m) |c| {
            const exp = host.silu(want_f[r * m + c]);
            try testing.expectApproxEqAbs(exp, @as(f32, yh[r * m + c]), 5e-3 + 2e-3 * @abs(exp));
        };
    }

    // 2. co_rmsnorm_half_64 (both n=768 fast path and n=288 fallback)
    {
        const T = 37;
        for ([_]usize{ 768, 288 }) |d| {
            const wbuf = try ctx.alloc(d);
            defer wbuf.deinit();
            fill(random, wbuf.floats(), 1.2);
            const arena = try ctx.alloc(T * d * 2);
            defer arena.deinit();
            fill(random, arena.floats()[0 .. T * d], 1.5);
            const cpu_x = try gpa.dupe(f32, arena.floats()[0 .. T * d]);
            defer gpa.free(cpu_x);
            host.rmsNorm(cpu_x, d, wbuf.floats(), eps);

            try gpu.dispatch(ctx, "co_rmsnorm_half_64", &.{ wbuf, arena }, &.{
                .bias = 0, .rows = T, .x = 0, .xs = @intCast(d), .y = @intCast(T * d), .ys = @intCast(d),
                .n = @intCast(d), .eps = eps,
            }, T * 64, 64);
            try ctx.finish();
            const yh: [*]const f16 = @ptrCast(@alignCast(arena.floats()[T * d ..].ptr));
            for (0 .. T * d) |i| try testing.expectApproxEqAbs(cpu_x[i], @as(f32, yh[i]), 3e-3);
        }
    }

    // 3. co_qknorm_rope96_half, co_flash_attn_half_8k, co_dwconv_silu_half_t
    {
        const T = 37;
        const Tp = 64;
        const H = 8;
        const D = 96;
        const d = H * D; // 768
        const wbuf = try ctx.alloc(2 * D + d);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.1);
        const qn_off = 0;
        const kn_off = D * 4;
        const db_off = 2 * D * 4;

        const enc_conv_w = try ctx.alloc(d * 9);
        defer enc_conv_w.deinit();
        const dw_orig = try gpa.alloc(f32, d * 9);
        defer gpa.free(dw_orig);
        fill(random, dw_orig, 0.5);
        for (0..9) |k| for (0..d) |ch| {
            enc_conv_w.floats()[k * d + ch] = dw_orig[ch * 9 + k];
        };

        const rope_cs = try ctx.alloc(Tp * D);
        defer rope_cs.deinit();
        for (0..Tp) |p_i| for (0..D / 2) |i| {
            const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
            const a = @as(f64, @floatFromInt(p_i)) * inv;
            rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
            rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
        };

        const arena = try ctx.alloc(Tp * d * 3);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        const Q = 0;
        const Kk = (Tp * d) / 2;
        const Vv = Kk + (Tp * d) / 2;
        const O = Vv + (Tp * d) / 2;
        const DW = O + (Tp * d) / 2;
        const qh: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
        const kh: [*]f16 = @ptrCast(@alignCast(mem[Kk..].ptr));
        const vh: [*]f16 = @ptrCast(@alignCast(mem[Vv..].ptr));
        const oh: [*]const f16 = @ptrCast(@alignCast(mem[O..].ptr));
        const dwh: [*]const f16 = @ptrCast(@alignCast(mem[DW..].ptr));

        const cpu_q = try gpa.alloc(f32, T * d);
        defer gpa.free(cpu_q);
        const cpu_k = try gpa.alloc(f32, T * d);
        defer gpa.free(cpu_k);
        const cpu_v = try gpa.alloc(f32, T * d);
        defer gpa.free(cpu_v);
        fill(random, cpu_q, 1.3);
        fill(random, cpu_k, 1.3);
        fill(random, cpu_v, 1.3);
        for (0 .. T * d) |i| {
            qh[i] = @floatCast(cpu_q[i]);
            kh[i] = @floatCast(cpu_k[i]);
            vh[i] = @floatCast(cpu_v[i]);
            cpu_q[i] = @floatCast(qh[i]);
            cpu_k[i] = @floatCast(kh[i]);
            cpu_v[i] = @floatCast(vh[i]);
        }

        const h_tiles = (2 * H + 3) / 4;
        try gpu.dispatch(ctx, "co_qknorm_rope96_half", &.{ wbuf, arena, rope_cs }, &.{
            .bias = qn_off, .w = kn_off, .rows = T, .x = Q, .xs = d, .z = Kk, .zs = d,
            .heads = H, .dim = D, .pos = 0, .eps = eps,
        }, T * h_tiles * 128, 128);

        const scale = 1.0 / @sqrt(@as(f32, D));
        try gpu.dispatch(ctx, "co_flash_attn_half_8k", &.{arena}, &.{
            .rows = T, .x = Q, .xs = d, .z = Kk, .zs = d, .v = Vv, .vs = d, .y = O, .ys = d,
            .heads = H, .dim = D, .scale = scale,
        }, H * ((T + 31) / 32) * 128, 128);

        try gpu.dispatch(ctx, "co_dwconv_silu_half_t", &.{ enc_conv_w, wbuf, arena }, &.{
            .w = 0, .bias = db_off, .rows = T, .x = Vv, .xs = d, .y = DW, .ys = d, .n = d, .m = 9,
        }, ((T + 3) / 4) * ((d + 255) / 256) * 256, 256);
        try ctx.finish();

        host.rmsNorm(cpu_q, D, wbuf.floats()[0..D], eps);
        host.rmsNorm(cpu_k, D, wbuf.floats()[D..][0..D], eps);
        for (0..T) |t| {
            host.ropeHalfSplit(cpu_q[t * d ..][0..d], H, D, t, theta);
            host.ropeHalfSplit(cpu_k[t * d ..][0..d], H, D, t, theta);
        }
        for (0 .. T * d) |i| {
            try testing.expectApproxEqAbs(cpu_q[i], @as(f32, qh[i]), 3e-3);
            try testing.expectApproxEqAbs(cpu_k[i], @as(f32, kh[i]), 3e-3);
        }
        var scores: [T]f32 = undefined;
        for (0..H) |h| for (0..T) |i| {
            var top: f32 = -std.math.inf(f32);
            for (0..T) |j| {
                scores[j] = host.dot(cpu_q[i * d + h * D ..][0..D], cpu_k[j * d + h * D ..][0..D]) * scale;
                top = @max(top, scores[j]);
            }
            var sum_e: f32 = 0;
            for (&scores) |*s| { s.* = @exp(s.* - top); sum_e += s.*; }
            for (0..D) |e| {
                var acc: f32 = 0;
                for (0..T) |j| acc += (scores[j] / sum_e) * cpu_v[j * d + h * D + e];
                try testing.expectApproxEqAbs(acc, @as(f32, oh[i * d + h * D + e]), 4e-3);
            }
        };
        for (0..T) |t| for (0..d) |c| {
            var acc: f32 = wbuf.floats()[db_off / 4 + c];
            for (0..9) |k| {
                const sr = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 4;
                if (sr >= 0 and sr < T) acc += dw_orig[c * 9 + k] * cpu_v[@as(usize, @intCast(sr)) * d + c];
            }
            try testing.expectApproxEqAbs(host.silu(acc), @as(f32, dwh[t * d + c]), 4e-3);
        };
    }

    // 4. co_sub_conv0_half, co_sub_dw_half, co_flatten_half
    {
        const T0 = 25;
        const F0 = 128;
        const C = 256;
        const T1 = (T0 - 1) / 2 + 1;
        const F1 = (F0 - 1) / 2 + 1;
        const T2 = (T1 - 1) / 2 + 1;
        const F2 = (F1 - 1) / 2 + 1;
        const T3 = (T2 - 1) / 2 + 1;
        const F3 = (F2 - 1) / 2 + 1;
        const w_words = C * 9;
        const conv_w = try ctx.alloc(w_words * 2);
        defer conv_w.deinit();
        const wbuf = try ctx.alloc(C * 2);
        defer wbuf.deinit();
        const w0_orig = try gpa.alloc(f32, w_words);
        defer gpa.free(w0_orig);
        const w1_orig = try gpa.alloc(f32, w_words);
        defer gpa.free(w1_orig);
        fill(random, w0_orig, 0.35);
        fill(random, w1_orig, 0.35);
        fill(random, wbuf.floats(), 0.2);
        for (0..9) |k| for (0..C) |ch| {
            conv_w.floats()[k * C + ch] = w0_orig[ch * 9 + k];
            conv_w.floats()[w_words + k * C + ch] = w1_orig[ch * 9 + k];
        };

        const mel_off: usize = 0;
        const stats_off = (T0 * F0 + 3) & ~@as(usize, 3);
        const a0_off = (stats_off + F0 * 2 + 3) & ~@as(usize, 3);
        const a1_off = (a0_off + (T1 * F1 * C + 1) / 2 + 3) & ~@as(usize, 3);
        const a4_off = (a1_off + (T2 * F2 * C + 1) / 2 + 3) & ~@as(usize, 3);
        const flat_off = (a4_off + (T3 * F3 * C + 1) / 2 + 3) & ~@as(usize, 3);
        const arena = try ctx.alloc(flat_off + (T3 * C * F3 + 1) / 2);
        defer arena.deinit();
        const mem = arena.floats();
        fill(random, mem[mel_off..][0 .. T0 * F0], 1.2);
        for (0..F0) |b| {
            mem[stats_off + b * 2] = (random.float(f32) - 0.5) * 0.3;
            mem[stats_off + b * 2 + 1] = 0.8 + random.float(f32) * 0.4;
        }
        try gpu.dispatch(ctx, "co_sub_conv0_half", &.{ conv_w, wbuf, arena }, &.{
            .w = 0, .bias = 0, .rows = T1, .n = F1, .m = C,
            .x = mel_off, .z = stats_off, .zs = T0, .vs = F0, .y = a0_off, .flags = gpu.flag_mel_norm,
        }, T1 * ((F1 + 3) / 4) * 256, 256);
        try gpu.dispatch(ctx, "co_sub_dw_half", &.{ conv_w, wbuf, arena }, &.{
            .w = w_words * 4, .bias = C * 4, .rows = T2, .n = F2, .m = C,
            .x = a0_off, .zs = T1, .vs = F1, .y = a1_off,
        }, T2 * ((F2 + 3) / 4) * 256, 256);

        const a4_h: [*]f16 = @ptrCast(@alignCast(mem[a4_off..].ptr));
        for (0 .. T3 * F3 * C) |i| a4_h[i] = @floatCast(@as(f32, @floatFromInt(i % 97)) * 0.125);
        try gpu.dispatch(ctx, "co_flatten_half", &.{ wbuf, arena }, &.{
            .rows = T3, .n = F3, .m = C, .x = a4_off, .y = flat_off, .ys = C * F3,
        }, T3 * 256, 256);
        try ctx.finish();

        const b0 = wbuf.floats()[0..C];
        const b1 = wbuf.floats()[C .. 2 * C];
        const a0_h: [*]const f16 = @ptrCast(@alignCast(mem[a0_off..].ptr));
        const a1_h: [*]const f16 = @ptrCast(@alignCast(mem[a1_off..].ptr));
        const flat_h: [*]const f16 = @ptrCast(@alignCast(mem[flat_off..].ptr));
        const cpu_a0 = try gpa.alloc(f32, T1 * F1 * C);
        defer gpa.free(cpu_a0);
        for (0..T1) |t| for (0..F1) |f| for (0..C) |ch| {
            var sum = b0[ch];
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > T0 or sf < 1 or sf > F0) continue;
                const raw = mem[mel_off + (st - 1) * F0 + (sf - 1)];
                const norm = (raw - mem[stats_off + (sf - 1) * 2]) * mem[stats_off + (sf - 1) * 2 + 1];
                sum += w0_orig[ch * 9 + kh * 3 + kw] * norm;
            };
            const val = host.silu(sum);
            cpu_a0[(t * F1 + f) * C + ch] = val;
            try testing.expectApproxEqAbs(val, @as(f32, a0_h[(t * F1 + f) * C + ch]), 3e-3);
        };
        for (0..T2) |t| for (0..F2) |f| for (0..C) |ch| {
            var sum = b1[ch];
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > T1 or sf < 1 or sf > F1) continue;
                sum += w1_orig[ch * 9 + kh * 3 + kw] * cpu_a0[((st - 1) * F1 + (sf - 1)) * C + ch];
            };
            try testing.expectApproxEqAbs(sum, @as(f32, a1_h[(t * F2 + f) * C + ch]), 6e-3);
        };
        for (0..T3) |t| for (0..F3) |f| for (0..C) |ch| {
            try testing.expectEqual(a4_h[(t * F3 + f) * C + ch], flat_h[t * C * F3 + ch * F3 + f]);
        };
    }
}

test "Stage 4C half-IO decoder GEMVs, LM head, self/cross attn, and batch prompt kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(443);
    const random = prng.random();
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;

    // 1. M=1 and M=3 half-IO GEMVs (norm_h, qkv_norm_h, swiglu_norm_h, h2f_add, lm_head_argmax_fast, batch_h)
    {
        const n = 1024; // exercises both uint4 Q8 fast path and TG-cached LM head
        const m_q = 64;
        const m_k = 32;
        const m_v = 32;
        const m_ff = 64;
        const V = 96;
        const M_b = 3;
        const group_size = 64;
        const groups = n / group_size;

        const q_off = 0;
        const q_sc = q_off + V * n;
        const q_bi = q_sc + V * groups * 2;
        const u_off = (q_bi + V * groups * 2 + 15) & ~@as(usize, 15);
        const u_sc = u_off + m_ff * n;
        const u_bi = u_sc + m_ff * groups * 2;
        const nw_off = (u_bi + m_ff * groups * 2 + 15) & ~@as(usize, 15);
        const wbuf = try ctx.alloc((nw_off + n * 4 + 3) / 4);
        defer wbuf.deinit();
        const wb = bytesOf(wbuf);
        const w_main = try gpa.alloc(f32, V * n);
        defer gpa.free(w_main);
        const w_up = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(w_up);
        const nw = try gpa.alloc(f32, n);
        defer gpa.free(nw);
        fillQ8Matrix(random, wb, q_off, q_sc, q_bi, V, n, group_size, w_main);
        fillQ8Matrix(random, wb, u_off, u_sc, u_bi, m_ff, n, group_size, w_up);
        fill(random, nw, 1.1);
        @memcpy(wbuf.floats()[nw_off / 4 ..][0..n], nw);

        const X = 0;
        const Y_OUT = X + M_b * n;
        const YQ = (Y_OUT + M_b * m_q + 3) & ~@as(usize, 3);
        const YK = (YQ + (M_b * m_q + 1) / 2 + 3) & ~@as(usize, 3);
        const YV = (YK + (M_b * m_k + 1) / 2 + 3) & ~@as(usize, 3);
        const YN = (YV + (M_b * m_v + 1) / 2 + 3) & ~@as(usize, 3);
        const YS = (YN + (M_b * m_q + 1) / 2 + 3) & ~@as(usize, 3);
        const LP = (YS + (M_b * m_ff + 1) / 2 + 3) & ~@as(usize, 3);
        const arena = try ctx.alloc(LP + ((V + 7) / 8) * 2 + 4);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        fill(random, mem[X..][0 .. M_b * n], 1.2);

        const xn = try gpa.dupe(f32, mem[X..][0 .. M_b * n]);
        defer gpa.free(xn);
        host.rmsNorm(xn, n, nw, eps);

        for ([_][5][:0]const u8{
            .{ "co_dec_qkv_norm_h_q8", "co_gemv_q8_norm_h_2r", "co_gemv_q8_swiglu_norm_h_8sg_1r", "co_gemv_q8_h2f_add_2r", "co_dec_lm_head_argmax_2r_tg_q8" },
        }) |kset| {
            const tol: f32 = 1.5e-2;
            const qkv_sgs = (m_q + 1) / 2 + ((m_k + 1) / 2) + ((m_v + 1) / 2);
            try gpu.dispatch(ctx, kset[0], &.{ wbuf, arena }, &.{
                .w = q_off, .s = q_sc, .b = q_bi,
                .w2 = q_off, .s2 = q_sc, .b2 = q_bi,
                .w3 = q_off, .s3 = q_sc, .b3 = q_bi,
                .bias = nw_off, .x = X, .y = YQ, .y2 = YK, .y3 = YV,
                .n = n, .m = m_q, .m2 = m_k, .m3 = m_v, .group_size = group_size, .eps = eps,
            }, ((qkv_sgs + 3) / 4) * 128, 128);

            try gpu.dispatch(ctx, kset[1], &.{ wbuf, arena }, &.{
                .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
                .x = X, .y = YN, .n = n, .m = m_q, .group_size = group_size, .eps = eps,
            }, ((m_q + 7) / 8) * 128, 128);

            try gpu.dispatch(ctx, kset[2], &.{ wbuf, arena }, &.{
                .w = q_off, .s = q_sc, .b = q_bi,
                .w2 = u_off, .s2 = u_sc, .b2 = u_bi,
                .bias = nw_off, .x = X, .y = YS, .n = n, .m = m_ff, .group_size = group_size, .eps = eps,
            }, ((m_ff + 7) / 8) * 256, 256);
            try ctx.finish();

            const yqh: [*]const f16 = @ptrCast(@alignCast(mem[YQ..].ptr));
            const ykh: [*]const f16 = @ptrCast(@alignCast(mem[YK..].ptr));
            const yvh: [*]const f16 = @ptrCast(@alignCast(mem[YV..].ptr));
            const ynh: [*]const f16 = @ptrCast(@alignCast(mem[YN..].ptr));
            const ysh: [*]const f16 = @ptrCast(@alignCast(mem[YS..].ptr));
            for (0..m_q) |r| {
                const want = host.dot(w_main[r * n ..][0..n], xn[0..n]);
                try testing.expectApproxEqAbs(want, @as(f32, yqh[r]), tol + 2e-3 * @abs(want));
                try testing.expectApproxEqAbs(want, @as(f32, ynh[r]), tol + 2e-3 * @abs(want));
            }
            for (0..m_k) |r| try testing.expectApproxEqAbs(host.dot(w_main[r * n ..][0..n], xn[0..n]), @as(f32, ykh[r]), tol + 2e-3 * @abs(ykh[r]));
            for (0..m_v) |r| try testing.expectApproxEqAbs(host.dot(w_main[r * n ..][0..n], xn[0..n]), @as(f32, yvh[r]), tol + 2e-3 * @abs(yvh[r]));
            for (0..m_ff) |r| {
                const g = host.dot(w_main[r * n ..][0..n], xn[0..n]);
                const u = host.dot(w_up[r * n ..][0..n], xn[0..n]);
                const want_sw = host.silu(g) * u;
                try testing.expectApproxEqAbs(want_sw, @as(f32, ysh[r]), 4e-2 + 3e-3 * @abs(want_sw));
            }

            // Test h2f_add reading half X[0..n] (borrow mem[YQ..]) -> Y_OUT with CO_ADD
            const hx_ptr: [*]f16 = @ptrCast(@alignCast(mem[YQ..].ptr));
            for (0..n) |i| hx_ptr[i] = @floatCast(xn[i]);
            for (0..m_q) |r| mem[Y_OUT + r] = 0.25;
            try gpu.dispatch(ctx, kset[3], &.{ wbuf, arena }, &.{
                .w = q_off, .s = q_sc, .b = q_bi,
                .x = YQ, .y = Y_OUT, .n = n, .m = m_q, .group_size = group_size, .flags = gpu.flag_add,
            }, ((m_q + 1) / 2) * 32, 32);

            // LM head fast argmax
            var best_v: f32 = -std.math.inf(f32);
            var best_idx: u32 = 0;
            for (0..V) |vi| {
                const d_v = host.dot(w_main[vi * n ..][0..n], xn[0..n]);
                if (d_v > best_v) {
                    best_v = d_v;
                    best_idx = @intCast(vi);
                }
            }
            const num_pairs: u32 = (V + 15) / 16;
            try gpu.dispatch(ctx, kset[4], &.{ wbuf, arena }, &.{
                .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
                .x = X, .y = LP, .n = n, .m = V, .group_size = group_size, .eps = eps,
            }, num_pairs * 256, 256);
            try ctx.finish();

            for (0..m_q) |r| {
                const want = 0.25 + host.dot(w_main[r * n ..][0..n], xn[0..n]);
                try testing.expectApproxEqAbs(want, mem[Y_OUT + r], tol + 2e-3 * @abs(want));
            }
            const lp_u32: [*]const u32 = @ptrCast(mem[LP..].ptr);
            var best_pair_v = mem[LP];
            var best_pair_i = lp_u32[1];
            for (1..num_pairs) |pi| {
                if (mem[LP + pi * 2] > best_pair_v) {
                    best_pair_v = mem[LP + pi * 2];
                    best_pair_i = lp_u32[pi * 2 + 1];
                }
            }
            try testing.expectEqual(best_idx, best_pair_i);
        }

        // Batched M=3 half-IO kernels
        try gpu.dispatch(ctx, "co_dec_qkv_norm_batch_h_q8", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = q_off, .s2 = q_sc, .b2 = q_bi,
            .w3 = q_off, .s3 = q_sc, .b3 = q_bi,
            .bias = nw_off, .rows = M_b, .x = X, .y = YQ, .y2 = YK, .y3 = YV,
            .n = n, .m = m_q, .m2 = m_k, .m3 = m_v, .group_size = group_size, .eps = eps,
        }, (m_q + m_k + m_v) * 32, 128);
        try gpu.dispatch(ctx, "co_gemv_q8_batch_h", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi, .bias = nw_off,
            .rows = M_b, .x = X, .y = YN, .n = n, .m = m_q, .group_size = group_size, .eps = eps,
            .flags = gpu.flag_norm | gpu.flag_half_out,
        }, m_q * 32, 128);
        try gpu.dispatch(ctx, "co_gemv_q8_swiglu_norm_batch_h", &.{ wbuf, arena }, &.{
            .w = q_off, .s = q_sc, .b = q_bi,
            .w2 = u_off, .s2 = u_sc, .b2 = u_bi,
            .bias = nw_off, .rows = M_b, .x = X, .y = YS, .n = n, .m = m_ff, .group_size = group_size, .eps = eps,
        }, m_ff * 32, 128);
        try ctx.finish();

        const yqh: [*]const f16 = @ptrCast(@alignCast(mem[YQ..].ptr));
        const ynh: [*]const f16 = @ptrCast(@alignCast(mem[YN..].ptr));
        const ysh: [*]const f16 = @ptrCast(@alignCast(mem[YS..].ptr));
        for (0..M_b) |row| {
            const xr = xn[row * n ..][0..n];
            for (0..m_q) |r| {
                const want = host.dot(w_main[r * n ..][0..n], xr);
                try testing.expectApproxEqAbs(want, @as(f32, yqh[row * m_q + r]), 1.5e-2 + 2e-3 * @abs(want));
                try testing.expectApproxEqAbs(want, @as(f32, ynh[row * m_q + r]), 1.5e-2 + 2e-3 * @abs(want));
            }
            for (0..m_ff) |r| {
                const g = host.dot(w_main[r * n ..][0..n], xr);
                const u = host.dot(w_up[r * n ..][0..n], xr);
                const want_sw = host.silu(g) * u;
                try testing.expectApproxEqAbs(want_sw, @as(f32, ysh[row * m_ff + r]), 2e-2 + 3e-3 * @abs(want_sw));
            }
        }
    }

    // 2. Half-IO self-attn (batch + single step indirect) and cross-attn
    {
        const H = 8;
        const Hkv = 4;
        const D = 128;
        const dh = H * D;
        const kv_w = Hkv * D;
        const max_steps = 16;
        const enc_T = 17;
        const enc_Tp = 32;
        const M_p = 3;

        const wbuf = try ctx.alloc(D * 4);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.1);
        const qn_at = 0;
        const kn_at = D * 4;
        const cqn_at = 2 * D * 4;
        const ckn_at = 3 * D * 4;

        const rope_cs = try ctx.alloc(max_steps * D);
        defer rope_cs.deinit();
        for (0..max_steps) |p_i| for (0..D / 2) |i| {
            const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
            const a = @as(f64, @floatFromInt(p_i)) * inv;
            rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
            rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
        };

        const tmp_ck = 0;
        const tmp_cv = tmp_ck + enc_Tp * dh;
        const cross_k = tmp_cv + enc_Tp * dh;
        const cross_v = cross_k + (enc_Tp * dh) / 2;
        const self_k = cross_v + (enc_Tp * dh) / 2;
        const self_v = self_k + (max_steps * kv_w) / 2;
        const Q = (self_v + (max_steps * kv_w) / 2 + 3) & ~@as(usize, 3);
        const K = (Q + (M_p * dh + 1) / 2 + 3) & ~@as(usize, 3);
        const Vb = (K + (M_p * kv_w + 1) / 2 + 3) & ~@as(usize, 3);
        const ATT_S = (Vb + (M_p * kv_w + 1) / 2 + 3) & ~@as(usize, 3);
        const ATT_C = (ATT_S + (M_p * dh + 1) / 2 + 3) & ~@as(usize, 3);
        const arena = try ctx.alloc(ATT_C + (M_p * dh + 1) / 2 + 4);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);

        fill(random, mem[tmp_ck..][0 .. enc_T * dh], 1.0);
        fill(random, mem[tmp_cv..][0 .. enc_T * dh], 1.0);
        const q_h: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
        const k_h: [*]f16 = @ptrCast(@alignCast(mem[K..].ptr));
        const v_h: [*]f16 = @ptrCast(@alignCast(mem[Vb..].ptr));
        const cpu_q = try gpa.alloc(f32, M_p * dh);
        defer gpa.free(cpu_q);
        const cpu_k = try gpa.alloc(f32, M_p * kv_w);
        defer gpa.free(cpu_k);
        const cpu_v = try gpa.alloc(f32, M_p * kv_w);
        defer gpa.free(cpu_v);
        for (0 .. M_p * dh) |i| {
            const val: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            q_h[i] = val;
            cpu_q[i] = @floatCast(val);
        }
        for (0 .. M_p * kv_w) |i| {
            const kv_val: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            k_h[i] = kv_val;
            cpu_k[i] = @floatCast(kv_val);
            const vv_val: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            v_h[i] = vv_val;
            cpu_v[i] = @floatCast(vv_val);
        }

        const cpu_ck = try gpa.dupe(f32, mem[tmp_ck..][0 .. enc_T * dh]);
        defer gpa.free(cpu_ck);
        const cpu_cv = try gpa.dupe(f32, mem[tmp_cv..][0 .. enc_T * dh]);
        defer gpa.free(cpu_cv);
        const scale = 1.0 / @sqrt(@as(f32, D));

        try gpu.dispatch(ctx, "co_cross_kv_norm_transpose", &.{ wbuf, arena }, &.{
            .bias = ckn_at, .rows = enc_T, .x = tmp_ck, .xs = dh, .z = tmp_cv, .zs = dh,
            .y = cross_k, .v = cross_v, .ys = enc_Tp, .heads = H, .dim = D, .eps = eps,
        }, enc_T * H * 32, H * 32);

        try gpu.dispatch(ctx, "co_dec_cross_attn_h", &.{ wbuf, arena }, &.{
            .bias = cqn_at, .rows = enc_T, .x = Q, .xs = dh,
            .z = cross_k, .zs = enc_Tp, .v = cross_v, .vs = enc_Tp,
            .y = ATT_C, .ys = dh, .heads = H, .dim = D, .scale = scale, .eps = eps, .flags = gpu.flag_bias,
        }, M_p * H * 512, 512);

        try gpu.dispatch(ctx, "co_dec_kv_prep_batch_h", &.{ wbuf, arena, rope_cs }, &.{
            .bias = qn_at, .w = kn_at, .rows = M_p,
            .x = Q, .xs = dh, .z = K, .zs = kv_w, .v = Vb, .vs = kv_w,
            .w2 = self_k, .s2 = self_v, .ys = max_steps,
            .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .eps = eps,
        }, M_p * (H + Hkv) * 32, 32);

        try gpu.dispatch(ctx, "co_dec_self_attn_batch_h", &.{ wbuf, arena }, &.{
            .rows = M_p, .x = Q, .xs = dh,
            .z = self_k, .zs = max_steps, .v = self_v, .vs = max_steps,
            .y = ATT_S, .ys = dh, .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .scale = scale,
        }, M_p * H * 128, 128);
        try ctx.finish();

        host.rmsNorm(cpu_ck, D, wbuf.floats()[3 * D ..][0..D], eps);
        const cpu_cq = try gpa.dupe(f32, cpu_q);
        defer gpa.free(cpu_cq);
        host.rmsNorm(cpu_cq, D, wbuf.floats()[2 * D ..][0..D], eps);
        const att_ch: [*]const f16 = @ptrCast(@alignCast(mem[ATT_C..].ptr));
        var sc_c: [enc_T]f32 = undefined;
        for (0..M_p) |r| for (0..H) |h| {
            var top: f32 = -std.math.inf(f32);
            for (0..enc_T) |s| {
                sc_c[s] = host.dot(cpu_cq[r * dh + h * D ..][0..D], cpu_ck[s * dh + h * D ..][0..D]) * scale;
                top = @max(top, sc_c[s]);
            }
            var sum_e: f32 = 0;
            for (&sc_c) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..enc_T) |s| acc += (sc_c[s] / sum_e) * cpu_cv[s * dh + h * D + di];
                try testing.expectApproxEqAbs(acc, @as(f32, att_ch[r * dh + h * D + di]), 2e-3);
            }
        };

        host.rmsNorm(cpu_q, D, wbuf.floats()[0..D], eps);
        host.rmsNorm(cpu_k, D, wbuf.floats()[D..][0..D], eps);
        for (0..M_p) |r| {
            host.ropeHalfSplit(cpu_q[r * dh ..][0..dh], H, D, r, theta);
            host.ropeHalfSplit(cpu_k[r * kv_w ..][0..kv_w], Hkv, D, r, theta);
        }
        const att_sh: [*]const f16 = @ptrCast(@alignCast(mem[ATT_S..].ptr));
        var sc_s: [M_p + 1]f32 = undefined;
        for (0..M_p) |r| for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..r + 1) |s| {
                sc_s[s] = host.dot(cpu_q[r * dh + h * D ..][0..D], cpu_k[s * kv_w + kvh * D ..][0..D]) * scale;
                top = @max(top, sc_s[s]);
            }
            var sum_e: f32 = 0;
            for (sc_s[0 .. r + 1]) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..r + 1) |s| acc += (sc_s[s] / sum_e) * cpu_v[s * kv_w + kvh * D + di];
                try testing.expectApproxEqAbs(acc, @as(f32, att_sh[r * dh + h * D + di]), 2e-3);
            }
        };

        // Single-step co_dec_self_attn_one_h at pos = M_p
        const q_step = try gpa.alloc(f32, dh);
        defer gpa.free(q_step);
        const k_step = try gpa.alloc(f32, kv_w);
        defer gpa.free(k_step);
        const v_step = try gpa.alloc(f32, kv_w);
        defer gpa.free(v_step);
        for (0..dh) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            q_h[i] = hv;
            q_step[i] = @floatCast(hv);
        }
        for (0..kv_w) |i| {
            const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            k_h[i] = hk;
            k_step[i] = @floatCast(hk);
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.5);
            v_h[i] = hv;
            v_step[i] = @floatCast(hv);
        }
        const ctrl_pos_buf = try ctx.alloc(4);
        defer ctrl_pos_buf.deinit();
        @as([*]u32, @ptrCast(ctrl_pos_buf.floats().ptr))[0] = M_p;
        try gpu.dispatch(ctx, "co_dec_self_attn_one_h", &.{ wbuf, arena, rope_cs, ctrl_pos_buf }, &.{
            .bias = qn_at, .w = kn_at, .x = Q, .z = K, .v = Vb,
            .w2 = self_k, .s2 = self_v, .y = ATT_S, .ys = max_steps,
            .heads = H, .kv_heads = Hkv, .dim = D, .pos = 0, .scale = scale, .eps = eps,
            .flags = gpu.flag_indirect_tok,
        }, H * 256, 256);
        try ctx.finish();

        host.rmsNorm(q_step, D, wbuf.floats()[0..D], eps);
        host.rmsNorm(k_step, D, wbuf.floats()[D..][0..D], eps);
        host.ropeHalfSplit(q_step, H, D, M_p, theta);
        host.ropeHalfSplit(k_step, Hkv, D, M_p, theta);
        for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..M_p + 1) |s| {
                const kh = if (s < M_p) cpu_k[s * kv_w + kvh * D ..][0..D] else k_step[kvh * D ..][0..D];
                sc_s[s] = host.dot(q_step[h * D ..][0..D], kh) * scale;
                top = @max(top, sc_s[s]);
            }
            var sum_e: f32 = 0;
            for (sc_s[0 .. M_p + 1]) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..M_p + 1) |s| {
                    const vh = if (s < M_p) cpu_v[s * kv_w + kvh * D + di] else v_step[kvh * D + di];
                    acc += (sc_s[s] / sum_e) * vh;
                }
                try testing.expectApproxEqAbs(acc, @as(f32, att_sh[h * D + di]), 2e-3);
            }
        }
    }
}

test "co_zero_words and co_mel_frames_ext private arena match host" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const gpa = testing.allocator;

    // 1. Verify co_zero_words zeroes exact [x, x + n) leaving neighbor sentinel words untouched.
    {
        const words: usize = 600;
        const zero_off: usize = 19;
        const zero_len: usize = 517;
        const sh = try ctx.alloc(words);
        defer sh.deinit();
        const priv = try ctx.allocPrivate(words);
        defer priv.deinit();
        for (sh.structs(u32), 0..) |*w, i| w.* = 0xA5000000 | @as(u32, @intCast(i));
        try ctx.blitCopy(sh, 0, priv, 0, words * 4);
        try gpu.dispatch(ctx, "co_zero_words", &.{priv}, &.{
            .x = @intCast(zero_off),
            .n = @intCast(zero_len),
        }, ((zero_len + 255) / 256) * 256, 256);
        try ctx.blitCopy(priv, 0, sh, 0, words * 4);
        try ctx.finish();
        for (sh.structs(u32), 0..) |got, i| {
            const want: u32 = if (i >= zero_off and i < zero_off + zero_len) 0 else (0xA5000000 | @as(u32, @intCast(i)));
            try testing.expectEqual(want, got);
        }
    }

    // 2. Verify co_mel_frames_ext + co_mel_stats into private arena matches CPU frontend.
    {
        var c = try config.Config.parse(gpa, config.test_json);
        defer c.deinit();
        var fe = try mel_mod.Frontend.init(gpa, &c);
        defer fe.deinit();
        try fe.initGpu(ctx);

        const pcm_len = 160 * 37 + 75;
        const frames = fe.frames(pcm_len);
        const pcm = try gpa.alloc(f32, pcm_len);
        defer gpa.free(pcm);
        for (pcm, 0..) |*s, i| {
            const t = @as(f64, @floatFromInt(i)) / 16000.0;
            s.* = @floatCast(0.25 * @sin(2.0 * std.math.pi * 440.0 * t) + 0.1 * @cos(2.0 * std.math.pi * 1100.0 * t));
        }

        const want_mel = try fe.compute(gpa, pcm);
        defer gpa.free(want_mel);

        const audio_buf = try ctx.alloc(pcm_len);
        defer audio_buf.deinit();
        @memcpy(audio_buf.floats(), pcm);

        const mel_words = frames * c.mels;
        const stats_off = (mel_words + 1) & ~@as(usize, 1);
        const total_words = stats_off + c.mels * 2;
        const priv = try ctx.allocPrivate(total_words);
        defer priv.deinit();
        const out_sh = try ctx.alloc(total_words);
        defer out_sh.deinit();

        try fe.dispatchGpuExt(ctx, priv, audio_buf, pcm_len, frames, 0, stats_off);
        try ctx.blitCopy(priv, 0, out_sh, 0, total_words * 4);
        try ctx.finish();

        const gpu_mel = out_sh.floats()[0..mel_words];
        const gpu_stats = out_sh.floats()[stats_off..][0 .. c.mels * 2];
        for (0..frames) |t| {
            for (0..c.mels) |b| {
                const got = (gpu_mel[t * c.mels + b] - gpu_stats[b * 2]) * gpu_stats[b * 2 + 1];
                try testing.expectApproxEqAbs(want_mel[t * c.mels + b], got, 5e-4);
            }
        }
    }
}

test "Stage 5D split-K cross/self attention and fused reduce output projection match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(540);
    const random = prng.random();

    const H: usize = 8;
    const Hkv: usize = 4;
    const D: usize = 128;
    const dh: usize = H * D;
    const kv_w: usize = Hkv * D;
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const group_size: usize = 64;
    const groups = dh / group_size;
    const out_rows: usize = dh;

    // Weight buffer: Q8 projection matrix + qn/kn/cqn RMSNorm weights
    const w_off: usize = 0;
    const s_off: usize = out_rows * dh;
    const b_off: usize = s_off + out_rows * groups * 2;
    const qn_off: usize = (b_off + out_rows * groups * 2 + 15) & ~@as(usize, 15);
    const kn_off: usize = qn_off + D * 4;
    const cqn_off: usize = kn_off + D * 4;
    const wbuf = try ctx.alloc((cqn_off + D * 4 + 3) / 4);
    defer wbuf.deinit();

    const w_mat = try gpa.alloc(f32, out_rows * dh);
    defer gpa.free(w_mat);
    fillQ8Matrix(random, bytesOf(wbuf), w_off, s_off, b_off, out_rows, dh, group_size, w_mat);
    fill(random, wbuf.floats()[qn_off / 4 ..][0..D], 1.1);
    fill(random, wbuf.floats()[kn_off / 4 ..][0..D], 1.1);
    fill(random, wbuf.floats()[cqn_off / 4 ..][0..D], 1.1);

    const max_steps: usize = 80;
    const rope_cs = try ctx.alloc(max_steps * D);
    defer rope_cs.deinit();
    for (0..max_steps) |p_i| {
        const fpos: f64 = @floatFromInt(p_i);
        for (0..D / 2) |i| {
            const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
            const a = fpos * inv;
            rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
            rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
        }
    }

    // 1. Cross-attention split4 (enc_rows=3, 63) and split8 (enc_rows=375) + fused reduce GEMV
    for ([_]struct { enc_rows: usize, splits: usize, ca_k: [:0]const u8, red_k: [:0]const u8 }{
        .{ .enc_rows = 3, .splits = 4, .ca_k = "co_dec_cross_attn_split4_h", .red_k = "co_gemv_q8_reduce4_h2f_add" },
        .{ .enc_rows = 63, .splits = 4, .ca_k = "co_dec_cross_attn_split4_h", .red_k = "co_gemv_q8_reduce4_h2f_add" },
        .{ .enc_rows = 375, .splits = 8, .ca_k = "co_dec_cross_attn_split8_h", .red_k = "co_gemv_q8_reduce8_h2f_add" },
    }) |tc| {
        const enc_T = tc.enc_rows;
        const Q = 0;
        const CROSS_K = (Q + (dh + 1) / 2 + 3) & ~@as(usize, 3);
        const CROSS_V = CROSS_K + (H * enc_T * D + 1) / 2;
        const SPLIT_O = (CROSS_V + (H * enc_T * D + 1) / 2 + 3) & ~@as(usize, 3);
        const SPLIT_ML = SPLIT_O + (H * tc.splits * D + 1) / 2;
        const X = SPLIT_ML + H * tc.splits * 2;
        const total = X + out_rows;
        const arena = try ctx.alloc(total);
        defer arena.deinit();
        const mem = arena.floats();

        const cpu_q = try gpa.alloc(f32, dh);
        defer gpa.free(cpu_q);
        const cpu_ck = try gpa.alloc(f32, H * enc_T * D);
        defer gpa.free(cpu_ck);
        const cpu_cv = try gpa.alloc(f32, H * enc_T * D);
        defer gpa.free(cpu_cv);
        const q_h: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
        for (0..dh) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            q_h[i] = hv;
            cpu_q[i] = @floatCast(hv);
        }
        const ck_h: [*]f16 = @ptrCast(@alignCast(mem[CROSS_K..].ptr));
        const cv_h: [*]f16 = @ptrCast(@alignCast(mem[CROSS_V..].ptr));
        for (0..H * enc_T * D) |i| {
            const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            ck_h[i] = hk;
            cv_h[i] = hv;
            cpu_ck[i] = @floatCast(hk);
            cpu_cv[i] = @floatCast(hv);
        }
        const x_init = try gpa.alloc(f32, out_rows);
        defer gpa.free(x_init);
        fill(random, x_init, 0.5);
        @memcpy(mem[X..][0..out_rows], x_init);

        try gpu.dispatch(ctx, tc.ca_k, &.{ wbuf, arena }, &.{
            .bias = cqn_off, .rows = @intCast(enc_T), .x = Q, .xs = dh,
            .z = @intCast(CROSS_K), .zs = @intCast(enc_T),
            .v = @intCast(CROSS_V), .vs = @intCast(enc_T),
            .y = @intCast(SPLIT_O), .y2 = @intCast(SPLIT_ML),
            .heads = H, .dim = D, .scale = scale, .eps = eps, .flags = gpu.flag_bias,
        }, H * tc.splits * 128, 128);

        try gpu.dispatch(ctx, tc.red_k, &.{ wbuf, arena }, &.{
            .w = w_off, .s = s_off, .b = b_off,
            .x = @intCast(SPLIT_O), .z = @intCast(SPLIT_ML), .y = @intCast(X),
            .n = dh, .m = out_rows, .group_size = group_size, .flags = gpu.flag_add,
        }, ((out_rows + 15) / 16) * 256, 256);
        try ctx.finish();

        for (0..H) |h| host.rmsNorm(cpu_q[h * D ..][0..D], D, wbuf.floats()[cqn_off / 4 ..][0..D], eps);
        const cpu_att = try gpa.alloc(f32, dh);
        defer gpa.free(cpu_att);
        const sc = try gpa.alloc(f32, enc_T);
        defer gpa.free(sc);
        for (0..H) |h| {
            var top: f32 = -std.math.inf(f32);
            for (0..enc_T) |s| {
                sc[s] = host.dot(cpu_q[h * D ..][0..D], cpu_ck[(h * enc_T + s) * D ..][0..D]) * scale;
                top = @max(top, sc[s]);
            }
            var sum_e: f32 = 0;
            for (sc) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..enc_T) |s| acc += (sc[s] / sum_e) * cpu_cv[(h * enc_T + s) * D + di];
                cpu_att[h * D + di] = acc;
            }
        }
        for (0..out_rows) |r| {
            const want = x_init[r] + host.dot(w_mat[r * dh ..][0..dh], cpu_att);
            try testing.expectApproxEqAbs(want, mem[X + r], 3e-2);
        }
    }

    // 2. Self-attention split4 (pos = 0, 7, 65) + cache write + fused reduce4 GEMV
    for ([_]usize{ 0, 7, 65 }) |pos| {
        const Q = 0;
        const K = (Q + (dh + 1) / 2 + 3) & ~@as(usize, 3);
        const Vb = (K + (kv_w + 1) / 2 + 3) & ~@as(usize, 3);
        const SELF_K = (Vb + (kv_w + 1) / 2 + 3) & ~@as(usize, 3);
        const SELF_V = SELF_K + (Hkv * max_steps * D + 1) / 2;
        const SPLIT_O = (SELF_V + (Hkv * max_steps * D + 1) / 2 + 3) & ~@as(usize, 3);
        const SPLIT_ML = SPLIT_O + (H * 4 * D + 1) / 2;
        const X = SPLIT_ML + H * 4 * 2;
        const arena = try ctx.alloc(X + out_rows);
        defer arena.deinit();
        const mem = arena.floats();

        const cpu_ck = try gpa.alloc(f32, Hkv * max_steps * D);
        defer gpa.free(cpu_ck);
        const cpu_cv = try gpa.alloc(f32, Hkv * max_steps * D);
        defer gpa.free(cpu_cv);
        const sk_h: [*]f16 = @ptrCast(@alignCast(mem[SELF_K..].ptr));
        const sv_h: [*]f16 = @ptrCast(@alignCast(mem[SELF_V..].ptr));
        for (0..Hkv) |kvh| for (0..pos) |s| for (0..D) |di| {
            const idx = (kvh * max_steps + s) * D + di;
            const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            sk_h[idx] = hk;
            sv_h[idx] = hv;
            cpu_ck[idx] = @floatCast(hk);
            cpu_cv[idx] = @floatCast(hv);
        };

        const q_step = try gpa.alloc(f32, dh);
        defer gpa.free(q_step);
        const k_step = try gpa.alloc(f32, kv_w);
        defer gpa.free(k_step);
        const v_step = try gpa.alloc(f32, kv_w);
        defer gpa.free(v_step);
        const q_h: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
        const k_h: [*]f16 = @ptrCast(@alignCast(mem[K..].ptr));
        const v_h: [*]f16 = @ptrCast(@alignCast(mem[Vb..].ptr));
        for (0..dh) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            q_h[i] = hv;
            q_step[i] = @floatCast(hv);
        }
        for (0..kv_w) |i| {
            const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            k_h[i] = hk;
            v_h[i] = hv;
            k_step[i] = @floatCast(hk);
            v_step[i] = @floatCast(hv);
        }
        const x_init = try gpa.alloc(f32, out_rows);
        defer gpa.free(x_init);
        fill(random, x_init, 0.5);
        @memcpy(mem[X..][0..out_rows], x_init);

        const ctrl_pos_buf = try ctx.alloc(4);
        defer ctrl_pos_buf.deinit();
        ctrl_pos_buf.structs(u32)[0] = @intCast(pos);

        try gpu.dispatch(ctx, "co_dec_self_attn_split4_h", &.{ wbuf, arena, rope_cs, ctrl_pos_buf }, &.{
            .bias = qn_off, .w = kn_off, .x = Q, .z = @intCast(K), .v = @intCast(Vb),
            .w2 = @intCast(SELF_K), .s2 = @intCast(SELF_V),
            .y = @intCast(SPLIT_O), .y2 = @intCast(SPLIT_ML),
            .ys = max_steps, .heads = H, .kv_heads = Hkv, .dim = D,
            .pos = 0, .scale = scale, .eps = eps, .flags = gpu.flag_indirect_tok,
        }, H * 4 * 64, 64);

        try gpu.dispatch(ctx, "co_gemv_q8_reduce4_h2f_add", &.{ wbuf, arena }, &.{
            .w = w_off, .s = s_off, .b = b_off,
            .x = @intCast(SPLIT_O), .z = @intCast(SPLIT_ML), .y = @intCast(X),
            .n = dh, .m = out_rows, .group_size = group_size, .flags = gpu.flag_add,
        }, ((out_rows + 15) / 16) * 256, 256);
        try ctx.finish();

        for (0..H) |h| host.rmsNorm(q_step[h * D ..][0..D], D, wbuf.floats()[qn_off / 4 ..][0..D], eps);
        for (0..Hkv) |kvh| host.rmsNorm(k_step[kvh * D ..][0..D], D, wbuf.floats()[kn_off / 4 ..][0..D], eps);
        host.ropeHalfSplit(q_step, H, D, pos, theta);
        host.ropeHalfSplit(k_step, Hkv, D, pos, theta);

        // Verify cache write at slot `pos`
        for (0..Hkv) |kvh| for (0..D) |di| {
            const idx = (kvh * max_steps + pos) * D + di;
            try testing.expectApproxEqAbs(k_step[kvh * D + di], @as(f32, sk_h[idx]), 2e-3);
            try testing.expectApproxEqAbs(v_step[kvh * D + di], @as(f32, sv_h[idx]), 1e-3);
            cpu_ck[idx] = k_step[kvh * D + di];
            cpu_cv[idx] = v_step[kvh * D + di];
        };

        const cpu_att = try gpa.alloc(f32, dh);
        defer gpa.free(cpu_att);
        const sc = try gpa.alloc(f32, pos + 1);
        defer gpa.free(sc);
        for (0..H) |h| {
            const kvh = h / 2;
            var top: f32 = -std.math.inf(f32);
            for (0..pos + 1) |s| {
                sc[s] = host.dot(q_step[h * D ..][0..D], cpu_ck[(kvh * max_steps + s) * D ..][0..D]) * scale;
                top = @max(top, sc[s]);
            }
            var sum_e: f32 = 0;
            for (sc) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..pos + 1) |s| acc += (sc[s] / sum_e) * cpu_cv[(kvh * max_steps + s) * D + di];
                cpu_att[h * D + di] = acc;
            }
        }
        for (0..out_rows) |r| {
            const want = x_init[r] + host.dot(w_mat[r * dh ..][0..dh], cpu_att);
            try testing.expectApproxEqAbs(want, mem[X + r], 3e-2);
        }
    }
}

fn dequantQ5G32(qb: []const u8, w_off: usize, s_off: usize, m: usize, n: usize, out_w: []f32) void {
    const groups = n / 32;
    for (0..m) |row| {
        for (0..groups) |g| {
            const gi = row * groups + g;
            const qh = std.mem.readInt(u32, qb[s_off + gi * 8 ..][0..4], .little);
            const sc: f16 = @bitCast(std.mem.readInt(u16, qb[s_off + gi * 8 + 4 ..][0..2], .little));
            const bi: f16 = @bitCast(std.mem.readInt(u16, qb[s_off + gi * 8 + 6 ..][0..2], .little));
            const scale: f32 = @floatCast(sc);
            const offset: f32 = @floatCast(bi);
            for (0..16) |j| {
                const byte = qb[w_off + gi * 16 + j];
                const qh_byte: u8 = @truncate(qh >> @as(u5, @intCast((j & 3) * 8)));
                const sh_lo: u3 = @intCast(j >> 2);
                const sh_hi: u3 = @intCast((j >> 2) + 4);
                const lo_q: f32 = @floatFromInt((byte & 0x0F) | (((qh_byte >> sh_lo) & 1) << 4));
                const hi_q: f32 = @floatFromInt(((byte >> 4) & 0x0F) | (((qh_byte >> sh_hi) & 1) << 4));
                out_w[row * n + g * 32 + j] = lo_q * scale + offset;
                out_w[row * n + g * 32 + 16 + j] = hi_q * scale + offset;
            }
        }
    }
}

const Q5Buf = struct {
    w: usize,
    s: usize,
};

fn reserveQ5Layout(base: usize, m: usize, n: usize) struct { q5: Q5Buf, total: usize } {
    const g32 = m * (n / 32);
    var off = base;
    const w_off = off;
    off = (off + g32 * 16 + 255) & ~@as(usize, 255);
    const s_off = off;
    off = (off + g32 * 8 + 255) & ~@as(usize, 255);
    return .{ .q5 = .{ .w = w_off, .s = s_off }, .total = off };
}

fn repackAndDequantQ5(
    ctx: metal.Context,
    wbuf: metal.Buffer,
    qbuf: metal.Buffer,
    q8_w: usize,
    q8_s: usize,
    q8_b: usize,
    q5: Q5Buf,
    m: usize,
    n: usize,
    gs: usize,
    out_w: []f32,
) !void {
    try gpu.dispatch(ctx, "co_repack_q8_to_q5_g32", &.{ wbuf, qbuf }, &.{
        .w = q8_w, .s = q8_s, .b = q8_b, .w2 = q5.w, .s2 = q5.s,
        .n = @intCast(n), .m = @intCast(m), .group_size = @intCast(gs),
    }, m * (n / 32), 256);
    try ctx.finish();
    dequantQ5G32(bytesOf(qbuf), q5.w, q5.s, m, n, out_w);
}

test "Stage 6C co_copy_bytes and co_repack_q8_to_q5 match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(630);
    const random = prng.random();

    // 1. co_copy_bytes: 16B aligned, 2B aligned, 1B unaligned
    {
        const total: usize = 2048;
        const src = try ctx.alloc(total / 4);
        defer src.deinit();
        const dst = try ctx.alloc(total / 4);
        defer dst.deinit();
        const sb = bytesOf(src);
        const db = bytesOf(dst);
        for (sb) |*b| b.* = random.int(u8);
        @memset(db, 0xA5);

        const cases = [_]struct { w: usize, w2: usize, n: usize }{
            .{ .w = 0, .w2 = 0, .n = 1024 },
            .{ .w = 1026, .w2 = 1028, .n = 514 },
            .{ .w = 1551, .w2 = 1553, .n = 37 },
        };
        for (cases) |tc| {
            const align_or = tc.w | tc.w2 | tc.n;
            const threads: usize = if ((align_or & 15) == 0) tc.n >> 4 else if ((align_or & 1) == 0) tc.n >> 1 else tc.n;
            try gpu.dispatch(ctx, "co_copy_bytes", &.{ src, dst }, &.{
                .w = tc.w,
                .w2 = tc.w2,
                .n = @intCast(tc.n),
            }, threads, 256);
        }
        try ctx.finish();
        for (cases) |tc| {
            try testing.expectEqualSlices(u8, sb[tc.w .. tc.w + tc.n], db[tc.w2 .. tc.w2 + tc.n]);
        }
        try testing.expectEqual(@as(u8, 0xA5), db[1552]);
        try testing.expectEqual(@as(u8, 0xA5), db[1553 + 37]);
    }

    // 2. co_repack_q8_to_q5_g32 for BOTH group_size=64 and group_size=32
    for ([_]usize{ 64, 32 }) |gs| {
        const m: usize = 13;
        const n: usize = 128;
        const src_groups = n / gs;
        const q8_w_off: usize = 3; // deliberate non-16B offset
        const q8_s_off: usize = (q8_w_off + m * n + 1) & ~@as(usize, 1);
        const q8_b_off: usize = q8_s_off + m * src_groups * 2;
        const wbuf = try ctx.alloc((q8_b_off + m * src_groups * 2 + 3) / 4);
        defer wbuf.deinit();

        const w_f32 = try gpa.alloc(f32, m * n);
        defer gpa.free(w_f32);
        fillQ8Matrix(random, bytesOf(wbuf), q8_w_off, q8_s_off, q8_b_off, m, n, gs, w_f32);

        const lay = reserveQ5Layout(0, m, n);
        const qbuf = try ctx.alloc(@max(lay.total, 256) / 4);
        defer qbuf.deinit();

        const gpu_deq = try gpa.alloc(f32, m * n);
        defer gpa.free(gpu_deq);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w_off, q8_s_off, q8_b_off, lay.q5, m, n, gs, gpu_deq);

        const qb = bytesOf(qbuf);
        for (0..m) |r| {
            for (0..(n / 32)) |g| {
                const base = r * n + g * 32;
                const gi = r * (n / 32) + g;
                var lo: f32 = std.math.inf(f32);
                var hi: f32 = -std.math.inf(f32);
                for (w_f32[base .. base + 32]) |v| {
                    lo = @min(lo, v);
                    hi = @max(hi, v);
                }
                const cpu_sc: f32 = @floatCast(@as(f16, @floatCast((hi - lo) / 31.0)));
                const cpu_bi: f32 = @floatCast(@as(f16, @floatCast(lo)));
                const sb_off = lay.q5.s + gi * 8 + 4;
                const gpu_sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, qb[sb_off..][0..2], .little))));
                const gpu_bi: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, qb[sb_off + 2 ..][0..2], .little))));
                try testing.expectApproxEqAbs(cpu_sc, gpu_sc, 2e-4);
                try testing.expectApproxEqAbs(cpu_bi, gpu_bi, 1e-3);
                for (0..32) |e| {
                    try testing.expect(@abs(gpu_deq[base + e] - w_f32[base + e]) <= 0.55 * gpu_sc + 1e-3);
                }
            }
        }
    }
}

test "Stage 6E Q5-g32 and Q8 high-ILP decoder kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(631);
    const random = prng.random();
    const eps: f32 = 1e-5;
    const gs: usize = 64;

    // 1. tg96 H2F with CO_ADD and overwrite
    for ([_]struct { n: usize, m: usize, kname: [:0]const u8, grp: usize, rows_per_tg: usize }{
        .{ .n = 3072, .m = 73, .kname = "co_gemv_q5_h2f_add_tg96", .grp = 256, .rows_per_tg = 8 },
    }) |tc| {
        const src_groups = tc.n / gs;
        const q8_w: usize = 0;
        const q8_s: usize = tc.m * tc.n;
        const q8_b: usize = q8_s + tc.m * src_groups * 2;
        const wbuf = try ctx.alloc((q8_b + tc.m * src_groups * 2 + 3) / 4);
        defer wbuf.deinit();

        const w_q8 = try gpa.alloc(f32, tc.m * tc.n);
        defer gpa.free(w_q8);
        fillQ8Matrix(random, bytesOf(wbuf), q8_w, q8_s, q8_b, tc.m, tc.n, gs, w_q8);

        const lay = reserveQ5Layout(0, tc.m, tc.n);
        const qbuf = try ctx.alloc(@max(lay.total, 256) / 4);
        defer qbuf.deinit();
        const w_q5 = try gpa.alloc(f32, tc.m * tc.n);
        defer gpa.free(w_q5);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w, q8_s, q8_b, lay.q5, tc.m, tc.n, gs, w_q5);

        const Y_off: usize = ((tc.n + 1) / 2 + 3) & ~@as(usize, 3);
        const arena = try ctx.alloc(Y_off + tc.m);
        defer arena.deinit();
        const mem = arena.floats();

        const cpu_x = try gpa.alloc(f32, tc.n);
        defer gpa.free(cpu_x);
        const hx: [*]f16 = @ptrCast(@alignCast(mem.ptr));
        for (0..tc.n) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.8);
            hx[i] = hv;
            cpu_x[i] = @floatCast(hv);
        }
        const y_init = try gpa.alloc(f32, tc.m);
        defer gpa.free(y_init);
        fill(random, y_init, 0.4);
        @memcpy(mem[Y_off..][0..tc.m], y_init);

        const tgs = (tc.m + tc.rows_per_tg - 1) / tc.rows_per_tg;
        try gpu.dispatch(ctx, tc.kname, &.{ qbuf, arena }, &.{
            .w = lay.q5.w, .s = lay.q5.s, .x = 0, .y = @intCast(Y_off),
            .n = @intCast(tc.n), .m = @intCast(tc.m), .flags = gpu.flag_add,
        }, tgs * tc.grp, tc.grp);
        try ctx.finish();

        for (0..tc.m) |r| {
            const want = y_init[r] + host.dot(w_q5[r * tc.n ..][0..tc.n], cpu_x);
            try testing.expectApproxEqAbs(want, mem[Y_off + r], 3e-2);
        }

        try gpu.dispatch(ctx, tc.kname, &.{ qbuf, arena }, &.{
            .w = lay.q5.w, .s = lay.q5.s, .x = 0, .y = @intCast(Y_off),
            .n = @intCast(tc.n), .m = @intCast(tc.m), .flags = 0,
        }, tgs * tc.grp, tc.grp);
        try ctx.finish();
        for (0..tc.m) |r| {
            const want = host.dot(w_q5[r * tc.n ..][0..tc.n], cpu_x);
            try testing.expectApproxEqAbs(want, mem[Y_off + r], 2e-2);
        }
    }

    // 2. co_gemv_q5_norm_h_8sg_1r, co_gemv_q5_swiglu_norm_h_8sg_1r, and co_dec_qkv_norm_h_q8_8sg
    const n: usize = 1024;
    const m_cq: usize = 77;
    const m_ff: usize = 131;
    const src_groups = n / gs;

    const max_m: usize = 512;
    const q8_w: usize = 0;
    const q8_s: usize = max_m * n;
    const q8_b: usize = q8_s + max_m * src_groups * 2;
    const wbuf = try ctx.alloc((q8_b + max_m * src_groups * 2 + 3) / 4);
    defer wbuf.deinit();

    const x_in = try gpa.alloc(f32, n);
    defer gpa.free(x_in);
    const nw_in = try gpa.alloc(f32, n);
    defer gpa.free(nw_in);
    fill(random, x_in, 0.8);
    fill(random, nw_in, 1.1);

    const arena = try ctx.alloc(n + 512);
    defer arena.deinit();
    const mem = arena.floats();
    @memcpy(mem[0..n], x_in);

    const cpu_nx = try gpa.alloc(f32, n);
    defer gpa.free(cpu_nx);
    @memcpy(cpu_nx, x_in);
    host.rmsNorm(cpu_nx, n, nw_in, eps);
    const cpu_rx = try gpa.alloc(f32, n);
    defer gpa.free(cpu_rx);
    for (0..n) |i| cpu_rx[i] = x_in[i] * nw_in[i];

    // 2a. co_gemv_q5_norm_h_8sg_1r
    {
        const w_q8 = try gpa.alloc(f32, m_cq * n);
        defer gpa.free(w_q8);
        fillQ8Matrix(random, bytesOf(wbuf), q8_w, q8_s, q8_b, m_cq, n, gs, w_q8);
        const lay = reserveQ5Layout(n * 4, m_cq, n);
        const qbuf = try ctx.alloc(lay.total / 4);
        defer qbuf.deinit();
        @memcpy(qbuf.floats()[0..n], nw_in);
        const w_q5 = try gpa.alloc(f32, m_cq * n);
        defer gpa.free(w_q5);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w, q8_s, q8_b, lay.q5, m_cq, n, gs, w_q5);

        try gpu.dispatch(ctx, "co_gemv_q5_norm_h_8sg_1r", &.{ qbuf, arena }, &.{
            .w = lay.q5.w, .s = lay.q5.s, .bias = 0, .x = 0, .y = n, .n = n, .m = m_cq, .eps = eps,
        }, ((m_cq + 7) / 8) * 256, 256);
        try ctx.finish();
        const hy: [*]const f16 = @ptrCast(@alignCast(mem[n..].ptr));
        for (0..m_cq) |r| {
            const want = host.dot(w_q5[r * n ..][0..n], cpu_nx);
            try testing.expectApproxEqAbs(want, @as(f32, hy[r]), 2e-2);
        }
    }

    // 2b. co_gemv_q5_swiglu_norm_h_8sg_1r
    {
        const lay_g = reserveQ5Layout(n * 4, m_ff, n);
        const lay_u = reserveQ5Layout(lay_g.total, m_ff, n);
        const qbuf = try ctx.alloc(lay_u.total / 4);
        defer qbuf.deinit();
        @memcpy(qbuf.floats()[0..n], nw_in);

        const g_q8 = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(g_q8);
        const u_q8 = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(u_q8);
        const g_q5 = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(g_q5);
        const u_q5 = try gpa.alloc(f32, m_ff * n);
        defer gpa.free(u_q5);

        fillQ8Matrix(random, bytesOf(wbuf), q8_w, q8_s, q8_b, m_ff, n, gs, g_q8);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w, q8_s, q8_b, lay_g.q5, m_ff, n, gs, g_q5);
        fillQ8Matrix(random, bytesOf(wbuf), q8_w, q8_s, q8_b, m_ff, n, gs, u_q8);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w, q8_s, q8_b, lay_u.q5, m_ff, n, gs, u_q5);

        try gpu.dispatch(ctx, "co_gemv_q5_swiglu_norm_h_8sg_1r", &.{ qbuf, arena }, &.{
            .w = lay_g.q5.w, .s = lay_g.q5.s,
            .w2 = lay_u.q5.w, .s2 = lay_u.q5.s,
            .bias = 0, .x = 0, .y = n, .n = n, .m = m_ff, .eps = eps,
        }, ((m_ff + 7) / 8) * 256, 256);
        try ctx.finish();

        const hy: [*]const f16 = @ptrCast(@alignCast(mem[n..].ptr));
        for (0..m_ff) |r| {
            const g_val = host.dot(g_q5[r * n ..][0..n], cpu_nx);
            const u_val = host.dot(u_q5[r * n ..][0..n], cpu_nx);
            const want = host.silu(g_val) * u_val;
            const tol = 2e-2 + 2e-2 * @abs(u_val) + 2e-2 * @abs(host.silu(g_val));
            try testing.expectApproxEqAbs(want, @as(f32, hy[r]), tol);
        }
    }

    // 2c. co_dec_qkv_norm_h_q8_8sg (n=1024, m=100, m2=36, m3=36)
    {
        const m_qkv_q: usize = 100;
        const m_qkv_k: usize = 36;
        const m_qkv_v: usize = 36;
        const nw_off: usize = (q8_b + m_qkv_q * src_groups * 2 + 15) & ~@as(usize, 15);
        const wq_buf = try ctx.alloc((nw_off + n * 4 + 3) / 4);
        defer wq_buf.deinit();
        const w_q = try gpa.alloc(f32, m_qkv_q * n);
        defer gpa.free(w_q);
        fillQ8Matrix(random, bytesOf(wq_buf), q8_w, q8_s, q8_b, m_qkv_q, n, gs, w_q);
        @memcpy(wq_buf.floats()[nw_off / 4 ..][0..n], nw_in);

        const yq = n;
        const yk = yq + ((m_qkv_q + 1) / 2 + 3);
        const yv = yk + ((m_qkv_k + 1) / 2 + 3);
        const sgs = m_qkv_q / 2 + m_qkv_k / 2 + m_qkv_v / 2;
        const tgs = (sgs + 7) / 8;
        try gpu.dispatch(ctx, "co_dec_qkv_norm_h_q8_8sg", &.{ wq_buf, arena }, &.{
            .w = q8_w, .s = q8_s, .b = q8_b,
            .w2 = q8_w, .s2 = q8_s, .b2 = q8_b,
            .w3 = q8_w, .s3 = q8_s, .b3 = q8_b,
            .bias = nw_off, .x = 0, .y = yq, .y2 = yk, .y3 = yv,
            .n = n, .m = m_qkv_q, .m2 = m_qkv_k, .m3 = m_qkv_v,
            .group_size = gs, .eps = eps,
        }, tgs * 256, 256);
        try ctx.finish();

        const hq: [*]const f16 = @ptrCast(@alignCast(mem[yq..].ptr));
        const hk: [*]const f16 = @ptrCast(@alignCast(mem[yk..].ptr));
        const hv: [*]const f16 = @ptrCast(@alignCast(mem[yv..].ptr));
        for (0..m_qkv_q) |r| try testing.expectApproxEqAbs(host.dot(w_q[r * n ..][0..n], cpu_nx), @as(f32, hq[r]), 2e-2);
        for (0..m_qkv_k) |r| try testing.expectApproxEqAbs(host.dot(w_q[r * n ..][0..n], cpu_nx), @as(f32, hk[r]), 2e-2);
        for (0..m_qkv_v) |r| try testing.expectApproxEqAbs(host.dot(w_q[r * n ..][0..n], cpu_nx), @as(f32, hv[r]), 2e-2);
    }
}

test "Stage 6C reduce4/8 (Q5), self_attn_one_h128, and half bridge->hx match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(632);
    const random = prng.random();

    const H: usize = 8;
    const Hkv: usize = 4;
    const D: usize = 128;
    const dh: usize = H * D;
    const kv_w: usize = Hkv * D;
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const group_size: usize = 64;
    const groups = dh / group_size;
    const out_rows: usize = dh;

    const w_off: usize = 0;
    const s_off: usize = out_rows * dh;
    const b_off: usize = s_off + out_rows * groups * 2;
    const qn_off: usize = (b_off + out_rows * groups * 2 + 15) & ~@as(usize, 15);
    const kn_off: usize = qn_off + D * 4;
    const cqn_off: usize = kn_off + D * 4;
    const wbuf = try ctx.alloc((cqn_off + D * 4 + 3) / 4);
    defer wbuf.deinit();

    const w_mat = try gpa.alloc(f32, out_rows * dh);
    defer gpa.free(w_mat);
    fillQ8Matrix(random, bytesOf(wbuf), w_off, s_off, b_off, out_rows, dh, group_size, w_mat);
    fill(random, wbuf.floats()[qn_off / 4 ..][0..D], 1.1);
    fill(random, wbuf.floats()[kn_off / 4 ..][0..D], 1.1);
    fill(random, wbuf.floats()[cqn_off / 4 ..][0..D], 1.1);

    const lay_q5 = reserveQ5Layout(0, out_rows, dh);
    const qbuf5 = try ctx.alloc(@max(lay_q5.total, 256) / 4);
    defer qbuf5.deinit();
    const w_q5 = try gpa.alloc(f32, out_rows * dh);
    defer gpa.free(w_q5);
    try repackAndDequantQ5(ctx, wbuf, qbuf5, w_off, s_off, b_off, lay_q5.q5, out_rows, dh, group_size, w_q5);

    // 1. Reduce4 and Reduce8 (Q5 1r)
    for ([_]struct { enc_rows: usize, splits: usize, ca_k: [:0]const u8, q5_k: [:0]const u8 }{
        .{ .enc_rows = 63, .splits = 4, .ca_k = "co_dec_cross_attn_split4_h", .q5_k = "co_gemv_q5_reduce4_h2f_add" },
        .{ .enc_rows = 375, .splits = 8, .ca_k = "co_dec_cross_attn_split8_h", .q5_k = "co_gemv_q5_reduce8_h2f_add" },
    }) |tc| {
        const enc_T = tc.enc_rows;
        const Q = 0;
        const CROSS_K = (Q + (dh + 1) / 2 + 3) & ~@as(usize, 3);
        const CROSS_V = CROSS_K + (H * enc_T * D + 1) / 2;
        const SPLIT_O = (CROSS_V + (H * enc_T * D + 1) / 2 + 3) & ~@as(usize, 3);
        const SPLIT_ML = SPLIT_O + (H * tc.splits * D + 1) / 2;
        const X = SPLIT_ML + H * tc.splits * 2;
        const arena = try ctx.alloc(X + out_rows);
        defer arena.deinit();
        const mem = arena.floats();

        const cpu_q = try gpa.alloc(f32, dh);
        defer gpa.free(cpu_q);
        const cpu_ck = try gpa.alloc(f32, H * enc_T * D);
        defer gpa.free(cpu_ck);
        const cpu_cv = try gpa.alloc(f32, H * enc_T * D);
        defer gpa.free(cpu_cv);
        const q_h: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
        for (0..dh) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            q_h[i] = hv;
            cpu_q[i] = @floatCast(hv);
        }
        const ck_h: [*]f16 = @ptrCast(@alignCast(mem[CROSS_K..].ptr));
        const cv_h: [*]f16 = @ptrCast(@alignCast(mem[CROSS_V..].ptr));
        for (0..H * enc_T * D) |i| {
            const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
            ck_h[i] = hk;
            cv_h[i] = hv;
            cpu_ck[i] = @floatCast(hk);
            cpu_cv[i] = @floatCast(hv);
        }
        const x_init = try gpa.alloc(f32, out_rows);
        defer gpa.free(x_init);
        fill(random, x_init, 0.5);

        try gpu.dispatch(ctx, tc.ca_k, &.{ wbuf, arena }, &.{
            .bias = cqn_off, .rows = @intCast(enc_T), .x = Q, .xs = dh,
            .z = @intCast(CROSS_K), .zs = @intCast(enc_T),
            .v = @intCast(CROSS_V), .vs = @intCast(enc_T),
            .y = @intCast(SPLIT_O), .y2 = @intCast(SPLIT_ML),
            .heads = H, .dim = D, .scale = scale, .eps = eps, .flags = gpu.flag_bias,
        }, H * tc.splits * 128, 128);

        for (0..H) |h| host.rmsNorm(cpu_q[h * D ..][0..D], D, wbuf.floats()[cqn_off / 4 ..][0..D], eps);
        const cpu_att = try gpa.alloc(f32, dh);
        defer gpa.free(cpu_att);
        const sc = try gpa.alloc(f32, enc_T);
        defer gpa.free(sc);
        for (0..H) |h| {
            var top: f32 = -std.math.inf(f32);
            for (0..enc_T) |s| {
                sc[s] = host.dot(cpu_q[h * D ..][0..D], cpu_ck[(h * enc_T + s) * D ..][0..D]) * scale;
                top = @max(top, sc[s]);
            }
            var sum_e: f32 = 0;
            for (sc) |*v| {
                v.* = @exp(v.* - top);
                sum_e += v.*;
            }
            for (0..D) |di| {
                var acc: f32 = 0;
                for (0..enc_T) |s| acc += (sc[s] / sum_e) * cpu_cv[(h * enc_T + s) * D + di];
                cpu_att[h * D + di] = acc;
            }
        }

        // Q5 1r
        @memcpy(mem[X..][0..out_rows], x_init);
        try gpu.dispatch(ctx, tc.q5_k, &.{ qbuf5, arena }, &.{
            .w = lay_q5.q5.w, .s = lay_q5.q5.s,
            .x = @intCast(SPLIT_O), .z = @intCast(SPLIT_ML), .y = @intCast(X),
            .n = dh, .m = out_rows, .flags = gpu.flag_add,
        }, ((out_rows + 7) / 8) * 256, 256);
        try ctx.finish();
        for (0..out_rows) |r| {
            try testing.expectApproxEqAbs(x_init[r] + host.dot(w_q5[r * dh ..][0..dh], cpu_att), mem[X + r], 3e-2);
        }
    }

    // 2. co_dec_self_attn_one_h128 at pos = 0, 7, 65 + cache write
    {
        const max_steps: usize = 80;
        const rope_cs = try ctx.alloc(max_steps * D);
        defer rope_cs.deinit();
        for (0..max_steps) |p_i| {
            const fpos: f64 = @floatFromInt(p_i);
            for (0..D / 2) |i| {
                const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
                const a = fpos * inv;
                rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
                rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
            }
        }

        for ([_]usize{ 0, 7, 65 }) |pos| {
            const Q = 0;
            const K = (Q + (dh + 1) / 2 + 3) & ~@as(usize, 3);
            const Vb = (K + (kv_w + 1) / 2 + 3) & ~@as(usize, 3);
            const SELF_K = (Vb + (kv_w + 1) / 2 + 3) & ~@as(usize, 3);
            const SELF_V = SELF_K + (Hkv * max_steps * D + 1) / 2;
            const ATT = (SELF_V + (Hkv * max_steps * D + 1) / 2 + 3) & ~@as(usize, 3);
            const arena = try ctx.alloc(ATT + (dh + 1) / 2);
            defer arena.deinit();
            const mem = arena.floats();

            const cpu_ck = try gpa.alloc(f32, Hkv * max_steps * D);
            defer gpa.free(cpu_ck);
            const cpu_cv = try gpa.alloc(f32, Hkv * max_steps * D);
            defer gpa.free(cpu_cv);
            const sk_h: [*]f16 = @ptrCast(@alignCast(mem[SELF_K..].ptr));
            const sv_h: [*]f16 = @ptrCast(@alignCast(mem[SELF_V..].ptr));
            for (0..Hkv) |kvh| for (0..pos) |s| for (0..D) |di| {
                const idx = (kvh * max_steps + s) * D + di;
                const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
                const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
                sk_h[idx] = hk;
                sv_h[idx] = hv;
                cpu_ck[idx] = @floatCast(hk);
                cpu_cv[idx] = @floatCast(hv);
            };

            const q_step = try gpa.alloc(f32, dh);
            defer gpa.free(q_step);
            const k_step = try gpa.alloc(f32, kv_w);
            defer gpa.free(k_step);
            const v_step = try gpa.alloc(f32, kv_w);
            defer gpa.free(v_step);
            const q_h: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
            const k_h: [*]f16 = @ptrCast(@alignCast(mem[K..].ptr));
            const v_h: [*]f16 = @ptrCast(@alignCast(mem[Vb..].ptr));
            for (0..dh) |i| {
                const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
                q_h[i] = hv;
                q_step[i] = @floatCast(hv);
            }
            for (0..kv_w) |i| {
                const hk: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
                const hv: f16 = @floatCast((random.float(f32) - 0.5) * 1.4);
                k_h[i] = hk;
                v_h[i] = hv;
                k_step[i] = @floatCast(hk);
                v_step[i] = @floatCast(hv);
            }

            const ctrl_pos_buf = try ctx.alloc(4);
            defer ctrl_pos_buf.deinit();
            ctrl_pos_buf.structs(u32)[0] = @intCast(pos);

            try gpu.dispatch(ctx, "co_dec_self_attn_one_h128", &.{ wbuf, arena, rope_cs, ctrl_pos_buf }, &.{
                .bias = qn_off, .w = kn_off, .x = Q, .z = @intCast(K), .v = @intCast(Vb),
                .w2 = @intCast(SELF_K), .s2 = @intCast(SELF_V), .y = @intCast(ATT),
                .ys = max_steps, .heads = H, .kv_heads = Hkv, .dim = D,
                .pos = 0, .scale = scale, .eps = eps, .flags = gpu.flag_indirect_tok,
            }, H * 256, 256);
            try ctx.finish();

            for (0..H) |h| host.rmsNorm(q_step[h * D ..][0..D], D, wbuf.floats()[qn_off / 4 ..][0..D], eps);
            for (0..Hkv) |kvh| host.rmsNorm(k_step[kvh * D ..][0..D], D, wbuf.floats()[kn_off / 4 ..][0..D], eps);
            host.ropeHalfSplit(q_step, H, D, pos, theta);
            host.ropeHalfSplit(k_step, Hkv, D, pos, theta);

            for (0..Hkv) |kvh| for (0..D) |di| {
                const idx = (kvh * max_steps + pos) * D + di;
                try testing.expectApproxEqAbs(k_step[kvh * D + di], @as(f32, sk_h[idx]), 2e-3);
                try testing.expectApproxEqAbs(v_step[kvh * D + di], @as(f32, sv_h[idx]), 1e-3);
                cpu_ck[idx] = k_step[kvh * D + di];
                cpu_cv[idx] = v_step[kvh * D + di];
            };

            const att_h: [*]const f16 = @ptrCast(@alignCast(mem[ATT..].ptr));
            const sc = try gpa.alloc(f32, pos + 1);
            defer gpa.free(sc);
            for (0..H) |h| {
                const kvh = h / 2;
                var top: f32 = -std.math.inf(f32);
                for (0..pos + 1) |s| {
                    sc[s] = host.dot(q_step[h * D ..][0..D], cpu_ck[(kvh * max_steps + s) * D ..][0..D]) * scale;
                    top = @max(top, sc[s]);
                }
                var sum_e: f32 = 0;
                for (sc) |*v| {
                    v.* = @exp(v.* - top);
                    sum_e += v.*;
                }
                for (0..D) |di| {
                    var acc: f32 = 0;
                    for (0..pos + 1) |s| acc += (sc[s] / sum_e) * cpu_cv[(kvh * max_steps + s) * D + di];
                    try testing.expectApproxEqAbs(acc, @as(f32, att_h[h * D + di]), 2e-3);
                }
            }
        }
    }

    // 3. co_linear_q8_half_16x32 (CO_HALF_OUT) -> co_linear_q8_hx_8x32 (rows=37) and co_linear_q8_hx_16x32 (rows=97)
    for ([_]usize{ 37, 97 }) |rows_t| {
        const Tp = ((rows_t + 31) / 32) * 32;
        const eh: usize = 768;
        const proj_m: usize = 256;
        const proj_n: usize = 256;
        const e_g = eh / group_size;
        const p_g = proj_n / group_size;

        const w_b = try gpa.alloc(f32, proj_n * eh);
        defer gpa.free(w_b);
        const w_p = try gpa.alloc(f32, proj_m * proj_n);
        defer gpa.free(w_p);

        const bw_off: usize = 0;
        const bs_off: usize = proj_n * eh;
        const bb_off: usize = bs_off + proj_n * e_g * 2;
        const pw_off: usize = (bb_off + proj_n * e_g * 2 + 15) & ~@as(usize, 15);
        const ps_off: usize = pw_off + proj_m * proj_n;
        const pb_off: usize = ps_off + proj_m * p_g * 2;
        const wbuf_bh = try ctx.alloc((pb_off + proj_m * p_g * 2 + 3) / 4);
        defer wbuf_bh.deinit();
        fillQ8Matrix(random, bytesOf(wbuf_bh), bw_off, bs_off, bb_off, proj_n, eh, group_size, w_b);
        fillQ8Matrix(random, bytesOf(wbuf_bh), pw_off, ps_off, pb_off, proj_m, proj_n, group_size, w_p);

        const ENC = 0;
        const PROJ = Tp * eh;
        const OUT = PROJ + Tp * proj_n;
        const arena = try ctx.alloc(OUT + Tp * proj_m);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        fill(random, mem[ENC .. rows_t * eh], 0.8);

        try gpu.dispatch(ctx, "co_linear_q8_half_16x32", &.{ wbuf_bh, arena }, &.{
            .w = bw_off, .s = bs_off, .b = bb_off,
            .rows = @intCast(rows_t), .x = ENC, .xs = eh, .y = @intCast(PROJ), .ys = proj_n,
            .n = eh, .m = proj_n, .group_size = group_size, .flags = gpu.flag_half_out,
        }, gpu.q8Tiles16x32(@intCast(rows_t), proj_n) * gpu.tile_threads, gpu.tile_threads);

        const hx_k: [:0]const u8 = if (rows_t <= 80) "co_linear_q8_hx_8x32" else "co_linear_q8_hx_16x32";
        const hx_tiles = if (rows_t <= 80) gpu.q8Tiles8x32(@intCast(rows_t), proj_m) else gpu.q8Tiles16x32(@intCast(rows_t), proj_m);
        try gpu.dispatch(ctx, hx_k, &.{ wbuf_bh, arena }, &.{
            .w = pw_off, .s = ps_off, .b = pb_off,
            .rows = @intCast(rows_t), .x = @intCast(PROJ), .xs = proj_n, .y = @intCast(OUT), .ys = proj_m,
            .n = proj_n, .m = proj_m, .group_size = group_size,
        }, hx_tiles * gpu.tile_threads, gpu.tile_threads);
        try ctx.finish();

        const cpu_mid = try gpa.alloc(f32, rows_t * proj_n);
        defer gpa.free(cpu_mid);
        const cpu_out = try gpa.alloc(f32, rows_t * proj_m);
        defer gpa.free(cpu_out);
        host.linear(w_b, null, mem[ENC .. rows_t * eh], cpu_mid, rows_t, eh, proj_n);
        const mid_h: [*]const f16 = @ptrCast(@alignCast(mem[PROJ..].ptr));
        for (0 .. rows_t * proj_n) |i| {
            try testing.expectApproxEqAbs(cpu_mid[i], @as(f32, mid_h[i]), 1.5e-2 + 2e-3 * @abs(cpu_mid[i]));
            cpu_mid[i] = @floatCast(mid_h[i]);
        }
        host.linear(w_p, null, cpu_mid, cpu_out, rows_t, proj_n, proj_m);
        for (0 .. rows_t * proj_m) |i| {
            try testing.expectApproxEqAbs(cpu_out[i], mem[OUT + i], 2e-2 + 2e-3 * @abs(cpu_out[i]));
        }
    }
}

test "Stage 6D folded cross-KV kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(640);
    const random = prng.random();

    // 1. co_fold_q8_mm_half_32x32 (M=64, K=64, N=128 for gs=64 / N=96 for gs=32)
    for ([_]usize{ 64, 32 }) |gs| {
        const M: usize = 64;
        const K: usize = 64;
        const N: usize = if (gs == 64) 128 else 96;
        const ga = K / gs;
        const gb = N / gs;
        const aw_off: usize = 0;
        const as_off: usize = M * K;
        const ab_off: usize = as_off + M * ga * 2;
        const bw_off: usize = (ab_off + M * ga * 2 + 15) & ~@as(usize, 15);
        const bs_off: usize = bw_off + K * N;
        const bb_off: usize = bs_off + K * gb * 2;
        const wbuf = try ctx.alloc((bb_off + K * gb * 2 + 3) / 4);
        defer wbuf.deinit();
        const qbuf = try ctx.alloc((M * N * 2 + 3) / 4);
        defer qbuf.deinit();

        const a_f32 = try gpa.alloc(f32, M * K);
        defer gpa.free(a_f32);
        const b_f32 = try gpa.alloc(f32, K * N);
        defer gpa.free(b_f32);
        fillQ8Matrix(random, bytesOf(wbuf), aw_off, as_off, ab_off, M, K, gs, a_f32);
        fillQ8Matrix(random, bytesOf(wbuf), bw_off, bs_off, bb_off, K, N, gs, b_f32);

        const tgs = (M / 32) * (N / 32);
        try gpu.dispatch(ctx, "co_fold_q8_mm_half_32x32", &.{ wbuf, qbuf }, &.{
            .w = aw_off, .s = as_off, .b = ab_off,
            .w2 = bw_off, .s2 = bs_off, .b2 = bb_off,
            .w3 = 0,
            .n = @intCast(K), .m = @intCast(M), .m2 = @intCast(N),
            .group_size = @intCast(gs), .dim = @intCast(gs),
        }, tgs * 128, 128);
        try ctx.finish();

        const c_h: [*]const f16 = @ptrCast(@alignCast(bytesOf(qbuf).ptr));
        for (0..M) |i| {
            for (0..N) |j| {
                var acc: f32 = 0;
                for (0..K) |k| acc += a_f32[i * K + k] * b_f32[k * N + j];
                try testing.expectApproxEqAbs(acc, @as(f32, c_h[i * N + j]), 2e-2 + 2e-3 * @abs(acc));
            }
        }
    }

    // 2. co_linear_f32_w16_half_32x64 + co_cross_kv_norm_transpose_all (L=2, H=8, D=128, dh=1024, eh=64, rows=19)
    {
        const L: usize = 2;
        const H: usize = 8;
        const D: usize = 128;
        const dh: usize = H * D;
        const eh: usize = 64;
        const rows_t: usize = 19;
        const Tp: usize = 32;
        const eps: f32 = 1e-5;
        const ckv_m: usize = L * 2 * dh;

        const norms_bytes = (L * D * 4 + 255) & ~@as(usize, 255);
        const w_bytes = ckv_m * eh * 2;
        const qbuf = try ctx.alloc((norms_bytes + w_bytes) / 4);
        defer qbuf.deinit();

        const ck_norm_f32 = qbuf.floats()[0 .. L * D];
        fill(random, ck_norm_f32, 1.1);
        const w_f32 = try gpa.alloc(f32, ckv_m * eh);
        defer gpa.free(w_f32);
        const w_h: [*]f16 = @ptrCast(@alignCast((bytesOf(qbuf).ptr + norms_bytes)));
        for (0 .. ckv_m * eh) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.5);
            w_h[i] = hv;
            w_f32[i] = @floatCast(hv);
        }

        const cross_half_words = ((Tp * dh + 1) / 2 + 3) & ~@as(usize, 3);
        const tmp_ckv = Tp * eh;
        const tmp_ckv_words = ((Tp * ckv_m + 1) / 2 + 3) & ~@as(usize, 3);
        const cross_k0 = tmp_ckv + tmp_ckv_words;
        const cross_v0 = cross_k0 + L * cross_half_words;
        const arena = try ctx.alloc(cross_v0 + L * cross_half_words);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        fill(random, mem[0 .. rows_t * eh], 0.8);

        const tiles = gpu.q8Tiles32x64(@intCast(rows_t), @intCast(ckv_m));
        try gpu.dispatch(ctx, "co_linear_f32_w16_half_32x64", &.{ qbuf, arena }, &.{
            .w = norms_bytes, .rows = @intCast(rows_t),
            .x = 0, .xs = @intCast(eh), .y = @intCast(tmp_ckv), .ys = @intCast(ckv_m),
            .n = @intCast(eh), .m = @intCast(ckv_m),
        }, tiles * gpu.tile_threads, gpu.tile_threads);

        try gpu.dispatch(ctx, "co_cross_kv_norm_transpose_all", &.{ qbuf, arena }, &.{
            .bias = 0, .rows = @intCast(rows_t),
            .x = @intCast(tmp_ckv), .xs = @intCast(ckv_m),
            .y = @intCast(cross_k0), .v = @intCast(cross_v0),
            .ys = @intCast(Tp), .n = @intCast(dh), .m = @intCast(L),
            .m2 = @intCast(cross_half_words), .heads = H, .dim = D, .eps = eps,
        }, rows_t * L * H * 32, H * 32);
        try ctx.finish();

        const cpu_tmp = try gpa.alloc(f32, rows_t * ckv_m);
        defer gpa.free(cpu_tmp);
        host.linear(w_f32, null, mem[0 .. rows_t * eh], cpu_tmp, rows_t, eh, ckv_m);
        for (0..L) |li| {
            const k_h: [*]const f16 = @ptrCast(@alignCast(mem[cross_k0 + li * cross_half_words ..].ptr));
            const v_h: [*]const f16 = @ptrCast(@alignCast(mem[cross_v0 + li * cross_half_words ..].ptr));
            for (0..rows_t) |t| {
                for (0..H) |h| {
                    var norm_k: [128]f32 = undefined;
                    const row_off = t * ckv_m + (li * 2 + 0) * dh + h * D;
                    @memcpy(&norm_k, cpu_tmp[row_off..][0..D]);
                    host.rmsNorm(&norm_k, D, ck_norm_f32[li * D ..][0..D], eps);
                    const v_off = t * ckv_m + (li * 2 + 1) * dh + h * D;
                    for (0..D) |di| {
                        const out_idx = (h * Tp + t) * D + di;
                        try testing.expectApproxEqAbs(norm_k[di], @as(f32, k_h[out_idx]), 3e-2 + 3e-3 * @abs(norm_k[di]));
                        try testing.expectApproxEqAbs(cpu_tmp[v_off + di], @as(f32, v_h[out_idx]), 2e-2 + 2e-3 * @abs(cpu_tmp[v_off + di]));
                    }
                }
            }
        }
    }
}

test "Stage 6F co_zero_tails, shifted co_mel_stats, co_rmsnorm_dual_64, and co_linear_h16_w16_half_32x64 match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(6401);
    const random = prng.random();
    const eps: f32 = 1e-5;

    // 1. co_zero_tails: non-contiguous ranges with unaligned starts & lengths
    {
        const total_words: usize = 4096;
        const arena = try ctx.alloc(total_words);
        defer arena.deinit();
        const words: [*]u32 = @ptrCast(arena.floats().ptr);
        for (0..total_words) |i| words[i] = 0xA55A0000 | @as(u32, @intCast(i));

        const ranges = [_]struct { start: u32, len: u32 }{
            .{ .start = 1, .len = 3 },
            .{ .start = 17, .len = 17 },
            .{ .start = 200, .len = 1025 },
            .{ .start = 2001, .len = 513 },
        };
        var max_len: u32 = 0;
        for (ranges) |r| max_len = @max(max_len, r.len);
        const tgs_per: usize = (max_len + 1023) / 1024;
        const pack = struct {
            fn f(r: @TypeOf(ranges[0])) u64 {
                return @as(u64, r.start) | (@as(u64, r.len) << 32);
            }
        }.f;
        try gpu.dispatch(ctx, "co_zero_tails", &.{arena}, &.{
            .w = pack(ranges[0]),
            .s = pack(ranges[1]),
            .b = pack(ranges[2]),
            .bias = pack(ranges[3]),
            .rows = ranges.len,
            .m = @intCast(tgs_per),
        }, ranges.len * tgs_per * 256, 256);
        try ctx.finish();

        for (0..total_words) |i| {
            var in_range = false;
            for (ranges) |r| {
                if (i >= r.start and i < r.start + r.len) {
                    in_range = true;
                    break;
                }
            }
            const want: u32 = if (in_range) 0 else (0xA55A0000 | @as(u32, @intCast(i)));
            try testing.expectEqual(want, words[i]);
        }
    }

    // 2. co_mel_stats (16-TG single-pass shifted variance)
    {
        const T: usize = 73;
        const mels: usize = 128;
        const MEL: usize = 0;
        const STATS: usize = T * mels;
        const arena = try ctx.alloc(STATS + mels * 2);
        defer arena.deinit();
        const mem = arena.floats();
        for (0..T * mels) |i| {
            mem[MEL + i] = -12.0 + (random.float(f32) - 0.5) * 4.5;
        }
        try gpu.dispatch(ctx, "co_mel_stats", &.{arena}, &.{
            .rows = T, .x = MEL, .y = STATS, .n = mels, .eps = eps,
        }, ((mels + 7) / 8) * 256, 256);
        try ctx.finish();

        for (0..mels) |b| {
            var sum: f64 = 0;
            for (0..T) |t| sum += mem[MEL + t * mels + b];
            const mean: f64 = sum / @as(f64, @floatFromInt(T));
            var vsum: f64 = 0;
            for (0..T) |t| {
                const d = mem[MEL + t * mels + b] - mean;
                vsum += d * d;
            }
            const inv_std: f32 = @floatCast(1.0 / (@sqrt(vsum / @as(f64, @floatFromInt(T - 1))) + eps));
            try testing.expectApproxEqAbs(@as(f32, @floatCast(mean)), mem[STATS + b * 2 + 0], 1e-4);
            try testing.expectApproxEqAbs(inv_std, mem[STATS + b * 2 + 1], 1e-4);
        }
    }

    // 3. co_rmsnorm_dual_64 (`n=768` fast path in-place `y==x`, plus `n=1024` general path)
    for ([_]usize{ 768, 1024 }) |d| {
        const rows_n: usize = 5;
        const wbuf = try ctx.alloc(d);
        defer wbuf.deinit();
        fill(random, wbuf.floats(), 1.2);

        const arena = try ctx.alloc(rows_n * d * 2);
        defer arena.deinit();
        const mem = arena.floats();
        fill(random, mem[0 .. rows_n * d], 1.5);
        const cpu_x = try gpa.dupe(f32, mem[0 .. rows_n * d]);
        defer gpa.free(cpu_x);

        const y2_off = rows_n * d;
        try gpu.dispatch(ctx, "co_rmsnorm_dual_64", &.{ wbuf, arena }, &.{
            .bias = 0, .rows = @intCast(rows_n), .x = 0, .xs = @intCast(d),
            .y = 0, .y2 = @intCast(y2_off), .ys = @intCast(d), .n = @intCast(d), .eps = eps,
        }, rows_n * 64, 64);
        try ctx.finish();

        host.rmsNorm(cpu_x, d, wbuf.floats(), eps);
        const yh: [*]const f16 = @ptrCast(@alignCast(mem[y2_off..].ptr));
        for (0..rows_n * d) |i| {
            try testing.expectApproxEqAbs(cpu_x[i], mem[i], 1e-5);
            try testing.expectApproxEqAbs(cpu_x[i], @as(f32, yh[i]), 2e-3 + 2e-3 * @abs(cpu_x[i]));
        }
    }

    // 4. co_linear_h16_w16_half_32x64
    {
        const rows_l: usize = 35;
        const Tp: usize = 64;
        const n: usize = 768;
        const m: usize = 128;

        const wbuf = try ctx.alloc((m * n + 1) / 2);
        defer wbuf.deinit();
        const w_h: [*]f16 = @ptrCast(@alignCast(wbuf.floats().ptr));
        const w_f32 = try gpa.alloc(f32, m * n);
        defer gpa.free(w_f32);
        for (0..m * n) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.6);
            w_h[i] = hv;
            w_f32[i] = @floatCast(hv);
        }

        const X_off: usize = 0;
        const Y_off: usize = (Tp * n + 1) / 2;
        const arena = try ctx.alloc(Y_off + (Tp * m + 1) / 2);
        defer arena.deinit();
        const mem = arena.floats();
        @memset(mem, 0);
        const x_h: [*]f16 = @ptrCast(@alignCast(mem[X_off..].ptr));
        const x_f32 = try gpa.alloc(f32, rows_l * n);
        defer gpa.free(x_f32);
        for (0..rows_l * n) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.8);
            x_h[i] = hv;
            x_f32[i] = @floatCast(hv);
        }

        try gpu.dispatch(ctx, "co_linear_h16_w16_half_32x64", &.{ wbuf, arena }, &.{
            .w = 0, .rows = rows_l, .x = X_off, .xs = n, .y = Y_off, .ys = m, .n = n, .m = m,
        }, gpu.q8Tiles32x64(rows_l, m) * gpu.tile_threads, gpu.tile_threads);
        try ctx.finish();

        const cpu_y = try gpa.alloc(f32, rows_l * m);
        defer gpa.free(cpu_y);
        host.linear(w_f32, null, x_f32, cpu_y, rows_l, n, m);
        const y_h: [*]const f16 = @ptrCast(@alignCast(mem[Y_off..].ptr));
        for (0..rows_l * m) |i| {
            try testing.expectApproxEqAbs(cpu_y[i], @as(f32, y_h[i]), 3e-2 + 3e-3 * @abs(cpu_y[i]));
        }
    }
}

test "Stage 6F nrows=6 batch fast paths and Q8/Q5 decoder kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(6402);
    const random = prng.random();
    const eps: f32 = 1e-5;
    const gs: usize = 64;
    const n: usize = 1024;
    const src_groups = n / gs;

    // 1. nrows = 6 explicit-scalar batch fast paths
    {
        const nrows: usize = 6;
        const mq: usize = 128;
        const mk: usize = 64;
        const mv: usize = 64;
        const mff: usize = 96;
        const mq_g = mq * src_groups;
        const mk_g = mk * src_groups;
        const mff_g = mff * src_groups;

        var off: usize = 0;
        const wq = off;
        off += mq * n;
        const sq = off;
        off += mq_g * 2;
        const bq = off;
        off = (off + mq_g * 2 + 15) & ~@as(usize, 15);
        const wk = off;
        off += mk * n;
        const sk = off;
        off += mk_g * 2;
        const bk = off;
        off = (off + mk_g * 2 + 15) & ~@as(usize, 15);
        const wu = off;
        off += mff * n;
        const su = off;
        off += mff_g * 2;
        const bu = off;
        off = (off + mff_g * 2 + 15) & ~@as(usize, 15);
        const nw_off = off;
        off += n * 4;

        const wbuf = try ctx.alloc((off + 3) / 4);
        defer wbuf.deinit();
        const wq_f = try gpa.alloc(f32, mq * n);
        defer gpa.free(wq_f);
        const wk_f = try gpa.alloc(f32, mk * n);
        defer gpa.free(wk_f);
        const wu_f = try gpa.alloc(f32, mff * n);
        defer gpa.free(wu_f);
        fillQ8Matrix(random, bytesOf(wbuf), wq, sq, bq, mq, n, gs, wq_f);
        fillQ8Matrix(random, bytesOf(wbuf), wk, sk, bk, mk, n, gs, wk_f);
        fillQ8Matrix(random, bytesOf(wbuf), wu, su, bu, mff, n, gs, wu_f);
        fill(random, wbuf.floats()[nw_off / 4 ..][0..n], 1.1);

        var a_at: usize = 0;
        const XF = a_at;
        a_at += nrows * n;
        const XH = a_at;
        a_at += (nrows * n + 1) / 2;
        const YQ = a_at;
        a_at += (nrows * mq + 1) / 2;
        const YK = a_at;
        a_at += (nrows * mk + 1) / 2;
        const YV = a_at;
        a_at += (nrows * mv + 1) / 2;
        const YBH = a_at;
        a_at += (nrows * mq + 1) / 2;
        const YBF = a_at;
        a_at += nrows * mq;
        const YBA = a_at;
        a_at += nrows * mq;
        const YS = a_at;
        a_at += (nrows * mff + 1) / 2;

        const arena = try ctx.alloc(a_at);
        defer arena.deinit();
        const mem = arena.floats();
        fill(random, mem[XF..][0 .. nrows * n], 0.9);
        const cpu_xf = try gpa.dupe(f32, mem[XF..][0 .. nrows * n]);
        defer gpa.free(cpu_xf);
        host.rmsNorm(cpu_xf, n, wbuf.floats()[nw_off / 4 ..][0..n], eps);

        const xh_ptr: [*]f16 = @ptrCast(@alignCast(mem[XH..].ptr));
        const cpu_xh = try gpa.alloc(f32, nrows * n);
        defer gpa.free(cpu_xh);
        for (0..nrows * n) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.8);
            xh_ptr[i] = hv;
            cpu_xh[i] = @floatCast(hv);
        }
        const y_init = try gpa.alloc(f32, nrows * mq);
        defer gpa.free(y_init);
        fill(random, y_init, 0.5);
        @memcpy(mem[YBA..][0 .. nrows * mq], y_init);

        try gpu.dispatch(ctx, "co_dec_qkv_norm_batch_h_q8", &.{ wbuf, arena }, &.{
            .w = wq, .s = sq, .b = bq,
            .w2 = wk, .s2 = sk, .b2 = bk,
            .w3 = wk, .s3 = sk, .b3 = bk,
            .bias = nw_off, .rows = nrows, .x = @intCast(XF),
            .y = @intCast(YQ), .y2 = @intCast(YK), .y3 = @intCast(YV), .n = n, .m = mq, .m2 = mk, .m3 = mv, .group_size = gs, .eps = eps,
        }, (mq + mk + mv) * 32, 256);

        try gpu.dispatch(ctx, "co_gemv_q8_batch_h", &.{ wbuf, arena }, &.{
            .w = wq, .s = sq, .b = bq, .bias = nw_off,
            .rows = nrows, .x = @intCast(XF), .y = @intCast(YBH), .n = n, .m = mq, .group_size = gs, .eps = eps,
            .flags = gpu.flag_norm | gpu.flag_half_out,
        }, mq * 32, 256);

        try gpu.dispatch(ctx, "co_gemv_q8_batch_h", &.{ wbuf, arena }, &.{
            .w = wq, .s = sq, .b = bq,
            .rows = nrows, .x = @intCast(XH), .y = @intCast(YBF), .n = n, .m = mq, .group_size = gs, .flags = 0,
        }, mq * 32, 256);

        try gpu.dispatch(ctx, "co_gemv_q8_batch_h", &.{ wbuf, arena }, &.{
            .w = wq, .s = sq, .b = bq,
            .rows = nrows, .x = @intCast(XH), .y = @intCast(YBA), .n = n, .m = mq, .group_size = gs, .flags = gpu.flag_add,
        }, mq * 32, 256);

        try gpu.dispatch(ctx, "co_gemv_q8_swiglu_norm_batch_h", &.{ wbuf, arena }, &.{
            .w = wu, .s = su, .b = bu,
            .w2 = wq, .s2 = sq, .b2 = bq,
            .bias = nw_off, .rows = nrows, .x = @intCast(XF), .y = @intCast(YS), .n = n, .m = mff, .group_size = gs, .eps = eps,
        }, mff * 32, 256);
        try ctx.finish();

        const yq_h: [*]const f16 = @ptrCast(@alignCast(mem[YQ..].ptr));
        const yk_h: [*]const f16 = @ptrCast(@alignCast(mem[YK..].ptr));
        const yv_h: [*]const f16 = @ptrCast(@alignCast(mem[YV..].ptr));
        const ybh_h: [*]const f16 = @ptrCast(@alignCast(mem[YBH..].ptr));
        const ys_h: [*]const f16 = @ptrCast(@alignCast(mem[YS..].ptr));
        for (0..nrows) |row| {
            const xn_row = cpu_xf[row * n ..][0..n];
            const xh_row = cpu_xh[row * n ..][0..n];
            for (0..mq) |r| {
                const want_n = host.dot(wq_f[r * n ..][0..n], xn_row);
                try testing.expectApproxEqAbs(want_n, @as(f32, yq_h[row * mq + r]), 8e-3 + 2e-3 * @abs(want_n));
                try testing.expectApproxEqAbs(want_n, @as(f32, ybh_h[row * mq + r]), 8e-3 + 2e-3 * @abs(want_n));
                const want_h = host.dot(wq_f[r * n ..][0..n], xh_row);
                try testing.expectApproxEqAbs(want_h, mem[YBF + row * mq + r], 3e-3 + 1e-3 * @abs(want_h));
                try testing.expectApproxEqAbs(y_init[row * mq + r] + want_h, mem[YBA + row * mq + r], 3e-3 + 1e-3 * @abs(want_h));
            }
            for (0..mk) |r| {
                const want_k = host.dot(wk_f[r * n ..][0..n], xn_row);
                try testing.expectApproxEqAbs(want_k, @as(f32, yk_h[row * mk + r]), 8e-3 + 2e-3 * @abs(want_k));
                try testing.expectApproxEqAbs(want_k, @as(f32, yv_h[row * mv + r]), 8e-3 + 2e-3 * @abs(want_k));
            }
            for (0..mff) |r| {
                const g = host.dot(wu_f[r * n ..][0..n], xn_row);
                const u = host.dot(wq_f[r * n ..][0..n], xn_row);
                const want_s = host.silu(g) * u;
                try testing.expectApproxEqAbs(want_s, @as(f32, ys_h[row * mff + r]), 1.5e-2 + 2e-3 * @abs(want_s));
            }
        }
    }

    // 2. Stage 6F LM head tie-breaking + warp-parallel `co_dec_next`
    {
        const V: usize = 53; // non-multiple of 32 to exercise boundary masks & tie-breaking
        const max_m = V;
        const nw_off: usize = ((max_m * n + max_m * src_groups * 4 + 15) & ~@as(usize, 15));
        const w_off: usize = 0;
        const s_off: usize = max_m * n;
        const b_off: usize = s_off + max_m * src_groups * 2;
        const wbuf = try ctx.alloc((nw_off + n * 4 + 3) / 4);
        defer wbuf.deinit();

        const w_f = try gpa.alloc(f32, V * n);
        defer gpa.free(w_f);
        fillQ8Matrix(random, bytesOf(wbuf), w_off, s_off, b_off, V, n, gs, w_f);
        for (0..n) |i| wbuf.floats()[nw_off / 4 + i] = 0.8 + @as(f32, @floatFromInt(i % 5)) * 0.1;

        // Set rows 2 and 19 to identical large weights to test deterministic smaller-index tie-breaking.
        const wb = bytesOf(wbuf);
        @memset(wb[w_off + 2 * n ..][0..n], 120);
        @memset(wb[w_off + 19 * n ..][0..n], 120);
        const s_h: [*]f16 = @ptrCast(@alignCast(wb[s_off..].ptr));
        const b_h: [*]f16 = @ptrCast(@alignCast(wb[b_off..].ptr));
        for (0..src_groups) |g| {
            s_h[2 * src_groups + g] = @floatCast(@as(f32, 0.05));
            b_h[2 * src_groups + g] = @floatCast(@as(f32, 0.0));
            s_h[19 * src_groups + g] = @floatCast(@as(f32, 0.05));
            b_h[19 * src_groups + g] = @floatCast(@as(f32, 0.0));
        }

        const X_off: usize = 0;
        const LP_off: usize = n;
        const X_NEXT_off: usize = LP_off + 64 * 2;
        const arena = try ctx.alloc(X_NEXT_off + n);
        defer arena.deinit();
        const mem = arena.floats();
        for (0..n) |i| mem[X_off + i] = 0.25 + @as(f32, @floatFromInt(i % 7)) * 0.05;

        const ctrl_toks: usize = 30;
        const ctrl_st: usize = 32;
        const ctrl_buf = try ctx.alloc(ctrl_st + 8);
        defer ctrl_buf.deinit();
        const ctrl_u32: [*]u32 = @ptrCast(ctrl_buf.floats().ptr);
        for (0..30) |i| ctrl_u32[i] = 7;
        ctrl_u32[ctrl_st + 0] = 0;
        ctrl_u32[ctrl_st + 1] = 0;
        ctrl_u32[ctrl_st + 2] = 16;
        ctrl_u32[ctrl_st + 3] = 5; // eos != 2

        const num_pairs: u32 = @intCast((V + 15) / 16);
        try gpu.dispatch(ctx, "co_dec_lm_head_argmax_2r_tg_q8", &.{ wbuf, arena }, &.{
            .w = w_off, .s = s_off, .b = b_off, .bias = nw_off,
            .x = X_off, .y = LP_off, .n = n, .m = V, .group_size = gs,
        }, @as(usize, num_pairs) * 256, 256);

        try gpu.dispatch(ctx, "co_dec_next", &.{ wbuf, arena, ctrl_buf }, &.{
            .w = w_off, .s = s_off, .b = b_off,
            .x = LP_off, .y = ctrl_toks, .z = ctrl_st, .v = X_NEXT_off,
            .n = n, .m = num_pairs, .rows = 10, .dim = V, .group_size = gs,
        }, 256, 256);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 2), ctrl_u32[ctrl_toks + 1]);
        try testing.expectEqual(@as(u32, 0), ctrl_u32[ctrl_st + 1]);
        try testing.expectEqual(@as(u32, 7), ctrl_u32[0]);
        const want_embed: f32 = @as(f32, @as(f16, 0.05)) * 120.0;
        for (0..n) |i| try testing.expectApproxEqAbs(want_embed, mem[X_NEXT_off + i], 1e-5);

        // Test warp-parallel co_dec_next across > 256 partials (m=513) + EOS indirect zeroing
        const big_pairs: usize = 513;
        const big_arena = try ctx.alloc(big_pairs * 2 + n);
        defer big_arena.deinit();
        const bmem = big_arena.floats();
        const bpairs: [*]struct { val: f32, idx: u32 } = @ptrCast(@alignCast(bmem.ptr));
        for (0..big_pairs) |pi| {
            bpairs[pi] = .{ .val = -1.0, .idx = @intCast(pi) };
        }
        bpairs[300] = .{ .val = 12.5, .idx = 41 };
        bpairs[512] = .{ .val = 12.5, .idx = 19 }; // earlier vocab index on later partial must win!
        ctrl_u32[ctrl_st + 0] = 0;
        ctrl_u32[ctrl_st + 1] = 0;
        ctrl_u32[ctrl_st + 3] = 19; // triggers EOS & indirect zeroing
        try gpu.dispatch(ctx, "co_dec_next", &.{ wbuf, big_arena, ctrl_buf }, &.{
            .w = w_off, .s = s_off, .b = b_off,
            .x = 0, .y = ctrl_toks, .z = ctrl_st, .v = big_pairs * 2,
            .n = n, .m = big_pairs, .rows = 10, .dim = V, .group_size = gs,
        }, 256, 256);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 19), ctrl_u32[ctrl_toks + 1]);
        try testing.expectEqual(@as(u32, 1), ctrl_u32[ctrl_st + 1]);
        for (0..30) |i| try testing.expectEqual(@as(u32, 0), ctrl_u32[i]);
    }

    // 3. Stage 6F zero-barrier Q5 kernel (`co_gemv_q5_h2f_add_1r`) for n=1024 and n=3072
    for ([_]struct { n: usize, m: usize, kname: [:0]const u8, grp: usize, rows_per_tg: usize }{
        .{ .n = 1024, .m = 135, .kname = "co_gemv_q5_h2f_add_1r", .grp = 128, .rows_per_tg = 4 },
        .{ .n = 3072, .m = 73, .kname = "co_gemv_q5_h2f_add_1r", .grp = 128, .rows_per_tg = 4 },
    }) |tc| {
        const sgroups = tc.n / gs;
        const q8_w: usize = 0;
        const q8_s: usize = tc.m * tc.n;
        const q8_b: usize = q8_s + tc.m * sgroups * 2;
        const wbuf = try ctx.alloc((q8_b + tc.m * sgroups * 2 + 3) / 4);
        defer wbuf.deinit();
        const w_q8 = try gpa.alloc(f32, tc.m * tc.n);
        defer gpa.free(w_q8);
        fillQ8Matrix(random, bytesOf(wbuf), q8_w, q8_s, q8_b, tc.m, tc.n, gs, w_q8);

        const lay = reserveQ5Layout(0, tc.m, tc.n);
        const qbuf = try ctx.alloc(@max(lay.total, 256) / 4);
        defer qbuf.deinit();
        const w_q5 = try gpa.alloc(f32, tc.m * tc.n);
        defer gpa.free(w_q5);
        try repackAndDequantQ5(ctx, wbuf, qbuf, q8_w, q8_s, q8_b, lay.q5, tc.m, tc.n, gs, w_q5);

        const Y_off: usize = ((tc.n + 1) / 2 + 3) & ~@as(usize, 3);
        const arena = try ctx.alloc(Y_off + tc.m);
        defer arena.deinit();
        const mem = arena.floats();
        const cpu_x = try gpa.alloc(f32, tc.n);
        defer gpa.free(cpu_x);
        const hx: [*]f16 = @ptrCast(@alignCast(mem.ptr));
        for (0..tc.n) |i| {
            const hv: f16 = @floatCast((random.float(f32) - 0.5) * 0.8);
            hx[i] = hv;
            cpu_x[i] = @floatCast(hv);
        }
        const y_init = try gpa.alloc(f32, tc.m);
        defer gpa.free(y_init);
        fill(random, y_init, 0.4);
        @memcpy(mem[Y_off..][0..tc.m], y_init);

        const tgs = (tc.m + tc.rows_per_tg - 1) / tc.rows_per_tg;
        try gpu.dispatch(ctx, tc.kname, &.{ qbuf, arena }, &.{
            .w = lay.q5.w, .s = lay.q5.s, .x = 0, .y = @intCast(Y_off),
            .n = @intCast(tc.n), .m = @intCast(tc.m), .flags = gpu.flag_add,
        }, tgs * tc.grp, tc.grp);
        try ctx.finish();
        for (0..tc.m) |r| {
            const want = y_init[r] + host.dot(w_q5[r * tc.n ..][0..tc.n], cpu_x);
            try testing.expectApproxEqAbs(want, mem[Y_off + r], 3e-2);
        }

        try gpu.dispatch(ctx, tc.kname, &.{ qbuf, arena }, &.{
            .w = lay.q5.w, .s = lay.q5.s, .x = 0, .y = @intCast(Y_off),
            .n = @intCast(tc.n), .m = @intCast(tc.m), .flags = 0,
        }, tgs * tc.grp, tc.grp);
        try ctx.finish();
        for (0..tc.m) |r| {
            const want = host.dot(w_q5[r * tc.n ..][0..tc.n], cpu_x);
            try testing.expectApproxEqAbs(want, mem[Y_off + r], 2e-2);
        }
    }
}

test "Hybrid Metal 3/Metal 4 backend selection matches hardware and overrides" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    const m4_env = if (std.c.getenv("NANO_METAL4")) |raw| std.mem.span(raw) else "";
    const mpp_env = if (std.c.getenv("NANO_COHERE_MPP")) |raw| std.mem.span(raw) else "";
    const is_apple10 = gpu.isApple10(ctx);
    const has_6gb = ctx.recommendedWorkingSetSize() >= @as(u64, 6) * 1024 * 1024 * 1024;
    const auto_m4 = m4_env.len == 0 or std.mem.eql(u8, m4_env, "auto");
    const want_m4 = std.mem.eql(u8, m4_env, "1") or std.mem.eql(u8, m4_env, "spin") or
        (auto_m4 and is_apple10 and has_6gb);
    try testing.expectEqual(want_m4, gpu.isMetal4(ctx));

    if (std.mem.eql(u8, mpp_env, "0")) {
        try testing.expectEqual(@as(u8, 0), gpu.mppMode(ctx));
    } else if (std.mem.eql(u8, mpp_env, "1")) {
        try testing.expectEqual(@as(u8, 1), gpu.mppMode(ctx));
    } else if (std.mem.eql(u8, mpp_env, "auto")) {
        if (gpu.mppMode(ctx) > 0) {
            try testing.expectEqual(if (is_apple10) @as(u8, 1) else @as(u8, 2), gpu.mppMode(ctx));
        }
    } else if (std.mem.eql(u8, m4_env, "0") or !is_apple10 or !has_6gb) {
        try testing.expectEqual(@as(u8, 0), gpu.mppMode(ctx));
    }

    const name = gpu.backendName(ctx);
    try testing.expect(name.len > 0);
}

test "Cohere 2B (D=160, d=1280) rmsnorm, qknorm_rope160, and flash_attn160 kernels match CPU" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng: std.Random.DefaultPrng = .init(9442);
    const random = prng.random();
    const eps: f32 = 2.44140625e-10;
    const theta: f32 = 10000.0;
    const H: usize = 8;
    const D: usize = 160;
    const d: usize = H * D; // 1280

    for ([_]usize{ 5, 37 }) |T| {
        const Tp: usize = ((T + 31) / 32) * 32;

        // 1. co_rmsnorm_half_64 and co_rmsnorm_dual_64 at n = 1280
        {
            const wbuf = try ctx.alloc(d);
            defer wbuf.deinit();
            fill(random, wbuf.floats(), 1.1);
            const arena = try ctx.alloc(T * d * 3);
            defer arena.deinit();
            fill(random, arena.floats()[0 .. T * d], 1.4);
            const cpu_x = try gpa.dupe(f32, arena.floats()[0 .. T * d]);
            defer gpa.free(cpu_x);
            host.rmsNorm(cpu_x, d, wbuf.floats(), eps);

            const YF = T * d;
            const YH = YF + T * d;
            const YH2 = YH + (T * d) / 2;
            try gpu.dispatch(ctx, "co_rmsnorm_dual_64", &.{ wbuf, arena }, &.{
                .bias = 0, .rows = @intCast(T), .x = 0, .xs = @intCast(d),
                .y = @intCast(YF), .y2 = @intCast(YH), .ys = @intCast(d),
                .n = @intCast(d), .eps = eps,
            }, T * 64, 64);
            try gpu.dispatch(ctx, "co_rmsnorm_half_64", &.{ wbuf, arena }, &.{
                .bias = 0, .rows = @intCast(T), .x = 0, .xs = @intCast(d),
                .y = @intCast(YH2), .ys = @intCast(d),
                .n = @intCast(d), .eps = eps,
            }, T * 64, 64);
            try ctx.finish();

            const yh: [*]const f16 = @ptrCast(@alignCast(arena.floats()[YH..].ptr));
            const yh2: [*]const f16 = @ptrCast(@alignCast(arena.floats()[YH2..].ptr));
            for (0 .. T * d) |i| {
                try testing.expectApproxEqAbs(cpu_x[i], arena.floats()[YF + i], 2e-4);
                try testing.expectApproxEqAbs(cpu_x[i], @as(f32, yh[i]), 3e-3);
                try testing.expectApproxEqAbs(cpu_x[i], @as(f32, yh2[i]), 3e-3);
            }
        }

        // 2. co_qknorm_rope160_half + co_flash_attn160_half_8k + co_flash_attn160 (FP32)
        {
            const wbuf = try ctx.alloc(2 * D);
            defer wbuf.deinit();
            fill(random, wbuf.floats(), 1.1);
            const qn_off = 0;
            const kn_off = D * 4;

            const rope_cs = try ctx.alloc(Tp * D);
            defer rope_cs.deinit();
            for (0..Tp) |p_i| for (0..D / 2) |i| {
                const inv = 1.0 / std.math.pow(f64, @floatCast(theta), @as(f64, @floatFromInt(2 * i)) / @as(f64, D));
                const a = @as(f64, @floatFromInt(p_i)) * inv;
                rope_cs.floats()[(p_i * (D / 2) + i) * 2] = @floatCast(@cos(a));
                rope_cs.floats()[(p_i * (D / 2) + i) * 2 + 1] = @floatCast(@sin(a));
            };

            const Q_F = Tp * d * 2;
            const K_F = Q_F + Tp * d;
            const V_F = K_F + Tp * d;
            const O_F = V_F + Tp * d;
            const arena = try ctx.alloc(O_F + Tp * d);
            defer arena.deinit();
            const mem = arena.floats();
            @memset(mem, 0);
            const Q = 0;
            const Kk = (Tp * d) / 2;
            const Vv = Kk + (Tp * d) / 2;
            const O = Vv + (Tp * d) / 2;

            const qh: [*]f16 = @ptrCast(@alignCast(mem[Q..].ptr));
            const kh: [*]f16 = @ptrCast(@alignCast(mem[Kk..].ptr));
            const vh: [*]f16 = @ptrCast(@alignCast(mem[Vv..].ptr));
            const oh: [*]const f16 = @ptrCast(@alignCast(mem[O..].ptr));

            const cpu_q = try gpa.alloc(f32, T * d);
            defer gpa.free(cpu_q);
            const cpu_k = try gpa.alloc(f32, T * d);
            defer gpa.free(cpu_k);
            const cpu_v = try gpa.alloc(f32, T * d);
            defer gpa.free(cpu_v);
            fill(random, cpu_q, 1.2);
            fill(random, cpu_k, 1.2);
            fill(random, cpu_v, 1.2);
            for (0 .. T * d) |i| {
                qh[i] = @floatCast(cpu_q[i]);
                kh[i] = @floatCast(cpu_k[i]);
                vh[i] = @floatCast(cpu_v[i]);
                cpu_q[i] = @floatCast(qh[i]);
                cpu_k[i] = @floatCast(kh[i]);
                cpu_v[i] = @floatCast(vh[i]);
                mem[V_F + i] = cpu_v[i];
            }

            const h_tiles = (2 * H + 3) / 4;
            try gpu.dispatch(ctx, "co_qknorm_rope160_half", &.{ wbuf, arena, rope_cs }, &.{
                .bias = qn_off, .w = kn_off, .rows = @intCast(T), .x = Q, .xs = @intCast(d),
                .z = @intCast(Kk), .zs = @intCast(d), .heads = @intCast(H), .dim = @intCast(D), .pos = 0, .eps = eps,
            }, T * h_tiles * 128, 128);

            const scale = 1.0 / @sqrt(@as(f32, D));
            try gpu.dispatch(ctx, "co_flash_attn160_half_8k", &.{arena}, &.{
                .rows = @intCast(T), .x = Q, .xs = @intCast(d), .z = @intCast(Kk), .zs = @intCast(d),
                .v = @intCast(Vv), .vs = @intCast(d), .y = @intCast(O), .ys = @intCast(d),
                .heads = @intCast(H), .dim = @intCast(D), .scale = scale,
            }, H * ((T + 31) / 32) * 128, 128);
            try ctx.finish();

            host.rmsNorm(cpu_q, D, wbuf.floats()[0..D], eps);
            host.rmsNorm(cpu_k, D, wbuf.floats()[D..][0..D], eps);
            for (0..T) |t| {
                host.ropeHalfSplit(cpu_q[t * d ..][0..d], H, D, t, theta);
                host.ropeHalfSplit(cpu_k[t * d ..][0..d], H, D, t, theta);
                @memcpy(mem[Q_F + t * d ..][0..d], cpu_q[t * d ..][0..d]);
                @memcpy(mem[K_F + t * d ..][0..d], cpu_k[t * d ..][0..d]);
            }

            try gpu.dispatch(ctx, "co_flash_attn160", &.{arena}, &.{
                .rows = @intCast(T), .x = @intCast(Q_F), .xs = @intCast(d), .z = @intCast(K_F), .zs = @intCast(d),
                .v = @intCast(V_F), .vs = @intCast(d), .y = @intCast(O_F), .ys = @intCast(d),
                .heads = @intCast(H), .dim = @intCast(D), .scale = scale,
            }, H * ((T + 31) / 32) * 128, 128);
            try ctx.finish();

            for (0 .. T * d) |i| {
                try testing.expectApproxEqAbs(cpu_q[i], @as(f32, qh[i]), 3e-3);
                try testing.expectApproxEqAbs(cpu_k[i], @as(f32, kh[i]), 3e-3);
            }
            const scores = try gpa.alloc(f32, T);
            defer gpa.free(scores);
            for (0..H) |h| for (0..T) |i| {
                var top: f32 = -std.math.inf(f32);
                for (0..T) |j| {
                    scores[j] = host.dot(cpu_q[i * d + h * D ..][0..D], cpu_k[j * d + h * D ..][0..D]) * scale;
                    top = @max(top, scores[j]);
                }
                var sum_e: f32 = 0;
                for (scores) |*s| { s.* = @exp(s.* - top); sum_e += s.*; }
                for (0..D) |e| {
                    var acc: f32 = 0;
                    for (0..T) |j| acc += (scores[j] / sum_e) * cpu_v[j * d + h * D + e];
                    try testing.expectApproxEqAbs(acc, @as(f32, oh[i * d + h * D + e]), 4e-3);
                    try testing.expectApproxEqAbs(acc, mem[O_F + i * d + h * D + e], 4e-3);
                }
            };
        }
    }
}

test "metal context survives open, dispatch, and close across threads" {
    const State = struct {
        ctx: ?metal.Context = null,
        arena: ?metal.Buffer = null,
        err: ?anyerror = null,
        dev_name_len: usize = 0,
    };

    // Case 1: open + dispatch on worker 1, dispatch + finish + close on worker 2.
    var s1: State = .{};
    const t1 = try std.Thread.spawn(.{}, struct {
        fn run(st: *State) void {
            const ctx = gpu.open() catch |e| {
                st.err = e;
                return;
            };
            const arena = ctx.alloc(64) catch |e| {
                ctx.deinit();
                st.err = e;
                return;
            };
            @memset(arena.floats(), -1);
            gpu.dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 16, .scale = 0.5 }, 32, 32) catch |e| {
                arena.deinit();
                ctx.deinit();
                st.err = e;
                return;
            };
            ctx.finish() catch |e| {
                arena.deinit();
                ctx.deinit();
                st.err = e;
                return;
            };
            st.dev_name_len = ctx.deviceName().len;
            st.ctx = ctx;
            st.arena = arena;
        }
    }.run, .{&s1});
    t1.join();
    if (s1.err) |e| return e;
    try testing.expect(s1.dev_name_len > 0);

    var s2: State = .{ .ctx = s1.ctx, .arena = s1.arena };
    const t2 = try std.Thread.spawn(.{}, struct {
        fn run(st: *State) void {
            const ctx = st.ctx.?;
            const arena = st.arena.?;
            defer ctx.deinit();
            defer arena.deinit();
            st.dev_name_len = ctx.deviceName().len;
            gpu.dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 32, .scale = 0.25 }, 32, 32) catch |e| {
                st.err = e;
                return;
            };
            ctx.finish() catch |e| {
                st.err = e;
                return;
            };
            if (arena.floats()[16 + 7] != 3.5 or arena.floats()[32 + 7] != 1.75) {
                st.err = error.UnexpectedResult;
            }
        }
    }.run, .{&s2});
    t2.join();
    if (s2.err) |e| return e;
    try testing.expect(s2.dev_name_len > 0);

    // Case 2: open on main thread, dispatch on worker 3, close on worker 4.
    const ctx_main = try gpu.open();
    const buf_main = try ctx_main.alloc(64);
    @memset(buf_main.floats(), -1);

    var s3: State = .{ .ctx = ctx_main, .arena = buf_main };
    const t3 = try std.Thread.spawn(.{}, struct {
        fn run(st: *State) void {
            const ctx = st.ctx.?;
            const arena = st.arena.?;
            gpu.dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 0, .scale = 1.0 }, 32, 32) catch |e| {
                st.err = e;
                return;
            };
            ctx.finish() catch |e| {
                st.err = e;
                return;
            };
        }
    }.run, .{&s3});
    t3.join();

    var s4: State = .{ .ctx = ctx_main, .arena = buf_main };
    const t4 = try std.Thread.spawn(.{}, struct {
        fn run(st: *State) void {
            st.dev_name_len = st.ctx.?.deviceName().len;
            st.arena.?.deinit();
            st.ctx.?.deinit();
        }
    }.run, .{&s4});
    t4.join();
    if (s3.err) |e| return e;
    try testing.expect(s4.dev_name_len > 0);
}
