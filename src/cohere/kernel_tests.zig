//! Headless Metal kernel unit tests for Cohere Transcribe 2.0 Nano
//! against plain CPU float32 arithmetic on non-tile-aligned dimensions.
const std = @import("std");
const metal = @import("weights").metal;
const gpu = @import("gpu.zig");
const host = @import("host.zig");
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
            try testing.expectApproxEqAbs(acc, arena.floats()[O + i * d + h * dim + e], 2e-4);
        }
    };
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
