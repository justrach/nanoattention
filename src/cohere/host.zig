//! Host-side float32 arithmetic and checkpoint tensor loading for Cohere ASR.
const std = @import("std");
const weights = @import("weights");

pub const Store = weights.Store;

/// Loads any checkpoint tensor (F32, F16, BF16, or affine Q8_0 U8) as float32.
pub fn tensor(gpa: std.mem.Allocator, store: *const Store, name: []const u8, shape: []const usize) ![]f32 {
    const w = store.get(name, shape) catch |err| {
        std.debug.print("cohere: tensor {s}: {s}\n", .{ name, @errorName(err) });
        return err;
    };
    defer if (w.quant != null) store.allocator.free(w.tensor.shape);
    var count: usize = 1;
    for (shape) |d| count *= d;
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    const base: [*]const u8 = @ptrCast(w.buffer.floats().ptr);
    const data = base + w.tensor.offset;
    if (w.quant) |q| {
        if (q.bits != 8 or w.tensor.dtype != .u8) return error.UnsupportedQuantization;
        const scales: [*]const u8 = @as([*]const u8, @ptrCast(q.scales.floats().ptr)) + q.scale_offset;
        const biases: [*]const u8 = @as([*]const u8, @ptrCast(q.biases.floats().ptr)) + q.bias_offset;
        const group = q.group_size;
        var g: usize = 0;
        while (g * group < count) : (g += 1) {
            const scale = float(scales, q.scale_dtype, g);
            const bias = float(biases, q.bias_dtype, g);
            for (out[g * group ..][0..group], data[g * group ..][0..group]) |*o, code| {
                o.* = scale * @as(f32, @floatFromInt(code)) + bias;
            }
        }
    } else {
        const dtype: u32 = @backingInt(w.tensor.dtype);
        for (out, 0..) |*o, i| o.* = float(data, dtype, i);
    }
    return out;
}

pub fn float(p: [*]const u8, dtype: u32, i: usize) f32 {
    return switch (dtype) {
        0 => @bitCast(std.mem.readInt(u32, p[i * 4 ..][0..4], .little)),
        1 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[i * 2 ..][0..2], .little)))),
        else => @bitCast(@as(u32, std.mem.readInt(u16, p[i * 2 ..][0..2], .little)) << 16),
    };
}

const Lanes = 16;
const V = @Vector(Lanes, f32);

pub fn dot(a: []const f32, b: []const f32) f32 {
    var acc: [4]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * Lanes <= a.len) : (i += 4 * Lanes) {
        inline for (0..4) |k| acc[k] = @mulAdd(V, a[i + k * Lanes ..][0..Lanes].*, b[i + k * Lanes ..][0..Lanes].*, acc[k]);
    }
    var sum = @reduce(.Add, acc[0] + acc[1] + acc[2] + acc[3]);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub fn linear(w: []const f32, bias: ?[]const f32, x: []const f32, y: []f32, rows: usize, n: usize, m: usize) void {
    std.debug.assert(w.len == m * n and x.len >= rows * n and y.len >= rows * m);
    const Job = struct {
        w: []const f32,
        bias: ?[]const f32,
        x: []const f32,
        y: []f32,
        n: usize,
        m: usize,
        fn run(j: @This(), from: usize, to: usize) void {
            for (from..to) |t| {
                const xr = j.x[t * j.n ..][0..j.n];
                const yr = j.y[t * j.m ..][0..j.m];
                for (yr, 0..) |*o, r| o.* = dot(j.w[r * j.n ..][0..j.n], xr) + (if (j.bias) |b| b[r] else 0);
            }
        }
    };
    const job: Job = .{ .w = w, .bias = bias, .x = x, .y = y, .n = n, .m = m };
    const cores = @min(rows, @min(16, std.Thread.getCpuCount() catch 4));
    if (cores <= 1 or rows * n * m < 1 << 22) return job.run(0, rows);
    var threads: [16]?std.Thread = @splat(null);
    const each = (rows + cores - 1) / cores;
    for (0..cores) |c| {
        const from = c * each;
        const to = @min(rows, from + each);
        if (from >= to) break;
        threads[c] = std.Thread.spawn(.{}, Job.run, .{ job, from, to }) catch {
            job.run(from, to);
            continue;
        };
    }
    for (threads) |t| if (t) |thread| thread.join();
}

pub fn rmsNorm(x: []f32, width: usize, weight: []const f32, eps: f32) void {
    std.debug.assert(x.len % width == 0 and weight.len == width);
    var at: usize = 0;
    while (at < x.len) : (at += width) {
        const row = x[at..][0..width];
        var ss: f32 = 0;
        for (row) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(width)) + eps);
        for (row, weight) |*v, w| v.* = (v.* * inv) * w;
    }
}

/// Half-split RoPE in place on `vec` [heads * dim] at position `pos`.
pub fn ropeHalfSplit(vec: []f32, heads: usize, dim: usize, pos: usize, theta: f32) void {
    const half = dim / 2;
    const fpos: f64 = @floatFromInt(pos);
    const fdim: f64 = @floatFromInt(dim);
    const ftheta: f64 = @floatCast(theta);
    for (0..half) |i| {
        const inv = 1.0 / std.math.pow(f64, ftheta, @as(f64, @floatFromInt(2 * i)) / fdim);
        const angle = fpos * inv;
        const cs: f32 = @floatCast(@cos(angle));
        const sn: f32 = @floatCast(@sin(angle));
        for (0..heads) |h| {
            const a = vec[h * dim + i];
            const b = vec[h * dim + half + i];
            vec[h * dim + i] = a * cs - b * sn;
            vec[h * dim + half + i] = b * cs + a * sn;
        }
    }
}

pub fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}
