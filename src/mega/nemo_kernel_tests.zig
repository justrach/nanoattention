//! Headless Metal parity tests for Mistral 5 / NemoChonk kernels in nemo_decode.metal.
//! All 8 suites compare against CPU FP64 references, including tight 2B/1B-aligned allocations.
const std = @import("std");
const gpu = @import("gpu.zig");
const ir = @import("ir.zig");
const nemo_packed = @import("nemo_packed.zig");
const nemo_exec = @import("nemo_exec.zig");
const nemo_moe_prefill = @import("nemo_moe_prefill.zig");
const nemo_gdp_prefill = @import("nemo_gdp_prefill.zig");
const nemo_dsa_prefill = @import("nemo_dsa_prefill.zig");
const exec = @import("exec.zig");
const kv_cartridge = @import("kv_cartridge.zig");
const mistral5 = @import("mistral5.zig");
const nemo_mtp = @import("nemo_mtp.zig");
const nemo_spec = @import("nemo_spec.zig");
const weights = @import("weights");
const metal = weights.metal;
const testing = std.testing;

const e2m1_lut = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
const RandWeight = struct { buf: metal.Buffer, vals: []f32 };
const Env = struct {
    aa: std.heap.ArenaAllocator,
    ctx: metal.Context,
    r: std.Random.DefaultPrng,
    bufs: std.ArrayListUnmanaged(metal.Buffer) = .empty,
    fn init(seed: u64) !Env {
        return .{ .aa = .init(testing.allocator), .ctx = try gpu.open(), .r = .init(seed) };
    }
    fn deinit(self: *Env) void {
        for (self.bufs.items) |b| b.deinit();
        self.bufs.deinit(testing.allocator);
        self.ctx.deinit();
        self.aa.deinit();
    }
    fn a(self: *Env) std.mem.Allocator {
        return self.aa.allocator();
    }
    fn track(self: *Env, b: metal.Buffer) !metal.Buffer {
        errdefer b.deinit();
        try self.bufs.append(testing.allocator, b);
        return b;
    }
    fn alloc(self: *Env, words: usize) !metal.Buffer {
        return self.track(try self.ctx.alloc(words));
    }
    fn fill(self: *Env, out: []f32, scale: f32) void {
        for (out) |*v| v.* = self.r.random().floatNorm(f32) * scale;
    }
    fn tightBuf(self: *Env, off: usize, payload: []const u8) !metal.Buffer {
        const b = try self.track(try self.ctx.allocBytes(off + payload.len));
        if (off > 0) {
            const pre = try self.a().alloc(u8, off);
            @memset(pre, 0xA5);
            try b.upload(self.ctx, 0, pre);
        }
        try b.upload(self.ctx, off, payload);
        return b;
    }
    fn weightBuf(self: *Env, vals: []const f32, dt: u32, off: usize) !metal.Buffer {
        const raw = try self.a().alloc(u8, vals.len * (if (dt == 0) @as(usize, 4) else 2));
        for (vals, 0..) |v, i| switch (dt) {
            0 => std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(v), .little),
            1 => std.mem.writeInt(u16, raw[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            2 => std.mem.writeInt(u16, raw[i * 2 ..][0..2], if (std.math.isNan(v)) 0x7fc0 else @intCast(@as(u32, @bitCast(mkBf16(v))) >> 16), .little),
            else => unreachable,
        };
        return self.tightBuf(off, raw);
    }
    fn randW(self: *Env, len: usize, scale: f32, dt: u32, off: usize) !RandWeight {
        const vals = try self.a().alloc(f32, len);
        self.fill(vals, scale);
        return .{ .buf = try self.weightBuf(vals, dt, off), .vals = vals };
    }
    fn randBytes(self: *Env, len: usize, lo: u8, hi: u8) ![]u8 {
        const out = try self.a().alloc(u8, len);
        for (out) |*b| b.* = self.r.random().intRangeAtMost(u8, lo, hi);
        return out;
    }
    fn res(self: *Env, w: metal.Buffer, s: metal.Buffer, t: *const nemo_packed.ExpertTable) !void {
        try self.ctx.resident(w);
        try self.ctx.resident(s);
        try t.resident(self.ctx);
    }
    fn run(self: *Env, k: [:0]const u8, bufs: []const metal.Buffer, p: anytype, grid: usize, tg: usize) !void {
        try gpu.dispatch(self.ctx, k, bufs, p, grid, tg);
        try self.ctx.finish();
    }
};

fn mkBf16(v: f32) f32 {
    const b: u32 = @bitCast(v);
    if ((b & 0x7f80_0000) == 0x7f80_0000) return v;
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff_0000);
}
fn sigmoid64(x: f64) f64 {
    const y = 1.0 / (1.0 + @exp(@abs(x)));
    return if (x < 0.0) y else 1.0 - y;
}
fn softplus64(x: f64) f64 {
    return if (x > 20.0) x else if (x < -20.0) @exp(x) else @log(1.0 + @exp(x));
}
fn e8m0Scale(e: u8) f32 {
    return @bitCast(@as(u32, if (e == 0) 0x0040_0000 else if (e == 255) 0x7fc0_0000 else @as(u32, e) << 23));
}
fn clampedRelu2(v: f32, limit: f32, rb: bool) f32 {
    var z: f32 = if (rb) mkBf16(v) else v;
    if (limit > 0.0) z = if (rb) mkBf16(limit * std.math.tanh(z / limit)) else limit * std.math.tanh(z / limit);
    z = if (z > 0.0) z else 0.0;
    return if (rb) mkBf16(z * z) else z * z;
}
fn qv(v: f32, dt: u32) f64 {
    return switch (dt) {
        0 => v,
        1 => @as(f32, @floatCast(@as(f16, @floatCast(v)))),
        2 => mkBf16(v),
        else => unreachable,
    };
}
fn l2Inv(x: []const f32, eps: f64) f64 {
    var sq: f64 = 0;
    for (x) |v| sq += @as(f64, v) * v;
    return 1.0 / @sqrt(sq + eps);
}
fn close(expected: f64, actual: f32, tol: f64) !void {
    const err = @abs(expected - @as(f64, actual));
    if (!std.math.isFinite(actual) or err > tol * (1.0 + @abs(expected))) {
        std.debug.print("expected {d} got {d} (err {d})\n", .{ expected, actual, err });
        return error.TestExpectedApproxEq;
    }
}
fn checkRms(mix: []const f64, nw: []const f32, dt: u32, eps: f32, out: []const f32) !void {
    var sq: f64 = 0;
    for (mix) |m| sq += m * m;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(mix.len)) + eps);
    for (mix, 0..) |m, c| try close(m * inv * qv(nw[c], dt), out[c], 1e-4);
}
fn wideMix(src: []const f32, rl: []const f32, dt: u32, n: usize, k: usize, dst: []f64) void {
    for (0..n) |c| {
        var s: f64 = 0;
        for (0..k) |si| s += sigmoid64(qv(rl[si], dt)) * src[si * n + c];
        dst[c] = s;
    }
}
fn mxfp4Dot(w: []const u8, s: []const u8, g: nemo_packed.Geometry, eid: usize, row: usize, x: []const f32) f64 {
    var acc: f64 = 0;
    for (0..g.scale_cols_u8) |blk| {
        const wb = w[eid * g.expert_weight_bytes + row * g.weight_cols_u8 + blk * 16 ..][0..16];
        var bs: f64 = 0;
        for (0..16) |i| bs += @as(f64, e2m1_lut[wb[i] & 0xf]) * x[blk * 32 + i * 2] + @as(f64, e2m1_lut[wb[i] >> 4]) * x[blk * 32 + i * 2 + 1];
        acc += bs * e8m0Scale(s[eid * g.expert_scale_bytes + row * g.scale_cols_u8 + blk]);
    }
    return acc;
}
fn bf16Dot(x: []const f32, w: []const f32, ri: bool, ro: bool) f64 {
    var sum: f64 = 0;
    for (x, w) |xv, wv| sum += @as(f64, if (ri) mkBf16(xv) else xv) * qv(wv, 2);
    return if (ro) mkBf16(@floatCast(sum)) else sum;
}
fn q8Dot(x: []const f32, w: []const u8, s: []const f32, b: []const f32, sdt: u32, bdt: u32, group: usize, ro: bool) f64 {
    var sum: f64 = 0;
    for (0..x.len / group) |g| {
        const sv = qv(s[g], sdt);
        const bv = qv(b[g], bdt);
        var gs: f64 = 0;
        var xs: f64 = 0;
        for (0..group) |i| {
            const xv = @as(f64, x[g * group + i]);
            gs += @as(f64, @floatFromInt(w[g * group + i])) * xv;
            xs += xv;
        }
        sum += sv * gs + bv * xs;
    }
    return if (ro) mkBf16(@floatCast(sum)) else sum;
}
fn stackedW(buf: metal.Buffer, shape: []const usize, off: usize, len: usize) weights.Weight {
    return .{ .buffer = buf, .tensor = .{ .dtype = .u8, .shape = shape, .offset = off, .len = len } };
}
fn dot64(x: []const f32, y: []const f32) f64 {
    var s: f64 = 0;
    for (x, y) |a, b| s += @as(f64, a) * b;
    return s;
}

test "nemo layernorm BF16/F32 multi-row grouped and full width" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(101);
    defer e.deinit();
    for ([_][6]u32{ .{ 512, 128, 2, 2, 2, 2 }, .{ 3072, 3072, 0, 0, 0, 0 }, .{ 256, 128, 2, 0, 2, 4 } }) |c| {
        const n, const g, const w_dt, const b_dt, const w_off, const b_off = c;
        const rows: u32 = 3;
        const row0: u32 = 1;
        const tot = row0 + rows;
        const arena = try e.alloc(tot * n * 2);
        const x = arena.floats()[0 .. tot * n];
        const y = arena.floats()[tot * n ..];
        e.fill(x, 1.5);
        @memset(y, -999.0);
        const w = try e.randW(n, 0.8, w_dt, w_off);
        const b = try e.randW(n, 0.3, b_dt, b_off);
        const tg = gpu.normThreads(g);
        const p: gpu.NemoParams = .{ .addr0 = w_off, .addr1 = b_off, .rows = rows, .row0 = row0, .n = n, .m = g, .x_stride = n, .y_off = tot * n, .y_stride = n, .flags = w_dt | (b_dt << 2), .eps = 1e-5 };
        try e.run("mk_nemo_layernorm", &.{ arena, w.buf, b.buf }, &p, rows * (n / g) * tg, tg);
        for (y[0 .. row0 * n]) |v| try testing.expectEqual(@as(f32, -999.0), v);
        for (0..rows) |rl| for (0..n / g) |gi| {
            const base = (row0 + rl) * n + gi * g;
            var mean: f64 = 0;
            var vr: f64 = 0;
            for (0..g) |j| mean += x[base + j];
            mean /= @floatFromInt(g);
            for (0..g) |j| vr += (@as(f64, x[base + j]) - mean) * (@as(f64, x[base + j]) - mean);
            const inv = 1.0 / @sqrt(vr / @as(f64, @floatFromInt(g)) + 1e-5);
            for (0..g) |j| try close((@as(f64, x[base + j]) - mean) * inv * qv(w.vals[j], w_dt) + qv(b.vals[j], b_dt), y[base + j], 1e-4);
        };
    }
}

test "nemo wide residual read, read_norm, read2_norm (1-pass/2-pass), and write" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(202);
    defer e.deinit();
    const k: u32 = 3; // 3 streams => 6-byte BF16 logits (matches Mistral 5).
    const rows: u32 = 2;
    const row0: u32 = 1;
    const tot = row0 + rows;
    for ([_][2]u32{ .{ 3072, 2 }, .{ 5632, 2 }, .{ 3072, 0 }, .{ 5632, 0 } }) |cfg| {
        const n, const dt = cfg;
        const off: usize = if (dt == 2) 2 else 0;
        const o1, const o2, const d2 = .{ tot * k * n, tot * k * n + tot * n, tot * k * n + 2 * tot * n };
        const arena = try e.alloc(d2 + tot * n);
        const f = arena.floats();
        e.fill(f[0..o1], 1.0);
        e.fill(f[d2..], 0.5);
        const orig = try e.a().dupe(f32, f[0..o1]);
        const rl1, const nw1, const rl2, const nw2, const wl, const ret = .{ try e.randW(k, 1.2, dt, off), try e.randW(n, 0.7, dt, off), try e.randW(k, 1.2, dt, off), try e.randW(n, 0.7, dt, off), try e.randW(k, 0.9, dt, off), try e.randW(k, 0.9, dt, off) };
        const m1, const m2 = .{ try e.a().alloc(f64, n), try e.a().alloc(f64, n) };
        const p_wr: gpu.NemoParams = .{ .addr0 = off, .rows = rows, .row0 = row0, .n = n, .k = k, .x_stride = k * n, .y_off = o1, .y_stride = n, .flags = dt };
        try e.run("mk_nemo_wide_read", &.{ arena, rl1.buf }, &p_wr, rows * n, @min(rows * n, 256));
        for (0..rows) |rl| {
            wideMix(orig[(row0 + rl) * k * n ..], rl1.vals, dt, n, k, m1);
            for (0..n) |c| try close(m1[c], f[o1 + (row0 + rl) * n + c], 1e-4);
        }
        const tg: usize = gpu.normThreads(n);
        const p_wrn: gpu.NemoParams = .{ .addr0 = off, .addr1 = off, .rows = rows, .row0 = row0, .n = n, .k = k, .x_stride = k * n, .y_off = o1, .y_stride = n, .flags = dt * 5, .eps = 1e-5 };
        try e.run("mk_nemo_wide_read_norm", &.{ arena, rl1.buf, nw1.buf }, &p_wrn, rows * tg, tg);
        for (0..rows) |rl| {
            wideMix(orig[(row0 + rl) * k * n ..], rl1.vals, dt, n, k, m1);
            try checkRms(m1, nw1.vals, dt, 1e-5, f[o1 + (row0 + rl) * n ..][0..n]);
        }
        const p_wr2: gpu.NemoParams = .{ .addr0 = off, .addr1 = off, .addr2 = off, .addr3 = off, .rows = rows, .row0 = row0, .n = n, .k = k, .x_stride = k * n, .y_off = o1, .y_stride = n, .z_off = o2, .z_stride = n, .flags = dt * 0x55, .eps = 1e-5, .aux0 = 2e-5 };
        try e.run("mk_nemo_wide_read2_norm", &.{ arena, rl1.buf, nw1.buf, rl2.buf, nw2.buf }, &p_wr2, rows * tg, tg);
        for (0..rows) |rl| {
            const sr = orig[(row0 + rl) * k * n ..];
            wideMix(sr, rl1.vals, dt, n, k, m1);
            wideMix(sr, rl2.vals, dt, n, k, m2);
            try checkRms(m1, nw1.vals, dt, 1e-5, f[o1 + (row0 + rl) * n ..][0..n]);
            try checkRms(m2, nw2.vals, dt, 2e-5, f[o2 + (row0 + rl) * n ..][0..n]);
        }
        for ([_]bool{ false, true }) |hd2| {
            @memcpy(f[0..o1], orig);
            const p_ww: gpu.NemoParams = .{ .addr0 = off, .addr1 = off, .rows = rows, .row0 = row0, .n = n, .k = k, .x_stride = k * n, .y_off = o1, .y_stride = n, .z_off = d2, .z_stride = n, .flags = dt * 5 | (if (hd2) @as(u32, 16) else 0), .aux0 = 0.85 };
            try e.run("mk_nemo_wide_write", &.{ arena, wl.buf, ret.buf }, &p_ww, rows * n, @min(rows * n, 256));
            for (0..rows) |rl| for (0..n) |c| {
                const row = row0 + rl;
                const d = @as(f64, f[o1 + row * n + c]) + if (hd2) @as(f64, f[d2 + row * n + c]) else 0.0;
                for (0..k) |s| try close(2.0 * sigmoid64(qv(wl.vals[s], dt)) * d + (1.0 - 0.85 * sigmoid64(-qv(ret.vals[s], dt))) * orig[row * k * n + s * n + c], f[row * k * n + s * n + c], 1e-4);
            };
            @memcpy(f[0..o1], orig);
            try e.run("mk_nemo_wide_write_vec4", &.{ arena, wl.buf, ret.buf }, &p_ww, rows * (n / 4), @min(rows * (n / 4), 256));
            for (0..rows) |rl| for (0..n) |c| {
                const row = row0 + rl;
                const d = @as(f64, f[o1 + row * n + c]) + if (hd2) @as(f64, f[d2 + row * n + c]) else 0.0;
                for (0..k) |s| try close(2.0 * sigmoid64(qv(wl.vals[s], dt)) * d + (1.0 - 0.85 * sigmoid64(-qv(ret.vals[s], dt))) * orig[row * k * n + s * n + c], f[row * k * n + s * n + c], 1e-4);
            };
            // Fused wide_write_read_norm (1-pass float4 at n=3072, 2-pass scalar at n=5632).
            const d1_buf = try e.a().dupe(f32, f[o1..o2]);
            const updated = try e.a().alloc(f32, o1);
            @memcpy(f[0..o1], orig);
            const p_wwrn: gpu.NemoParams = .{
                .addr0 = off,
                .addr1 = off,
                .addr2 = off,
                .addr3 = off,
                .rows = rows,
                .row0 = row0,
                .n = n,
                .k = k,
                .x_stride = k * n,
                .y_off = o1,
                .y_stride = n,
                .z_off = d2,
                .z_stride = n,
                .w_off = o2,
                .w_stride = n,
                .flags = dt * 0x55 | (if (hd2) @as(u32, 0x10000) else 0),
                .eps = 1e-5,
                .aux0 = 0.85,
            };
            try e.run("mk_nemo_wide_write_read_norm", &.{ arena, wl.buf, ret.buf, rl1.buf, nw1.buf }, &p_wwrn, rows * tg, tg);
            for (0..rows) |rl| {
                const row = row0 + rl;
                for (0..n) |c| {
                    const d = @as(f64, d1_buf[row * n + c]) + if (hd2) @as(f64, f[d2 + row * n + c]) else 0.0;
                    for (0..k) |s| {
                        const idx = row * k * n + s * n + c;
                        const uv = 2.0 * sigmoid64(qv(wl.vals[s], dt)) * d + (1.0 - 0.85 * sigmoid64(-qv(ret.vals[s], dt))) * orig[idx];
                        updated[idx] = @floatCast(uv);
                        try close(uv, f[idx], 1e-4);
                    }
                }
                wideMix(updated[row * k * n ..], rl1.vals, dt, n, k, m1);
                try checkRms(m1, nw1.vals, dt, 1e-5, f[o2 + row * n ..][0..n]);
            }
            // Fused wide_write_read2_norm (1-pass float4 at n=3072, 2-pass scalar at n=5632).
            const o3 = d2 + tot * n;
            const ar2 = try e.alloc(o3 + tot * n);
            const f2 = ar2.floats();
            @memcpy(f2[0..o1], orig);
            @memcpy(f2[o1..o2], d1_buf);
            @memcpy(f2[d2..o3], f[d2..o3]);
            const p_wwr2: gpu.NemoParams = .{
                .addr0 = off,
                .addr1 = off,
                .addr2 = off,
                .addr3 = off,
                .addr4 = off,
                .addr5 = off,
                .rows = rows,
                .row0 = row0,
                .n = n,
                .k = k,
                .x_stride = k * n,
                .y_off = o1,
                .y_stride = n,
                .z_off = d2,
                .z_stride = n,
                .w_off = o2,
                .w_stride = n,
                .u_off = o3,
                .v_off = n,
                .flags = dt * 0x555 | (if (hd2) @as(u32, 0x10000) else 0),
                .eps = 1e-5,
                .aux0 = 0.85,
                .aux1 = 2e-5,
            };
            try e.run("mk_nemo_wide_write_read2_norm", &.{ ar2, wl.buf, ret.buf, rl1.buf, nw1.buf, rl2.buf, nw2.buf }, &p_wwr2, rows * tg, tg);
            for (0..rows) |rl| {
                const row = row0 + rl;
                for (0..n) |c| {
                    for (0..k) |s| {
                        const idx = row * k * n + s * n + c;
                        try close(updated[idx], f2[idx], 1e-4);
                    }
                }
                wideMix(updated[row * k * n ..], rl1.vals, dt, n, k, m1);
                wideMix(updated[row * k * n ..], rl2.vals, dt, n, k, m2);
                try checkRms(m1, nw1.vals, dt, 1e-5, f2[o2 + row * n ..][0..n]);
                try checkRms(m2, nw2.vals, dt, 2e-5, f2[o3 + row * n ..][0..n]);
            }
        }
    }
}

test "nemo clamped_relu2 bf16 and fp32 rounding with clamp extremes" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(303);
    defer e.deinit();
    const vals = [_]f32{ -1e4, -20.0, -0.5, -0.0, 0.0, 1e-4, 0.75, 4.25, 16.0, 50.0, 1e4, 15.99 };
    const arena = try e.alloc(vals.len * 2);
    @memcpy(arena.floats()[0..vals.len], &vals);
    for ([_]bool{ false, true }) |rb| {
        const p: gpu.NemoParams = .{ .rows = 1, .n = vals.len, .x_stride = vals.len, .y_off = vals.len, .y_stride = vals.len, .flags = @intFromBool(rb), .aux0 = 16.0 };
        try e.run("mk_nemo_clamped_relu2", &.{arena}, &p, vals.len, vals.len);
        for (vals, 0..) |v, i| try close(clampedRelu2(v, 16.0, rb), arena.floats()[vals.len + i], 1e-5);
    }
}

test "nemo route_topk F32/BF16 correction, ties, NaN exclusion, and zero-mass" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(404);
    defer e.deinit();
    const experts: u32 = 512;
    const topk: u32 = 10;
    const rows: u32 = 3;
    const os: u32 = topk * 2;
    const arena = try e.alloc(rows * experts + rows * os);
    const logits = arena.floats()[0 .. rows * experts];
    const out = arena.floats()[rows * experts ..];
    e.fill(logits[0..experts], 2.0);
    @memset(logits[experts .. 2 * experts], -5.0);
    for ([_]usize{ 400, 17, 255, 5, 100, 300, 12, 511, 200, 1, 50, 2 }) |i| logits[experts + i] = 1.5;
    e.fill(logits[2 * experts ..], 1.5);
    for ([_]usize{ 0, 7, 128, 256, 384, 511 }) |i| logits[2 * experts + i] = std.math.nan(f32);
    for ([_]u32{ 0, 2 }) |dt| {
        const off: usize = if (dt == 2) 2 else 0;
        const corr = try e.randW(experts, 0.2, dt, off);
        const p: gpu.NemoParams = .{ .addr0 = off, .rows = rows, .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .flags = dt, .eps = 1e-6, .scale = 2.5 };
        try e.run("mk_nemo_route_topk", &.{ arena, corr.buf }, &p, rows * 256, 256);
        for (0..rows) |row| {
            var ids: [topk]u32 = undefined;
            var raws: [topk]f64 = undefined;
            var used: [experts]bool = @splat(false);
            var total: f64 = 0;
            for (0..topk) |kk| {
                var bb: f64 = -std.math.inf(f64);
                var br: f64 = 0;
                var bi: u32 = 0;
                for (0..experts) |ex| if (!used[ex]) {
                    const lv = logits[row * experts + ex];
                    const rv: f64 = if (std.math.isFinite(lv)) sigmoid64(lv) else 0.0;
                    const bv: f64 = if (std.math.isFinite(lv) and std.math.isFinite(rv + qv(corr.vals[ex], dt))) rv + qv(corr.vals[ex], dt) else -std.math.inf(f64);
                    if (bv > bb) {
                        bb = bv;
                        br = rv;
                        bi = @intCast(ex);
                    }
                };
                used[bi] = true;
                ids[kk] = bi;
                raws[kk] = br;
                total += br;
            }
            for (0..topk) |kk| {
                try testing.expectEqual(@as(f32, @floatFromInt(ids[kk])), out[row * os + kk]);
                try close(if (total + 1e-6 > 0) raws[kk] / (total + 1e-6) * 2.5 else 0.0, out[row * os + topk + kk], 1e-5);
                if (row == 2) try testing.expect(!std.math.isNan(logits[row * experts + @as(usize, @intFromFloat(out[row * os + kk]))]));
            }
        }
    }
    const z_corr: [experts]f32 = @splat(0.0);
    const z_buf = try e.weightBuf(&z_corr, 0, 0);
    @memset(logits[0..experts], 0.0);
    @memset(logits[experts .. 2 * experts], -5.0);
    const tied_idx = [_]usize{ 400, 17, 255, 5, 100, 300, 12, 511, 200, 1, 50, 2 };
    for (tied_idx) |i| logits[experts + i] = 1.5;
    @memset(logits[2 * experts .. 3 * experts], -1000.0);
    const pz: gpu.NemoParams = .{ .rows = 3, .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .scale = 1.0 };
    try e.run("mk_nemo_route_topk", &.{ arena, z_buf }, &pz, 3 * 256, 256);
    const exp_tie_ids = [topk]f32{ 1, 2, 5, 12, 17, 50, 100, 200, 255, 300 };
    for (0..topk) |kk| {
        try testing.expectEqual(@as(f32, @floatFromInt(kk)), out[kk]);
        try close(1.0 / @as(f64, @floatFromInt(topk)), out[topk + kk], 1e-6);
        try testing.expectEqual(exp_tie_ids[kk], out[os + kk]);
        try close(1.0 / @as(f64, @floatFromInt(topk)), out[os + topk + kk], 1e-6);
        try testing.expectEqual(@as(f32, 0.0), out[2 * os + topk + kk]);
    }
}

test "nemo mxfp4_up and mxfp4_down_reduce via ExpertTable at alignments 16/4/2/1" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(505);
    defer e.deinit();
    const ex: u32, const topk: u32, const h: u32, const inter: u32 = .{ 4, 3, 64, 128 };
    const w1g, const w2g = .{ try nemo_packed.Geometry.validate(ex, inter, h), try nemo_packed.Geometry.validate(ex, h, inter) };
    const rids, const rws = .{ [topk]u32{ 2, 0, 1 }, [topk]f32{ 0.5, 0.3, 0.2 } };
    for ([_]usize{ 16, 6, 4, 2, 1 }) |off| {
        const w1r, const s1r, const w2r, const s2r = .{ try e.randBytes(ex * w1g.expert_weight_bytes, 0, 255), try e.randBytes(ex * w1g.expert_scale_bytes, 122, 130), try e.randBytes(ex * w2g.expert_weight_bytes, 0, 255), try e.randBytes(ex * w2g.expert_scale_bytes, 122, 130) };
        for (0..16) |i| w1r[w1g.expert_weight_bytes + i] = @intCast(i | ((15 - i) << 4));
        s1r[2 * w1g.expert_scale_bytes + w1g.scale_cols_u8] = 255;
        s2r[2 * w2g.expert_scale_bytes + w2g.scale_cols_u8] = 255;
        s1r[2 * w1g.scale_cols_u8] = 0;
        const w1b, const s1b, const w2b, const s2b = .{ try e.tightBuf(off, w1r), try e.tightBuf(off, s1r), try e.tightBuf(off, w2r), try e.tightBuf(off, s2r) };
        var t1 = try nemo_packed.ExpertTable.initStacked(e.a(), e.ctx, stackedW(w1b, &.{ ex, inter, w1g.weight_cols_u8 }, off, w1r.len), stackedW(s1b, &.{ ex, inter, w1g.scale_cols_u8 }, off, s1r.len), ex, inter, h);
        defer t1.deinit();
        var t2 = try nemo_packed.ExpertTable.initStacked(e.a(), e.ctx, stackedW(w2b, &.{ ex, h, w2g.weight_cols_u8 }, off, w2r.len), stackedW(s2b, &.{ ex, h, w2g.scale_cols_u8 }, off, s2r.len), ex, h, inter);
        defer t2.deinit();
        const mid, const out = .{ h + topk * 2, h + topk * 2 + topk * inter };
        const arena = try e.alloc(out + h);
        const f = arena.floats();
        e.fill(f[0..h], 0.8);
        for (0..topk) |kk| {
            f[h + kk] = @floatFromInt(rids[kk]);
            f[h + topk + kk] = rws[kk];
        }
        try e.res(w1b, s1b, &t1);
        const p_up: gpu.NemoParams = .{ .rows = 1, .n = h, .m = inter, .k = ex, .topk = topk, .x_stride = h, .z_off = h, .z_stride = topk * 2, .y_off = mid, .y_stride = topk * inter, .flags = 1, .aux0 = 16.0 };
        try gpu.dispatch(e.ctx, "mk_nemo_mxfp4_up", &.{ arena, t1.weight_addrs, t1.scale_addrs, t1.weight_addrs }, &p_up, topk * ((inter + 3) / 4) * 32, 64);
        try e.res(w2b, s2b, &t2);
        const p_dn: gpu.NemoParams = .{ .rows = 1, .n = inter, .m = h, .k = ex, .topk = topk, .x_off = mid, .x_stride = topk * inter, .z_off = h, .z_stride = topk * 2, .y_off = out, .y_stride = h };
        try e.run("mk_nemo_mxfp4_down_reduce", &.{ arena, t2.weight_addrs, t2.scale_addrs, t2.weight_addrs }, &p_dn, h * topk * 32, topk * 32);
        const exp_mid = try e.a().alloc(f32, topk * inter);
        for (0..topk) |kk| for (0..inter) |row| {
            exp_mid[kk * inter + row] = clampedRelu2(@floatCast(mxfp4Dot(w1r, s1r, w1g, rids[kk], row, f[0..h])), 16.0, true);
            try close(exp_mid[kk * inter + row], f[mid + kk * inter + row], 1e-4);
        };
        for (0..h) |row| {
            var tot: f64 = 0;
            for (0..topk) |kk| tot += @as(f64, rws[kk]) * mxfp4Dot(w2r, s2r, w2g, rids[kk], row, exp_mid[kk * inter ..][0..inter]);
            if (row == 1) try testing.expect(std.math.isNan(f[out + row])) else try close(tot, f[out + row], 1e-3);
        }
    }
    // Distinguish E8M0=0 (2^-127) from 0.0 and 2^-126 via x=1e35 (32*6*1e35 < FLT_MAX, no overflow).
    const w_one: [32 * 16]u8 = @splat(0x77);
    const s_zero: [32]u8 = @splat(0);
    const wb0, const sb0 = .{ try e.tightBuf(1, &w_one), try e.tightBuf(1, &s_zero) };
    var t0 = try nemo_packed.ExpertTable.initStacked(e.a(), e.ctx, stackedW(wb0, &.{ 1, 32, 16 }, 1, w_one.len), stackedW(sb0, &.{ 1, 32, 1 }, 1, s_zero.len), 1, 32, 32);
    defer t0.deinit();
    const ar0 = try e.alloc(66);
    @memset(ar0.floats()[0..32], 1e35);
    ar0.floats()[32] = 0.0;
    ar0.floats()[33] = 1.0;
    try e.res(wb0, sb0, &t0);
    const p0: gpu.NemoParams = .{ .rows = 1, .n = 32, .m = 32, .k = 1, .topk = 1, .x_stride = 32, .z_off = 32, .z_stride = 2, .y_off = 34, .y_stride = 32 };
    try e.run("mk_nemo_mxfp4_down_reduce", &.{ ar0, t0.weight_addrs, t0.scale_addrs, t0.weight_addrs }, &p0, 32 * 1 * 32, 32);
    try close(32.0 * 6.0 * 1e35 * @as(f64, e8m0Scale(0)), ar0.floats()[34], 1e-4);
    // Odd m (hidden = 33) parity at tight al16/al4/al2/al1 end-of-buffer offsets.
    const oh: u32, const oex: u32, const otopk: u32, const ointer: u32 = .{ 33, 3, 2, 64 };
    const og = try nemo_packed.Geometry.validate(oex, oh, ointer);
    const orids = [otopk]u32{ 2, 0 };
    const orws = [otopk]f32{ 0.65, -0.35 };
    for ([_]usize{ 16, 4, 2, 1 }) |off| {
        const wr = try e.randBytes(oex * og.expert_weight_bytes, 0, 255);
        const sr = try e.randBytes(oex * og.expert_scale_bytes, 122, 130);
        const wb = try e.tightBuf(off, wr);
        const sb = try e.tightBuf(off, sr);
        var to = try nemo_packed.ExpertTable.initStacked(e.a(), e.ctx, stackedW(wb, &.{ oex, oh, og.weight_cols_u8 }, off, wr.len), stackedW(sb, &.{ oex, oh, og.scale_cols_u8 }, off, sr.len), oex, oh, ointer);
        defer to.deinit();
        const o_r_off = otopk * ointer;
        const o_y_off = o_r_off + otopk * 2;
        const aro = try e.alloc(o_y_off + oh + 4);
        const fo = aro.floats();
        e.fill(fo[0..o_r_off], 0.8);
        for (0..otopk) |kk| {
            fo[o_r_off + kk] = @floatFromInt(orids[kk]);
            fo[o_r_off + otopk + kk] = orws[kk];
        }
        @memset(fo[o_y_off..], -999.0);
        try e.res(wb, sb, &to);
        const po: gpu.NemoParams = .{ .rows = 1, .n = ointer, .m = oh, .k = oex, .topk = otopk, .x_stride = otopk * ointer, .z_off = o_r_off, .z_stride = otopk * 2, .y_off = o_y_off, .y_stride = oh };
        try e.run("mk_nemo_mxfp4_down_reduce", &.{ aro, to.weight_addrs, to.scale_addrs, to.weight_addrs }, &po, oh * otopk * 32, otopk * 32);
        for (0..oh) |row| {
            var tot: f64 = 0;
            for (0..otopk) |kk| tot += @as(f64, orws[kk]) * mxfp4Dot(wr, sr, og, orids[kk], row, fo[kk * ointer ..][0..ointer]);
            try close(tot, fo[o_y_off + row], 1e-3);
        }
        for (fo[o_y_off + oh ..]) |v| try testing.expectEqual(@as(f32, -999.0), v);
    }
}

// Reference layout matches ABI: k[k_head, hh, d], v[v_head, hh, v_row], beta[v_head, hh], beta=sigmoid.
test "nemo gdp_conv_silu (in-place & out-of-place) and gdp_step seq vs batch vs FP64" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(606);
    defer e.deinit();
    const khs: u32, const vhs: u32, const dim: u32, const v_dim: u32, const hh: u32, const taps: u32, const rows: u32 = .{ 2, 4, 64, 32, 3, 4, 5 };
    const ch = khs * dim;
    const cw = try e.randW(ch * taps, 0.5, 2, 2);
    const inp = try e.a().alloc(f32, rows * ch);
    e.fill(inp, 1.0);
    const rs, const rb, const ac = .{ try e.alloc(4 * ch), try e.alloc(4 * ch), try e.alloc(rows * ch * 2) };
    @memset(rs.floats(), 0);
    @memset(rb.floats(), 0);
    @memcpy(ac.floats()[0 .. rows * ch], inp);
    for (0..rows) |t| {
        const p: gpu.NemoParams = .{ .addr0 = 2, .rows = 1, .row0 = @intCast(t), .n = ch, .k = taps, .capacity = 4, .x_stride = ch, .y_off = rows * ch, .y_stride = ch, .flags = 2 };
        try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv_silu", &.{ ac, rs, cw.buf }, &p, ch, @min(ch, 256));
    }
    try e.ctx.finish();
    const seq_c = try e.a().dupe(f32, ac.floats()[rows * ch ..]);
    const pcb: gpu.NemoParams = .{ .addr0 = 2, .rows = rows, .n = ch, .k = taps, .capacity = 4, .x_stride = ch, .y_stride = ch, .flags = 2 };
    try e.run("mk_nemo_gdp_conv_silu", &.{ ac, rb, cw.buf }, &pcb, ch, @min(ch, 256));
    for (0..rows) |t| for (0..ch) |c| {
        var acc: f64 = 0;
        for (0..taps) |tp| {
            const st = @as(i64, @intCast(t)) - @as(i64, @intCast(taps - 1 - tp));
            acc += (if (st >= 0) @as(f64, inp[@as(usize, @intCast(st)) * ch + c]) else 0.0) * qv(cw.vals[c * taps + tp], 2);
        }
        try close(acc * sigmoid64(acc), seq_c[t * ch + c], 1e-5);
        try close(acc * sigmoid64(acc), ac.floats()[t * ch + c], 1e-5);
    };
    const r3q, const r3k, const r3v, const a3 = .{ try e.alloc(4 * ch), try e.alloc(4 * ch), try e.alloc(4 * ch), try e.alloc(rows * ch * 3) };
    @memset(r3q.floats(), 0);
    @memset(r3k.floats(), 0);
    @memset(r3v.floats(), 0);
    @memcpy(a3.floats()[0 .. rows * ch], inp);
    @memcpy(a3.floats()[rows * ch .. 2 * rows * ch], inp);
    @memcpy(a3.floats()[2 * rows * ch .. 3 * rows * ch], inp);
    const pc3: gpu.NemoParams = .{ .addr0 = 2, .addr1 = 2, .addr2 = 2, .addr3 = (@as(u64, 4) << 32) | 4, .addr4 = 4, .rows = rows, .n = ch, .m = ch, .dim = ch, .k = taps, .x_stride = ch, .y_off = rows * ch, .y_stride = ch, .z_off = 2 * rows * ch, .z_stride = ch, .flags = 2 | (2 << 2) | (2 << 4) };
    try e.run("mk_nemo_gdp_conv3_silu", &.{ a3, r3q, r3k, r3v, cw.buf, cw.buf, cw.buf }, &pc3, ch * 3, 256);
    for (0..3) |seg| for (0..rows) |t| for (0..ch) |c| {
        try close(seq_c[t * ch + c], a3.floats()[seg * rows * ch + t * ch + c], 1e-5);
    };
    const q_w, const k_w, const v_w, const b_w, const o_w = .{ khs * dim, khs * hh * dim, vhs * hh * v_dim, vhs * hh, vhs * v_dim };
    const k_off = rows * q_w;
    const v_off = k_off + rows * k_w;
    const b_off = v_off + rows * v_w;
    const d_off = b_off + rows * b_w;
    const g_off = d_off + rows * vhs;
    const o_off = g_off + rows * o_w;
    const ag = try e.alloc(o_off + rows * o_w);
    const f = ag.floats();
    e.fill(f[0..o_off], 0.8);
    f[d_off + vhs] = 3.0;
    f[d_off + 2 * vhs + 2] = 4.0;
    const al, const db, const nw = .{ try e.randW(vhs, 0.4, 2, 2), try e.randW(vhs, 0.3, 2, 2), try e.randW(o_w, 0.6, 2, 2) };
    const st_n: usize = vhs * v_dim * dim;
    const sts, const stb = .{ try e.alloc(st_n), try e.alloc(st_n) };
    for ([_]f32{ -1e9, -0.5 }) |lb| {
        @memset(sts.floats(), 0);
        @memset(stb.floats(), 0);
        var pg: gpu.NemoParams = .{ .addr0 = 2, .addr1 = 2, .addr2 = 2, .addr3 = (@as(u64, b_w) << 32) | b_off, .addr4 = (@as(u64, vhs) << 32) | d_off, .addr5 = (@as(u64, o_w) << 32) | g_off, .x_stride = q_w, .y_off = k_off, .y_stride = k_w, .z_off = v_off, .z_stride = v_w, .w_off = o_off, .w_stride = o_w, .heads = khs, .kv_heads = vhs, .dim = dim, .v_dim = v_dim, .k = hh, .flags = 0x2a, .eps = 1e-6, .scale = 1e-5, .aux0 = lb };
        for (0..rows) |t| {
            pg.rows = 1;
            pg.row0 = @intCast(t);
            try gpu.dispatch(e.ctx, "mk_nemo_gdp_step", &.{ ag, sts, al.buf, db.buf, nw.buf }, &pg, vhs * v_dim * 8, v_dim * 8);
        }
        try e.ctx.finish();
        const so = try e.a().dupe(f32, f[o_off..]);
        pg.rows = rows;
        pg.row0 = 0;
        try e.run("mk_nemo_gdp_step", &.{ ag, stb, al.buf, db.buf, nw.buf }, &pg, vhs * v_dim * 8, v_dim * 8);
        const sr = try e.a().alloc(f64, st_n);
        @memset(sr, 0);
        for (0..rows) |t| for (0..vhs) |vh| {
            const kh = vh / (vhs / khs);
            var lg = -@exp(qv(al.vals[vh], 2)) * softplus64(@as(f64, f[d_off + t * vhs + vh]) + qv(db.vals[vh], 2));
            if (lb > -1e8 and lg < lb) lg = lb;
            for (sr[vh * v_dim * dim ..][0 .. v_dim * dim]) |*s| s.* *= @exp(lg);
            for (0..hh) |hi| {
                const kb = f[k_off + t * k_w + (kh * hh + hi) * dim ..][0..dim];
                const kinv = l2Inv(kb, 1e-6);
                const bv = sigmoid64(f[b_off + t * b_w + vh * hh + hi]);
                for (0..v_dim) |vr| {
                    var dk: f64 = 0;
                    const row = sr[(vh * v_dim + vr) * dim ..][0..dim];
                    for (0..dim) |d| dk += row[d] * kb[d] * kinv;
                    const delta = bv * (@as(f64, f[v_off + t * v_w + (vh * hh + hi) * v_dim + vr]) - dk);
                    for (0..dim) |d| row[d] += delta * kb[d] * kinv;
                }
            }
            const qb = f[t * q_w + kh * dim ..][0..dim];
            const qinv = l2Inv(qb, 1e-6) / @sqrt(@as(f64, @floatFromInt(dim)));
            var gated: [v_dim]f64 = undefined;
            var gsq: f64 = 0;
            for (0..v_dim) |vr| {
                var acc: f64 = 0;
                for (0..dim) |d| acc += sr[(vh * v_dim + vr) * dim + d] * qb[d] * qinv;
                const gv = f[g_off + t * o_w + vh * v_dim + vr];
                gated[vr] = acc * (gv * sigmoid64(gv));
                gsq += gated[vr] * gated[vr];
            }
            const rinv = 1.0 / @sqrt(gsq / @as(f64, @floatFromInt(v_dim)) + 1e-5);
            for (0..v_dim) |vr| {
                const idx = t * o_w + vh * v_dim + vr;
                try close(gated[vr] * rinv * qv(nw.vals[vh * v_dim + vr], 2), so[idx], 1e-4);
                try close(gated[vr] * rinv * qv(nw.vals[vh * v_dim + vr], 2), f[o_off + idx], 1e-4);
            }
        };
        for (0..st_n) |i| try close(sr[i], stb.floats()[i], 1e-4);
    }
    // Exercise p.dim == 128u specialized zero-spill path (Nano/Flash shape).
    {
        const d128: u32, const vd64: u32 = .{ 128, 64 };
        const q_w2, const k_w2, const v_w2, const b_w2, const o_w2 = .{ khs * d128, khs * hh * d128, vhs * hh * vd64, vhs * hh, vhs * vd64 };
        const k_o2 = rows * q_w2;
        const v_o2 = k_o2 + rows * k_w2;
        const b_o2 = v_o2 + rows * v_w2;
        const d_o2 = b_o2 + rows * b_w2;
        const g_o2 = d_o2 + rows * vhs;
        const o_o2 = g_o2 + rows * o_w2;
        const ag2 = try e.alloc(o_o2 + rows * o_w2);
        const f2 = ag2.floats();
        e.fill(f2[0..o_o2], 0.7);
        const nw2 = try e.randW(o_w2, 0.6, 2, 2);
        const st2 = try e.alloc(vhs * vd64 * d128);
        @memset(st2.floats(), 0);
        const pg2: gpu.NemoParams = .{ .addr0 = 2, .addr1 = 2, .addr2 = 2, .addr3 = (@as(u64, b_w2) << 32) | b_o2, .addr4 = (@as(u64, vhs) << 32) | d_o2, .addr5 = (@as(u64, o_w2) << 32) | g_o2, .rows = rows, .x_stride = q_w2, .y_off = k_o2, .y_stride = k_w2, .z_off = v_o2, .z_stride = v_w2, .w_off = o_o2, .w_stride = o_w2, .heads = khs, .kv_heads = vhs, .dim = d128, .v_dim = vd64, .k = hh, .flags = 0x2a, .eps = 1e-6, .scale = 1e-5, .aux0 = -1e9 };
        try e.run("mk_nemo_gdp_step", &.{ ag2, st2, al.buf, db.buf, nw2.buf }, &pg2, vhs * vd64 * 8, vd64 * 8);
        const sr2 = try e.a().alloc(f64, vhs * vd64 * d128);
        @memset(sr2, 0);
        for (0..rows) |t| for (0..vhs) |vh| {
            const kh = vh / (vhs / khs);
            const lg = -@exp(qv(al.vals[vh], 2)) * softplus64(@as(f64, f2[d_o2 + t * vhs + vh]) + qv(db.vals[vh], 2));
            for (sr2[vh * vd64 * d128 ..][0 .. vd64 * d128]) |*s| s.* *= @exp(lg);
            for (0..hh) |hi| {
                const kb = f2[k_o2 + t * k_w2 + (kh * hh + hi) * d128 ..][0..d128];
                const kinv = l2Inv(kb, 1e-6);
                const bv = sigmoid64(f2[b_o2 + t * b_w2 + vh * hh + hi]);
                for (0..vd64) |vr| {
                    var dk: f64 = 0;
                    const row = sr2[(vh * vd64 + vr) * d128 ..][0..d128];
                    for (0..d128) |d| dk += row[d] * kb[d] * kinv;
                    const delta = bv * (@as(f64, f2[v_o2 + t * v_w2 + (vh * hh + hi) * vd64 + vr]) - dk);
                    for (0..d128) |d| row[d] += delta * kb[d] * kinv;
                }
            }
            const qb = f2[t * q_w2 + kh * d128 ..][0..d128];
            const qinv = l2Inv(qb, 1e-6) / @sqrt(@as(f64, @floatFromInt(d128)));
            var gated: [vd64]f64 = undefined;
            var gsq: f64 = 0;
            for (0..vd64) |vr| {
                var acc: f64 = 0;
                for (0..d128) |d| acc += sr2[(vh * vd64 + vr) * d128 + d] * qb[d] * qinv;
                const gv = f2[g_o2 + t * o_w2 + vh * vd64 + vr];
                gated[vr] = acc * (gv * sigmoid64(gv));
                gsq += gated[vr] * gated[vr];
            }
            const rinv = 1.0 / @sqrt(gsq / @as(f64, @floatFromInt(vd64)) + 1e-5);
            for (0..vd64) |vr| try close(gated[vr] * rinv * qv(nw2.vals[vh * vd64 + vr], 2), f2[o_o2 + t * o_w2 + vh * vd64 + vr], 1e-4);
        };
        for (0..vhs * vd64 * d128) |i| try close(sr2[i], st2.floats()[i], 1e-4);
    }
}

test "nemo DSA append/score/topk/sparse_mqa/mqa_merge dense, straddle, sparse, ties, NaN" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(707);
    defer e.deinit();
    const heads: u32, const dim: u32, const ihs: u32, const idim: u32 = .{ 4, 64, 4, 32 };
    const q_w, const iq_w = .{ heads * dim, ihs * idim };
    const dsa_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const idx_s: f32 = 1.0 / (@sqrt(@as(f32, @floatFromInt(idim))) * @sqrt(@as(f32, @floatFromInt(ihs))));
    for ([_][3]u32{ .{ 0, 4, 16 }, .{ 14, 5, 16 }, .{ 138, 2, 32 } }) |sc| {
        const pos, const rows, const topk = sc;
        const kv_len = pos + rows;
        const k_off = kv_len * q_w;
        const v_off = k_off + kv_len * dim;
        const iq_off = v_off + kv_len * dim;
        const ik_off = iq_off + kv_len * iq_w;
        const iw_off = ik_off + kv_len * idim;
        const o_off = iw_off + kv_len * ihs;
        const arena, const kc, const vc, const ikc, const scores, const sel, const part = .{ try e.alloc(o_off + kv_len * q_w), try e.alloc(144 * dim), try e.alloc(144 * dim), try e.alloc(144 * idim), try e.alloc(rows * kv_len), try e.alloc(rows * topk), try e.alloc(rows * heads * 4 * (dim + 2)) };
        const f = arena.floats();
        e.fill(f[0..o_off], 0.7);
        e.fill(kc.floats()[0 .. pos * dim], 0.7);
        e.fill(vc.floats()[0 .. pos * dim], 0.7);
        e.fill(ikc.floats()[0 .. pos * idim], 0.7);
        if (pos >= 10) @memset(ikc.floats()[3 * idim .. 4 * idim], std.math.nan(f32));
        const pa: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = dim, .m = idim, .x_off = k_off, .x_stride = dim, .y_off = v_off, .y_stride = dim, .z_off = ik_off, .z_stride = idim };
        try gpu.dispatch(e.ctx, "mk_nemo_dsa_append", &.{ arena, kc, vc, ikc }, &pa, rows * @max(dim, idim), @min(rows * @max(dim, idim), 256));
        const ps: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = kv_len, .idx_heads = ihs, .dim = idim, .capacity = kv_len, .x_off = iq_off, .x_stride = iq_w, .y_off = iw_off, .y_stride = ihs, .scale = idx_s };
        try gpu.dispatch(e.ctx, "mk_nemo_dsa_score", &.{ arena, ikc, scores }, &ps, kv_len * 32, 128);
        const pt: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = kv_len, .topk = topk, .capacity = kv_len };
        try e.run("mk_nemo_dsa_topk", &.{ scores, sel }, &pt, rows * 256, 256);
        const exp_sel = try e.a().alloc(u32, rows * topk);
        for (0..rows) |rl| {
            const vl = pos + rl + 1;
            const sr = scores.floats()[rl * kv_len ..][0..kv_len];
            for (0..kv_len) |kp| {
                if (kp > pos + rl) {
                    try testing.expectEqual(-std.math.inf(f32), sr[kp]);
                    continue;
                }
                var sum: f64 = 0;
                for (0..ihs) |ih| {
                    const dd = dot64(f[iq_off + (pos + rl) * iq_w + ih * idim ..][0..idim], ikc.floats()[kp * idim ..][0..idim]);
                    const wv = @as(f64, f[iw_off + (pos + rl) * ihs + ih]);
                    if (!std.math.isFinite(dd) or !std.math.isFinite(wv)) {
                        sum = std.math.nan(f64);
                        break;
                    }
                    sum += @max(dd, 0.0) * (wv * idx_s);
                }
                if (!std.math.isFinite(sum)) try testing.expectEqual(-std.math.inf(f32), sr[kp]) else try close(sum, sr[kp], 1e-4);
            }
            const take = @min(vl, topk);
            if (vl <= topk) {
                for (0..take) |kp| exp_sel[rl * topk + kp] = @intCast(kp);
            } else {
                const used = try e.a().alloc(bool, vl);
                @memset(used, false);
                for (0..take) |_| {
                    var bs: f64 = -std.math.inf(f64);
                    var bk: usize = 0;
                    for (0..vl) |kp| if (!used[kp] and @as(f64, sr[kp]) > bs) {
                        bs = sr[kp];
                        bk = kp;
                    };
                    used[bk] = true;
                }
                var cnt: usize = 0;
                for (0..vl) |kp| if (used[kp]) {
                    exp_sel[rl * topk + cnt] = @intCast(kp);
                    cnt += 1;
                };
            }
            try testing.expectEqualSlices(u32, exp_sel[rl * topk ..][0..take], sel.structs(u32)[rl * topk ..][0..take]);
            if (pos >= 10 and vl > topk) for (exp_sel[rl * topk ..][0..take]) |id| try testing.expect(id != 3);
        }
        for ([_]u32{ 1, 4 }) |splits| {
            const pm: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .heads = heads, .kv_heads = 1, .dim = dim, .topk = topk, .k = splits, .x_stride = q_w, .y_off = o_off, .y_stride = q_w, .flags = 1, .scale = dsa_s };
            try gpu.dispatch(e.ctx, "mk_nemo_sparse_mqa", &.{ arena, kc, vc, sel, part }, &pm, rows * splits * heads * 32, heads * 32);
            if (splits > 1) {
                const pmg: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .heads = heads, .dim = dim, .k = splits, .y_off = o_off, .y_stride = q_w };
                try gpu.dispatch(e.ctx, "mk_nemo_mqa_merge", &.{ part, arena }, &pmg, rows * heads * 32, 128);
            }
            try e.ctx.finish();
            for (0..rows) |rl| {
                const vl = pos + rl + 1;
                const eff = @min(vl, topk);
                const scs = try e.a().alloc(f64, eff);
                for (0..heads) |qh| {
                    var mx: f64 = -std.math.inf(f64);
                    for (0..eff) |ei| {
                        const kp: usize = if (vl > topk) exp_sel[rl * topk + ei] else ei;
                        scs[ei] = dot64(f[(pos + rl) * q_w + qh * dim ..][0..dim], kc.floats()[kp * dim ..][0..dim]) * dsa_s;
                        if (scs[ei] > mx) mx = scs[ei];
                    }
                    var denom: f64 = 0;
                    for (scs) |*v| {
                        v.* = @exp(v.* - mx);
                        denom += v.*;
                    }
                    for (0..dim) |d| {
                        var acc: f64 = 0;
                        for (0..eff) |ei| acc += scs[ei] * vc.floats()[(if (vl > topk) exp_sel[rl * topk + ei] else ei) * dim + d];
                        try close(acc / denom, f[o_off + (pos + rl) * q_w + qh * dim + d], 1e-4);
                    }
                }
            }
        }
    }
    const tk_s = try e.alloc(64);
    const tk_o = try e.alloc(8);
    @memset(tk_s.floats(), 0.0);
    for ([_]usize{ 60, 5, 42, 12, 33, 2, 19, 55, 1, 27 }) |i| tk_s.floats()[i] = 3.5;
    const pt2: gpu.NemoParams = .{ .rows = 1, .pos = 63, .n = 64, .topk = 8, .capacity = 64 };
    try e.run("mk_nemo_dsa_topk", &.{ tk_s, tk_o }, &pt2, 256, 256);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 5, 12, 19, 27, 33, 42 }, tk_o.structs(u32));

    // Exercise heads = 32 (q_groups = 2, q_tg = 16) and kv_len = 300 > 256.
    {
        const h32: u32 = 32;
        const qw32: u32 = h32 * dim;
        const pos: u32 = 296;
        const rows: u32 = 4;
        const topk: u32 = 32;
        const kv_len: u32 = pos + rows;
        const k_off = kv_len * qw32;
        const v_off = k_off + kv_len * dim;
        const iq_off = v_off + kv_len * dim;
        const ik_off = iq_off + kv_len * iq_w;
        const iw_off = ik_off + kv_len * idim;
        const o_off = iw_off + kv_len * ihs;
        const ar = try e.alloc(o_off + kv_len * qw32);
        const kc = try e.alloc(kv_len * dim);
        const vc = try e.alloc(kv_len * dim);
        const ikc = try e.alloc(kv_len * idim);
        const scores = try e.alloc(rows * kv_len);
        const sel = try e.alloc(rows * topk);
        const part = try e.alloc(rows * h32 * 4 * (dim + 2));
        const f = ar.floats();
        e.fill(f[0..o_off], 0.6);
        e.fill(kc.floats()[0 .. pos * dim], 0.6);
        e.fill(vc.floats()[0 .. pos * dim], 0.6);
        e.fill(ikc.floats()[0 .. pos * idim], 0.6);
        @memset(ikc.floats()[17 * idim .. 18 * idim], std.math.nan(f32));
        const pa: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = dim, .m = idim, .x_off = k_off, .x_stride = dim, .y_off = v_off, .y_stride = dim, .z_off = ik_off, .z_stride = idim };
        try gpu.dispatch(e.ctx, "mk_nemo_dsa_append", &.{ ar, kc, vc, ikc }, &pa, rows * @max(dim, idim), @min(rows * @max(dim, idim), 256));
        const ps: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = kv_len, .idx_heads = ihs, .dim = idim, .capacity = kv_len, .x_off = iq_off, .x_stride = iq_w, .y_off = iw_off, .y_stride = ihs, .scale = idx_s };
        try gpu.dispatch(e.ctx, "mk_nemo_dsa_score", &.{ ar, ikc, scores }, &ps, kv_len * 32, 128);
        const pt: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .n = kv_len, .topk = topk, .capacity = kv_len };
        try e.run("mk_nemo_dsa_topk", &.{ scores, sel }, &pt, rows * 256, 256);
        const exp_sel = try e.a().alloc(u32, rows * topk);
        for (0..rows) |rl| {
            const vl = pos + rl + 1;
            const sr = scores.floats()[rl * kv_len ..][0..kv_len];
            for (0..kv_len) |kp| {
                if (kp > pos + rl) {
                    try testing.expectEqual(-std.math.inf(f32), sr[kp]);
                    continue;
                }
                var sum: f64 = 0;
                for (0..ihs) |ih| {
                    const dd = dot64(f[iq_off + (pos + rl) * iq_w + ih * idim ..][0..idim], ikc.floats()[kp * idim ..][0..idim]);
                    const wv = @as(f64, f[iw_off + (pos + rl) * ihs + ih]);
                    if (!std.math.isFinite(dd) or !std.math.isFinite(wv)) {
                        sum = std.math.nan(f64);
                        break;
                    }
                    sum += @max(dd, 0.0) * (wv * idx_s);
                }
                if (!std.math.isFinite(sum)) try testing.expectEqual(-std.math.inf(f32), sr[kp]) else try close(sum, sr[kp], 1e-4);
            }
            const used = try e.a().alloc(bool, vl);
            @memset(used, false);
            for (0..topk) |_| {
                var bs: f64 = -std.math.inf(f64);
                var bk: usize = 0;
                for (0..vl) |kp| if (!used[kp] and @as(f64, sr[kp]) > bs) {
                    bs = sr[kp];
                    bk = kp;
                };
                used[bk] = true;
            }
            var cnt: usize = 0;
            for (0..vl) |kp| if (used[kp]) {
                exp_sel[rl * topk + cnt] = @intCast(kp);
                cnt += 1;
            };
            try testing.expectEqualSlices(u32, exp_sel[rl * topk ..][0..topk], sel.structs(u32)[rl * topk ..][0..topk]);
            for (exp_sel[rl * topk ..][0..topk]) |id| try testing.expect(id != 17);
        }
        const q_tg: u32 = @min(h32, 16);
        const q_groups: u32 = (h32 + q_tg - 1) / q_tg;
        for ([_]u32{ 1, 4 }) |splits| {
            const pm: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .heads = h32, .kv_heads = 1, .dim = dim, .topk = topk, .k = splits, .x_stride = qw32, .y_off = o_off, .y_stride = qw32, .flags = 1, .scale = dsa_s };
            try gpu.dispatch(e.ctx, "mk_nemo_sparse_mqa", &.{ ar, kc, vc, sel, part }, &pm, rows * q_groups * splits * q_tg * 32, q_tg * 32);
            if (splits > 1) {
                const pmg: gpu.NemoParams = .{ .rows = rows, .row0 = pos, .heads = h32, .dim = dim, .k = splits, .y_off = o_off, .y_stride = qw32 };
                try gpu.dispatch(e.ctx, "mk_nemo_mqa_merge", &.{ part, ar }, &pmg, rows * h32 * 32, 128);
            }
            try e.ctx.finish();
            for (0..rows) |rl| {
                const scs = try e.a().alloc(f64, topk);
                for (0..h32) |qh| {
                    var mx: f64 = -std.math.inf(f64);
                    for (0..topk) |ei| {
                        const kp: usize = exp_sel[rl * topk + ei];
                        scs[ei] = dot64(f[(pos + rl) * qw32 + qh * dim ..][0..dim], kc.floats()[kp * dim ..][0..dim]) * dsa_s;
                        if (scs[ei] > mx) mx = scs[ei];
                    }
                    var denom: f64 = 0;
                    for (scs) |*v| {
                        v.* = @exp(v.* - mx);
                        denom += v.*;
                    }
                    for (0..dim) |d| {
                        var acc: f64 = 0;
                        for (0..topk) |ei| acc += scs[ei] * vc.floats()[exp_sel[rl * topk + ei] * dim + d];
                        try close(acc / denom, f[o_off + (pos + rl) * qw32 + qh * dim + d], 1e-4);
                    }
                }
            }
        }
    }
}

test "nemo 2-byte-aligned BF16 linear, multi_bf16, and splitk at offsets 0/2/4" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(808);
    defer e.deinit();
    const n: u32 = 256;
    const m: u32 = 7;
    const arena = try e.alloc(n + 32);
    const f = arena.floats();
    e.fill(f[0..n], 0.9);
    for ([_]usize{ 0, 2, 4, 6 }) |off| {
        const w = try e.randW(m * n, 0.4, 2, off);
        for ([_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_out, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
            const p: gpu.Params = .{ .w = off, .rows = 1, .xs = n, .y = n, .ys = m, .n = n, .m = m, .flags = flags };
            const ri = (flags & gpu.flag_round_bf16) != 0;
            const ro = (flags & gpu.flag_round_out) != 0;
            try e.run("mk_nemo_bf16_linear_4x1_al2", &.{ w.buf, arena }, &p, ((m + 3) / 4) * 32, 128);
            for (0..m) |row| try close(bf16Dot(f[0..n], w.vals[row * n ..][0..n], ri, ro), f[n + row], 1e-4);
            try e.run("mk_nemo_bf16_linear_2x1_al2", &.{ w.buf, arena }, &p, ((m + 1) / 2) * 32, 128);
            for (0..m) |row| try close(bf16Dot(f[0..n], w.vals[row * n ..][0..n], ri, ro), f[n + row], 1e-4);
            try e.run("mk_nemo_bf16_linear_1x1_al2", &.{ w.buf, arena }, &p, m * 32, 128);
            for (0..m) |row| try close(bf16Dot(f[0..n], w.vals[row * n ..][0..n], ri, ro), f[n + row], 1e-4);
            try e.run("mk_nemo_bf16_linear_splitk_al2", &.{ w.buf, arena }, &p, m * 256, 256);
            for (0..m) |row| try close(bf16Dot(f[0..n], w.vals[row * n ..][0..n], ri, ro), f[n + row], 1e-4);
        }
    }
    const ms = [3]u32{ 5, 7, 3 };
    for ([_]usize{ 0, 2, 4, 6 }) |moff| {
        const mw = try e.randW((ms[0] + ms[1] + ms[2]) * n, 0.4, 2, moff);
        var px: gpu.ParamsX = .{ .p = .{ .rows = 1, .xs = n, .n = n }, .count = 3, .kind = 0b101 };
        var w_cur: u64 = moff;
        var y_cur: u32 = n;
        var tiles4: usize = 0;
        var tiles2: usize = 0;
        var tiles1: usize = 0;
        for (ms, 0..) |mk, i| {
            px.mat[i] = .{ .w = w_cur, .m = mk, .y = y_cur, .ys = mk };
            w_cur += @as(u64, mk) * n * 2;
            y_cur += mk;
            tiles4 += (mk + 3) / 4;
            tiles2 += (mk + 1) / 2;
            tiles1 += mk;
        }
        try e.run("mk_nemo_multi_bf16_4x1_al2", &.{ mw.buf, arena }, &px, tiles4 * 32, 128);
        var base: usize = 0;
        for (ms, 0..) |mk, i| {
            for (0..mk) |row| try close(bf16Dot(f[0..n], mw.vals[(base + row) * n ..][0..n], false, ((px.kind >> @intCast(i)) & 1) != 0), f[px.mat[i].y + row], 1e-4);
            base += mk;
        }
        try e.run("mk_nemo_multi_bf16_2x1_al2", &.{ mw.buf, arena }, &px, tiles2 * 32, 128);
        base = 0;
        for (ms, 0..) |mk, i| {
            for (0..mk) |row| try close(bf16Dot(f[0..n], mw.vals[(base + row) * n ..][0..n], false, ((px.kind >> @intCast(i)) & 1) != 0), f[px.mat[i].y + row], 1e-4);
            base += mk;
        }
        try e.run("mk_nemo_multi_bf16_1x1_al2", &.{ mw.buf, arena }, &px, tiles1 * 32, 128);
        base = 0;
        for (ms, 0..) |mk, i| {
            for (0..mk) |row| try close(bf16Dot(f[0..n], mw.vals[(base + row) * n ..][0..n], false, ((px.kind >> @intCast(i)) & 1) != 0), f[px.mat[i].y + row], 1e-4);
            base += mk;
        }
    }
    // Boundary widths n = 8, 16 (k_fast = 0 and k_fast = 1) with rows = 2 at offsets 0/2/4/6.
    for ([_]u32{ 8, 16 }) |ns| {
        const rows: u32 = 2;
        const ar = try e.alloc(rows * ns + rows * m);
        const af = ar.floats();
        e.fill(af[0 .. rows * ns], 0.9);
        for ([_]usize{ 0, 2, 4, 6 }) |off| {
            const w = try e.randW(m * ns, 0.4, 2, off);
            for ([_]u32{ 0, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
                const ri = (flags & gpu.flag_round_bf16) != 0;
                const ro = (flags & gpu.flag_round_out) != 0;
                const p: gpu.Params = .{ .w = off, .rows = rows, .xs = ns, .y = rows * ns, .ys = m, .n = ns, .m = m, .flags = flags };
                try e.run("mk_nemo_bf16_linear_4x1_al2", &.{ w.buf, ar }, &p, ((m + 3) / 4) * 32, 128);
                for (0..rows) |r| for (0..m) |row| try close(bf16Dot(af[r * ns ..][0..ns], w.vals[row * ns ..][0..ns], ri, ro), af[rows * ns + r * m + row], 1e-4);
                try e.run("mk_nemo_bf16_linear_2x1_al2", &.{ w.buf, ar }, &p, ((m + 1) / 2) * 32, 128);
                for (0..rows) |r| for (0..m) |row| try close(bf16Dot(af[r * ns ..][0..ns], w.vals[row * ns ..][0..ns], ri, ro), af[rows * ns + r * m + row], 1e-4);
                try e.run("mk_nemo_bf16_linear_1x1_al2", &.{ w.buf, ar }, &p, m * 32, 128);
                for (0..rows) |r| for (0..m) |row| try close(bf16Dot(af[r * ns ..][0..ns], w.vals[row * ns ..][0..ns], ri, ro), af[rows * ns + r * m + row], 1e-4);
            }
            const p1: gpu.Params = .{ .w = off, .rows = 1, .xs = ns, .y = rows * ns, .ys = m, .n = ns, .m = m };
            try e.run("mk_nemo_bf16_linear_splitk_al2", &.{ w.buf, ar }, &p1, m * 256, 256);
            for (0..m) |row| try close(bf16Dot(af[0..ns], w.vals[row * ns ..][0..ns], false, false), af[rows * ns + row], 1e-4);
        }
    }
}

test "nemo_oq q8 head/g64/sk3 and bf16 unaligned kernels at odd/aligned offsets" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(909);
    defer e.deinit();
    const m: u32 = 7;
    const group: u32 = 64;
    const row0: u32 = 1;
    for ([_]u32{ 64, 3072 }) |n| {
        const tol: f64 = if (n > 256) 1e-3 else 1e-4;
        const max_rows: u32 = 4;
        const tot = row0 + max_rows;
        const y_off = tot * n;
        const arena = try e.alloc(y_off + tot * m);
        const f = arena.floats();
        e.fill(f[0..y_off], 0.5);
        const n_groups: usize = n / group;
        const wq = try e.randBytes(m * n, 0, 255);
        const sv = try e.a().alloc(f32, m * n_groups);
        const bv = try e.a().alloc(f32, m * n_groups);
        e.fill(sv, 0.05);
        e.fill(bv, 0.1);
        for ([_]usize{ 9, 16 }) |off| {
            const al16 = off % 16 == 0;
            const wb = try e.tightBuf(off, wq);
            for ([_]u32{ 2, 0 }) |dt| {
                const sb = try e.weightBuf(sv, dt, off);
                const bb = try e.weightBuf(bv, dt, off);
                for ([_]u32{ 0, gpu.flag_round_out }) |flags| {
                    const ro = (flags & gpu.flag_round_out) != 0;
                    const p1: gpu.Params = .{ .w = off, .s = off, .b = off, .rows = 1, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .group = group, .bits = 8, .sdtype = dt, .bdtype = dt, .flags = flags };
                    const g_m1 = ((@as(usize, m) + 1) / 2) * 32;
                    @memset(f[y_off..], -999.0);
                    try e.run(if (al16) "mk_nemo_q8_head_g64_m1_al16" else "mk_nemo_q8_head_g64_m1", &.{ wb, sb, bb, arena }, &p1, g_m1, @min(g_m1, 128));
                    for (0..m) |col| try close(q8Dot(f[row0 * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, ro), f[y_off + row0 * m + col], tol);

                    @memset(f[y_off..], -999.0);
                    try e.run(if (al16) "mk_nemo_q8_g64_r1_sk2_al16" else "mk_nemo_q8_g64_r1_sk2", &.{ wb, sb, bb, arena }, &p1, @as(usize, m) * 64, 64);
                    for (0..m) |col| try close(q8Dot(f[row0 * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, ro), f[y_off + row0 * m + col], tol);

                    @memset(f[y_off..], -999.0);
                    try e.run(if (al16) "mk_nemo_q8_g64_r1_sk3_al16" else "mk_nemo_q8_g64_r1_sk3", &.{ wb, sb, bb, arena }, &p1, @as(usize, m) * 96, 96);
                    for (0..m) |col| try close(q8Dot(f[row0 * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, ro), f[y_off + row0 * m + col], tol);

                    for ([_]u32{ 2, 3, 4 }) |rows| {
                        const pr: gpu.Params = .{ .w = off, .s = off, .b = off, .rows = rows, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .group = group, .bits = 8, .sdtype = dt, .bdtype = dt, .flags = flags };
                        @memset(f[y_off..], -999.0);
                        try e.run(if (al16) "mk_nemo_q8_head_g64_m2to4_al16" else "mk_nemo_q8_head_g64_m2to4", &.{ wb, sb, bb, arena }, &pr, g_m1, @min(g_m1, 128));
                        for (0..rows) |rl| {
                            const r = row0 + rl;
                            for (0..m) |col| try close(q8Dot(f[r * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, ro), f[y_off + r * m + col], tol);
                        }
                    }
                }
            }
        }
        // BF16 linear unaligned at odd offset 9 and aligned offset 0, rows = 1..4.
        const g_u = ((@as(usize, m) + 1) / 2) * 32;
        for ([_]usize{ 9, 0 }) |boff| {
            const bw = try e.randW(m * n, 0.4, 2, boff);
            for ([_]u32{ 1, 2, 3, 4 }) |rows| {
                for ([_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_out, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
                    const ri = (flags & gpu.flag_round_bf16) != 0;
                    const ro = (flags & gpu.flag_round_out) != 0;
                    const pb: gpu.Params = .{ .w = boff, .rows = rows, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .dtype = 2, .flags = flags };
                    @memset(f[y_off..], -999.0);
                    try e.run("mk_nemo_bf16_linear_2x1_unaligned", &.{ bw.buf, arena }, &pb, g_u, @min(g_u, 128));
                    for (0..rows) |rl| {
                        const r = row0 + rl;
                        for (0..m) |col| try close(bf16Dot(f[r * n ..][0..n], bw.vals[col * n ..][0..n], ri, ro), f[y_off + r * m + col], tol);
                    }
                }
            }
        }
    }
    // Q8 edge cases: XAl4 == false (x_off=1), sdtype != bdtype (F32/BF16), odd s/b offsets with 16B-aligned w.
    {
        const n: u32 = 3072;
        const x_off: u32 = 1;
        const tot: u32 = row0 + 2;
        const y_off: u32 = x_off + tot * n;
        const ar = try e.alloc(y_off + tot * m);
        const f = ar.floats();
        @memset(f[0..x_off], -77.0);
        e.fill(f[x_off..y_off], 0.5);
        const n_groups: usize = n / group;
        const wq = try e.randBytes(m * n, 0, 255);
        const sv = try e.a().alloc(f32, m * n_groups);
        const bv = try e.a().alloc(f32, m * n_groups);
        e.fill(sv, 0.05);
        e.fill(bv, 0.1);
        const wb = try e.tightBuf(16, wq);
        const sb = try e.weightBuf(sv, 0, 1);
        const bb = try e.weightBuf(bv, 2, 3);
        const g_m1 = ((@as(usize, m) + 1) / 2) * 32;
        const p1: gpu.Params = .{ .w = 16, .s = 1, .b = 3, .rows = 1, .row0 = row0, .x = x_off, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .group = group, .bits = 8, .sdtype = 0, .bdtype = 2, .flags = gpu.flag_round_out };
        const q8_cases = [_]struct { kn: [:0]const u8, grid: usize, tg: usize }{
            .{ .kn = "mk_nemo_q8_head_g64_m1_al16", .grid = g_m1, .tg = @min(g_m1, 128) },
            .{ .kn = "mk_nemo_q8_g64_r1_sk2_al16", .grid = @as(usize, m) * 64, .tg = 64 },
            .{ .kn = "mk_nemo_q8_g64_r1_sk2", .grid = @as(usize, m) * 64, .tg = 64 },
            .{ .kn = "mk_nemo_q8_g64_r1_sk3_al16", .grid = @as(usize, m) * 96, .tg = 96 },
            .{ .kn = "mk_nemo_q8_g64_r2_al16", .grid = g_m1, .tg = @min(g_m1, 128) },
            .{ .kn = "mk_nemo_q8_g64_h16_r2_al16", .grid = g_m1, .tg = @min(g_m1, 128) },
        };
        for (q8_cases) |qc| {
            @memset(f[y_off..], -999.0);
            try e.run(qc.kn, &.{ wb, sb, bb, ar }, &p1, qc.grid, qc.tg);
            for (f[y_off .. y_off + row0 * m]) |v| try testing.expectEqual(@as(f32, -999.0), v);
            for (0..m) |col| try close(q8Dot(f[x_off + row0 * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], 0, 2, group, true), f[y_off + row0 * m + col], 1e-3);
        }
        var p2 = p1;
        p2.rows = 2;
        @memset(f[y_off..], -999.0);
        try e.run("mk_nemo_q8_head_g64_m2to4_al16", &.{ wb, sb, bb, ar }, &p2, g_m1, @min(g_m1, 128));
        for (0..2) |rl| {
            const r = row0 + rl;
            for (0..m) |col| try close(q8Dot(f[x_off + r * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], 0, 2, group, true), f[y_off + r * m + col], 1e-3);
        }
    }
    // Odd-offset BF16 prefill (rows = 12, m = 4 and m = 64) on mk_nemo_bf16_linear_2x1_unaligned.
    {
        const n: u32 = 256;
        const rows: u32 = 12;
        const tot: u32 = row0 + rows;
        for ([_]u32{ 4, 64 }) |mm| {
            const y_off: u32 = tot * n;
            const ar = try e.alloc(y_off + tot * mm);
            const f = ar.floats();
            e.fill(f[0..y_off], 0.4);
            const g_u = ((@as(usize, mm) + 1) / 2) * 32;
            for ([_]usize{ 1, 9 }) |boff| {
                const bw = try e.randW(mm * n, 0.35, 2, boff);
                for ([_]u32{ 0, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
                    const ri = (flags & gpu.flag_round_bf16) != 0;
                    const ro = (flags & gpu.flag_round_out) != 0;
                    const pb: gpu.Params = .{ .w = boff, .rows = rows, .row0 = row0, .xs = n, .y = y_off, .ys = mm, .n = n, .m = mm, .dtype = 2, .flags = flags };
                    @memset(f[y_off..], -999.0);
                    try e.run("mk_nemo_bf16_linear_2x1_unaligned", &.{ bw.buf, ar }, &pb, g_u, @min(g_u, 128));
                    for (f[y_off .. y_off + row0 * mm]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                    for (0..rows) |rl| {
                        const r = row0 + rl;
                        for (0..mm) |col| try close(bf16Dot(f[r * n ..][0..n], bw.vals[col * n ..][0..n], ri, ro), f[y_off + r * mm + col], 1e-3);
                    }
                }
            }
        }
    }
}

test "nemo_oq q8_g64_r2 and q8_g64_h16_r2 at n=768 odd m=17 aligned and unaligned" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1010);
    defer e.deinit();
    const n: u32 = 768;
    const m: u32 = 17;
    const group: u32 = 64;
    const row0: u32 = 1;
    const tot: u32 = row0 + 2;
    const y_off: u32 = tot * n;
    const arena = try e.alloc(y_off + tot * m);
    const f = arena.floats();
    e.fill(f[0..y_off], 0.5);
    const n_groups: usize = n / group;
    const wq = try e.randBytes(m * n, 0, 255);
    const sv = try e.a().alloc(f32, m * n_groups);
    const bv = try e.a().alloc(f32, m * n_groups);
    e.fill(sv, 0.05);
    e.fill(bv, 0.1);
    const g_r2 = ((@as(usize, m) + 1) / 2) * 32;
    const tol: f64 = 1e-3;
    for ([_]usize{ 16, 9 }) |off| {
        const al16 = off % 16 == 0;
        const wb = try e.tightBuf(off, wq);
        for ([_]u32{ 2, 0 }) |dt| {
            const sb = try e.weightBuf(sv, dt, off);
            const bb = try e.weightBuf(bv, dt, off);
            for ([_]u32{ 0, gpu.flag_round_out }) |flags| {
                const ro = (flags & gpu.flag_round_out) != 0;
                const p: gpu.Params = .{ .w = off, .s = off, .b = off, .rows = 1, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .group = group, .bits = 8, .sdtype = dt, .bdtype = dt, .flags = flags };
                for ([_][:0]const u8{
                    if (al16) "mk_nemo_q8_g64_r2_al16" else "mk_nemo_q8_g64_r2",
                    if (al16) "mk_nemo_q8_g64_h16_r2_al16" else "mk_nemo_q8_g64_h16_r2",
                }) |kn| {
                    @memset(f[y_off..], -999.0);
                    try e.run(kn, &.{ wb, sb, bb, arena }, &p, g_r2, @min(g_r2, 128));
                    for (f[y_off .. y_off + row0 * m]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                    for (0..m) |col| try close(q8Dot(f[row0 * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, ro), f[y_off + row0 * m + col], tol);
                    for (f[y_off + (row0 + 1) * m ..]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                }
            }
        }
    }
}

test "nemo route_topk_fast vs FP64 (n=512/300, tk=10/16, rows=1/3, BF16/F32, ties, NaN, zero-mass)" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1111);
    defer e.deinit();
    const Cfg = struct { experts: u32, topk: u32 };
    const cfgs = [_]Cfg{
        .{ .experts = 512, .topk = 10 },
        .{ .experts = 300, .topk = 16 },
    };
    inline for (cfgs) |cfg| {
        const experts = cfg.experts;
        const topk = cfg.topk;
        const rows: u32 = 3;
        const os: u32 = topk * 2;
        const nan_idx = if (experts == 512)
            [_]usize{ 0, 7, 128, 256, 384, 511 }
        else
            [_]usize{ 0, 7, 64, 128, 256, 299 };
        const tied_idx = if (topk == 10)
            [_]usize{ 400, 17, 255, 5, 100, 300, 12, 511, 200, 1, 50, 2 }
        else
            [_]usize{ 299, 17, 255, 5, 100, 280, 12, 240, 200, 1, 50, 2, 140, 180, 77, 199, 260, 33 };
        const exp_tie_ids = if (topk == 10)
            [topk]f32{ 1, 2, 5, 12, 17, 50, 100, 200, 255, 300 }
        else
            [topk]f32{ 1, 2, 5, 12, 17, 33, 50, 77, 100, 140, 180, 199, 200, 240, 255, 260 };

        const arena = try e.alloc(rows * experts + rows * os);
        const logits = arena.floats()[0 .. rows * experts];
        const out = arena.floats()[rows * experts ..];
        e.fill(logits[0..experts], 2.0);
        @memset(logits[experts .. 2 * experts], -5.0);
        for (tied_idx) |i| logits[experts + i] = 1.5;
        e.fill(logits[2 * experts ..], 1.5);
        for (nan_idx) |i| logits[2 * experts + i] = std.math.nan(f32);
        for ([_]u32{ 0, 2 }) |dt| {
            const off: usize = if (dt == 2) 2 else 0;
            const corr = try e.randW(experts, 0.2, dt, off);
            for ([_]bool{ false, true }) |single| {
                @memset(out, -999.0);
                if (single) {
                    for (0..rows) |r0| {
                        const p: gpu.NemoParams = .{ .addr0 = off, .rows = 1, .row0 = @intCast(r0), .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .flags = dt, .eps = 1e-6, .scale = 2.5 };
                        try e.run("mk_nemo_route_topk_fast", &.{ arena, corr.buf }, &p, 256, 256);
                    }
                } else {
                    const p: gpu.NemoParams = .{ .addr0 = off, .rows = rows, .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .flags = dt, .eps = 1e-6, .scale = 2.5 };
                    try e.run("mk_nemo_route_topk_fast", &.{ arena, corr.buf }, &p, rows * 256, 256);
                }
                for (0..rows) |row| {
                    var ids: [topk]u32 = undefined;
                    var raws: [topk]f64 = undefined;
                    var used: [experts]bool = @splat(false);
                    var total: f64 = 0;
                    for (0..topk) |kk| {
                        var bb: f64 = -std.math.inf(f64);
                        var br: f64 = 0;
                        var bi: u32 = 0;
                        for (0..experts) |ex| if (!used[ex]) {
                            const lv = logits[row * experts + ex];
                            const rv: f64 = if (std.math.isFinite(lv)) sigmoid64(lv) else 0.0;
                            const bv: f64 = if (std.math.isFinite(lv) and std.math.isFinite(rv + qv(corr.vals[ex], dt))) rv + qv(corr.vals[ex], dt) else -std.math.inf(f64);
                            if (bv > bb) {
                                bb = bv;
                                br = rv;
                                bi = @intCast(ex);
                            }
                        };
                        used[bi] = true;
                        ids[kk] = bi;
                        raws[kk] = br;
                        total += br;
                    }
                    for (0..topk) |kk| {
                        try testing.expectEqual(@as(f32, @floatFromInt(ids[kk])), out[row * os + kk]);
                        try close(if (total + 1e-6 > 0) raws[kk] / (total + 1e-6) * 2.5 else 0.0, out[row * os + topk + kk], 1e-5);
                        if (row == 2) try testing.expect(!std.math.isNan(logits[row * experts + @as(usize, @intFromFloat(out[row * os + kk]))]));
                    }
                }
            }
        }
        const z_corr: [experts]f32 = @splat(0.0);
        const z_buf = try e.weightBuf(&z_corr, 0, 0);
        @memset(logits[0..experts], 0.0);
        @memset(logits[experts .. 2 * experts], -5.0);
        for (tied_idx) |i| logits[experts + i] = 1.5;
        @memset(logits[2 * experts .. 3 * experts], -1000.0);
        for ([_]bool{ false, true }) |single| {
            @memset(out, -999.0);
            if (single) {
                for (0..3) |r0| {
                    const pz: gpu.NemoParams = .{ .rows = 1, .row0 = @intCast(r0), .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .scale = 1.0 };
                    try e.run("mk_nemo_route_topk_fast", &.{ arena, z_buf }, &pz, 256, 256);
                }
            } else {
                const pz: gpu.NemoParams = .{ .rows = 3, .n = experts, .topk = topk, .x_stride = experts, .y_off = rows * experts, .y_stride = os, .scale = 1.0 };
                try e.run("mk_nemo_route_topk_fast", &.{ arena, z_buf }, &pz, 3 * 256, 256);
            }
            for (0..topk) |kk| {
                try testing.expectEqual(@as(f32, @floatFromInt(kk)), out[kk]);
                try close(1.0 / @as(f64, @floatFromInt(topk)), out[topk + kk], 1e-6);
                try testing.expectEqual(exp_tie_ids[kk], out[os + kk]);
                try close(1.0 / @as(f64, @floatFromInt(topk)), out[os + topk + kk], 1e-6);
                try testing.expectEqual(@as(f32, 0.0), out[2 * os + topk + kk]);
            }
        }
    }
    // Edge cases: all-NaN, all-(-inf), n=10/tk=10, and row0=1/rows=3.
    const edge_cfgs = [_]struct { experts: u32, topk: u32 }{
        .{ .experts = 512, .topk = 10 },
        .{ .experts = 10, .topk = 10 },
    };
    inline for (edge_cfgs) |ec| {
        const experts = ec.experts;
        const topk = ec.topk;
        const row0: u32 = 1;
        const rows: u32 = 3;
        const tot: u32 = row0 + rows;
        const os: u32 = topk * 2;
        const ar = try e.alloc(tot * experts + tot * os);
        const logits = ar.floats()[0 .. tot * experts];
        const out = ar.floats()[tot * experts ..];
        e.fill(logits[0..experts], 3.0); // row0 sentinel input
        @memset(logits[row0 * experts .. (row0 + 1) * experts], std.math.nan(f32));
        @memset(logits[(row0 + 1) * experts .. (row0 + 2) * experts], -std.math.inf(f32));
        e.fill(logits[(row0 + 2) * experts .. tot * experts], 1.5);
        const z_corr: [experts]f32 = @splat(0.0);
        const z_buf = try e.weightBuf(&z_corr, 0, 0);
        @memset(out, -999.0);
        const pe: gpu.NemoParams = .{ .rows = rows, .row0 = row0, .n = experts, .topk = topk, .x_stride = experts, .y_off = tot * experts, .y_stride = os, .eps = 1e-6, .scale = 1.5 };
        try e.run("mk_nemo_route_topk_fast", &.{ ar, z_buf }, &pe, rows * 256, 256);
        for (out[0 .. row0 * os]) |v| try testing.expectEqual(@as(f32, -999.0), v);
        for (0..topk) |kk| {
            // All-NaN row and all-(-inf) row with zero correction break ties to lowest indices with zero weights.
            try testing.expectEqual(@as(f32, @floatFromInt(kk)), out[row0 * os + kk]);
            try testing.expectEqual(@as(f32, 0.0), out[row0 * os + topk + kk]);
            try testing.expectEqual(@as(f32, @floatFromInt(kk)), out[(row0 + 1) * os + kk]);
            try testing.expectEqual(@as(f32, 0.0), out[(row0 + 1) * os + topk + kk]);
        }
        var used: [experts]bool = @splat(false);
        var raws: [topk]f64 = undefined;
        var ids: [topk]u32 = undefined;
        var total: f64 = 0;
        const fin_row = row0 + 2;
        for (0..topk) |kk| {
            var bb: f64 = -std.math.inf(f64);
            var br: f64 = 0;
            var bi: u32 = 0;
            for (0..experts) |ex| if (!used[ex]) {
                const rv = sigmoid64(logits[fin_row * experts + ex]);
                if (rv > bb) {
                    bb = rv;
                    br = rv;
                    bi = @intCast(ex);
                }
            };
            used[bi] = true;
            ids[kk] = bi;
            raws[kk] = br;
            total += br;
        }
        for (0..topk) |kk| {
            try testing.expectEqual(@as(f32, @floatFromInt(ids[kk])), out[fin_row * os + kk]);
            try close(if (total + 1e-6 > 0) raws[kk] / (total + 1e-6) * 1.5 else 0.0, out[fin_row * os + topk + kk], 1e-5);
        }
    }
}

test "nemo gdp_conv_step bit-for-bit parity vs conv3_silu + gdp_step across ring wrap" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1212);
    defer e.deinit();
    const khs: u32, const vhs: u32, const dim: u32, const v_dim: u32, const hh: u32, const taps: u32, const cap: u32, const tokens: u32 = .{ 2, 4, 128, 64, 3, 4, 4, 5 };
    const q_w: u32 = khs * dim;
    const k_w: u32 = khs * hh * dim;
    const v_w: u32 = vhs * hh * v_dim;
    const b_w: u32 = vhs * hh;
    const o_w: u32 = vhs * v_dim;
    const k_off = q_w;
    const v_off = k_off + k_w;
    const b_off = v_off + v_w;
    const d_off = b_off + b_w;
    const g_off = d_off + vhs;
    const o_off = g_off + o_w;
    const tot_arena = o_off + o_w;
    // Exercise every dtype field (bits 0..11) and non-zero GdpPtr.off values.
    const qw_dt: u32, const qw_off: usize = .{ 2, 2 };
    const kw_dt: u32, const kw_off: usize = .{ 1, 6 };
    const vw_dt: u32, const vw_off: usize = .{ 0, 4 };
    const al_dt: u32, const al_off: usize = .{ 0, 8 };
    const db_dt: u32, const db_off: usize = .{ 2, 2 };
    const nw_dt: u32, const nw_off: usize = .{ 1, 6 };
    const qw = try e.randW(q_w * taps, 0.5, qw_dt, qw_off);
    const kw = try e.randW(k_w * taps, 0.5, kw_dt, kw_off);
    const vw = try e.randW(v_w * taps, 0.5, vw_dt, vw_off);
    const al = try e.randW(vhs, 0.4, al_dt, al_off);
    const db = try e.randW(vhs, 0.3, db_dt, db_off);
    const nw = try e.randW(o_w, 0.6, nw_dt, nw_off);
    // Store at slot 1 (v_off = 6) so non-zero GdpPtr table base indexing is also exercised.
    var ptr_table: [12]nemo_exec.GdpPtr = @splat(.{ .p = 0, .off = 0 });
    ptr_table[6] = .{ .p = qw.buf.address(), .off = qw_off };
    ptr_table[7] = .{ .p = kw.buf.address(), .off = kw_off };
    ptr_table[8] = .{ .p = vw.buf.address(), .off = vw_off };
    ptr_table[9] = .{ .p = al.buf.address(), .off = al_off };
    ptr_table[10] = .{ .p = db.buf.address(), .off = db_off };
    ptr_table[11] = .{ .p = nw.buf.address(), .off = nw_off };
    const w_ptrs = try e.tightBuf(0, std.mem.sliceAsBytes(&ptr_table));
    const st_n: usize = vhs * v_dim * dim;
    const ar_ref, const ar_fused = .{ try e.alloc(tot_arena), try e.alloc(tot_arena) };
    const st_ref, const st_fused = .{ try e.alloc(st_n), try e.alloc(st_n) };
    const rq_ref, const rk_ref, const rv_ref = .{ try e.alloc(cap * q_w), try e.alloc(cap * k_w), try e.alloc(cap * v_w) };
    const rq_fus, const rk_fus, const rv_fus = .{ try e.alloc(cap * q_w), try e.alloc(cap * k_w), try e.alloc(cap * v_w) };
    const inputs = try e.a().alloc(f32, tokens * o_off);
    e.fill(inputs, 0.7);
    for (0..tokens) |t| {
        if (t == 1) inputs[t * o_off + d_off] = 3.0;
        if (t == 2) inputs[t * o_off + d_off + 2] = 4.0;
    }
    const tg: usize = v_dim * 8;
    const conv_grid: usize = @as(usize, q_w) + k_w + v_w;
    for ([_]f32{ -1e9, -0.5 }) |lb| {
        @memset(st_ref.floats(), 0);
        @memset(st_fused.floats(), 0);
        @memset(rq_ref.floats(), 0);
        @memset(rk_ref.floats(), 0);
        @memset(rv_ref.floats(), 0);
        @memset(rq_fus.floats(), 0);
        @memset(rk_fus.floats(), 0);
        @memset(rv_fus.floats(), 0);
        for (0..tokens) |t| {
            const raw = inputs[t * o_off ..][0..o_off];
            @memcpy(ar_ref.floats()[0..o_off], raw);
            @memset(ar_ref.floats()[o_off..], 0);
            @memcpy(ar_fused.floats()[0..o_off], raw);
            @memset(ar_fused.floats()[o_off..], 0);

            const pc: gpu.NemoParams = .{
                .addr0 = qw_off,
                .addr1 = kw_off,
                .addr2 = vw_off,
                .addr3 = (@as(u64, cap) << 32) | cap,
                .addr4 = cap,
                .rows = 1,
                .pos = @intCast(t),
                .n = q_w,
                .m = k_w,
                .dim = v_w,
                .k = taps,
                .x_stride = q_w,
                .y_off = k_off,
                .y_stride = k_w,
                .z_off = v_off,
                .z_stride = v_w,
                .flags = qw_dt | (kw_dt << 2) | (vw_dt << 4),
            };
            try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv3_silu", &.{ ar_ref, rq_ref, rk_ref, rv_ref, qw.buf, kw.buf, vw.buf }, &pc, conv_grid, @min(conv_grid, 256));
            const ps: gpu.NemoParams = .{
                .addr0 = al_off,
                .addr1 = db_off,
                .addr2 = nw_off,
                .addr3 = (@as(u64, b_w) << 32) | b_off,
                .addr4 = (@as(u64, vhs) << 32) | d_off,
                .addr5 = (@as(u64, o_w) << 32) | g_off,
                .rows = 1,
                .x_stride = q_w,
                .y_off = k_off,
                .y_stride = k_w,
                .z_off = v_off,
                .z_stride = v_w,
                .w_off = o_off,
                .w_stride = o_w,
                .heads = khs,
                .kv_heads = vhs,
                .dim = dim,
                .v_dim = v_dim,
                .k = hh,
                .flags = al_dt | (db_dt << 2) | (nw_dt << 4),
                .eps = 1e-6,
                .scale = 1e-5,
                .aux0 = lb,
            };
            try e.run("mk_nemo_gdp_step", &.{ ar_ref, st_ref, al.buf, db.buf, nw.buf }, &ps, vhs * tg, tg);

            for ([_]metal.Buffer{ qw.buf, kw.buf, vw.buf, al.buf, db.buf, nw.buf, w_ptrs }) |b| try e.ctx.resident(b);
            const pf: gpu.NemoParams = .{
                .addr0 = cap,
                .addr1 = cap,
                .addr2 = cap,
                .addr3 = (@as(u64, b_w) << 32) | b_off,
                .addr4 = (@as(u64, vhs) << 32) | d_off,
                .addr5 = (@as(u64, o_w) << 32) | g_off,
                .rows = 1,
                .pos = @intCast(t),
                .heads = khs,
                .kv_heads = vhs,
                .dim = dim,
                .v_dim = v_dim,
                .k = hh,
                .x_stride = q_w,
                .y_off = k_off,
                .y_stride = k_w,
                .z_off = v_off,
                .z_stride = v_w,
                .w_off = o_off,
                .w_stride = o_w,
                .u_off = taps,
                .v_off = 6,
                .flags = al_dt | (db_dt << 2) | (nw_dt << 4) | (qw_dt << 6) | (kw_dt << 8) | (vw_dt << 10),
                .eps = 1e-6,
                .scale = 1e-5,
                .aux0 = lb,
            };
            try e.run("mk_nemo_gdp_conv_step", &.{ ar_fused, st_fused, rq_fus, rk_fus, rv_fus, w_ptrs }, &pf, vhs * tg, tg);

            try testing.expectEqualSlices(u32, ar_ref.structs(u32)[o_off..][0..o_w], ar_fused.structs(u32)[o_off..][0..o_w]);
            try testing.expectEqualSlices(u32, st_ref.structs(u32), st_fused.structs(u32));
            try testing.expectEqualSlices(u32, rq_ref.structs(u32), rq_fus.structs(u32));
            try testing.expectEqualSlices(u32, rk_ref.structs(u32), rk_fus.structs(u32));
            try testing.expectEqualSlices(u32, rv_ref.structs(u32), rv_fus.structs(u32));
        }
    }
    // Edge case: v_dim = 32 (tg = 256 < 512), gqa = 1 (khs == vhs == 2), row0 = 1, odd byte off = 1 on all GdpPtr weights.
    {
        const e_khs: u32, const e_vhs: u32, const e_vd: u32, const e_row0: u32 = .{ 2, 2, 32, 1 };
        const e_tot: u32 = e_row0 + 1;
        const eq_w: u32 = e_khs * dim;
        const ek_w: u32 = e_khs * hh * dim;
        const ev_w: u32 = e_vhs * hh * e_vd;
        const eb_w: u32 = e_vhs * hh;
        const eo_w: u32 = e_vhs * e_vd;
        const ek_off = e_tot * eq_w;
        const ev_off = ek_off + e_tot * ek_w;
        const eb_off = ev_off + e_tot * ev_w;
        const ed_off = eb_off + e_tot * eb_w;
        const eg_off = ed_off + e_tot * e_vhs;
        const eo_off = eg_off + e_tot * eo_w;
        const e_arena = eo_off + e_tot * eo_w;
        const eqw = try e.randW(eq_w * taps, 0.5, 2, 1);
        const ekw = try e.randW(ek_w * taps, 0.5, 1, 1);
        const evw = try e.randW(ev_w * taps, 0.5, 0, 1);
        const eal = try e.randW(e_vhs, 0.4, 0, 1);
        const edb = try e.randW(e_vhs, 0.3, 2, 1);
        const enw = try e.randW(eo_w, 0.6, 1, 1);
        var e_ptrs_arr: [6]nemo_exec.GdpPtr = .{
            .{ .p = eqw.buf.address(), .off = 1 },
            .{ .p = ekw.buf.address(), .off = 1 },
            .{ .p = evw.buf.address(), .off = 1 },
            .{ .p = eal.buf.address(), .off = 1 },
            .{ .p = edb.buf.address(), .off = 1 },
            .{ .p = enw.buf.address(), .off = 1 },
        };
        const e_w_ptrs = try e.tightBuf(0, std.mem.sliceAsBytes(&e_ptrs_arr));
        const e_st_n: usize = e_vhs * e_vd * dim;
        const ear_ref, const ear_fus = .{ try e.alloc(e_arena), try e.alloc(e_arena) };
        const est_ref, const est_fus = .{ try e.alloc(e_st_n), try e.alloc(e_st_n) };
        const erq_r, const erk_r, const erv_r = .{ try e.alloc(cap * eq_w), try e.alloc(cap * ek_w), try e.alloc(cap * ev_w) };
        const erq_f, const erk_f, const erv_f = .{ try e.alloc(cap * eq_w), try e.alloc(cap * ek_w), try e.alloc(cap * ev_w) };
        @memset(est_ref.floats(), 0);
        @memset(est_fus.floats(), 0);
        @memset(erq_r.floats(), 0);
        @memset(erk_r.floats(), 0);
        @memset(erv_r.floats(), 0);
        @memset(erq_f.floats(), 0);
        @memset(erk_f.floats(), 0);
        @memset(erv_f.floats(), 0);
        const e_tg: usize = e_vd * 8;
        const e_conv_grid: usize = @as(usize, eq_w) + ek_w + ev_w;
        const e_raw_row = try e.a().alloc(f32, eo_w + e_vhs + eb_w + ev_w + ek_w + eq_w);
        for (0..tokens) |t| {
            e.fill(e_raw_row, 0.7);
            for ([_]metal.Buffer{ ear_ref, ear_fus }) |ab| {
                const af = ab.floats();
                @memset(af[0..eo_off], -77.0);
                @memset(af[eo_off..], -999.0);
                var src: usize = 0;
                @memcpy(af[e_row0 * eq_w ..][0..eq_w], e_raw_row[src..][0..eq_w]);
                src += eq_w;
                @memcpy(af[ek_off + e_row0 * ek_w ..][0..ek_w], e_raw_row[src..][0..ek_w]);
                src += ek_w;
                @memcpy(af[ev_off + e_row0 * ev_w ..][0..ev_w], e_raw_row[src..][0..ev_w]);
                src += ev_w;
                @memcpy(af[eb_off + e_row0 * eb_w ..][0..eb_w], e_raw_row[src..][0..eb_w]);
                src += eb_w;
                @memcpy(af[ed_off + e_row0 * e_vhs ..][0..e_vhs], e_raw_row[src..][0..e_vhs]);
                src += e_vhs;
                @memcpy(af[eg_off + e_row0 * eo_w ..][0..eo_w], e_raw_row[src..][0..eo_w]);
            }
            const pc: gpu.NemoParams = .{
                .addr0 = 1,
                .addr1 = 1,
                .addr2 = 1,
                .addr3 = (@as(u64, cap) << 32) | cap,
                .addr4 = cap,
                .rows = 1,
                .row0 = e_row0,
                .pos = @intCast(t),
                .n = eq_w,
                .m = ek_w,
                .dim = ev_w,
                .k = taps,
                .x_stride = eq_w,
                .y_off = ek_off,
                .y_stride = ek_w,
                .z_off = ev_off,
                .z_stride = ev_w,
                .flags = 2 | (1 << 2) | (0 << 4),
            };
            try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv3_silu", &.{ ear_ref, erq_r, erk_r, erv_r, eqw.buf, ekw.buf, evw.buf }, &pc, e_conv_grid, @min(e_conv_grid, 256));
            const ps: gpu.NemoParams = .{
                .addr0 = 1,
                .addr1 = 1,
                .addr2 = 1,
                .addr3 = (@as(u64, eb_w) << 32) | eb_off,
                .addr4 = (@as(u64, e_vhs) << 32) | ed_off,
                .addr5 = (@as(u64, eo_w) << 32) | eg_off,
                .rows = 1,
                .row0 = e_row0,
                .x_stride = eq_w,
                .y_off = ek_off,
                .y_stride = ek_w,
                .z_off = ev_off,
                .z_stride = ev_w,
                .w_off = eo_off,
                .w_stride = eo_w,
                .heads = e_khs,
                .kv_heads = e_vhs,
                .dim = dim,
                .v_dim = e_vd,
                .k = hh,
                .flags = 0 | (2 << 2) | (1 << 4),
                .eps = 1e-6,
                .scale = 1e-5,
                .aux0 = -0.5,
            };
            try e.run("mk_nemo_gdp_step", &.{ ear_ref, est_ref, eal.buf, edb.buf, enw.buf }, &ps, e_vhs * e_tg, e_tg);

            for ([_]metal.Buffer{ eqw.buf, ekw.buf, evw.buf, eal.buf, edb.buf, enw.buf, e_w_ptrs }) |b| try e.ctx.resident(b);
            const pf: gpu.NemoParams = .{
                .addr0 = cap,
                .addr1 = cap,
                .addr2 = cap,
                .addr3 = (@as(u64, eb_w) << 32) | eb_off,
                .addr4 = (@as(u64, e_vhs) << 32) | ed_off,
                .addr5 = (@as(u64, eo_w) << 32) | eg_off,
                .rows = 1,
                .row0 = e_row0,
                .pos = @intCast(t),
                .heads = e_khs,
                .kv_heads = e_vhs,
                .dim = dim,
                .v_dim = e_vd,
                .k = hh,
                .x_stride = eq_w,
                .y_off = ek_off,
                .y_stride = ek_w,
                .z_off = ev_off,
                .z_stride = ev_w,
                .w_off = eo_off,
                .w_stride = eo_w,
                .u_off = taps,
                .v_off = 0,
                .flags = 0 | (2 << 2) | (1 << 4) | (2 << 6) | (1 << 8) | (0 << 10),
                .eps = 1e-6,
                .scale = 1e-5,
                .aux0 = -0.5,
            };
            try e.run("mk_nemo_gdp_conv_step", &.{ ear_fus, est_fus, erq_f, erk_f, erv_f, e_w_ptrs }, &pf, e_vhs * e_tg, e_tg);

            for (ear_fus.floats()[eo_off .. eo_off + e_row0 * eo_w]) |v| try testing.expectEqual(@as(f32, -999.0), v);
            try testing.expectEqualSlices(u32, ear_ref.structs(u32)[eo_off + e_row0 * eo_w ..][0..eo_w], ear_fus.structs(u32)[eo_off + e_row0 * eo_w ..][0..eo_w]);
            try testing.expectEqualSlices(u32, est_ref.structs(u32), est_fus.structs(u32));
            try testing.expectEqualSlices(u32, erq_r.structs(u32), erq_f.structs(u32));
            try testing.expectEqualSlices(u32, erk_r.structs(u32), erk_f.structs(u32));
            try testing.expectEqualSlices(u32, erv_r.structs(u32), erv_f.structs(u32));
        }
    }
}

test "nemo wide_write_read_norm/read2_norm at n=3072 tg=768 for streams=3 and streams=4" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1313);
    defer e.deinit();
    const n: u32 = 3072;
    const tg: usize = gpu.normThreads(n);
    try testing.expectEqual(@as(usize, 768), tg);
    const rows: u32 = 2;
    const row0: u32 = 1;
    const tot = row0 + rows;
    const m1 = try e.a().alloc(f64, n);
    const m2 = try e.a().alloc(f64, n);
    for ([_]u32{ 3, 4 }) |k| {
        const o1 = tot * k * n;
        const o2 = o1 + tot * n;
        const d2 = o2 + tot * n;
        const o3 = d2 + tot * n;
        for ([_]u32{ 2, 0 }) |dt| {
            for ([_]usize{ if (dt == 2) 2 else 0, 1 }) |off| {
                const ar1 = try e.alloc(o3);
                const ar2 = try e.alloc(o3 + tot * n);
                const f1 = ar1.floats();
                const f2 = ar2.floats();
                e.fill(f1[0..o1], 1.0);
                e.fill(f1[o1..o2], 0.6);
                e.fill(f1[d2..o3], 0.5);
                const orig = try e.a().dupe(f32, f1[0..o1]);
                const d1_buf = try e.a().dupe(f32, f1[o1..o2]);
                const d2_buf = try e.a().dupe(f32, f1[d2..o3]);
                const updated = try e.a().alloc(f32, o1);
                const rl1 = try e.randW(k, 1.2, dt, off);
                const nw1 = try e.randW(n, 0.7, dt, off);
                const rl2 = try e.randW(k, 1.2, dt, off);
                const nw2 = try e.randW(n, 0.7, dt, off);
                const wl = try e.randW(k, 0.9, dt, off);
                const ret = try e.randW(k, 0.9, dt, off);
                for ([_]bool{ false, true }) |hd2| {
                    const d2_flag: u32 = if (hd2) 0x10000 else 0;
                    @memcpy(f1[0..o1], orig);
                    @memcpy(f1[o1..o2], d1_buf);
                    @memset(f1[o2..d2], -999.0);
                    @memcpy(f1[d2..o3], d2_buf);
                    const p_wwrn: gpu.NemoParams = .{
                        .addr0 = off,
                        .addr1 = off,
                        .addr2 = off,
                        .addr3 = off,
                        .rows = rows,
                        .row0 = row0,
                        .n = n,
                        .k = k,
                        .x_stride = k * n,
                        .y_off = o1,
                        .y_stride = n,
                        .z_off = d2,
                        .z_stride = n,
                        .w_off = o2,
                        .w_stride = n,
                        .flags = dt * 0x55 | d2_flag,
                        .eps = 1e-5,
                        .aux0 = 0.85,
                    };
                    try e.run("mk_nemo_wide_write_read_norm", &.{ ar1, wl.buf, ret.buf, rl1.buf, nw1.buf }, &p_wwrn, rows * tg, tg);
                    try testing.expectEqualSlices(f32, orig[0 .. row0 * k * n], f1[0 .. row0 * k * n]);
                    for (0..rows) |rl| {
                        const row = row0 + rl;
                        for (0..n) |c| {
                            const d = @as(f64, d1_buf[row * n + c]) + if (hd2) @as(f64, d2_buf[row * n + c]) else 0.0;
                            for (0..k) |s| {
                                const idx = row * k * n + s * n + c;
                                const uv = 2.0 * sigmoid64(qv(wl.vals[s], dt)) * d + (1.0 - 0.85 * sigmoid64(-qv(ret.vals[s], dt))) * orig[idx];
                                updated[idx] = @floatCast(uv);
                                try close(uv, f1[idx], 1e-4);
                            }
                        }
                        wideMix(updated[row * k * n ..], rl1.vals, dt, n, k, m1);
                        try checkRms(m1, nw1.vals, dt, 1e-5, f1[o2 + row * n ..][0..n]);
                    }

                    @memcpy(f2[0..o1], orig);
                    @memcpy(f2[o1..o2], d1_buf);
                    @memset(f2[o2..d2], -999.0);
                    @memcpy(f2[d2..o3], d2_buf);
                    @memset(f2[o3..], -999.0);
                    const p_wwr2: gpu.NemoParams = .{
                        .addr0 = off,
                        .addr1 = off,
                        .addr2 = off,
                        .addr3 = off,
                        .addr4 = off,
                        .addr5 = off,
                        .rows = rows,
                        .row0 = row0,
                        .n = n,
                        .k = k,
                        .x_stride = k * n,
                        .y_off = o1,
                        .y_stride = n,
                        .z_off = d2,
                        .z_stride = n,
                        .w_off = o2,
                        .w_stride = n,
                        .u_off = o3,
                        .v_off = n,
                        .flags = dt * 0x555 | d2_flag,
                        .eps = 1e-5,
                        .aux0 = 0.85,
                        .aux1 = 2e-5,
                    };
                    try e.run("mk_nemo_wide_write_read2_norm", &.{ ar2, wl.buf, ret.buf, rl1.buf, nw1.buf, rl2.buf, nw2.buf }, &p_wwr2, rows * tg, tg);
                    try testing.expectEqualSlices(f32, orig[0 .. row0 * k * n], f2[0 .. row0 * k * n]);
                    for (0..rows) |rl| {
                        const row = row0 + rl;
                        for (0..n) |c| {
                            for (0..k) |s| {
                                const idx = row * k * n + s * n + c;
                                try close(updated[idx], f2[idx], 1e-4);
                            }
                        }
                        wideMix(updated[row * k * n ..], rl1.vals, dt, n, k, m1);
                        wideMix(updated[row * k * n ..], rl2.vals, dt, n, k, m2);
                        try checkRms(m1, nw1.vals, dt, 1e-5, f2[o2 + row * n ..][0..n]);
                        try checkRms(m2, nw2.vals, dt, 2e-5, f2[o3 + row * n ..][0..n]);
                    }
                }
            }
        }
    }
}

test "nemo sparse_mqa + mqa_merge dim=256 heads=16 kv_heads=1 splits=1/4 aligned and unaligned" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1414);
    defer e.deinit();
    const heads: u32 = 16;
    const kv_heads: u32 = 1;
    const dim: u32 = 256;
    const q_w: u32 = heads * dim;
    const q_per_kv: u32 = heads / kv_heads;
    const dsa_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const rows: u32 = 2;

    const Case = struct { kv_len: u32, splits: u32, sparse: bool, topk: u32, y_pad: u32, y_stride: u32, x_off: u32 = 0, u_off: u32 = 0 };
    const cases = [_]Case{
        .{ .kv_len = 80, .splits = 1, .sparse = false, .topk = 128, .y_pad = 0, .y_stride = q_w },
        .{ .kv_len = 80, .splits = 1, .sparse = false, .topk = 128, .y_pad = 1, .y_stride = q_w + 1 },
        .{ .kv_len = 80, .splits = 1, .sparse = false, .topk = 128, .y_pad = 1, .y_stride = q_w + 1, .x_off = 1 },
        .{ .kv_len = 80, .splits = 1, .sparse = false, .topk = 128, .y_pad = 0, .y_stride = q_w, .u_off = 1 },
        .{ .kv_len = 20, .splits = 4, .sparse = true, .topk = 9, .y_pad = 0, .y_stride = q_w },
        .{ .kv_len = 300, .splits = 4, .sparse = false, .topk = 300, .y_pad = 0, .y_stride = q_w },
        .{ .kv_len = 300, .splits = 4, .sparse = true, .topk = 64, .y_pad = 0, .y_stride = q_w },
        .{ .kv_len = 300, .splits = 4, .sparse = true, .topk = 64, .y_pad = 1, .y_stride = q_w + 1 },
        .{ .kv_len = 300, .splits = 4, .sparse = true, .topk = 64, .y_pad = 1, .y_stride = q_w + 1, .x_off = 1 },
        .{ .kv_len = 300, .splits = 4, .sparse = true, .topk = 64, .y_pad = 0, .y_stride = q_w, .u_off = 1 },
    };

    for (cases) |tc| {
        const q_tg: u32 = @min(q_per_kv, if (tc.u_off > 0) @min(tc.u_off, 16) else 16);
        const q_groups: u32 = (q_per_kv + q_tg - 1) / q_tg;
        const mqa_tg: usize = q_tg * 32;
        const pos = tc.kv_len - rows;
        const o_off = tc.x_off + rows * q_w;
        const y_off = o_off + tc.y_pad;
        const tail_pad: usize = 4;
        const arena = try e.alloc(y_off + rows * tc.y_stride + tail_pad);
        const kc = try e.alloc(tc.kv_len * kv_heads * dim);
        const vc = try e.alloc(tc.kv_len * kv_heads * dim);
        const sel = try e.alloc(@max(rows * tc.topk, 1));
        const part = try e.alloc(rows * heads * tc.splits * (dim + 2));

        const f = arena.floats();
        @memset(f[0..tc.x_off], -999.0);
        e.fill(f[tc.x_off..o_off], 0.45);
        @memset(f[o_off..], -999.0);
        e.fill(kc.floats(), 0.45);
        e.fill(vc.floats(), 0.45);
        const sel_u = sel.structs(u32);
        if (tc.sparse) {
            for (0..rows) |rl| {
                const vl = pos + rl + 1;
                const perm = try e.a().alloc(u32, vl);
                for (perm, 0..) |*v, i| v.* = @intCast(i);
                e.r.random().shuffle(u32, perm);
                @memcpy(sel_u[rl * tc.topk ..][0..tc.topk], perm[0..tc.topk]);
            }
        } else {
            @memset(sel_u, 0);
        }

        const pm: gpu.NemoParams = .{
            .rows = rows,
            .row0 = 0,
            .pos = pos,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .topk = tc.topk,
            .k = tc.splits,
            .x_off = tc.x_off,
            .x_stride = q_w,
            .y_off = y_off,
            .y_stride = tc.y_stride,
            .u_off = tc.u_off,
            .flags = if (tc.sparse) 1 else 0,
            .scale = dsa_s,
        };
        const mqa_grid: usize = @as(usize, rows) * kv_heads * q_groups * tc.splits * mqa_tg;
        try gpu.dispatch(e.ctx, "mk_nemo_sparse_mqa_d256", &.{ arena, kc, vc, sel, part }, &pm, mqa_grid, mqa_tg);
        if (tc.splits > 1) {
            const pmg: gpu.NemoParams = .{
                .rows = rows,
                .row0 = 0,
                .heads = heads,
                .dim = dim,
                .k = tc.splits,
                .y_off = y_off,
                .y_stride = tc.y_stride,
            };
            const mg_grid: usize = @as(usize, rows) * heads * 32;
            try gpu.dispatch(e.ctx, "mk_nemo_mqa_merge", &.{ part, arena }, &pmg, mg_grid, @min(mg_grid, 128));
        }
        try e.ctx.finish();

        for (f[0..tc.x_off]) |v| try testing.expectEqual(@as(f32, -999.0), v);
        if (tc.y_pad > 0) {
            for (f[o_off..y_off]) |v| try testing.expectEqual(@as(f32, -999.0), v);
        }
        for (0..rows) |rl| {
            const vl = pos + rl + 1;
            const eff = if (tc.sparse) @min(vl, tc.topk) else vl;
            const scs = try e.a().alloc(f64, eff);
            for (0..heads) |qh| {
                var mx: f64 = -std.math.inf(f64);
                for (0..eff) |ei| {
                    const kp: usize = if (tc.sparse) sel_u[rl * tc.topk + ei] else ei;
                    scs[ei] = dot64(f[tc.x_off + rl * q_w + qh * dim ..][0..dim], kc.floats()[kp * dim ..][0..dim]) * dsa_s;
                    if (scs[ei] > mx) mx = scs[ei];
                }
                var denom: f64 = 0;
                for (scs) |*v| {
                    v.* = @exp(v.* - mx);
                    denom += v.*;
                }
                for (0..dim) |d| {
                    var acc: f64 = 0;
                    for (0..eff) |ei| {
                        const kp: usize = if (tc.sparse) sel_u[rl * tc.topk + ei] else ei;
                        acc += scs[ei] * vc.floats()[kp * dim + d];
                    }
                    try close(acc / denom, f[y_off + rl * tc.y_stride + qh * dim + d], 1e-4);
                }
            }
            for (f[y_off + rl * tc.y_stride + q_w .. y_off + (rl + 1) * tc.y_stride]) |v| {
                try testing.expectEqual(@as(f32, -999.0), v);
            }
        }
        for (f[y_off + rows * tc.y_stride ..]) |v| try testing.expectEqual(@as(f32, -999.0), v);
    }
}

test "nemo mpp noop compiles and executes on Metal 4" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    if (!gpu.hasMpp(ctx)) return;
    const out = try ctx.alloc(1);
    defer out.deinit();
    out.floats()[0] = -1.0;
    const p: gpu.NemoParams = .{};
    try gpu.dispatch(ctx, "mk_nemo_mpp_noop", &.{out}, &p, 1, 1);
    try ctx.finish();
    try testing.expectEqual(@as(f32, 1.0), out.floats()[0]);
}

fn fillBf16Rand(ctx: metal.Context, r: *std.Random.DefaultPrng, len: usize) !struct { buf: metal.Buffer, vals: []f32 } {
    const vals = try testing.allocator.alloc(f32, len);
    errdefer testing.allocator.free(vals);
    const raw = try testing.allocator.alloc(u8, len * 2);
    defer testing.allocator.free(raw);
    for (vals, 0..) |*v, i| {
        const q = mkBf16(r.random().floatNorm(f32) * 0.5);
        v.* = q;
        const bits: u32 = @bitCast(q);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    const buf = try ctx.allocBytes(raw.len);
    errdefer buf.deinit();
    try buf.upload(ctx, 0, raw);
    return .{ .buf = buf, .vals = vals };
}

fn checkMatmulNtFp64(label: []const u8, a: []const f32, b: []const f32, c: []const f32, m: usize, n: usize, k: usize, tol: f64) !void {
    var max_abs: f64 = 0.0;
    var max_rel: f64 = 0.0;
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, a[mi * k + ki]) * @as(f64, b[ni * k + ki]);
            const got: f64 = c[mi * n + ni];
            const diff = @abs(acc - got);
            const rel = diff / (1.0 + @abs(acc));
            if (diff > max_abs) max_abs = diff;
            if (rel > max_rel) max_rel = rel;
            if (!std.math.isFinite(c[mi * n + ni]) or rel > tol) {
                std.debug.print("[{s}] mismatch at ({d},{d}): expected {d} got {d} (abs={d} rel={d})\n", .{ label, mi, ni, acc, got, diff, rel });
                return error.TestExpectedApproxEq;
            }
        }
    }
    std.debug.print("[{s}] PASS max_abs={e:.3} max_rel={e:.3}\n", .{ label, max_abs, max_rel });
}

fn verifyLayoutDump(label: []const u8, data: []const i32, lanes: usize, max_slots: usize, expected_m: usize, expected_n: usize, expected_k: usize, tb: bool, check_mlx_formula: bool) !void {
    const names = [3][]const u8{ "ct_a", "ct_b", "ct_c" };
    const start_role: usize = if (lanes == 128) 2 else 0;
    for (start_role..3) |role| {
        var min_cap: i32 = std.math.maxInt(i32);
        var max_cap: i32 = -1;
        var min_c0: i32 = std.math.maxInt(i32);
        var max_c0: i32 = -1;
        var min_c1: i32 = std.math.maxInt(i32);
        var max_c1: i32 = -1;
        var valid_total: usize = 0;
        var invalid_total: usize = 0;
        for (0..lanes) |lane| {
            for (0..max_slots) |slot| {
                const base = ((role * lanes + lane) * max_slots + slot) * 4;
                const cap = data[base + 3];
                if (cap < 0) break;
                if (cap < min_cap) min_cap = cap;
                if (cap > max_cap) max_cap = cap;
                const valid = data[base + 0];
                const c0 = data[base + 1];
                const c1 = data[base + 2];
                if (valid == 1) {
                    valid_total += 1;
                    if (c0 < min_c0) min_c0 = c0;
                    if (c0 > max_c0) max_c0 = c0;
                    if (c1 < min_c1) min_c1 = c1;
                    if (c1 > max_c1) max_c1 = c1;
                } else {
                    invalid_total += 1;
                }
            }
        }
        const exp_elems: usize = switch (role) {
            0 => expected_m * expected_k,
            1 => expected_k * expected_n,
            2 => expected_m * expected_n,
            else => unreachable,
        };
        std.debug.print("[{s}] {s}: cap={d}..{d} valid={d} invalid={d} exp={d} idx0={d}..{d} idx1={d}..{d}\n", .{
            label, names[role], min_cap, max_cap, valid_total, invalid_total, exp_elems, min_c0, max_c0, min_c1, max_c1,
        });
        try testing.expect(min_cap == max_cap and min_cap > 0);
        try testing.expectEqual(exp_elems, valid_total);

        if (check_mlx_formula and lanes == 32) {
            var matched: usize = 0;
            var total: usize = 0;
            var first_mismatch: ?struct { lane: usize, slot: usize, got0: i32, got1: i32, exp0: i32, exp1: i32 } = null;
            for (0..lanes) |lane| {
                const qid: i32 = @intCast(lane >> 2);
                const fm: i32 = (qid & 4) | @as(i32, @intCast((lane >> 1) & 3));
                const fn_: i32 = ((qid & 2) | @as(i32, @intCast(lane & 1))) * 4;
                const cap: usize = @intCast(max_cap);
                for (0..cap) |slot| {
                    const base = ((role * lanes + lane) * max_slots + slot) * 4;
                    const got0 = data[base + 1];
                    const got1 = data[base + 2];
                    var exp0: i32 = -1;
                    var exp1: i32 = -1;
                    const i: i32 = @intCast((slot >> 2) & 1);
                    const j: i32 = @intCast(slot & 3);
                    if (role == 2) {
                        // C: [M, N], idx=(col=n, row=m)
                        const tn: i32 = @intCast((slot >> 3) & 1);
                        const tm: i32 = @intCast((slot >> 4) & 1);
                        exp0 = tn * 16 + fn_ + j;
                        exp1 = tm * 16 + fm + i * 8;
                    } else if (role == 0) {
                        // A (transpose_left=false): [M, K], idx=(col=k, row=m), K-outer (tk before tm).
                        if (expected_m == 16) {
                            const tk: i32 = @intCast((slot >> 3) & 1);
                            exp0 = tk * 16 + fn_ + j;
                            exp1 = fm + i * 8;
                        } else if (expected_m == 32) {
                            const tk: i32 = @intCast((slot >> 3) & 1);
                            const tm: i32 = @intCast((slot >> 4) & 1);
                            exp0 = tk * 16 + fn_ + j;
                            exp1 = tm * 16 + fm + i * 8;
                        }
                    } else if (role == 1) {
                        if (tb) {
                            // B (transpose_right=true): physical storage is [N, K] row-major,
                            // so get_multidimensional_index() returns (col=k, row=n), N-outer (tn before tk)!
                            const tn: i32 = @intCast((slot >> 3) & 1);
                            const tk: i32 = @intCast((slot >> 4) & 1);
                            exp0 = tk * 16 + fn_ + j;
                            exp1 = tn * 16 + fm + i * 8;
                        } else {
                            // B (transpose_right=false): [K, N], idx=(col=n, row=k)
                            const tn: i32 = @intCast((slot >> 3) & 1);
                            const tk: i32 = @intCast((slot >> 4) & 1);
                            exp0 = tn * 16 + fn_ + j;
                            exp1 = tk * 16 + fm + i * 8;
                        }
                    }
                    total += 1;
                    if (got0 == exp0 and got1 == exp1) {
                        matched += 1;
                    } else if (first_mismatch == null) {
                        first_mismatch = .{ .lane = lane, .slot = slot, .got0 = got0, .got1 = got1, .exp0 = exp0, .exp1 = exp1 };
                    }
                }
            }
            if (first_mismatch) |mm| {
                std.debug.print("[{s}] {s} MLX-formula match: {d}/{d} (first mismatch lane={d} slot={d}: got=({d},{d}) exp=({d},{d}))\n", .{
                    label, names[role], matched, total, mm.lane, mm.slot, mm.got0, mm.got1, mm.exp0, mm.exp1,
                });
            } else {
                std.debug.print("[{s}] {s} MLX-formula match: {d}/{d} (100%%)\n", .{ label, names[role], matched, total });
            }
        }
    }
    // Print lane 0 sample indices (and sg heads for 128-thread scope).
    for (start_role..3) |role| {
        const cap: usize = @intCast(data[((role * lanes + 0) * max_slots + 0) * 4 + 3]);
        const sg_step: usize = 32;
        var l: usize = 0;
        while (l < lanes) : (l += sg_step) {
            const show = @min(cap, 32);
            std.debug.print("[{s}] {s} lane{d}[0..{d}]:", .{ label, names[role], l, show });
            for (0..show) |slot| {
                const base = ((role * lanes + l) * max_slots + slot) * 4;
                std.debug.print(" ({d},{d})", .{ data[base + 1], data[base + 2] });
            }
            std.debug.print("\n", .{});
        }
    }
}

test "nemo mpp probe bf16 matmul path A (coop) and path B (tg tensor_inline)" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    std.debug.print("nemo mpp probe: isMetal4={} hasMpp={}\n", .{ gpu.isMetal4(ctx), gpu.hasMpp(ctx) });
    if (!gpu.hasMpp(ctx)) return;

    var r = std.Random.DefaultPrng.init(0x50B_2026);
    const K: usize = 64;

    // Path A: [16, 64] x [32, 64]^T via cooperative_tensor manual load/store (relaxed=false & true).
    const a16 = try fillBf16Rand(ctx, &r, 16 * K);
    defer {
        a16.buf.deinit();
        testing.allocator.free(a16.vals);
    }
    const b32 = try fillBf16Rand(ctx, &r, 32 * K);
    defer {
        b32.buf.deinit();
        testing.allocator.free(b32.vals);
    }
    const c16 = try ctx.alloc(16 * 32);
    defer c16.deinit();

    for ([_]u32{ 0, 1 }) |relaxed| {
        @memset(c16.floats(), -777.0);
        const p: gpu.NemoParams = .{ .k = @intCast(K), .flags = relaxed };
        try gpu.dispatch(ctx, "mk_nemo_mpp_probe_bf16_ct", &.{ a16.buf, b32.buf, c16 }, &p, 32, 32);
        try ctx.finish();
        const label = if (relaxed == 0) "pathA_ct_relaxed0" else "pathA_ct_relaxed1";
        try checkMatmulNtFp64(label, a16.vals, b32.vals, c16.floats(), 16, 32, K, 1e-6);
    }

    // Path B: [64, 64] x [64, 64]^T via threadgroup bfloat As[64][40], Bs[64][40] tensor_inline.
    const a64 = try fillBf16Rand(ctx, &r, 64 * K);
    defer {
        a64.buf.deinit();
        testing.allocator.free(a64.vals);
    }
    const b64 = try fillBf16Rand(ctx, &r, 64 * K);
    defer {
        b64.buf.deinit();
        testing.allocator.free(b64.vals);
    }
    const c64 = try ctx.alloc(64 * 64);
    defer c64.deinit();

    @memset(c64.floats(), -777.0);
    const p64: gpu.NemoParams = .{ .k = @intCast(K) };
    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_bf16_tg_inline_sg4", &.{ a64.buf, b64.buf, c64 }, &p64, 128, 128);
    try ctx.finish();
    try checkMatmulNtFp64("pathB_tg_inline_sg4_64x64x32", a64.vals, b64.vals, c64.floats(), 64, 64, K, 1e-6);

    @memset(c64.floats(), -777.0);
    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_bf16_tg_inline_4xsg1", &.{ a64.buf, b64.buf, c64 }, &p64, 128, 128);
    try ctx.finish();
    try checkMatmulNtFp64("pathB_tg_inline_4xsg1_32x32x32", a64.vals, b64.vals, c64.floats(), 64, 64, K, 1e-6);
}

test "nemo mpp probe lane layout verification" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    if (!gpu.hasMpp(ctx)) return;

    const max_slots: usize = 64;
    const out_sg1 = try ctx.alloc(3 * 32 * max_slots * 4);
    defer out_sg1.deinit();
    const out_sg1_i32: []i32 = @as([*]i32, @ptrCast(@alignCast(out_sg1.floats().ptr)))[0 .. 3 * 32 * max_slots * 4];

    const cases = [_]struct { flag: u32, label: []const u8, m: usize, n: usize, k: usize, tb: bool, check: bool }{
        .{ .flag = 0, .label = "sg1_16x32x32_NT_bf16", .m = 16, .n = 32, .k = 32, .tb = true, .check = true },
        .{ .flag = 1, .label = "sg1_16x32x16_NT_bf16", .m = 16, .n = 32, .k = 16, .tb = true, .check = true },
        .{ .flag = 2, .label = "sg1_32x32x32_NT_bf16", .m = 32, .n = 32, .k = 32, .tb = true, .check = true },
        .{ .flag = 3, .label = "sg1_16x32x32_NN_hbf16", .m = 16, .n = 32, .k = 32, .tb = false, .check = true },
    };
    for (cases) |tc| {
        @memset(out_sg1_i32, -1);
        const p: gpu.NemoParams = .{ .flags = tc.flag };
        try gpu.dispatch(ctx, "mk_nemo_mpp_probe_layout", &.{out_sg1}, &p, 32, 32);
        try ctx.finish();
        try verifyLayoutDump(tc.label, out_sg1_i32, 32, max_slots, tc.m, tc.n, tc.k, tc.tb, tc.check);
    }

    const out_sg4 = try ctx.alloc(3 * 128 * max_slots * 4);
    defer out_sg4.deinit();
    const out_sg4_i32: []i32 = @as([*]i32, @ptrCast(@alignCast(out_sg4.floats().ptr)))[0 .. 3 * 128 * max_slots * 4];
    @memset(out_sg4_i32, -1);
    const p4: gpu.NemoParams = .{};
    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_layout_sg4", &.{out_sg4}, &p4, 128, 128);
    try ctx.finish();
    try verifyLayoutDump("sg4_64x64x32_NT_bf16", out_sg4_i32, 128, max_slots, 64, 64, 32, true, false);
}

test "nemo mpp probe hostile half x bfloat -> float accumulator" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    if (!gpu.hasMpp(ctx)) return;

    const out = try ctx.alloc(3);
    defer out.deinit();
    const expected: f32 = 455.9375;

    for ([_]u32{ 0, 1 }) |relaxed| {
        @memset(out.floats(), -1.0);
        const p: gpu.NemoParams = .{ .flags = relaxed };
        try gpu.dispatch(ctx, "mk_nemo_mpp_probe_half_bf16_accum", &.{out}, &p, 32, 32);
        try ctx.finish();
        std.debug.print("[half_bf16_accum relaxed={d}] k128={d:.6} seq128={d:.6} preload127={d:.6} expected={d:.6}\n", .{
            relaxed, out.floats()[0], out.floats()[1], out.floats()[2], expected,
        });
        try testing.expectEqual(expected, out.floats()[0]);
        try testing.expectEqual(expected, out.floats()[1]);
        try testing.expectEqual(expected, out.floats()[2]);
    }
}

fn checkI8MatmulNtExact(label: []const u8, a: []const i8, b: []const i8, c: []const i32, m: usize, n: usize, k: usize) !void {
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: i64 = 0;
            for (0..k) |ki| acc += @as(i64, a[mi * k + ki]) * @as(i64, b[ni * k + ki]);
            const got: i64 = c[mi * n + ni];
            if (acc != got) {
                std.debug.print("[{s}] mismatch at ({d},{d}): expected {d} got {d} (diff={d})\n", .{ label, mi, ni, acc, got, got - acc });
                return error.TestExpectedEqual;
            }
        }
    }
    std.debug.print("[{s}] PASS exact 0 error ({d}x{d}x{d})\n", .{ label, m, n, k });
}

fn checkI8PackingAndFormula(label: []const u8, data: []const i32, max_slots: usize, expected_m: usize, expected_n: usize, expected_k: usize) !void {
    const names = [3][]const u8{ "ct_a", "ct_b", "ct_c" };
    for (0..3) |role| {
        const cap: usize = @intCast(data[((role * 32 + 0) * max_slots + 0) * 4 + 3]);
        var contig4_ok: usize = 0;
        var contig4_tot: usize = 0;
        var first_bad_pack: ?struct { lane: usize, g: usize, c0: [4]i32, c1: [4]i32 } = null;
        var k_outer_match: usize = 0;
        var n_outer_match: usize = 0;
        var total: usize = 0;
        for (0..32) |lane| {
            const qid: i32 = @intCast(lane >> 2);
            const fm: i32 = (qid & 4) | @as(i32, @intCast((lane >> 1) & 3));
            const fn_: i32 = ((qid & 2) | @as(i32, @intCast(lane & 1))) * 4;
            var g: usize = 0;
            while (g * 4 + 3 < cap) : (g += 1) {
                var c0s: [4]i32 = undefined;
                var c1s: [4]i32 = undefined;
                for (0..4) |j| {
                    const base = ((role * 32 + lane) * max_slots + (g * 4 + j)) * 4;
                    c0s[j] = data[base + 1];
                    c1s[j] = data[base + 2];
                }
                const ok = (@mod(c0s[0], 4) == 0) and
                    c0s[1] == c0s[0] + 1 and c0s[2] == c0s[0] + 2 and c0s[3] == c0s[0] + 3 and
                    c1s[0] == c1s[1] and c1s[0] == c1s[2] and c1s[0] == c1s[3];
                contig4_tot += 1;
                if (ok) {
                    contig4_ok += 1;
                } else if (first_bad_pack == null) {
                    first_bad_pack = .{ .lane = lane, .g = g, .c0 = c0s, .c1 = c1s };
                }
            }
            for (0..cap) |slot| {
                const base = ((role * 32 + lane) * max_slots + slot) * 4;
                const got0 = data[base + 1];
                const got1 = data[base + 2];
                const i: i32 = @intCast((slot >> 2) & 1);
                const j: i32 = @intCast(slot & 3);
                const t0: i32 = @intCast((slot >> 3) & 1);
                const t1: i32 = @intCast((slot >> 4) & 1);
                total += 1;
                // Hypothesis A: t0=col_tile(k or n), t1=row_tile(m or n)
                if (got0 == t0 * 16 + fn_ + j and got1 == t1 * 16 + fm + i * 8) k_outer_match += 1;
                // Hypothesis B: t0=row_tile, t1=col_tile
                if (got0 == t1 * 16 + fn_ + j and got1 == t0 * 16 + fm + i * 8) n_outer_match += 1;
            }
        }
        std.debug.print("[{s}] {s}: cap={d} contig4={d}/{d} ({d}%), col_tile_inner={d}/{d}, row_tile_inner={d}/{d} (M={d} N={d} K={d})\n", .{
            label, names[role], cap, contig4_ok, contig4_tot, if (contig4_tot > 0) (contig4_ok * 100) / contig4_tot else 0, k_outer_match, total, n_outer_match, total, expected_m, expected_n, expected_k,
        });
        if (first_bad_pack) |bp| {
            std.debug.print("  first non-contig4 lane={d} g={d}: idx0={any} idx1={any}\n", .{ bp.lane, bp.g, bp.c0, bp.c1 });
        }
        // Print lane 0 and lane 1 coordinates for exact cheat-sheet inspection.
        for ([_]usize{ 0, 1, 4, 8 }) |l| {
            std.debug.print("  lane{d}:", .{l});
            for (0..cap) |slot| {
                const base = ((role * 32 + l) * max_slots + slot) * 4;
                std.debug.print(" ({d},{d})", .{ data[base + 1], data[base + 2] });
            }
            std.debug.print("\n", .{});
        }
    }
}

test "nemo mpp probe int8 matmul2d ABI, centering, typedefs, and lane layout" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    if (!gpu.hasMpp(ctx)) return;

    std.debug.print("nemo mpp i8 probe: isMetal4={} hasMpp={}\n", .{ gpu.isMetal4(ctx), gpu.hasMpp(ctx) });

    var r = std.Random.DefaultPrng.init(0x18_2026_A8);
    const M_max: usize = 32;
    const N: usize = 32;
    const K: usize = 128;

    const a_i8 = try testing.allocator.alloc(i8, M_max * K);
    defer testing.allocator.free(a_i8);
    const b_i8 = try testing.allocator.alloc(i8, N * K);
    defer testing.allocator.free(b_i8);
    const a_u8 = try testing.allocator.alloc(u8, 16 * K);
    defer testing.allocator.free(a_u8);

    for (a_i8) |*v| v.* = r.random().int(i8);
    for (b_i8) |*v| v.* = r.random().int(i8);
    for (a_u8) |*v| v.* = r.random().int(u8);

    // Inject hostile extremes: -128, +127, 0, -1, 1 and worst-case row/col saturation checks.
    for (0..K) |ki| {
        a_i8[0 * K + ki] = -128;
        b_i8[0 * K + ki] = -128; // dot = +128*128*128 = +2,097,152
        a_i8[1 * K + ki] = 127;
        b_i8[1 * K + ki] = -128; // dot = -127*128*128 = -2,080,768
        a_i8[2 * K + ki] = if (ki % 2 == 0) 127 else -128;
        b_i8[2 * K + ki] = if (ki % 3 == 0) -128 else 127;
        a_u8[0 * K + ki] = 0;
        a_u8[1 * K + ki] = 127;
        a_u8[2 * K + ki] = 128;
        a_u8[3 * K + ki] = 255;
    }

    const a_buf = try ctx.allocBytes(a_i8.len);
    defer a_buf.deinit();
    try a_buf.upload(ctx, 0, std.mem.sliceAsBytes(a_i8));
    const a_u8_buf = try ctx.allocBytes(a_u8.len);
    defer a_u8_buf.deinit();
    try a_u8_buf.upload(ctx, 0, a_u8);
    const b_buf = try ctx.allocBytes(b_i8.len);
    defer b_buf.deinit();
    try b_buf.upload(ctx, 0, std.mem.sliceAsBytes(b_i8));
    const c_buf = try ctx.alloc(M_max * N);
    defer c_buf.deinit();
    const c_i32 = c_buf.structs(i32);

    // Check type identity flags first (flag 6).
    @memset(c_i32, -999);
    const p_types: gpu.NemoParams = .{ .k = @intCast(K), .flags = 6 };
    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_i8_ct", &.{ a_buf, b_buf, c_buf }, &p_types, 32, 32);
    try ctx.finish();
    std.debug.print("[i8_typedefs] is_same<char,int8_t>={d} is_same<signed char,int8_t>={d} is_same<int,int32_t>={d}\n", .{
        c_i32[0], c_i32[1], c_i32[2],
    });

    const cases = [_]struct { flag: u32, label: []const u8, m: usize }{
        .{ .flag = 0, .label = "i8_16x32x16_mul_mac", .m = 16 },
        .{ .flag = 1, .label = "i8_16x32x16_zero_mac", .m = 16 },
        .{ .flag = 2, .label = "i8_16x32x32_zero_mac", .m = 16 },
        .{ .flag = 3, .label = "i8_32x32x32_zero_mac", .m = 32 },
        .{ .flag = 5, .label = "schar_int_16x32x16_mul_mac", .m = 16 },
    };
    for (cases) |tc| {
        @memset(c_i32, -777777);
        const p: gpu.NemoParams = .{ .k = @intCast(K), .flags = tc.flag };
        try gpu.dispatch(ctx, "mk_nemo_mpp_probe_i8_ct", &.{ a_buf, b_buf, c_buf }, &p, 32, 32);
        try ctx.finish();
        try checkI8MatmulNtExact(tc.label, a_i8[0 .. tc.m * K], b_i8, c_i32[0 .. tc.m * N], tc.m, N, K);
    }

    // Unsigned-Q8 centering check (flag 4): sum(w_u8 * a_i8) == acc_i32 + 128 * sum(a_i8) bit-exact!
    @memset(c_i32, -777777);
    const p_center: gpu.NemoParams = .{ .k = @intCast(K), .flags = 4 };
    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_i8_ct", &.{ a_u8_buf, b_buf, c_buf }, &p_center, 32, 32);
    try ctx.finish();
    for (0..16) |mi| {
        for (0..N) |ni| {
            var ref_u8: i64 = 0;
            var sum_b: i64 = 0;
            for (0..K) |ki| {
                const bv: i64 = b_i8[ni * K + ki];
                ref_u8 += @as(i64, a_u8[mi * K + ki]) * bv;
                sum_b += bv;
            }
            const got_centered: i64 = @as(i64, c_i32[mi * N + ni]) + 128 * sum_b;
            if (ref_u8 != got_centered) {
                std.debug.print("[i8_q8_center] mismatch ({d},{d}): ref_u8={d} got={d}\n", .{ mi, ni, ref_u8, got_centered });
                return error.TestExpectedEqual;
            }
        }
    }
    std.debug.print("[i8_q8_center_packed_char4] PASS bit-exact 0 error (sum(u8*i8) == acc_i32 + 128*sum(i8))\n", .{});

    // Layout dumps + exact formula + 4-byte packed uint/char4 verification.
    const max_slots: usize = 64;
    const out_l = try ctx.alloc(3 * 32 * max_slots * 4);
    defer out_l.deinit();
    const out_i32 = out_l.structs(i32);

    const lcases = [_]struct { flag: u32, label: []const u8, m: usize, n: usize, k: usize }{
        .{ .flag = 0, .label = "i8_sg1_16x32x16_NT", .m = 16, .n = 32, .k = 16 },
        .{ .flag = 1, .label = "i8_sg1_16x32x32_NT", .m = 16, .n = 32, .k = 32 },
        .{ .flag = 2, .label = "i8_sg1_32x32x32_NT", .m = 32, .n = 32, .k = 32 },
    };
    for (lcases) |tc| {
        @memset(out_i32, -1);
        const p: gpu.NemoParams = .{ .flags = tc.flag };
        try gpu.dispatch(ctx, "mk_nemo_mpp_probe_i8_layout", &.{out_l}, &p, 32, 32);
        try ctx.finish();
        try verifyLayoutDump(tc.label, out_i32, 32, max_slots, tc.m, tc.n, tc.k, true, false);
        try checkI8PackingAndFormula(tc.label, out_i32, max_slots, tc.m, tc.n, tc.k);
    }
}

test "nemo wave1 q8 g64 NAX 64x64 and 32x64 parity" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x51A_6400);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    if (!gpu.hasMpp(env.ctx)) return;

    const cases = [_]struct { rows: u32, m: u32, n: u32, bm: u32, kn: [:0]const u8, sdtype: u32, round_out: bool }{
        .{ .rows = 17, .m = 70, .n = 128, .bm = 32, .kn = "mk_nemo_q8_g64_nax_32x64_al16", .sdtype = 2, .round_out = false },
        .{ .rows = 17, .m = 130, .n = 128, .bm = 32, .kn = "mk_nemo_q8_g64_nax_32x64_al16", .sdtype = 0, .round_out = true },
        .{ .rows = 67, .m = 70, .n = 128, .bm = 64, .kn = "mk_nemo_q8_g64_nax_64x64_al16", .sdtype = 2, .round_out = true },
        .{ .rows = 67, .m = 130, .n = 128, .bm = 64, .kn = "mk_nemo_q8_g64_nax_64x64_al16", .sdtype = 0, .round_out = false },
    };

    for (cases) |tc| {
        const groups = tc.n / 64;
        const x_stride = tc.n + 3;
        const y_stride = tc.m + 5;
        const x_off: usize = 3;
        const row0: u32 = 2;
        const x_vals = try env.a().alloc(f32, @as(usize, row0 + tc.rows) * x_stride + x_off);
        @memset(x_vals, -11.0);
        for (0..tc.rows) |r| for (0..tc.n) |c| {
            x_vals[x_off + (row0 + r) * x_stride + c] = env.r.random().floatNorm(f32) * 0.5;
        };

        const w_bytes = try env.randBytes(@as(usize, tc.m) * tc.n, 0, 255);
        const wb = try env.tightBuf(0, w_bytes);
        const sc_raw = try env.randW(@as(usize, tc.m) * groups, 0.02, tc.sdtype, if (tc.sdtype == 2) 2 else 0);
        const bi_raw = try env.randW(@as(usize, tc.m) * groups, 0.05, tc.sdtype, if (tc.sdtype == 2) 2 else 0);

        const y_off: usize = x_vals.len + 5;
        const arena_words = y_off + @as(usize, row0 + tc.rows) * y_stride + 16;
        const arena = try env.alloc(arena_words);
        @memset(arena.floats(), -999.0);
        @memcpy(arena.floats()[0..x_vals.len], x_vals);

        const p: gpu.Params = .{
            .w = 0,
            .s = if (tc.sdtype == 2) 2 else 0,
            .b = if (tc.sdtype == 2) 2 else 0,
            .rows = tc.rows,
            .row0 = row0,
            .x = @intCast(x_off),
            .xs = x_stride,
            .y = @intCast(y_off),
            .ys = y_stride,
            .n = tc.n,
            .m = tc.m,
            .group = 64,
            .sdtype = tc.sdtype,
            .bdtype = tc.sdtype,
            .flags = if (tc.round_out) gpu.flag_round_out else 0,
        };
        const m_tiles = (@as(usize, tc.rows) + tc.bm - 1) / tc.bm;
        const n_tiles = (@as(usize, tc.m) + 63) / 64;
        try env.run(tc.kn, &.{ wb, sc_raw.buf, bi_raw.buf, arena }, &p, m_tiles * n_tiles * 128, 128);

        var max_bf16_err: f64 = 0.0;
        var max_f32_err: f64 = 0.0;
        for (0..tc.rows) |r| {
            for (0..tc.m) |ni| {
                var acc_bf16: f64 = 0.0;
                var acc_f32: f64 = 0.0;
                for (0..tc.n) |ki| {
                    const g = ki / 64;
                    const sc = qv(sc_raw.vals[ni * groups + g], tc.sdtype);
                    const bi = qv(bi_raw.vals[ni * groups + g], tc.sdtype);
                    const wq = @as(f64, @floatFromInt(w_bytes[ni * tc.n + ki])) * sc + bi;
                    const xf = x_vals[x_off + (row0 + r) * x_stride + ki];
                    acc_bf16 += @as(f64, mkBf16(xf)) * @as(f64, mkBf16(@floatCast(wq)));
                    acc_f32 += @as(f64, xf) * wq;
                }
                const exp_bf16 = if (tc.round_out) mkBf16(@floatCast(acc_bf16)) else acc_bf16;
                const got = arena.floats()[y_off + (row0 + r) * y_stride + ni];
                try testing.expect(std.math.isFinite(got));
                const e_bf16 = @abs(@as(f64, got) - exp_bf16) / (1.0 + @abs(exp_bf16));
                const e_f32 = @abs(@as(f64, got) - acc_f32) / (1.0 + @abs(acc_f32));
                if (e_bf16 > max_bf16_err) max_bf16_err = e_bf16;
                if (e_f32 > max_f32_err) max_f32_err = e_f32;
            }
            for (tc.m..y_stride) |pad| {
                try testing.expectEqual(@as(f32, -999.0), arena.floats()[y_off + (row0 + r) * y_stride + pad]);
            }
        }
        if (max_bf16_err > 1e-4) {
            std.debug.print("q8 g64 nax {s} rows={d} m={d} sdt={d}: max_bf16={e:.3} max_f32={e:.3}\n", .{ tc.kn, tc.rows, tc.m, tc.sdtype, max_bf16_err, max_f32_err });
        }
        try testing.expect(max_bf16_err <= 1e-4);
    }
}

test "nemo wave1 bf16 NAX 64x64/32x64 and MSL3 fallback across all even offsets 0..14" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x51B_BF16);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    const has_mpp = gpu.hasMpp(env.ctx);

    const n: u32 = 96;
    const m: u32 = 70;
    const rems = [_]usize{ 0, 2, 4, 6, 8, 10, 12, 14 };
    const x_rows: u32 = 67;
    const x_stride = n + 2;
    const y_stride = m + 3;
    const x_vals = try env.a().alloc(f32, @as(usize, x_rows) * x_stride + 2);
    @memset(x_vals, 0.0);
    for (0..x_rows) |r| for (0..n) |c| {
        x_vals[2 + r * x_stride + c] = env.r.random().floatNorm(f32) * 0.4;
    };
    const w_vals = try env.a().alloc(f32, @as(usize, m) * n);
    for (w_vals) |*v| v.* = mkBf16(env.r.random().floatNorm(f32) * 0.4);
    const w_raw = try env.a().alloc(u8, w_vals.len * 2);
    for (w_vals, 0..) |v, i| {
        std.mem.writeInt(u16, w_raw[i * 2 ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
    }

    const arena = try env.alloc(2 + @as(usize, x_rows) * x_stride + @as(usize, x_rows) * y_stride + 16);
    const y_off: usize = 2 + @as(usize, x_rows) * x_stride;

    for (rems) |rem| {
        const wb = try env.tightBuf(rem, w_raw);
        for ([_]u32{ 17, 67 }) |rows| {
            const p: gpu.Params = .{
                .w = rem,
                .rows = rows,
                .row0 = 0,
                .x = 2,
                .xs = x_stride,
                .y = @intCast(y_off),
                .ys = y_stride,
                .n = n,
                .m = m,
                .flags = gpu.flag_round_bf16,
            };

            // Pure MSL 3 fallback (runs unconditionally for all even offsets 0..14)
            @memset(arena.floats(), -888.0);
            @memcpy(arena.floats()[0..x_vals.len], x_vals);
            const fb_tg = ((@as(usize, rows) + 63) / 64) * ((@as(usize, m) + 15) / 16);
            try env.run("mk_nemo_bf16_prefill_64x16_bk32_al2", &.{ wb, arena }, &p, fb_tg * 64, 64);
            for (0..rows) |r| for (0..m) |ni| {
                var acc: f64 = 0.0;
                for (0..n) |ki| acc += @as(f64, mkBf16(x_vals[2 + r * x_stride + ki])) * @as(f64, w_vals[ni * n + ki]);
                try close(acc, arena.floats()[y_off + r * y_stride + ni], 1e-4);
            };

            if (has_mpp) {
                @memset(arena.floats(), -888.0);
                @memcpy(arena.floats()[0..x_vals.len], x_vals);
                const bm: usize = if (rows > 48) 64 else 32;
                const kn: [:0]const u8 = if (rows > 48) "mk_nemo_bf16_nax_64x64" else "mk_nemo_bf16_nax_32x64";
                const m_tiles = (@as(usize, rows) + bm - 1) / bm;
                const n_tiles = (@as(usize, m) + 63) / 64;
                try env.run(kn, &.{ wb, arena }, &p, m_tiles * n_tiles * 128, 128);
                for (0..rows) |r| for (0..m) |ni| {
                    var acc: f64 = 0.0;
                    for (0..n) |ki| acc += @as(f64, mkBf16(x_vals[2 + r * x_stride + ki])) * @as(f64, w_vals[ni * n + ki]);
                    try close(acc, arena.floats()[y_off + r * y_stride + ni], 1e-4);
                };
            }
        }
    }
}

test "nemo wave1 grouped MXFP4 NAX and MSL3 fallback plus large-K uint4 up" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x51C_F400);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    const has_mpp = gpu.hasMpp(env.ctx);

    // 1. Large-K uint4 path in mk_nemo_mxfp4_up (n = 1024, alignments 0/2/4/10/14/1)
    {
        const rows: u32 = 2;
        const experts: u32 = 4;
        const top_k: u32 = 2;
        const hidden: u32 = 1024;
        const inter: u32 = 32;
        const x = try env.a().alloc(f32, rows * hidden);
        env.fill(x, 0.25);
        const routes = [_]f32{ 0, 2, 0.6, 0.4, 1, 3, 0.5, 0.5 };
        const arena = try env.alloc(x.len + routes.len + rows * top_k * inter + 16);
        const r_off: u32 = @intCast(x.len);
        const y_off: u32 = r_off + @as(u32, @intCast(routes.len));
        @memcpy(arena.floats()[0..x.len], x);
        @memcpy(arena.floats()[r_off..y_off], &routes);

        for ([_]usize{ 0, 2, 4, 10, 14, 1 }) |al| {
            const w_bytes = try env.randBytes(experts * inter * (hidden / 2), 0, 255);
            const s_bytes = try env.randBytes(experts * inter * (hidden / 32), 120, 130);
            s_bytes[0] = 0; // subnormal E8M0
            const w_buf = try env.tightBuf(al, w_bytes);
            const s_buf = try env.tightBuf(al, s_bytes);
            var t = try nemo_packed.ExpertTable.initStacked(
                env.a(),
                env.ctx,
                stackedW(w_buf, &.{ experts, inter, hidden / 2 }, al, w_bytes.len),
                stackedW(s_buf, &.{ experts, inter, hidden / 32 }, al, s_bytes.len),
                experts,
                inter,
                hidden,
            );
            defer t.deinit();
            try env.res(w_buf, s_buf, &t);

            @memset(arena.floats()[y_off..], -77.0);
            const p: gpu.NemoParams = .{
                .rows = rows,
                .n = hidden,
                .m = inter,
                .k = experts,
                .topk = top_k,
                .x_off = 0,
                .x_stride = hidden,
                .z_off = r_off,
                .z_stride = top_k * 2,
                .y_off = y_off,
                .y_stride = top_k * inter,
                .flags = 1,
                .aux0 = 4.0,
            };
            const grid = @as(usize, rows) * top_k * ((inter + 3) / 4) * 32;
            try env.run("mk_nemo_mxfp4_up_k1024_al16", &.{ arena, t.weight_addrs, t.scale_addrs, t.weight_addrs }, &p, grid, 64);

            for (0..rows) |row| for (0..top_k) |slot| {
                const eid: usize = @intFromFloat(routes[row * top_k * 2 + slot]);
                for (0..inter) |o| {
                    var acc: f64 = 0.0;
                    for (0..hidden / 32) |g| {
                        const sc: f64 = e8m0Scale(s_bytes[eid * inter * (hidden / 32) + o * (hidden / 32) + g]);
                        const wb_base = eid * inter * (hidden / 2) + o * (hidden / 2) + g * 16;
                        for (0..16) |bi| {
                            const byte = w_bytes[wb_base + bi];
                            const x0 = x[row * hidden + g * 32 + bi * 2];
                            const x1 = x[row * hidden + g * 32 + bi * 2 + 1];
                            acc += @as(f64, x0) * (@as(f64, e2m1_lut[byte & 15]) * sc);
                            acc += @as(f64, x1) * (@as(f64, e2m1_lut[byte >> 4]) * sc);
                        }
                    }
                    const exp = clampedRelu2(@floatCast(acc), 4.0, true);
                    try close(exp, arena.floats()[y_off + row * top_k * inter + slot * inter + o], 1e-3);
                }
            };
        }
    }

    // 2. Grouped MXFP4 (both MSL3 fallback and NAX) vs mk_nemo_mxfp4_{up,down_reduce},
    //    covering alignments {0, 2, 4, 10, 14, 1}, E8M0 e=0 & e=255, empty experts, invalid/NaN routes, and total_tiles==0.
    const rows: u32 = 16;
    const experts: u32 = 16;
    const top_k: u32 = 4; // rows * top_k = 64 == min_grouped_routes
    const hidden: u32 = 64;
    const inter: u32 = 64;
    const x = try env.a().alloc(f32, rows * hidden);
    env.fill(x, 0.3);
    for (x) |*v| v.* = mkBf16(v.*);
    const routes = try env.a().alloc(f32, rows * top_k * 2);
    for (0..rows) |r| {
        for (0..top_k) |s| {
            // Leave odd experts empty; inject invalid/NaN route IDs on row 3 slot 2 and row 7 slot 3.
            const base = r * top_k * 2;
            if (r == 3 and s == 2) {
                routes[base + s] = -1.0;
                routes[base + top_k + s] = 0.25;
            } else if (r == 7 and s == 3) {
                routes[base + s] = std.math.nan(f32);
                routes[base + top_k + s] = 0.25;
            } else {
                const eid = ((r * 3 + s * 2) % (experts / 2)) * 2;
                routes[base + s] = @floatFromInt(eid);
                routes[base + top_k + s] = 0.25;
            }
        }
    }
    const r_off: u32 = @intCast(x.len);
    const mid_off: u32 = r_off + @as(u32, @intCast(routes.len));
    const y_ref_off: u32 = mid_off + rows * top_k * inter;
    const y_got_off: u32 = y_ref_off + rows * hidden;
    const arena = try env.alloc(y_got_off + rows * hidden + 16);
    @memcpy(arena.floats()[0..x.len], x);
    @memcpy(arena.floats()[r_off..mid_off], routes);

    var scratch = (try nemo_moe_prefill.Scratch.init(env.ctx, rows, experts, top_k, inter, hidden)).?;
    defer scratch.deinit();
    try scratch.resident(env.ctx);

    // Check total_tiles == 0 when every route is invalid
    {
        const bad_routes = try env.a().alloc(f32, rows * top_k * 2);
        for (0..rows) |r| for (0..top_k) |s| {
            bad_routes[r * top_k * 2 + s] = 9999.0;
            bad_routes[r * top_k * 2 + top_k + s] = 0.5;
        };
        const z_arena = try env.alloc(x.len + bad_routes.len + rows * hidden);
        @memcpy(z_arena.floats()[0..x.len], x);
        @memcpy(z_arena.floats()[r_off .. r_off + bad_routes.len], bad_routes);
        const zp: gpu.NemoParams = .{
            .rows = rows,
            .n = hidden,
            .m = inter,
            .k = experts,
            .topk = top_k,
            .capacity = scratch.max_tiles,
            .z_off = r_off,
            .z_stride = top_k * 2,
            .u_off = 64,
        };
        try env.run("mk_nemo_moe_sort_setup", &.{ z_arena, scratch.meta, scratch.indirect }, &zp, 512, 512);
        const meta_u32: []const u32 = @as([*]const u32, @ptrCast(@alignCast(scratch.meta.floats().ptr)))[0..4];
        const ind_u32: []const u32 = @as([*]const u32, @ptrCast(@alignCast(scratch.indirect.floats().ptr)))[0..8];
        try testing.expectEqual(@as(u32, 0), meta_u32[0]);
        try testing.expectEqual(@as(u32, 0), ind_u32[0]);
        try testing.expectEqual(@as(u32, 0), ind_u32[4]);
    }

    const up_op: @FieldType(ir.Op, "mxfp4_expert_up") = .{
        .x = .{ .state = 0, .col = 0, .width = hidden },
        .routes = .{ .state = 0, .col = r_off, .width = top_k * 2 },
        .out = .{ .state = 0, .col = mid_off, .width = top_k * inter },
        .source = .{ .per_expert = .{ .prefix = "e", .proj = .w1 } },
        .experts = experts,
        .top_k = top_k,
        .hidden = hidden,
        .intermediate = inter,
        .round_before_square = .bf16,
        .clamp_scale = 4.0,
    };
    const dn_op: @FieldType(ir.Op, "mxfp4_expert_down") = .{
        .x = up_op.out,
        .routes = up_op.routes,
        .out = .{ .state = 0, .col = y_got_off, .width = hidden },
        .source = .{ .per_expert = .{ .prefix = "e", .proj = .w2 } },
        .experts = experts,
        .top_k = top_k,
        .hidden = hidden,
        .intermediate = inter,
    };

    for ([_]usize{ 0, 2, 4, 10, 14, 1 }) |al| {
        const w1 = try env.randBytes(experts * inter * (hidden / 2), 0, 255);
        const s1 = try env.randBytes(experts * inter * (hidden / 32), 120, 130);
        const w2 = try env.randBytes(experts * hidden * (inter / 2), 0, 255);
        const s2 = try env.randBytes(experts * hidden * (inter / 32), 120, 130);
        // Subnormal E8M0 (e=0) and NaN E8M0 (e=255 on an unused expert slot 1)
        s1[0] = 0;
        s2[0] = 0;
        s1[1 * inter * (hidden / 32)] = 255;
        s2[1 * hidden * (inter / 32)] = 255;
        const w1_buf = try env.tightBuf(al, w1);
        const s1_buf = try env.tightBuf(al, s1);
        const w2_buf = try env.tightBuf(al, w2);
        const s2_buf = try env.tightBuf(al, s2);
        var t1 = try nemo_packed.ExpertTable.initStacked(
            env.a(),
            env.ctx,
            stackedW(w1_buf, &.{ experts, inter, hidden / 2 }, al, w1.len),
            stackedW(s1_buf, &.{ experts, inter, hidden / 32 }, al, s1.len),
            experts,
            inter,
            hidden,
        );
        defer t1.deinit();
        var t2 = try nemo_packed.ExpertTable.initStacked(
            env.a(),
            env.ctx,
            stackedW(w2_buf, &.{ experts, hidden, inter / 2 }, al, w2.len),
            stackedW(s2_buf, &.{ experts, hidden, inter / 32 }, al, s2.len),
            experts,
            hidden,
            inter,
        );
        defer t2.deinit();
        try env.res(w1_buf, s1_buf, &t1);
        try env.res(w2_buf, s2_buf, &t2);

        // Reference via mk_nemo_mxfp4_up + mk_nemo_mxfp4_down_reduce
        @memset(arena.floats()[mid_off..], 0.0);
        const up_p: gpu.NemoParams = .{
            .rows = rows,
            .n = hidden,
            .m = inter,
            .k = experts,
            .topk = top_k,
            .x_off = 0,
            .x_stride = hidden,
            .z_off = r_off,
            .z_stride = top_k * 2,
            .y_off = mid_off,
            .y_stride = top_k * inter,
            .flags = 1,
            .aux0 = 4.0,
        };
        try env.run("mk_nemo_mxfp4_up", &.{ arena, t1.weight_addrs, t1.scale_addrs, t1.weight_addrs }, &up_p, @as(usize, rows) * top_k * (inter / 4) * 32, 64);
        const dn_p: gpu.NemoParams = .{
            .rows = rows,
            .n = inter,
            .m = hidden,
            .k = experts,
            .topk = top_k,
            .x_off = mid_off,
            .x_stride = top_k * inter,
            .z_off = r_off,
            .z_stride = top_k * 2,
            .y_off = y_ref_off,
            .y_stride = hidden,
        };
        const dn_tg: usize = @as(usize, top_k) * 32;
        try env.run("mk_nemo_mxfp4_down_reduce", &.{ arena, t2.weight_addrs, t2.scale_addrs, t2.weight_addrs }, &dn_p, @as(usize, rows) * hidden * dn_tg, dn_tg);

        const modes: []const bool = if (has_mpp) &.{ false, true } else &.{false};
        for (modes) |use_nax| {
            @memset(arena.floats()[y_got_off .. y_got_off + rows * hidden], -55.0);
            try scratch.dispatchGroupedUp(env.ctx, arena, &t1, up_op, .{ .off = 0, .stride = hidden }, .{ .off = r_off, .stride = top_k * 2 }, 0, rows, use_nax, t2.all_aligned_16);
            try scratch.dispatchGroupedDown(env.ctx, arena, &t2, dn_op, .{ .off = r_off, .stride = top_k * 2 }, .{ .off = y_got_off, .stride = hidden }, 0, rows, use_nax);
            try env.ctx.finish();

            var max_abs: f64 = 0.0;
            for (0..rows * hidden) |i| {
                const ref_v = arena.floats()[y_ref_off + i];
                const got_v = arena.floats()[y_got_off + i];
                try testing.expect(std.math.isFinite(got_v));
                const d = @abs(@as(f64, ref_v) - @as(f64, got_v));
                if (d > max_abs) max_abs = d;
            }
            if (max_abs > 1e-3) {
                var shown: usize = 0;
                for (0..rows * hidden) |i| {
                    const ref_v = arena.floats()[y_ref_off + i];
                    const got_v = arena.floats()[y_got_off + i];
                    const tol = 1e-3 * (1.0 + @abs(@as(f64, ref_v)));
                    if (@abs(@as(f64, ref_v) - @as(f64, got_v)) > tol and shown < 5) {
                        std.debug.print("  idx={d} (r={d},c={d}): ref={d:.6} got={d:.6}\n", .{ i, i / hidden, i % hidden, ref_v, got_v });
                        shown += 1;
                    }
                }
                if (shown > 0) {
                    std.debug.print("grouped mxfp4 al={d} nax={} max_abs={e:.4}\n", .{ al, use_nax, max_abs });
                    return error.TestExpectedApproxEq;
                }
            }
        }
    }
}

test "nemo wave1 GDP parallel conv3_silu + ring_tail + wy8 + rms_norm_gated parity" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x51D_6D90);
    defer env.deinit();

    const k_heads: u32 = 1;
    const v_heads: u32 = 2;
    const k_dim: u32 = 128;
    const v_dim: u32 = 32;
    const hh: u32 = 3;
    const taps: u32 = 4;
    const q_w_dim = k_heads * k_dim;
    const k_w_dim = k_heads * k_dim * hh;
    const v_w_dim = v_heads * v_dim * hh;
    const o_w_dim = v_heads * v_dim;
    const total_c = q_w_dim + k_w_dim + v_w_dim;
    const ring_cap: u32 = 6;
    const max_rows: u32 = 33;

    const q_cw = try env.randW(q_w_dim * taps, 0.2, 2, 0);
    const k_cw = try env.randW(k_w_dim * taps, 0.2, 2, 0);
    const v_cw = try env.randW(v_w_dim * taps, 0.2, 2, 0);
    const a_log = try env.randW(v_heads, 0.5, 0, 0);
    const dt_bias = try env.randW(v_heads, 0.3, 0, 0);
    const norm_w = try env.randW(o_w_dim, 0.5, 2, 0);

    var scratch = (try nemo_gdp_prefill.Scratch.init(env.ctx, max_rows, total_c)).?;
    defer scratch.deinit();
    try scratch.resident(env.ctx);

    const row_counts = [_]u32{ 2, 7, 8, 9, 17, 33 };
    const positions = [_]u32{ 0, 2, 5 };
    const decay_lbs = [_]f32{ -1e9, -0.5 };
    var worst_out: f64 = 0.0;
    var worst_st: f64 = 0.0;

    for (row_counts) |rows| {
        for (positions) |pos| {
            for (decay_lbs) |decay_lb| {
                const row_w = q_w_dim + k_w_dim + v_w_dim + v_heads * hh + v_heads + o_w_dim + o_w_dim;
                const arena_ref = try env.alloc(@as(usize, rows) * row_w);
                const arena_wy = try env.alloc(@as(usize, rows) * row_w);

                const q_off: u32 = 0;
                const k_off: u32 = q_w_dim;
                const v_off: u32 = k_off + k_w_dim;
                const beta_off: u32 = v_off + v_w_dim;
                const decay_off: u32 = beta_off + v_heads * hh;
                const gate_off: u32 = decay_off + v_heads;
                const out_off: u32 = gate_off + o_w_dim;

                for (0..rows) |r| {
                    const base = r * row_w;
                    env.fill(arena_ref.floats()[base .. base + v_heads * hh + q_w_dim + k_w_dim + v_w_dim], 0.3);
                    for (0..v_heads) |vh| {
                        // Exercise extreme xd in {-25, +25} alongside normal values.
                        arena_ref.floats()[base + decay_off + vh] = if (r % 5 == 0) -25.0 else if (r % 5 == 1) 25.0 else env.r.random().floatNorm(f32);
                    }
                    env.fill(arena_ref.floats()[base + gate_off .. base + out_off], 0.5);
                    @memset(arena_ref.floats()[base + out_off .. base + row_w], 0.0);
                }
                @memcpy(arena_wy.floats(), arena_ref.floats());

                const state_len = @as(usize, v_heads) * v_dim * k_dim;
                const st_ref = try env.alloc(state_len);
                const st_wy = try env.alloc(state_len);
                env.fill(st_ref.floats(), 0.1);
                @memcpy(st_wy.floats(), st_ref.floats());

                const qr_ref = try env.alloc(ring_cap * q_w_dim);
                const kr_ref = try env.alloc(ring_cap * k_w_dim);
                const vr_ref = try env.alloc(ring_cap * v_w_dim);
                const qr_wy = try env.alloc(ring_cap * q_w_dim);
                const kr_wy = try env.alloc(ring_cap * k_w_dim);
                const vr_wy = try env.alloc(ring_cap * v_w_dim);
                env.fill(qr_ref.floats(), 0.2);
                env.fill(kr_ref.floats(), 0.2);
                env.fill(vr_ref.floats(), 0.2);
                const qr_init = try env.a().dupe(f32, qr_ref.floats());
                const kr_init = try env.a().dupe(f32, kr_ref.floats());
                const vr_init = try env.a().dupe(f32, vr_ref.floats());
                @memcpy(qr_wy.floats(), qr_ref.floats());
                @memcpy(kr_wy.floats(), kr_ref.floats());
                @memcpy(vr_wy.floats(), vr_ref.floats());

                // Reference: sequential mk_nemo_gdp_conv3_silu + mk_nemo_gdp_step
                const conv_p: gpu.NemoParams = .{
                    .addr0 = 0,
                    .addr1 = 0,
                    .addr2 = 0,
                    .addr3 = (@as(u64, ring_cap) << 32) | @as(u64, ring_cap),
                    .addr4 = ring_cap,
                    .rows = rows,
                    .row0 = 0,
                    .pos = pos,
                    .n = q_w_dim,
                    .m = k_w_dim,
                    .dim = v_w_dim,
                    .k = taps,
                    .x_off = q_off,
                    .x_stride = row_w,
                    .y_off = k_off,
                    .y_stride = row_w,
                    .z_off = v_off,
                    .z_stride = row_w,
                    .flags = 2 | (2 << 2) | (2 << 4),
                };
                try env.run("mk_nemo_gdp_conv3_silu", &.{ arena_ref, qr_ref, kr_ref, vr_ref, q_cw.buf, k_cw.buf, v_cw.buf }, &conv_p, total_c, @min(total_c, 256));

                const pack = struct {
                    fn f(off: u32, stride: u32) u64 {
                        return (@as(u64, stride) << 32) | @as(u64, off);
                    }
                }.f;
                const step_p: gpu.NemoParams = .{
                    .addr0 = 0,
                    .addr1 = 0,
                    .addr2 = 0,
                    .addr3 = pack(beta_off, row_w),
                    .addr4 = pack(decay_off, row_w),
                    .addr5 = pack(gate_off, row_w),
                    .rows = rows,
                    .row0 = 0,
                    .heads = k_heads,
                    .kv_heads = v_heads,
                    .dim = k_dim,
                    .v_dim = v_dim,
                    .k = hh,
                    .x_off = q_off,
                    .x_stride = row_w,
                    .y_off = k_off,
                    .y_stride = row_w,
                    .z_off = v_off,
                    .z_stride = row_w,
                    .w_off = out_off,
                    .w_stride = row_w,
                    .flags = 0 | (0 << 2) | (2 << 4),
                    .eps = 1e-6,
                    .scale = 1e-5,
                    .aux0 = decay_lb,
                };
                try env.run("mk_nemo_gdp_step", &.{ arena_ref, st_ref, a_log.buf, dt_bias.buf, norm_w.buf }, &step_p, @as(usize, v_heads) * v_dim * 8, v_dim * 8);

                // Parallel WY8
                const op: @FieldType(ir.Op, "gdp_recurrence") = .{
                    .q = .{ .state = 0, .col = q_off, .width = q_w_dim },
                    .k = .{ .state = 0, .col = k_off, .width = k_w_dim },
                    .v = .{ .state = 0, .col = v_off, .width = v_w_dim },
                    .beta = .{ .state = 0, .col = beta_off, .width = v_heads * hh },
                    .decay = .{ .state = 0, .col = decay_off, .width = v_heads },
                    .gate = .{ .state = 0, .col = gate_off, .width = o_w_dim },
                    .out = .{ .state = 0, .col = out_off, .width = o_w_dim },
                    .state = 1,
                    .q_conv_ring = 2,
                    .k_conv_ring = 3,
                    .v_conv_ring = 4,
                    .q_conv_w = 0,
                    .k_conv_w = 1,
                    .v_conv_w = 2,
                    .a_log = 3,
                    .dt_bias = 4,
                    .norm_weight = 5,
                    .k_heads = k_heads,
                    .v_heads = v_heads,
                    .k_head_dim = k_dim,
                    .v_head_dim = v_dim,
                    .num_householder = hh,
                    .conv_taps = taps,
                    .eps = 1e-6,
                    .norm_eps = 1e-5,
                    .decay_lb = decay_lb,
                };
                try scratch.dispatchPrefill(.{
                    .ctx = env.ctx,
                    .arena = arena_wy,
                    .state = st_wy,
                    .q_ring = .{ .buf = qr_wy, .cap = ring_cap },
                    .k_ring = .{ .buf = kr_wy, .cap = ring_cap },
                    .v_ring = .{ .buf = vr_wy, .cap = ring_cap },
                    .q_w = .{ .buf = q_cw.buf, .off = 0, .dt = 2 },
                    .k_w = .{ .buf = k_cw.buf, .off = 0, .dt = 2 },
                    .v_w = .{ .buf = v_cw.buf, .off = 0, .dt = 2 },
                    .a_log = .{ .buf = a_log.buf, .off = 0, .dt = 0 },
                    .dt_bias = .{ .buf = dt_bias.buf, .off = 0, .dt = 0 },
                    .norm_w = .{ .buf = norm_w.buf, .off = 0, .dt = 2 },
                    .q = .{ .off = q_off, .stride = row_w },
                    .k = .{ .off = k_off, .stride = row_w },
                    .v = .{ .off = v_off, .stride = row_w },
                    .beta = .{ .off = beta_off, .stride = row_w },
                    .decay = .{ .off = decay_off, .stride = row_w },
                    .gate = .{ .off = gate_off, .stride = row_w },
                    .out = .{ .off = out_off, .stride = row_w },
                    .op = op,
                    .pos = pos,
                    .row0 = 0,
                    .rows = rows,
                });
                try env.ctx.finish();

                // Ring equality: full ring when rewindable (state_hist != null),
                // otherwise only the final min(rows, taps - 1) slots are updated.
                if (taps > 1) {
                    const tail_n = @min(rows, taps - 1);
                    const ring_refs = [_]struct { ref: []const f32, got: []const f32, w: u32, init: []const f32 }{
                        .{ .ref = qr_ref.floats(), .got = qr_wy.floats(), .w = q_w_dim, .init = qr_init },
                        .{ .ref = kr_ref.floats(), .got = kr_wy.floats(), .w = k_w_dim, .init = kr_init },
                        .{ .ref = vr_ref.floats(), .got = vr_wy.floats(), .w = v_w_dim, .init = vr_init },
                    };
                    for (ring_refs) |rr| {
                        var touched = try env.a().alloc(bool, ring_cap);
                        @memset(touched, false);
                        for (0..tail_n) |t| {
                            const row = rows - tail_n + @as(u32, @intCast(t));
                            const slot = (pos + row) % ring_cap;
                            touched[slot] = true;
                        }
                        for (0..ring_cap) |slot| {
                            const lo = slot * rr.w;
                            const hi = lo + rr.w;
                            if (touched[slot]) {
                                try testing.expectEqualSlices(f32, rr.ref[lo..hi], rr.got[lo..hi]);
                            } else {
                                try testing.expectEqualSlices(f32, rr.init[lo..hi], rr.got[lo..hi]);
                            }
                        }
                    }
                }

                var max_out: f64 = 0.0;
                for (0..rows) |r| for (0..o_w_dim) |c| {
                    const rv = arena_ref.floats()[r * row_w + out_off + c];
                    const wv = arena_wy.floats()[r * row_w + out_off + c];
                    try testing.expect(std.math.isFinite(wv));
                    max_out = @max(max_out, @abs(@as(f64, rv) - @as(f64, wv)));
                };
                var max_st: f64 = 0.0;
                for (st_ref.floats(), st_wy.floats()) |rv, wv| {
                    try testing.expect(std.math.isFinite(wv));
                    max_st = @max(max_st, @abs(@as(f64, rv) - @as(f64, wv)));
                }
                worst_out = @max(worst_out, max_out);
                worst_st = @max(worst_st, max_st);
                if (max_out > 1.5e-2 or max_st > 5e-4) {
                    std.debug.print("gdp wy8 rows={d} pos={d} lb={d}: max_out={e:.4} max_st={e:.4}\n", .{ rows, pos, decay_lb, max_out, max_st });
                    var shown: usize = 0;
                    for (0..rows) |r| for (0..o_w_dim) |c| {
                        const rv = arena_ref.floats()[r * row_w + out_off + c];
                        const wv = arena_wy.floats()[r * row_w + out_off + c];
                        if (@abs(@as(f64, rv) - @as(f64, wv)) > 1.5e-2 and shown < 3) {
                            std.debug.print("  r={d} c={d}: ref={e:.6} wy={e:.6}\n", .{ r, c, rv, wv });
                            shown += 1;
                        }
                    };
                    return error.TestExpectedApproxEq;
                }
            }
        }
    }
    std.debug.print("gdp wy8 bf16 conv_tmp v_dim=32: max_out={e:.4} max_st={e:.4}\n", .{ worst_out, worst_st });

    // v_dim=64 + state_hist != null (full-ring rewindable)
    {
        const v_dim64: u32 = 64;
        const v_w_dim64 = v_heads * v_dim64 * hh;
        const o_w_dim64 = v_heads * v_dim64;
        const total_c64 = q_w_dim + k_w_dim + v_w_dim64;
        const rows: u32 = 17;
        const pos: u32 = 2;
        const decay_lb: f32 = -0.5;
        const v_cw64 = try env.randW(v_w_dim64 * taps, 0.2, 2, 0);
        const norm_w64 = try env.randW(o_w_dim64, 0.5, 2, 0);
        var scratch64 = (try nemo_gdp_prefill.Scratch.init(env.ctx, rows, total_c64)).?;
        defer scratch64.deinit();
        try scratch64.resident(env.ctx);

        const row_w = q_w_dim + k_w_dim + v_w_dim64 + v_heads * hh + v_heads + o_w_dim64 + o_w_dim64;
        const arena_ref = try env.alloc(@as(usize, rows) * row_w);
        const arena_wy = try env.alloc(@as(usize, rows) * row_w);
        const q_off: u32 = 0;
        const k_off: u32 = q_w_dim;
        const v_off: u32 = k_off + k_w_dim;
        const beta_off: u32 = v_off + v_w_dim64;
        const decay_off: u32 = beta_off + v_heads * hh;
        const gate_off: u32 = decay_off + v_heads;
        const out_off: u32 = gate_off + o_w_dim64;
        for (0..rows) |r| {
            const base = r * row_w;
            env.fill(arena_ref.floats()[base .. base + total_c64 + v_heads * hh], 0.3);
            for (0..v_heads) |vh| arena_ref.floats()[base + decay_off + vh] = env.r.random().floatNorm(f32);
            env.fill(arena_ref.floats()[base + gate_off .. base + out_off], 0.5);
            @memset(arena_ref.floats()[base + out_off .. base + row_w], 0.0);
        }
        @memcpy(arena_wy.floats(), arena_ref.floats());

        const state_len = @as(usize, v_heads) * v_dim64 * k_dim;
        const st_ref = try env.alloc(state_len);
        const st_wy = try env.alloc(state_len);
        const st_hist = try env.alloc(@as(usize, rows) * state_len);
        env.fill(st_ref.floats(), 0.1);
        @memcpy(st_wy.floats(), st_ref.floats());
        @memset(st_hist.floats(), -999.0);

        const qr_ref = try env.alloc(ring_cap * q_w_dim);
        const kr_ref = try env.alloc(ring_cap * k_w_dim);
        const vr_ref = try env.alloc(ring_cap * v_w_dim64);
        const qr_wy = try env.alloc(ring_cap * q_w_dim);
        const kr_wy = try env.alloc(ring_cap * k_w_dim);
        const vr_wy = try env.alloc(ring_cap * v_w_dim64);
        env.fill(qr_ref.floats(), 0.2);
        env.fill(kr_ref.floats(), 0.2);
        env.fill(vr_ref.floats(), 0.2);
        @memcpy(qr_wy.floats(), qr_ref.floats());
        @memcpy(kr_wy.floats(), kr_ref.floats());
        @memcpy(vr_wy.floats(), vr_ref.floats());

        const conv_p: gpu.NemoParams = .{
            .addr0 = 0,
            .addr1 = 0,
            .addr2 = 0,
            .addr3 = (@as(u64, ring_cap) << 32) | @as(u64, ring_cap),
            .addr4 = ring_cap,
            .rows = rows,
            .row0 = 0,
            .pos = pos,
            .n = q_w_dim,
            .m = k_w_dim,
            .dim = v_w_dim64,
            .k = taps,
            .x_off = q_off,
            .x_stride = row_w,
            .y_off = k_off,
            .y_stride = row_w,
            .z_off = v_off,
            .z_stride = row_w,
            .flags = 2 | (2 << 2) | (2 << 4),
        };
        try env.run("mk_nemo_gdp_conv3_silu", &.{ arena_ref, qr_ref, kr_ref, vr_ref, q_cw.buf, k_cw.buf, v_cw64.buf }, &conv_p, total_c64, @min(total_c64, 256));
        const pack = struct {
            fn f(off: u32, stride: u32) u64 {
                return (@as(u64, stride) << 32) | @as(u64, off);
            }
        }.f;
        const step_p: gpu.NemoParams = .{
            .addr0 = 0,
            .addr1 = 0,
            .addr2 = 0,
            .addr3 = pack(beta_off, row_w),
            .addr4 = pack(decay_off, row_w),
            .addr5 = pack(gate_off, row_w),
            .rows = rows,
            .row0 = 0,
            .heads = k_heads,
            .kv_heads = v_heads,
            .dim = k_dim,
            .v_dim = v_dim64,
            .k = hh,
            .x_off = q_off,
            .x_stride = row_w,
            .y_off = k_off,
            .y_stride = row_w,
            .z_off = v_off,
            .z_stride = row_w,
            .w_off = out_off,
            .w_stride = row_w,
            .flags = 0 | (0 << 2) | (2 << 4),
            .eps = 1e-6,
            .scale = 1e-5,
            .aux0 = decay_lb,
        };
        try env.run("mk_nemo_gdp_step", &.{ arena_ref, st_ref, a_log.buf, dt_bias.buf, norm_w64.buf }, &step_p, @as(usize, v_heads) * v_dim64 * 8, v_dim64 * 8);

        const op64: @FieldType(ir.Op, "gdp_recurrence") = .{
            .q = .{ .state = 0, .col = q_off, .width = q_w_dim },
            .k = .{ .state = 0, .col = k_off, .width = k_w_dim },
            .v = .{ .state = 0, .col = v_off, .width = v_w_dim64 },
            .beta = .{ .state = 0, .col = beta_off, .width = v_heads * hh },
            .decay = .{ .state = 0, .col = decay_off, .width = v_heads },
            .gate = .{ .state = 0, .col = gate_off, .width = o_w_dim64 },
            .out = .{ .state = 0, .col = out_off, .width = o_w_dim64 },
            .state = 1,
            .q_conv_ring = 2,
            .k_conv_ring = 3,
            .v_conv_ring = 4,
            .q_conv_w = 0,
            .k_conv_w = 1,
            .v_conv_w = 2,
            .a_log = 3,
            .dt_bias = 4,
            .norm_weight = 5,
            .k_heads = k_heads,
            .v_heads = v_heads,
            .k_head_dim = k_dim,
            .v_head_dim = v_dim64,
            .num_householder = hh,
            .conv_taps = taps,
            .eps = 1e-6,
            .norm_eps = 1e-5,
            .decay_lb = decay_lb,
        };
        try scratch64.dispatchPrefill(.{
            .ctx = env.ctx,
            .arena = arena_wy,
            .state = st_wy,
            .state_hist = st_hist,
            .q_ring = .{ .buf = qr_wy, .cap = ring_cap },
            .k_ring = .{ .buf = kr_wy, .cap = ring_cap },
            .v_ring = .{ .buf = vr_wy, .cap = ring_cap },
            .q_w = .{ .buf = q_cw.buf, .off = 0, .dt = 2 },
            .k_w = .{ .buf = k_cw.buf, .off = 0, .dt = 2 },
            .v_w = .{ .buf = v_cw64.buf, .off = 0, .dt = 2 },
            .a_log = .{ .buf = a_log.buf, .off = 0, .dt = 0 },
            .dt_bias = .{ .buf = dt_bias.buf, .off = 0, .dt = 0 },
            .norm_w = .{ .buf = norm_w64.buf, .off = 0, .dt = 2 },
            .q = .{ .off = q_off, .stride = row_w },
            .k = .{ .off = k_off, .stride = row_w },
            .v = .{ .off = v_off, .stride = row_w },
            .beta = .{ .off = beta_off, .stride = row_w },
            .decay = .{ .off = decay_off, .stride = row_w },
            .gate = .{ .off = gate_off, .stride = row_w },
            .out = .{ .off = out_off, .stride = row_w },
            .op = op64,
            .pos = pos,
            .row0 = 0,
            .rows = rows,
        });
        try env.ctx.finish();

        // Full-ring equality when state_hist != null.
        try testing.expectEqualSlices(f32, qr_ref.floats(), qr_wy.floats());
        try testing.expectEqualSlices(f32, kr_ref.floats(), kr_wy.floats());
        try testing.expectEqualSlices(f32, vr_ref.floats(), vr_wy.floats());
        // Only snapshots 0..rows-2 are written (slot rows-1 stays untouched sentinel -999.0).
        const snap_end = (rows - 1) * state_len;
        for (st_hist.floats()[0..snap_end]) |sv| try testing.expect(std.math.isFinite(sv) and sv != -999.0);
        for (st_hist.floats()[snap_end .. rows * state_len]) |sv| try testing.expectEqual(@as(f32, -999.0), sv);

        var max_out64: f64 = 0.0;
        for (0..rows) |r| for (0..o_w_dim64) |c| {
            const rv = arena_ref.floats()[r * row_w + out_off + c];
            const wv = arena_wy.floats()[r * row_w + out_off + c];
            try testing.expect(std.math.isFinite(wv));
            max_out64 = @max(max_out64, @abs(@as(f64, rv) - @as(f64, wv)));
        };
        var max_st64: f64 = 0.0;
        for (st_ref.floats(), st_wy.floats()) |rv, wv| {
            try testing.expect(std.math.isFinite(wv));
            max_st64 = @max(max_st64, @abs(@as(f64, rv) - @as(f64, wv)));
        }
        std.debug.print("gdp wy8 bf16 conv_tmp v_dim=64 hist=true: max_out={e:.4} max_st={e:.4}\n", .{ max_out64, max_st64 });
        try testing.expect(max_out64 <= 1.5e-2 and max_st64 <= 5e-4);
    }
}

fn f32ToBf16Bits(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(mkBf16(v))) >> 16);
}

fn scoreToBf16Bits(v: f32) u16 {
    if (!std.math.isFinite(v)) return 0xFF7F;
    const b = f32ToBf16Bits(v);
    if (b == 0x8000) return 0x0000;
    if (b == 0x7F80) return 0x7F7F;
    if (b == 0xFF80) return 0xFF7F;
    return b;
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bf16AscKey(b: u16) u32 {
    if ((b & 0x7F80) == 0x7F80 and (b & 0x007F) != 0) return 0x0000;
    const x: u16 = if (b == 0x8000) 0x0000 else b;
    return if ((x & 0x8000) != 0) @as(u32, (~x) & 0xFFFF) else @as(u32, x | 0x8000);
}

fn cpuTopk16Ref(a: std.mem.Allocator, scores: []const u16, valid_len: usize, topk: usize, out: []u32) !void {
    if (valid_len <= topk) {
        for (0..topk) |i| out[i] = if (i < valid_len) @intCast(i) else 0;
        return;
    }
    var hist_hi: [256]u32 = @splat(0);
    for (0..valid_len) |i| hist_hi[bf16AscKey(scores[i]) >> 8] += 1;
    var greater: u32 = 0;
    var thr_hi: u32 = 0;
    var h: i32 = 255;
    while (h >= 0) : (h -= 1) {
        const c = hist_hi[@intCast(h)];
        if (greater + c >= topk) {
            thr_hi = @intCast(h);
            break;
        }
        greater += c;
    }
    var hist_lo: [256]u32 = @splat(0);
    for (0..valid_len) |i| {
        const k = bf16AscKey(scores[i]);
        if ((k >> 8) == thr_hi) hist_lo[k & 0xFF] += 1;
    }
    var thr_lo: u32 = 0;
    var l: i32 = 255;
    while (l >= 0) : (l -= 1) {
        const c = hist_lo[@intCast(l)];
        if (greater + c >= topk) {
            thr_lo = @intCast(l);
            break;
        }
        greater += c;
    }
    const thr_key = (thr_hi << 8) | thr_lo;
    var pg: usize = 0;
    var pt: usize = greater;
    _ = a;
    for (0..valid_len) |i| {
        const k = bf16AscKey(scores[i]);
        if (k > thr_key) {
            if (pg < topk) {
                out[pg] = @intCast(i);
                pg += 1;
            }
        } else if (k == thr_key) {
            if (pt < topk) {
                out[pt] = @intCast(i);
                pt += 1;
            }
        }
    }
}

test "nemo wave2 BF16 append and score_nax vs score_h4_d128_bf16 vs CPU FP64" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x52A_5C07);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    const has_mpp = gpu.hasMpp(env.ctx);

    const ihs: u32 = 4;
    const idim: u32 = 128;
    const kv_dim: u32 = 256;
    const iq_w: u32 = ihs * idim;
    const scale: f32 = 1.0 / (@sqrt(@as(f32, @floatFromInt(idim))) * @sqrt(@as(f32, @floatFromInt(ihs))));

    const cases = [_]struct { rows: u32, kv_len: u32 }{
        .{ .rows = 1, .kv_len = 17 },
        .{ .rows = 8, .kv_len = 17 },
        .{ .rows = 17, .kv_len = 67 },
        .{ .rows = 67, .kv_len = 130 },
    };
    for (cases) |tc| {
        const pos = tc.kv_len - tc.rows;
        const row_stride = iq_w + ihs + kv_dim * 2 + idim;
        const arena = try env.alloc(@as(usize, tc.rows) * row_stride + 16);
        const kc = try env.track(try env.ctx.allocBytes(@as(usize, tc.kv_len) * kv_dim * 2));
        const vc = try env.track(try env.ctx.allocBytes(@as(usize, tc.kv_len) * kv_dim * 2));
        const ikc = try env.track(try env.ctx.allocBytes(@as(usize, tc.kv_len) * idim * 2));
        const sc_msl3 = try env.track(try env.ctx.allocBytes(@as(usize, tc.rows) * tc.kv_len * 2));
        const sc_nax = try env.track(try env.ctx.allocBytes(@as(usize, tc.rows) * tc.kv_len * 2));

        // Populate non-symmetric random data across all 128 dims (plus NaN & -0.0 cases).
        const f = arena.floats();
        for (0..tc.rows) |r| {
            const base = r * row_stride;
            for (0..iq_w) |c| {
                const bias = @as(f32, @floatFromInt((c * 13 + r * 7) % 19)) * 0.03 - 0.27;
                f[base + c] = env.r.random().floatNorm(f32) * 0.35 + bias;
            }
            for (0..ihs) |h| f[base + iq_w + h] = (env.r.random().float(f32) * 1.4 - 0.4) * (if (h == 1) @as(f32, -0.8) else 1.0);
            for (0..kv_dim) |c| {
                f[base + iq_w + ihs + c] = env.r.random().floatNorm(f32) * 0.4;
                f[base + iq_w + ihs + kv_dim + c] = env.r.random().floatNorm(f32) * 0.4;
            }
            for (0..idim) |c| {
                const bias = @as(f32, @floatFromInt((c * 29 + r * 3) % 23)) * 0.025 - 0.25;
                f[base + iq_w + ihs + kv_dim * 2 + c] = env.r.random().floatNorm(f32) * 0.4 + bias;
            }
        }
        // Pre-fill prefix KV cache rows (0..pos) with BF16 values.
        const kc_u16 = kc.structs(u16);
        const vc_u16 = vc.structs(u16);
        const ikc_u16 = ikc.structs(u16);
        for (0..pos) |kp| {
            for (0..kv_dim) |c| {
                kc_u16[kp * kv_dim + c] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 0.4);
                vc_u16[kp * kv_dim + c] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 0.4);
            }
            for (0..idim) |c| {
                const bias = @as(f32, @floatFromInt((c * 17 + kp * 11) % 29)) * 0.02 - 0.28;
                ikc_u16[kp * idim + c] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 0.4 + bias);
            }
        }
        // Inject NaN key row and -0.0 query/weight row to verify guard rails.
        if (pos >= 3) {
            for (0..idim) |c| ikc_u16[2 * idim + c] = 0x7FC0;
        }
        if (tc.rows >= 8) {
            for (0..ihs) |h| f[1 * row_stride + iq_w + h] = -0.0;
        }
        if (tc.rows >= 17) {
            f[5 * row_stride + iq_w + 2] = std.math.nan(f32);
        }

        const app_p: gpu.NemoParams = .{
            .rows = tc.rows,
            .row0 = 0,
            .pos = pos,
            .n = kv_dim,
            .m = idim,
            .x_off = iq_w + ihs,
            .x_stride = row_stride,
            .y_off = iq_w + ihs + kv_dim,
            .y_stride = row_stride,
            .z_off = iq_w + ihs + kv_dim * 2,
            .z_stride = row_stride,
        };
        const app_grid = @as(usize, tc.rows) * @max(kv_dim, idim);
        try env.run("mk_nemo_dsa_append_bf16", &.{ arena, kc, vc, ikc }, &app_p, app_grid, @min(app_grid, 256));

        // Verify appended BF16 bits exactly match IEEE RNE conversion.
        for (0..tc.rows) |r| {
            const dst_row = pos + r;
            const src = r * row_stride;
            for (0..kv_dim) |c| {
                try testing.expectEqual(f32ToBf16Bits(f[src + iq_w + ihs + c]), kc_u16[dst_row * kv_dim + c]);
                try testing.expectEqual(f32ToBf16Bits(f[src + iq_w + ihs + kv_dim + c]), vc_u16[dst_row * kv_dim + c]);
            }
            for (0..idim) |c| {
                try testing.expectEqual(f32ToBf16Bits(f[src + iq_w + ihs + kv_dim * 2 + c]), ikc_u16[dst_row * idim + c]);
            }
        }

        const sc_p: gpu.NemoParams = .{
            .rows = tc.rows,
            .row0 = 0,
            .pos = pos,
            .n = tc.kv_len,
            .idx_heads = ihs,
            .dim = idim,
            .capacity = tc.kv_len,
            .x_off = 0,
            .x_stride = row_stride,
            .y_off = iq_w,
            .y_stride = row_stride,
            .scale = scale,
        };
        const msl3_grid = @as(usize, (tc.kv_len + 15) / 16) * 32;
        try env.run("mk_nemo_dsa_score_h4_d128_bf16", &.{ arena, ikc, sc_msl3 }, &sc_p, msl3_grid, @min(msl3_grid, 128));
        if (has_mpp) {
            const m_tiles: usize = (@as(usize, tc.rows) + 63) / 64;
            const n_tiles: usize = (@as(usize, tc.kv_len) + 63) / 64;
            try env.run("mk_nemo_dsa_score_nax", &.{ arena, ikc, sc_nax }, &sc_p, m_tiles * n_tiles * 128, 128);
        }

        const msl3_out = sc_msl3.structs(u16);
        const nax_out = sc_nax.structs(u16);
        for (0..tc.rows) |r| {
            const q_pos = pos + r;
            const base = r * row_stride;
            for (0..tc.kv_len) |kp| {
                const idx = r * tc.kv_len + kp;
                if (kp > q_pos) {
                    try testing.expectEqual(@as(u16, 0xFF7F), msl3_out[idx]);
                    if (has_mpp) try testing.expectEqual(@as(u16, 0xFF7F), nax_out[idx]);
                    continue;
                }
                var sum64: f64 = 0.0;
                var bad = false;
                for (0..ihs) |h| {
                    var dd: f64 = 0.0;
                    for (0..idim) |d| {
                        const qv_bf = @as(f64, mkBf16(f[base + h * idim + d]));
                        const kv_bf = @as(f64, bf16BitsToF32(ikc_u16[kp * idim + d]));
                        dd += qv_bf * kv_bf;
                    }
                    const wv = @as(f64, f[base + iq_w + h]);
                    if (!std.math.isFinite(dd) or !std.math.isFinite(wv)) {
                        bad = true;
                        break;
                    }
                    sum64 += @max(dd, 0.0) * (wv * scale);
                }
                if (bad) {
                    try testing.expectEqual(@as(u16, 0xFF7F), msl3_out[idx]);
                    if (has_mpp) try testing.expectEqual(@as(u16, 0xFF7F), nax_out[idx]);
                    continue;
                }
                const exp_b = scoreToBf16Bits(@floatCast(sum64));
                const exp_f = bf16BitsToF32(exp_b);
                const got3_b = msl3_out[idx];
                try testing.expect(got3_b != 0x8000);
                const got3_f = bf16BitsToF32(got3_b);
                if (@abs(@as(f64, exp_f) - @as(f64, got3_f)) > 0.06 * (1.0 + @abs(@as(f64, exp_f)))) {
                    std.debug.print("score_msl3 rows={d} kv={d} r={d} kp={d}: exp={d} got={d}\n", .{ tc.rows, tc.kv_len, r, kp, exp_f, got3_f });
                    return error.TestExpectedApproxEq;
                }
                if (has_mpp) {
                    const gotn_b = nax_out[idx];
                    try testing.expect(gotn_b != 0x8000);
                    const gotn_f = bf16BitsToF32(gotn_b);
                    if (@abs(@as(f64, exp_f) - @as(f64, gotn_f)) > 0.06 * (1.0 + @abs(@as(f64, exp_f)))) {
                        std.debug.print("score_nax rows={d} kv={d} r={d} kp={d}: exp={d} got={d} (msl3={d})\n", .{ tc.rows, tc.kv_len, r, kp, exp_f, gotn_f, got3_f });
                        return error.TestExpectedApproxEq;
                    }
                    // Verify score_nax matches score_msl3 within 1 BF16 ULP or tiny tolerance (f16/bf16 rounding on q).
                    if (@abs(@as(f64, got3_f) - @as(f64, gotn_f)) > 0.06 * (1.0 + @abs(@as(f64, got3_f)))) {
                        std.debug.print("score_nax vs msl3 mismatch rows={d} kv={d} r={d} kp={d}: msl3={d} nax={d}\n", .{ tc.rows, tc.kv_len, r, kp, got3_f, gotn_f });
                        return error.TestExpectedApproxEq;
                    }
                }
            }
        }
        // Explicitly assert -0.0 query weights produced +0x0000 (never 0x8000).
        if (tc.rows >= 8) {
            try testing.expectEqual(@as(u16, 0x0000), msl3_out[1 * tc.kv_len + 0]);
            if (has_mpp) try testing.expectEqual(@as(u16, 0x0000), nax_out[1 * tc.kv_len + 0]);
        }
    }
}

test "nemo wave2 topk_16bit and multi-block 1M topk_rp bit-exact parity" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x52A_709B);
    defer env.deinit();

    // Part A: single-block topk_16bit across dense, sparse, ties, NaN, -0.0/+0.0.
    const rows: u32 = 4;
    const cap: u32 = 256;
    const topk: u32 = 32;
    const sc_buf = try env.track(try env.ctx.allocBytes(@as(usize, rows) * cap * 2));
    const sel_buf = try env.alloc(@as(usize, rows) * topk);
    const sc = sc_buf.structs(u16);
    // Row 0: valid_len <= topk (row0=0, pos=19 -> vl=20 <= 32)
    // Row 1: tie band + NaN (0x7FC0) + -0.0 (0x8000) vs +0.0 (0x0000)
    // Row 2: negative values with tie band
    // Row 3: random scores with duplicates
    for (0..cap) |i| {
        sc[0 * cap + i] = f32ToBf16Bits(env.r.random().floatNorm(f32));
        sc[1 * cap + i] = 0x3F80; // +1.0 tie band
        sc[2 * cap + i] = f32ToBf16Bits(-@as(f32, @floatFromInt(i % 7)) - 1.0);
        sc[3 * cap + i] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 3.0);
    }
    // Row 1: put NaN early, +0.0/-0.0 mix, and a few > 1.0 values.
    sc[1 * cap + 0] = 0x7FC0; // NaN MUST sort lowest!
    sc[1 * cap + 1] = 0x7FC1; // NaN payload
    sc[1 * cap + 2] = 0x8000; // -0.0
    sc[1 * cap + 3] = 0x0000; // +0.0
    sc[1 * cap + 10] = 0x4000; // +2.0
    sc[1 * cap + 50] = 0x4000; // +2.0
    sc[1 * cap + 100] = 0x4040; // +3.0

    // Test row 0 dense (pos=19, rows=1 -> valid_len=20 <= 32).
    const tk_dense: gpu.NemoParams = .{ .rows = 1, .row0 = 0, .pos = 19, .n = cap, .topk = topk, .capacity = cap };
    try env.run("mk_nemo_dsa_topk_16bit", &.{ sc_buf, sel_buf }, &tk_dense, 512, 512);
    const exp_dense = try env.a().alloc(u32, topk);
    try cpuTopk16Ref(env.a(), sc[0..cap], 20, topk, exp_dense);
    try testing.expectEqualSlices(u32, exp_dense, sel_buf.structs(u32)[0..topk]);

    // Test rows 0..3 sparse (pos=199 -> valid_len=200..203 > 32).
    const tk_sp: gpu.NemoParams = .{ .rows = rows, .row0 = 0, .pos = 199, .n = cap, .topk = topk, .capacity = cap };
    try env.run("mk_nemo_dsa_topk_16bit", &.{ sc_buf, sel_buf }, &tk_sp, rows * 512, 512);
    const exp_row = try env.a().alloc(u32, topk);
    for (0..rows) |r| {
        const vl: usize = 199 + r + 1;
        try cpuTopk16Ref(env.a(), sc[r * cap ..][0..cap], vl, topk, exp_row);
        try testing.expectEqualSlices(u32, exp_row, sel_buf.structs(u32)[r * topk ..][0..topk]);
    }
    // NaN indices (0, 1) must NOT appear in row 1 top-32; strictly-greater (10, 50, 100) emitted lowest-index-first.
    const r1 = sel_buf.structs(u32)[topk .. 2 * topk];
    try testing.expectEqual(@as(u32, 10), r1[0]);
    try testing.expectEqual(@as(u32, 50), r1[1]);
    try testing.expectEqual(@as(u32, 100), r1[2]);
    for (r1) |id| try testing.expect(id != 0 and id != 1);

    // Explicitly verify -0.0 and +0.0 tie identically (lowest-index-first) when they cross topk.
    const z_buf = try env.track(try env.ctx.allocBytes(64 * 2));
    const z_sel = try env.alloc(16);
    const z_sc = z_buf.structs(u16);
    for (0..64) |i| z_sc[i] = if (i % 2 == 0) 0x8000 else 0x0000;
    z_sc[0] = 0x7FC0; // NaN sorts below both -0.0 and +0.0!
    const tk_z: gpu.NemoParams = .{ .rows = 1, .row0 = 0, .pos = 63, .n = 64, .topk = 16, .capacity = 64 };
    try env.run("mk_nemo_dsa_topk_16bit", &.{ z_buf, z_sel }, &tk_z, 512, 512);
    for (0..16) |i| try testing.expectEqual(@as(u32, @intCast(i + 1)), z_sel.structs(u32)[i]);

    // Part B: multi-block 1M rp_* with valid_len = 70000 > rp_min_kv_len (65536), topk = 2048.
    const rp_len: u32 = 70000;
    const rp_topk: u32 = 2048;
    const nb: u32 = @min(nemo_dsa_prefill.rp_max_nb, (rp_len + 16383) / 16384);
    const rp_sc_buf = try env.track(try env.ctx.allocBytes(@as(usize, rp_len) * 2));
    const rp_sel_1 = try env.alloc(rp_topk);
    const rp_sel_rp = try env.alloc(rp_topk);
    const rp_scratch = try env.alloc(nemo_dsa_prefill.rp_scratch_words);
    const rp_sc = rp_sc_buf.structs(u16);
    for (0..rp_len) |i| {
        rp_sc[i] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 2.0);
    }
    // Inject NaN band, -0.0/+0.0 band, and a deliberate tie band right at the topk threshold.
    for (0..100) |i| rp_sc[i] = 0x7FC0;
    for (1000..1500) |i| rp_sc[i] = if (i % 2 == 0) 0x8000 else 0x0000;
    for (0..500) |i| rp_sc[2000 + i * 100] = 0x4200; // +32.0
    for (0..2500) |i| rp_sc[300 + i * 23] = 0x4180; // +16.0 tie band straddling topk=2048

    const tk1_p: gpu.NemoParams = .{ .rows = 1, .row0 = 0, .pos = rp_len - 1, .n = rp_len, .topk = rp_topk, .capacity = rp_len };
    try env.run("mk_nemo_dsa_topk_16bit", &.{ rp_sc_buf, rp_sel_1 }, &tk1_p, 512, 512);

    const rp_p: gpu.NemoParams = .{ .rows = 1, .row0 = 0, .pos = rp_len - 1, .n = rp_len, .m = nb, .topk = rp_topk, .capacity = rp_len };
    const rp_grid = @as(usize, nb) * nemo_dsa_prefill.rp_threads;
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_clear", &.{rp_scratch}, &rp_p, nemo_dsa_prefill.rp_threads, nemo_dsa_prefill.rp_threads);
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_hist_hi", &.{ rp_sc_buf, rp_scratch }, &rp_p, rp_grid, nemo_dsa_prefill.rp_threads);
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_reduce_hi", &.{rp_scratch}, &rp_p, nemo_dsa_prefill.rp_threads, nemo_dsa_prefill.rp_threads);
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_hist_lo", &.{ rp_sc_buf, rp_scratch }, &rp_p, rp_grid, nemo_dsa_prefill.rp_threads);
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_reduce_lo", &.{rp_scratch}, &rp_p, nemo_dsa_prefill.rp_threads, nemo_dsa_prefill.rp_threads);
    try gpu.dispatch(env.ctx, "mk_nemo_dsa_topk_rp_count", &.{ rp_sc_buf, rp_scratch }, &rp_p, rp_grid, nemo_dsa_prefill.rp_threads);
    try env.run("mk_nemo_dsa_topk_rp_emit", &.{ rp_sc_buf, rp_sel_rp, rp_scratch }, &rp_p, rp_grid, nemo_dsa_prefill.rp_threads);

    const exp_rp = try env.a().alloc(u32, rp_topk);
    try cpuTopk16Ref(env.a(), rp_sc[0..rp_len], rp_len, rp_topk, exp_rp);
    try testing.expectEqualSlices(u32, exp_rp, rp_sel_1.structs(u32)[0..rp_topk]);
    try testing.expectEqualSlices(u32, exp_rp, rp_sel_rp.structs(u32)[0..rp_topk]);
}

test "nemo wave2 sparse_mqa_nax hi+lo PV vs sparse_mqa_bf16_d256 vs CPU FP64" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x52A_40A1);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    const has_mpp = gpu.hasMpp(env.ctx);

    const heads: u32 = 32;
    const kv_heads: u32 = 1;
    const dim: u32 = 256;
    const q_w: u32 = heads * dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const partials = try env.alloc(8 * heads * 32 * (dim + 2));

    const cases = [_]struct { rows: u32, pos: u32, topk: u32, flags: u32, inject_bad: bool }{
        .{ .rows = 4, .pos = 15, .topk = 64, .flags = 0, .inject_bad = false }, // dense eff_len=16..19
        .{ .rows = 4, .pos = 33, .topk = 64, .flags = 0, .inject_bad = false }, // dense eff_len=34..37
        .{ .rows = 4, .pos = 60, .topk = 64, .flags = 0, .inject_bad = false }, // dense eff_len=61..64
        .{ .rows = 4, .pos = 80, .topk = 32, .flags = 1, .inject_bad = false }, // sparse topk=32
        .{ .rows = 4, .pos = 80, .topk = 48, .flags = 1, .inject_bad = true }, // sparse topk=48 + NaN/out-of-bounds guards
        .{ .rows = 4, .pos = 96, .topk = 64, .flags = 1, .inject_bad = false }, // sparse topk=64
    };

    for (cases) |tc| {
        const kv_len = tc.pos + tc.rows;
        const row_stride = q_w + q_w;
        const arena = try env.alloc(@as(usize, tc.rows) * row_stride + 16);
        const arena_nax = try env.alloc(@as(usize, tc.rows) * row_stride + 16);
        const kc = try env.track(try env.ctx.allocBytes(@as(usize, kv_len) * dim * 2));
        const vc = try env.track(try env.ctx.allocBytes(@as(usize, kv_len) * dim * 2));
        const sel = try env.alloc(@as(usize, tc.rows) * tc.topk);

        const f = arena.floats();
        for (0..tc.rows) |r| {
            for (0..q_w) |c| f[r * row_stride + c] = env.r.random().floatNorm(f32) * 0.5;
        }
        @memcpy(arena_nax.floats(), f);
        const kc_u16 = kc.structs(u16);
        const vc_u16 = vc.structs(u16);
        for (0..kv_len * dim) |i| {
            kc_u16[i] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 0.6);
            vc_u16[i] = f32ToBf16Bits(env.r.random().floatNorm(f32) * 0.6);
        }
        const sel_u32 = sel.structs(u32);
        for (0..tc.rows) |r| {
            const vl = tc.pos + r + 1;
            for (0..tc.topk) |j| {
                // Deterministic strided permutation inside valid_len.
                sel_u32[r * tc.topk + j] = @intCast((j * 13 + r * 7) % vl);
            }
            if (tc.inject_bad and r == 1) {
                // Inject NaN key inside selected row and out-of-range index to verify guards.
                const bad_k = sel_u32[r * tc.topk + 3];
                for (0..dim) |d| kc_u16[bad_k * dim + d] = 0x7FC0;
                sel_u32[r * tc.topk + 5] = kv_len + 10;
            }
            if (tc.inject_bad and r == 2) {
                // All-masked row: every selected index is out of valid_len -> output must be finite 0.0.
                for (0..tc.topk) |j| sel_u32[r * tc.topk + j] = kv_len + 5;
            }
        }

        // Run MSL 3 BF16 split-KV + merge (test splits=1 and splits=2).
        for ([_]u32{ 1, 2 }) |splits| {
            const q_tg: u32 = 16;
            const q_groups = (heads + q_tg - 1) / q_tg;
            const mqa_tg = @as(usize, q_tg) * 32;
            const mqa_p: gpu.NemoParams = .{
                .rows = tc.rows,
                .row0 = 0,
                .pos = tc.pos,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .topk = tc.topk,
                .k = splits,
                .x_off = 0,
                .x_stride = row_stride,
                .y_off = q_w,
                .y_stride = row_stride,
                .u_off = q_tg,
                .flags = tc.flags,
                .scale = scale,
            };
            try gpu.dispatch(env.ctx, "mk_nemo_sparse_mqa_bf16_d256", &.{ arena, kc, vc, sel, partials }, &mqa_p, @as(usize, tc.rows) * q_groups * splits * mqa_tg, mqa_tg);
            if (splits > 1) {
                const mg_p: gpu.NemoParams = .{ .rows = tc.rows, .row0 = 0, .heads = heads, .dim = dim, .k = splits, .y_off = q_w, .y_stride = row_stride };
                try gpu.dispatch(env.ctx, "mk_nemo_mqa_merge", &.{ partials, arena }, &mg_p, @as(usize, tc.rows) * heads * 32, 128);
            }
            try env.ctx.finish();

            if (has_mpp and splits == 1) {
                const nax_p: gpu.NemoParams = .{
                    .rows = tc.rows,
                    .row0 = 0,
                    .pos = tc.pos,
                    .heads = heads,
                    .kv_heads = kv_heads,
                    .dim = dim,
                    .topk = tc.topk,
                    .x_off = 0,
                    .x_stride = row_stride,
                    .y_off = q_w,
                    .y_stride = row_stride,
                    .flags = tc.flags,
                    .scale = scale,
                };
                try env.run("mk_nemo_sparse_mqa_nax", &.{ arena_nax, kc, vc, sel }, &nax_p, @as(usize, tc.rows) * (heads / 16) * 64, 64);
            }

            var max_msl3: f64 = 0.0;
            var max_nax: f64 = 0.0;
            const out3 = arena.floats();
            const outn = arena_nax.floats();
            for (0..tc.rows) |r| {
                const vl = tc.pos + r + 1;
                const use_sparse = (tc.flags & 1) != 0 and vl > tc.topk;
                const eff_len: usize = if (use_sparse) tc.topk else vl;
                for (0..heads) |h| {
                    const q_slice = f[r * row_stride + h * dim ..][0..dim];
                    var m64: f64 = -std.math.inf(f64);
                    var l64: f64 = 0.0;
                    var acc64: [256]f64 = @splat(0.0);
                    for (0..eff_len) |j| {
                        const kp: usize = if (use_sparse) sel_u32[r * tc.topk + j] else j;
                        if (kp >= vl) continue;
                        var dv: f64 = 0.0;
                        for (0..dim) |d| dv += @as(f64, q_slice[d]) * @as(f64, bf16BitsToF32(kc_u16[kp * dim + d]));
                        dv *= scale;
                        if (!std.math.isFinite(dv)) continue;
                        const mn = @max(m64, dv);
                        const alpha = if (std.math.isFinite(m64)) @exp(m64 - mn) else 0.0;
                        const pv = @exp(dv - mn);
                        l64 = l64 * alpha + pv;
                        for (0..dim) |d| acc64[d] = acc64[d] * alpha + pv * @as(f64, bf16BitsToF32(vc_u16[kp * dim + d]));
                        m64 = mn;
                    }
                    const inv_l = if (l64 > 0.0 and std.math.isFinite(l64)) 1.0 / l64 else 0.0;
                    for (0..dim) |d| {
                        const exp = acc64[d] * inv_l;
                        const g3 = out3[r * row_stride + q_w + h * dim + d];
                        try testing.expect(std.math.isFinite(g3));
                        max_msl3 = @max(max_msl3, @abs(exp - @as(f64, g3)));
                        if (tc.inject_bad and r == 2) try testing.expectEqual(@as(f32, 0.0), g3);
                        if (has_mpp and splits == 1) {
                            const gn = outn[r * row_stride + q_w + h * dim + d];
                            try testing.expect(std.math.isFinite(gn));
                            max_nax = @max(max_nax, @abs(exp - @as(f64, gn)));
                            if (tc.inject_bad and r == 2) try testing.expectEqual(@as(f32, 0.0), gn);
                        }
                    }
                }
            }
            if (max_msl3 > 2e-3 or (has_mpp and splits == 1 and max_nax > 2e-3)) {
                std.debug.print("sparse_mqa pos={d} topk={d} flags={d} splits={d}: max_msl3={e:.4} max_nax={e:.4}\n", .{ tc.pos, tc.topk, tc.flags, splits, max_msl3, max_nax });
                return error.TestExpectedApproxEq;
            }
        }
    }
}

extern "c" fn mkdtemp([*:0]u8) ?[*:0]u8;
extern "c" fn rmdir([*:0]const u8) c_int;
extern "c" fn unlink([*:0]const u8) c_int;

test "nemo wave2 BF16 cache sizing, growable copy, and kv_cartridge guard" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();

    const heads: u32 = 16;
    const kv_heads: u32 = 1;
    const dim: u32 = 256;
    const q_w: u32 = heads * dim;
    const ihs: u32 = 4;
    const idim: u32 = 128;
    const vocab: u32 = 16;
    const hidden: u32 = q_w;

    var p_arena = std.heap.ArenaAllocator.init(gpa);
    defer p_arena.deinit();
    const pa = p_arena.allocator();

    const states = try pa.dupe(ir.State, &.{
        .{ .name = "tokens", .kind = .tokens, .width = 1 },
        .{ .name = "pos", .kind = .position, .width = 1 },
        .{ .name = "x", .kind = .scratch, .width = hidden },
        .{ .name = "k", .kind = .scratch, .width = dim },
        .{ .name = "v", .kind = .scratch, .width = dim },
        .{ .name = "iq", .kind = .scratch, .width = ihs * idim },
        .{ .name = "ik", .kind = .scratch, .width = idim },
        .{ .name = "iw", .kind = .scratch, .width = ihs },
        .{ .name = "out", .kind = .scratch, .width = hidden },
        .{ .name = "logits", .kind = .scratch, .width = vocab },
        .{ .name = "next", .kind = .scratch, .width = 1 },
        .{ .name = "k_cache", .kind = .sequence, .width = dim },
        .{ .name = "v_cache", .kind = .sequence, .width = dim },
        .{ .name = "idx_k_cache", .kind = .sequence, .width = idim },
        .{ .name = "other_seq", .kind = .sequence, .width = 16 },
    });
    const w_defs = try pa.dupe(ir.Weight, &.{
        .{ .name = "emb", .shape = &.{ vocab, hidden } },
        .{ .name = "k_w", .shape = &.{ dim, hidden } },
        .{ .name = "v_w", .shape = &.{ dim, hidden } },
        .{ .name = "iq_w", .shape = &.{ ihs * idim, hidden } },
        .{ .name = "ik_w", .shape = &.{ idim, hidden } },
        .{ .name = "iw_w", .shape = &.{ ihs, hidden } },
        .{ .name = "lm_w", .shape = &.{ vocab, hidden } },
    });
    const ops = try pa.dupe(ir.Op, &.{
        .{ .embed = .{ .table = 0, .tokens = .{ .state = 0, .width = 1 }, .out = .{ .state = 2, .width = hidden } } },
        .{ .linear = .{ .w = 1, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 3, .width = dim } } },
        .{ .linear = .{ .w = 2, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 4, .width = dim } } },
        .{ .linear = .{ .w = 3, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 5, .width = ihs * idim } } },
        .{ .linear = .{ .w = 4, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 6, .width = idim } } },
        .{ .linear = .{ .w = 5, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 7, .width = ihs } } },
        .{ .dsa_sparse_mqa = .{
            .q = .{ .state = 2, .width = hidden },
            .k = .{ .state = 3, .width = dim },
            .v = .{ .state = 4, .width = dim },
            .idx_q = .{ .state = 5, .width = ihs * idim },
            .idx_k = .{ .state = 6, .width = idim },
            .idx_weights = .{ .state = 7, .width = ihs },
            .out = .{ .state = 8, .width = hidden },
            .k_cache = 11,
            .v_cache = 12,
            .idx_k_cache = 13,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .idx_heads = ihs,
            .idx_dim = idim,
            .topk = 32,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim))),
        } },
        .{ .linear = .{ .w = 6, .x = .{ .state = 8, .width = hidden }, .out = .{ .state = 9, .width = vocab } } },
        .{ .argmax = .{ .x = .{ .state = 9, .width = vocab }, .out = .{ .state = 10, .width = 1 } } },
    });
    const program: ir.Program = .{
        .arena = p_arena,
        .meta = .{ .model_type = "mistral_large5", .vocab = vocab, .eos = &.{0}, .max_context = 8192 },
        .weights = w_defs,
        .states = states,
        .tables = &.{},
        .ops = ops,
        .head_start = 7,
        .traces = &.{},
        .tokens = .{ .state = 0, .width = 1 },
        .logits = .{ .state = 9, .width = vocab },
        .next = .{ .state = 10, .width = 1 },
    };
    try program.validate();

    // Write minimal safetensors fixture with deterministic random FP32 weights.
    var tmp = "/tmp/nano-dsa-bf16-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);

    var prng = std.Random.DefaultPrng.init(0x52A_C4E);
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (w_defs, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const len_b = elems * 4;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ wd.name, wd.shape[0], wd.shape[1], data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    for (w_defs) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const buf = try a.alloc(f32, elems);
        for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
        try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
    }

    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    // Non-growable full 128-context BF16 reference engine.
    var eng_full = try exec.Engine.init(gpa, &program, ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 128);
    defer eng_full.deinit();
    try testing.expectEqual(@as(u8, 2), eng_full.cacheElemBytes(11));
    try testing.expectEqual(@as(u8, 2), eng_full.cacheElemBytes(12));
    try testing.expectEqual(@as(u8, 2), eng_full.cacheElemBytes(13));
    try testing.expectEqual(@as(u8, 4), eng_full.cacheElemBytes(14));

    // Growable BF16 engine (context=8192 > base_seq_init=4096) crossing ensureSequenceCapacity.
    var eng_grow = try exec.Engine.init(gpa, &program, ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 8192);
    defer eng_grow.deinit();
    try testing.expect(eng_grow.growable_seq);
    try testing.expectEqual(@as(u8, 2), eng_grow.cacheElemBytes(11));
    const init_k_len = eng_grow.caches[11].?.len;
    try testing.expectEqual(@as(usize, 4096) * dim * 2, init_k_len);

    var toks: [80]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 5 + 3) % vocab);
    // Prefill past topk=32 sparse boundary, force growth past 4096, then continue forward.
    var pos: usize = 0;
    while (pos < 64) : (pos += 16) {
        try eng_full.forward(toks[pos .. pos + 16], 15);
        try eng_grow.forward(toks[pos .. pos + 16], 15);
    }
    try eng_grow.ensureSequenceCapacity(4200);
    try testing.expect(eng_grow.caches[11].?.len >= @as(usize, 4200) * dim * 2);
    try testing.expectEqual(@as(u8, 2), eng_grow.cacheElemBytes(11));
    try eng_full.forward(toks[64..80], 15);
    try eng_grow.forward(toks[64..80], 15);
    try testing.expectEqualSlices(f32, try eng_full.logits(15), try eng_grow.logits(15));
    try testing.expectEqual(try eng_full.next(15), try eng_grow.next(15));
    // Verify BF16 cache bytes preserved across growth (and still 2 bytes/elem!).
    try testing.expectEqualSlices(u16, eng_full.caches[11].?.structs(u16)[0 .. 80 * dim], eng_grow.caches[11].?.structs(u16)[0 .. 80 * dim]);
    try testing.expectEqualSlices(u16, eng_full.caches[12].?.structs(u16)[0 .. 80 * dim], eng_grow.caches[12].?.structs(u16)[0 .. 80 * dim]);
    try testing.expectEqualSlices(u16, eng_full.caches[13].?.structs(u16)[0 .. 80 * idim], eng_grow.caches[13].?.structs(u16)[0 .. 80 * idim]);

    // Full NANOKV01 v2 mixed BF16+FP32 cartridge roundtrip parity.
    const ser = try kv_cartridge.serializeToBytes(&eng_full, a, .f32, "{\"test\":\"v2\"}");
    try testing.expect(std.mem.eql(u8, ser.bytes[0..8], "NANOKV01"));
    try testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, ser.bytes[8..12], .little));
    const saved_k11 = try a.dupe(u16, eng_full.caches[11].?.structs(u16)[0 .. 80 * dim]);
    const saved_k12 = try a.dupe(u16, eng_full.caches[12].?.structs(u16)[0 .. 80 * dim]);
    const saved_k13 = try a.dupe(u16, eng_full.caches[13].?.structs(u16)[0 .. 80 * idim]);
    const saved_r14 = try a.dupe(f32, eng_full.caches[14].?.floats()[0 .. 16 * idim]);
    const cont_tok: [1]u32 = .{7};
    try eng_full.forward(&cont_tok, 0);
    const ref_logits = try a.dupe(f32, try eng_full.logits(0));
    const ref_next = try eng_full.next(0);
    eng_full.reset();
    const loaded_sum = try kv_cartridge.loadFromBytes(&eng_full, a, ser.bytes);
    try testing.expectEqual(@as(u32, 80), loaded_sum.position);
    try testing.expectEqualSlices(u16, saved_k11, eng_full.caches[11].?.structs(u16)[0 .. 80 * dim]);
    try testing.expectEqualSlices(u16, saved_k12, eng_full.caches[12].?.structs(u16)[0 .. 80 * dim]);
    try testing.expectEqualSlices(u16, saved_k13, eng_full.caches[13].?.structs(u16)[0 .. 80 * idim]);
    try testing.expectEqualSlices(f32, saved_r14, eng_full.caches[14].?.floats()[0 .. 16 * idim]);
    try eng_full.forward(&cont_tok, 0);
    try testing.expectEqualSlices(f32, ref_logits, try eng_full.logits(0));
    try testing.expectEqual(ref_next, try eng_full.next(0));
}

test "nemo wave3 W8A8 INT8 NAX 32x64 and 64x64 parity vs FP64" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x53A_0808);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    if (!gpu.hasMpp(env.ctx)) return;

    const cases = [_]struct { rows: u32, m: u32, n: u32, bm: u32, tg: usize, kn: [:0]const u8, sdtype: u32, round_out: bool, sa_pad: u32 }{
        .{ .rows = 33, .m = 70, .n = 128, .bm = 32, .tg = 128, .kn = "mk_nemo_q8_a8_nax_32x64_al16", .sdtype = 2, .round_out = false, .sa_pad = 31 },
        .{ .rows = 65, .m = 130, .n = 192, .bm = 64, .tg = 256, .kn = "mk_nemo_q8_a8_nax_64x64_al16", .sdtype = 2, .round_out = true, .sa_pad = 31 },
        .{ .rows = 67, .m = 66, .n = 128, .bm = 64, .tg = 256, .kn = "mk_nemo_q8_a8_nax_64x64_al16", .sdtype = 0, .round_out = false, .sa_pad = 13 },
        .{ .rows = 35, .m = 129, .n = 128, .bm = 32, .tg = 128, .kn = "mk_nemo_q8_a8_nax_32x64_al16", .sdtype = 1, .round_out = true, .sa_pad = 29 },
        .{ .rows = 65, .m = 130, .n = 192, .bm = 64, .tg = 128, .kn = "mk_nemo_q8_a8_nax_64x64_2acc_al16", .sdtype = 2, .round_out = true, .sa_pad = 31 },
    };

    for (cases) |tc| {
        const groups = tc.n / 64;
        const sa_stride: u32 = tc.rows + tc.sa_pad;
        const x_stride = tc.n + 3;
        const y_stride = tc.m + 5;
        const x_off: usize = 3;
        const row0: u32 = 2;
        const x_vals = try env.a().alloc(f32, @as(usize, row0 + tc.rows) * x_stride + x_off);
        @memset(x_vals, -11.0);
        for (0..tc.rows) |r| for (0..tc.n) |c| {
            const val: f32 = if (r == 0)
                0.0
            else if (r == 1 and c < 64)
                (if (c % 2 == 0) 12.5 else -12.5)
            else if (r == 2 and c >= 64)
                1e-6 * @as(f32, @floatFromInt(@as(i32, @intCast(c % 17)) - 8))
            else
                env.r.random().floatNorm(f32) * 0.6;
            x_vals[x_off + (row0 + r) * x_stride + c] = val;
        };

        const w_bytes = try env.randBytes(@as(usize, tc.m) * tc.n, 0, 255);
        const wb = try env.tightBuf(0, w_bytes);
        const s_off: usize = if (tc.sdtype == 0) 0 else 2;
        const sc_raw = try env.randW(@as(usize, tc.m) * groups, 0.02, tc.sdtype, s_off);
        const bi_raw = try env.randW(@as(usize, tc.m) * groups, 0.05, tc.sdtype, s_off);

        const qa = try env.track(try env.ctx.allocBytes(@as(usize, tc.rows) * tc.n));
        const sa = try env.track(try env.ctx.allocBytes(@as(usize, groups) * sa_stride * @sizeOf(f32)));
        const ra = try env.track(try env.ctx.allocBytes(@as(usize, groups) * sa_stride * @sizeOf(i16)));
        @memset(sa.floats(), -777.0);
        @memset(ra.structs(i16), -12345);

        const y_off: usize = x_vals.len + 5;
        const arena = try env.alloc(y_off + @as(usize, row0 + tc.rows) * y_stride + 16);
        @memset(arena.floats(), -999.0);
        @memcpy(arena.floats()[0..x_vals.len], x_vals);

        const p: gpu.Params = .{
            .w = 0,
            .s = s_off,
            .b = s_off,
            .rows = tc.rows,
            .row0 = row0,
            .x = @intCast(x_off),
            .xs = x_stride,
            .y = @intCast(y_off),
            .ys = y_stride,
            .n = tc.n,
            .m = tc.m,
            .group = 64,
            .sdtype = tc.sdtype,
            .bdtype = tc.sdtype,
            .capacity = sa_stride,
            .flags = if (tc.round_out) gpu.flag_round_out else 0,
        };
        const qgrid = @as(usize, tc.rows) * groups * 32;
        try env.run("mk_nemo_a8_quant_g64", &.{ arena, qa, sa, ra }, &p, qgrid, @min(qgrid, 256));
        const m_tiles = (@as(usize, tc.rows) + tc.bm - 1) / tc.bm;
        const n_tiles = (@as(usize, tc.m) + 63) / 64;
        try env.run(tc.kn, &.{ wb, sc_raw.buf, bi_raw.buf, qa, sa, ra, arena }, &p, m_tiles * n_tiles * tc.tg, tc.tg);

        // Verify pad regions in sa/ra untouched.
        for (0..groups) |g| {
            for (tc.rows..sa_stride) |r_pad| {
                const idx = g * sa_stride + r_pad;
                try testing.expectEqual(@as(f32, -777.0), sa.floats()[idx]);
                try testing.expectEqual(@as(i16, -12345), ra.structs(i16)[idx]);
            }
        }

        // Verify Stage A output + Stage B exact FP64 dot parity.
        const qa_bytes = qa.structs(i8);
        var max_err: f64 = 0.0;
        for (0..tc.rows) |r| {
            for (0..groups) |g| {
                var amax: f32 = 0.0;
                for (0..64) |k| amax = @max(amax, @abs(x_vals[x_off + (row0 + r) * x_stride + g * 64 + k]));
                const exp_sa: f32 = if (amax > 0.0 and std.math.isFinite(amax)) amax / 127.0 else 0.0;
                const inv_s: f32 = if (amax > 0.0 and std.math.isFinite(amax)) 127.0 / amax else 0.0;
                try close(exp_sa, sa.floats()[g * sa_stride + r], 1e-6);
                var rsum: i32 = 0;
                for (0..64) |k| {
                    const xv = x_vals[x_off + (row0 + r) * x_stride + g * 64 + k];
                    const exp_q: i32 = if (amax > 0.0) @intFromFloat(std.math.clamp(@round(xv * inv_s), -127.0, 127.0)) else 0;
                    const got_q: i32 = qa_bytes[r * tc.n + g * 64 + k];
                    try testing.expect(@abs(got_q - exp_q) <= 1);
                    rsum += got_q;
                }
                try testing.expectEqual(@as(i16, @intCast(rsum)), ra.structs(i16)[g * sa_stride + r]);
            }
            for (0..tc.m) |ni| {
                var acc: f64 = 0.0;
                for (0..groups) |g| {
                    const s_a: f64 = sa.floats()[g * sa_stride + r];
                    const s_w: f64 = qv(sc_raw.vals[ni * groups + g], tc.sdtype);
                    const b_w: f64 = qv(bi_raw.vals[ni * groups + g], tc.sdtype);
                    var dot_i: i64 = 0;
                    for (0..64) |k| {
                        const qi: i64 = qa_bytes[r * tc.n + g * 64 + k];
                        const wi: i64 = w_bytes[ni * tc.n + g * 64 + k];
                        dot_i += qi * wi;
                    }
                    const ra_i: i64 = ra.structs(i16)[g * sa_stride + r];
                    acc += s_a * (@as(f64, @floatFromInt(dot_i)) * s_w + @as(f64, @floatFromInt(ra_i)) * b_w);
                }
                const exp = if (tc.round_out) mkBf16(@floatCast(acc)) else acc;
                const got = arena.floats()[y_off + (row0 + r) * y_stride + ni];
                try testing.expect(std.math.isFinite(got));
                const rel = @abs(@as(f64, got) - exp) / (1.0 + @abs(exp));
                if (rel > max_err) max_err = rel;
            }
            for (tc.m..y_stride) |pad| {
                try testing.expectEqual(@as(f32, -999.0), arena.floats()[y_off + (row0 + r) * y_stride + pad]);
            }
        }
        if (max_err > 1e-4) {
            std.debug.print("w8a8 {s} rows={d} m={d} sdt={d}: max_err={e:.4}\n", .{ tc.kn, tc.rows, tc.m, tc.sdtype, max_err });
        }
        try testing.expect(max_err <= 1e-4);
    }

    // Single-lane NaN/Inf zeroing check in mk_nemo_a8_quant_g64.
    {
        const rows: u32 = 3;
        const n: u32 = 128;
        const groups: u32 = n / 64;
        const arena = try env.alloc(@as(usize, rows) * n);
        env.fill(arena.floats(), 1.5);
        // Row 0 group 0: single NaN at lane 17; group 1: clean.
        arena.floats()[0 * n + 17] = std.math.nan(f32);
        // Row 1 group 1: single +Inf at lane 63; group 0: clean.
        arena.floats()[1 * n + 64 + 63] = std.math.inf(f32);
        // Row 2 group 0: single -Inf at lane 0.
        arena.floats()[2 * n + 0] = -std.math.inf(f32);

        const qa = try env.track(try env.ctx.allocBytes(@as(usize, rows) * n));
        const sa = try env.track(try env.ctx.allocBytes(@as(usize, groups) * rows * @sizeOf(f32)));
        const ra = try env.track(try env.ctx.allocBytes(@as(usize, groups) * rows * @sizeOf(i16)));
        @memset(qa.structs(i8), 42);
        @memset(sa.floats(), 99.0);
        @memset(ra.structs(i16), 77);
        const p: gpu.Params = .{ .rows = rows, .n = n, .xs = n, .capacity = rows, .group = 64 };
        try env.run("mk_nemo_a8_quant_g64", &.{ arena, qa, sa, ra }, &p, @as(usize, rows) * groups * 32, 128);

        const bad_cases = [_]struct { r: usize, g: usize }{
            .{ .r = 0, .g = 0 },
            .{ .r = 1, .g = 1 },
            .{ .r = 2, .g = 0 },
        };
        for (bad_cases) |bc| {
            try testing.expectEqual(@as(f32, 0.0), sa.floats()[bc.g * rows + bc.r]);
            try testing.expectEqual(@as(i16, 0), ra.structs(i16)[bc.g * rows + bc.r]);
            for (0..64) |k| {
                try testing.expectEqual(@as(i8, 0), qa.structs(i8)[bc.r * n + bc.g * 64 + k]);
            }
        }
        // Clean groups stay non-zero.
        try testing.expect(sa.floats()[1 * rows + 0] > 0.0);
        try testing.expect(sa.floats()[0 * rows + 1] > 0.0);
        try testing.expect(sa.floats()[1 * rows + 2] > 0.0);
    }
}

test "nemo wave3 zero-TG direct-CT BF16 NAX 32x32/64x64/32x64 across all even offsets" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x53B_BF16);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    if (!gpu.hasMpp(env.ctx)) return;

    const specs = [_]struct { kn_al16: [:0]const u8, kn_al2: [:0]const u8, rows: u32, m: u32, n: u32, bm: u32, bn: u32, tg: usize }{
        .{ .kn_al16 = "mk_nemo_bf16_nax_32x32_al16", .kn_al2 = "mk_nemo_bf16_nax_32x32", .rows = 33, .m = 47, .n = 96, .bm = 32, .bn = 32, .tg = 32 },
        .{ .kn_al16 = "mk_nemo_bf16_nax_64x64_al16", .kn_al2 = "mk_nemo_bf16_nax_64x64", .rows = 67, .m = 205, .n = 96, .bm = 64, .bn = 64, .tg = 128 },
        .{ .kn_al16 = "mk_nemo_bf16_nax_32x64_al16", .kn_al2 = "mk_nemo_bf16_nax_32x64", .rows = 35, .m = 205, .n = 96, .bm = 32, .bn = 64, .tg = 128 },
    };
    const rems = [_]usize{ 0, 2, 4, 6, 8, 10, 12, 14 };

    for (specs) |sp| {
        const x_stride = sp.n + 2;
        const y_stride = sp.m + 3;
        const row0: u32 = 1;
        const x_vals = try env.a().alloc(f32, @as(usize, row0 + sp.rows) * x_stride + 2);
        @memset(x_vals, -5.0);
        for (0..sp.rows) |r| for (0..sp.n) |c| {
            x_vals[2 + (row0 + r) * x_stride + c] = env.r.random().floatNorm(f32) * 0.4;
        };
        const w_vals = try env.a().alloc(f32, @as(usize, sp.m) * sp.n);
        for (w_vals) |*v| v.* = mkBf16(env.r.random().floatNorm(f32) * 0.4);
        const w_raw = try env.a().alloc(u8, w_vals.len * 2);
        for (w_vals, 0..) |v, i| {
            std.mem.writeInt(u16, w_raw[i * 2 ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
        }
        const y_off: usize = x_vals.len + 2;
        const arena = try env.alloc(y_off + @as(usize, row0 + sp.rows) * y_stride + 16);
        const m_tiles = (@as(usize, sp.rows) + sp.bm - 1) / sp.bm;
        const n_tiles = (@as(usize, sp.m) + sp.bn - 1) / sp.bn;

        for (rems) |rem| {
            const wb = try env.tightBuf(rem, w_raw);
            const p: gpu.Params = .{
                .w = rem,
                .rows = sp.rows,
                .row0 = row0,
                .x = 2,
                .xs = x_stride,
                .y = @intCast(y_off),
                .ys = y_stride,
                .n = sp.n,
                .m = sp.m,
                .flags = gpu.flag_round_bf16,
            };
            @memset(arena.floats(), -888.0);
            @memcpy(arena.floats()[0..x_vals.len], x_vals);
            try env.run(sp.kn_al2, &.{ wb, arena }, &p, m_tiles * n_tiles * sp.tg, sp.tg);
            for (0..sp.rows) |r| {
                for (0..sp.m) |ni| {
                    var acc: f64 = 0.0;
                    for (0..sp.n) |ki| acc += @as(f64, mkBf16(x_vals[2 + (row0 + r) * x_stride + ki])) * @as(f64, w_vals[ni * sp.n + ki]);
                    try close(acc, arena.floats()[y_off + (row0 + r) * y_stride + ni], 1e-4);
                }
                for (sp.m..y_stride) |pad| {
                    try testing.expectEqual(@as(f32, -888.0), arena.floats()[y_off + (row0 + r) * y_stride + pad]);
                }
            }
            if (rem == 0) {
                @memset(arena.floats(), -888.0);
                @memcpy(arena.floats()[0..x_vals.len], x_vals);
                try env.run(sp.kn_al16, &.{ wb, arena }, &p, m_tiles * n_tiles * sp.tg, sp.tg);
                for (0..sp.rows) |r| for (0..sp.m) |ni| {
                    var acc: f64 = 0.0;
                    for (0..sp.n) |ki| acc += @as(f64, mkBf16(x_vals[2 + (row0 + r) * x_stride + ki])) * @as(f64, w_vals[ni * sp.n + ki]);
                    try close(acc, arena.floats()[y_off + (row0 + r) * y_stride + ni], 1e-4);
                };
            }
        }
    }
}

test "nemo wave3 grouped MXFP4 BM=64 BK=64 E=600 multi-pass, al16=10, GX=32 w2" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x53C_F464);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    if (!gpu.hasMpp(env.ctx)) return;

    const experts: u32 = 600; // > 512 triggers multi-pass scan in mk_nemo_moe_sort_setup
    const rows: u32 = 64;
    const top_k: u32 = 2; // 128 routes across <= 64 active experts -> total_tiles >= 64 triggers GX=32 swizzle
    const hidden: u32 = 64;
    const inter: u32 = 64;
    const x = try env.a().alloc(f32, rows * hidden);
    env.fill(x, 0.25);
    for (x) |*v| v.* = mkBf16(v.*);
    const routes = try env.a().alloc(f32, rows * top_k * 2);
    for (0..rows) |r| {
        const base = r * top_k * 2;
        // Spread routes across low (<512) and high (>=512) experts to force >= 64 distinct single-row tiles.
        routes[base + 0] = @floatFromInt((r * 7) % 500);
        routes[base + 1] = @floatFromInt(512 + ((r * 3) % (experts - 512)));
        routes[base + 2] = 0.6;
        routes[base + 3] = 0.4;
    }

    const r_off: u32 = @intCast(x.len);
    const mid_off: u32 = r_off + @as(u32, @intCast(routes.len));
    const y_ref_off: u32 = mid_off + rows * top_k * inter;
    const y_got_off: u32 = y_ref_off + rows * hidden;
    const arena = try env.alloc(y_got_off + rows * hidden + 16);
    @memcpy(arena.floats()[0..x.len], x);
    @memcpy(arena.floats()[r_off..mid_off], routes);

    const w1 = try env.randBytes(experts * inter * (hidden / 2), 0, 255);
    const s1 = try env.randBytes(experts * inter * (hidden / 32), 120, 128);
    const w2 = try env.randBytes(experts * hidden * (inter / 2), 0, 255);
    const s2 = try env.randBytes(experts * hidden * (inter / 32), 120, 128);
    const al: usize = 10; // non-16B aligned w_al16 == 10
    const w1_buf = try env.tightBuf(al, w1);
    const s1_buf = try env.tightBuf(al, s1);
    const w2_buf = try env.tightBuf(al, w2);
    const s2_buf = try env.tightBuf(al, s2);
    var t1 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(w1_buf, &.{ experts, inter, hidden / 2 }, al, w1.len), stackedW(s1_buf, &.{ experts, inter, hidden / 32 }, al, s1.len), experts, inter, hidden);
    defer t1.deinit();
    var t2 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(w2_buf, &.{ experts, hidden, inter / 2 }, al, w2.len), stackedW(s2_buf, &.{ experts, hidden, inter / 32 }, al, s2.len), experts, hidden, inter);
    defer t2.deinit();
    try env.res(w1_buf, s1_buf, &t1);
    try env.res(w2_buf, s2_buf, &t2);

    var scratch = (try nemo_moe_prefill.Scratch.init(env.ctx, rows, experts, top_k, inter, hidden)).?;
    defer scratch.deinit();
    try scratch.resident(env.ctx);

    const up_op: @FieldType(ir.Op, "mxfp4_expert_up") = .{
        .x = .{ .state = 0, .col = 0, .width = hidden },
        .routes = .{ .state = 0, .col = r_off, .width = top_k * 2 },
        .out = .{ .state = 0, .col = mid_off, .width = top_k * inter },
        .source = .{ .per_expert = .{ .prefix = "e", .proj = .w1 } },
        .experts = experts,
        .top_k = top_k,
        .hidden = hidden,
        .intermediate = inter,
        .round_before_square = .bf16,
        .clamp_scale = 4.0,
    };
    const dn_op: @FieldType(ir.Op, "mxfp4_expert_down") = .{
        .x = up_op.out,
        .routes = up_op.routes,
        .out = .{ .state = 0, .col = y_got_off, .width = hidden },
        .source = .{ .per_expert = .{ .prefix = "e", .proj = .w2 } },
        .experts = experts,
        .top_k = top_k,
        .hidden = hidden,
        .intermediate = inter,
    };

    const up_p: gpu.NemoParams = .{ .rows = rows, .n = hidden, .m = inter, .k = experts, .topk = top_k, .x_off = 0, .x_stride = hidden, .z_off = r_off, .z_stride = top_k * 2, .y_off = mid_off, .y_stride = top_k * inter, .flags = 1, .aux0 = 4.0 };
    try env.run("mk_nemo_mxfp4_up", &.{ arena, t1.weight_addrs, t1.scale_addrs, t1.weight_addrs }, &up_p, @as(usize, rows) * top_k * (inter / 4) * 32, 64);
    const dn_p: gpu.NemoParams = .{ .rows = rows, .n = inter, .m = hidden, .k = experts, .topk = top_k, .x_off = mid_off, .x_stride = top_k * inter, .z_off = r_off, .z_stride = top_k * 2, .y_off = y_ref_off, .y_stride = hidden };
    try env.run("mk_nemo_mxfp4_down_reduce", &.{ arena, t2.weight_addrs, t2.scale_addrs, t2.weight_addrs }, &dn_p, @as(usize, rows) * hidden * top_k * 32, top_k * 32);

    @memset(arena.floats()[y_got_off .. y_got_off + rows * hidden], -55.0);
    try scratch.dispatchGroupedUp(env.ctx, arena, &t1, up_op, .{ .off = 0, .stride = hidden }, .{ .off = r_off, .stride = top_k * 2 }, 0, rows, true, t2.all_aligned_16);
    try scratch.dispatchGroupedDown(env.ctx, arena, &t2, dn_op, .{ .off = r_off, .stride = top_k * 2 }, .{ .off = y_got_off, .stride = hidden }, 0, rows, true);
    try env.ctx.finish();

    const meta_u32: []const u32 = @as([*]const u32, @ptrCast(@alignCast(scratch.meta.floats().ptr)))[0..4];
    try testing.expect(meta_u32[0] >= 64); // GX=32 swizzle actually exercised!
    try testing.expectEqual(@as(u32, 16), meta_u32[1]); // avg_routes = 128/600 = 0 <= 12 -> bm=16

    for (0..rows * hidden) |i| {
        const ref_v = arena.floats()[y_ref_off + i];
        const got_v = arena.floats()[y_got_off + i];
        try close(ref_v, got_v, 1e-3);
    }

    // Additional Wave 4B coverage: bm=32 (avg 13..24), bm=64 + GX=32 (avg > 24, total_tiles >= 64),
    // K=96 (K%32==0 && K%64!=0), and active-row E8M0 e in {0, 252, 253, 254, 255}.
    const extra_cases = [_]struct {
        name: []const u8,
        experts: u32,
        rows: u32,
        top_k: u32,
        hidden: u32,
        inter: u32,
        expect_bm: u32,
        expect_gx: bool,
        e8m0_edge: bool,
    }{
        .{ .name = "bm32_k64", .experts = 4, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .expect_bm = 32, .expect_gx = false, .e8m0_edge = false },
        .{ .name = "bm64_gx32", .experts = 64, .rows = 400, .top_k = 4, .hidden = 64, .inter = 64, .expect_bm = 64, .expect_gx = true, .e8m0_edge = false },
        .{ .name = "k96_bm16", .experts = 8, .rows = 32, .top_k = 2, .hidden = 96, .inter = 96, .expect_bm = 16, .expect_gx = false, .e8m0_edge = false },
        .{ .name = "e8m0_edges", .experts = 8, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .expect_bm = 16, .expect_gx = false, .e8m0_edge = true },
    };
    for (extra_cases) |ec| {
        const ex = try env.a().alloc(f32, @as(usize, ec.rows) * ec.hidden);
        env.fill(ex, 0.2);
        for (ex) |*v| v.* = mkBf16(v.*);
        const er = try env.a().alloc(f32, @as(usize, ec.rows) * ec.top_k * 2);
        for (0..ec.rows) |r| {
            const base = r * ec.top_k * 2;
            for (0..ec.top_k) |s| {
                const eid = if (ec.expect_gx)
                    ((r * ec.top_k + s) % ec.experts)
                else
                    ((r * 3 + s) % ec.experts);
                er[base + s] = @floatFromInt(eid);
                er[base + ec.top_k + s] = 1.0 / @as(f32, @floatFromInt(ec.top_k));
            }
        }
        const er_off: u32 = @intCast(ex.len);
        const emid_off: u32 = er_off + @as(u32, @intCast(er.len));
        const eref_off: u32 = emid_off + ec.rows * ec.top_k * ec.inter;
        const egot_off: u32 = eref_off + ec.rows * ec.hidden;
        const earena = try env.alloc(egot_off + ec.rows * ec.hidden + 16);
        @memcpy(earena.floats()[0..ex.len], ex);
        @memcpy(earena.floats()[er_off..emid_off], er);

        const ew1 = try env.randBytes(@as(usize, ec.experts) * ec.inter * (ec.hidden / 2), 0, 255);
        const es1 = try env.randBytes(@as(usize, ec.experts) * ec.inter * (ec.hidden / 32), 120, 128);
        const ew2 = try env.randBytes(@as(usize, ec.experts) * ec.hidden * (ec.inter / 2), 0, 255);
        const es2 = try env.randBytes(@as(usize, ec.experts) * ec.hidden * (ec.inter / 32), 120, 128);
        if (ec.e8m0_edge) {
            const edge_vals = [_]u8{ 0, 252, 253, 254, 255 };
            // Put each edge E8M0 value into active expert rows (experts 0..4 are all hit)
            // with deterministic uniform nibbles (0x22 -> +1.0) so ref and NAX don't race on +inf/-inf.
            const w_blk1 = ec.hidden / 2;
            const w_blk2 = ec.inter / 2;
            for (edge_vals, 0..) |ev, ei| {
                const stride1 = ec.inter * (ec.hidden / 32);
                const stride2 = ec.hidden * (ec.inter / 32);
                es1[ei * stride1] = ev;
                es2[ei * stride2] = ev;
                const b1 = ei * ec.inter * w_blk1;
                const b2 = ei * ec.hidden * w_blk2;
                @memset(ew1[b1 .. b1 + 16], 0x22);
                @memset(ew2[b2 .. b2 + 16], 0x22);
            }
        }
        const ew1_buf = try env.tightBuf(al, ew1);
        const es1_buf = try env.tightBuf(al, es1);
        const ew2_buf = try env.tightBuf(al, ew2);
        const es2_buf = try env.tightBuf(al, es2);
        var et1 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(ew1_buf, &.{ ec.experts, ec.inter, ec.hidden / 2 }, al, ew1.len), stackedW(es1_buf, &.{ ec.experts, ec.inter, ec.hidden / 32 }, al, es1.len), ec.experts, ec.inter, ec.hidden);
        defer et1.deinit();
        var et2 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(ew2_buf, &.{ ec.experts, ec.hidden, ec.inter / 2 }, al, ew2.len), stackedW(es2_buf, &.{ ec.experts, ec.hidden, ec.inter / 32 }, al, es2.len), ec.experts, ec.hidden, ec.inter);
        defer et2.deinit();
        try env.res(ew1_buf, es1_buf, &et1);
        try env.res(ew2_buf, es2_buf, &et2);

        var escratch = (try nemo_moe_prefill.Scratch.init(env.ctx, ec.rows, ec.experts, ec.top_k, ec.inter, ec.hidden)).?;
        defer escratch.deinit();
        try escratch.resident(env.ctx);

        const eup_op: @FieldType(ir.Op, "mxfp4_expert_up") = .{
            .x = .{ .state = 0, .col = 0, .width = ec.hidden },
            .routes = .{ .state = 0, .col = er_off, .width = ec.top_k * 2 },
            .out = .{ .state = 0, .col = emid_off, .width = ec.top_k * ec.inter },
            .source = .{ .per_expert = .{ .prefix = "e", .proj = .w1 } },
            .experts = ec.experts,
            .top_k = ec.top_k,
            .hidden = ec.hidden,
            .intermediate = ec.inter,
            .round_before_square = .bf16,
            .clamp_scale = 4.0,
        };
        const edn_op: @FieldType(ir.Op, "mxfp4_expert_down") = .{
            .x = eup_op.out,
            .routes = eup_op.routes,
            .out = .{ .state = 0, .col = egot_off, .width = ec.hidden },
            .source = .{ .per_expert = .{ .prefix = "e", .proj = .w2 } },
            .experts = ec.experts,
            .top_k = ec.top_k,
            .hidden = ec.hidden,
            .intermediate = ec.inter,
        };

        const eup_p: gpu.NemoParams = .{ .rows = ec.rows, .n = ec.hidden, .m = ec.inter, .k = ec.experts, .topk = ec.top_k, .x_off = 0, .x_stride = ec.hidden, .z_off = er_off, .z_stride = ec.top_k * 2, .y_off = emid_off, .y_stride = ec.top_k * ec.inter, .flags = 1, .aux0 = 4.0 };
        try env.run("mk_nemo_mxfp4_up", &.{ earena, et1.weight_addrs, et1.scale_addrs, et1.weight_addrs }, &eup_p, @as(usize, ec.rows) * ec.top_k * (ec.inter / 4) * 32, 64);
        const edn_p: gpu.NemoParams = .{ .rows = ec.rows, .n = ec.inter, .m = ec.hidden, .k = ec.experts, .topk = ec.top_k, .x_off = emid_off, .x_stride = ec.top_k * ec.inter, .z_off = er_off, .z_stride = ec.top_k * 2, .y_off = eref_off, .y_stride = ec.hidden };
        try env.run("mk_nemo_mxfp4_down_reduce", &.{ earena, et2.weight_addrs, et2.scale_addrs, et2.weight_addrs }, &edn_p, @as(usize, ec.rows) * ec.hidden * ec.top_k * 32, ec.top_k * 32);

        @memset(earena.floats()[egot_off .. egot_off + ec.rows * ec.hidden], -55.0);
        try escratch.dispatchGroupedUp(env.ctx, earena, &et1, eup_op, .{ .off = 0, .stride = ec.hidden }, .{ .off = er_off, .stride = ec.top_k * 2 }, 0, ec.rows, true, et2.all_aligned_16);
        try escratch.dispatchGroupedDown(env.ctx, earena, &et2, edn_op, .{ .off = er_off, .stride = ec.top_k * 2 }, .{ .off = egot_off, .stride = ec.hidden }, 0, ec.rows, true);
        try env.ctx.finish();

        const emeta: []const u32 = @as([*]const u32, @ptrCast(@alignCast(escratch.meta.floats().ptr)))[0..4];
        try testing.expectEqual(ec.expect_bm, emeta[1]);
        if (ec.expect_gx) try testing.expect(emeta[0] >= 64);

        for (0..ec.rows * ec.hidden) |i| {
            const ref_v = earena.floats()[eref_off + i];
            const got_v = earena.floats()[egot_off + i];
            if (ec.e8m0_edge) {
                if (std.math.isNan(ref_v)) {
                    try testing.expect(std.math.isNan(got_v));
                } else if (std.math.isInf(ref_v)) {
                    if (!std.math.isInf(got_v) or ref_v != got_v) {
                        const r = i / ec.hidden;
                        const c = i % ec.hidden;
                        std.debug.print("mxfp4 e8m0 mismatch idx={d} r={d} c={d} eids=({d},{d}): ref={e:.6} got={e:.6} mid0={e:.6} mid1={e:.6}\n", .{
                            i,
                            r,
                            c,
                            @as(u32, @intFromFloat(er[r * ec.top_k * 2 + 0])),
                            @as(u32, @intFromFloat(er[r * ec.top_k * 2 + 1])),
                            ref_v,
                            got_v,
                            earena.floats()[emid_off + r * ec.top_k * ec.inter],
                            earena.floats()[emid_off + r * ec.top_k * ec.inter + ec.inter],
                        });
                        return error.TestExpectedEqual;
                    }
                } else {
                    const tol = 1e-3 * (1.0 + @abs(@as(f64, ref_v)));
                    if (@abs(@as(f64, ref_v) - @as(f64, got_v)) > tol) {
                        std.debug.print("mxfp4 {s} idx={d}: ref={e:.6} got={e:.6}\n", .{ ec.name, i, ref_v, got_v });
                        return error.TestExpectedApproxEq;
                    }
                }
            } else {
                const tol = 1e-3 * (1.0 + @abs(@as(f64, ref_v)));
                if (@abs(@as(f64, ref_v) - @as(f64, got_v)) > tol) {
                    std.debug.print("mxfp4 {s} idx={d}: ref={e:.6} got={e:.6}\n", .{ ec.name, i, ref_v, got_v });
                    return error.TestExpectedApproxEq;
                }
            }
        }
        std.debug.print("mxfp4 {s}: tiles={d} bm={d} ok\n", .{ ec.name, emeta[0], emeta[1] });
    }
}

test "nemo wave3 DSA sub-chunking with row0 > 0 and Engine.reset shrinkDsaScoresCap" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0x53D_54B0);
    defer env.deinit();
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");

    // 1. Sub-chunking with row0 > 0 (tiny scores_cap forces multiple sub-chunks).
    const heads: u32 = 16;
    const kv_heads: u32 = 1;
    const dim: u32 = 256;
    const ihs: u32 = 4;
    const idim: u32 = 128;
    const topk: u32 = 8;
    const pos: u32 = 12;
    const row0: u32 = 3;
    const rows: u32 = 9;
    const tot_rows = row0 + rows;
    const kv_cap: u32 = 64;

    const op: @FieldType(ir.Op, "dsa_sparse_mqa") = .{
        .q = .{ .state = 0, .width = heads * dim },
        .k = .{ .state = 0, .width = dim },
        .v = .{ .state = 0, .width = dim },
        .idx_q = .{ .state = 0, .width = ihs * idim },
        .idx_k = .{ .state = 0, .width = idim },
        .idx_weights = .{ .state = 0, .width = ihs },
        .out = .{ .state = 0, .width = heads * dim },
        .k_cache = 1,
        .v_cache = 2,
        .idx_k_cache = 3,
        .heads = heads,
        .kv_heads = kv_heads,
        .dim = dim,
        .idx_heads = ihs,
        .idx_dim = idim,
        .topk = topk,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim))),
    };

    const q_off: u32 = 0;
    const k_off: u32 = q_off + tot_rows * heads * dim;
    const v_off: u32 = k_off + tot_rows * dim;
    const iq_off: u32 = v_off + tot_rows * dim;
    const ik_off: u32 = iq_off + tot_rows * ihs * idim;
    const iw_off: u32 = ik_off + tot_rows * idim;
    const o1_off: u32 = iw_off + tot_rows * ihs;
    const o2_off: u32 = o1_off + tot_rows * heads * dim;
    const arena = try env.alloc(o2_off + tot_rows * heads * dim);
    env.fill(arena.floats()[0..o1_off], 0.25);

    const k_cache1 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * dim * 2));
    const v_cache1 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * dim * 2));
    const ik_cache1 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * idim * 2));
    const k_cache2 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * dim * 2));
    const v_cache2 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * dim * 2));
    const ik_cache2 = try env.track(try env.ctx.allocBytes(@as(usize, kv_cap) * idim * 2));
    for ([_]metal.Buffer{ k_cache1, v_cache1, ik_cache1 }) |b| {
        const s = b.structs(u16);
        for (s) |*v| v.* = @intCast(@as(u32, @bitCast(mkBf16(env.r.random().floatNorm(f32) * 0.2))) >> 16);
    }
    @memcpy(k_cache2.structs(u16), k_cache1.structs(u16));
    @memcpy(v_cache2.structs(u16), v_cache1.structs(u16));
    @memcpy(ik_cache2.structs(u16), ik_cache1.structs(u16));

    // Full scratch (single chunk) vs tiny scores_cap_elems (forces sub_rows == 1 or 2 with row0 > 0)
    var sc_full = (try nemo_dsa_prefill.Scratch.init(env.ctx, tot_rows, kv_cap, heads, dim, topk)).?;
    defer sc_full.deinit();
    var sc_tiny = (try nemo_dsa_prefill.Scratch.init(env.ctx, 1, kv_cap, heads, dim, topk)).?;
    defer sc_tiny.deinit();
    try testing.expect(sc_tiny.scores_cap_elems < @as(usize, rows) * (pos + row0 + rows));

    try sc_full.dispatchBf16(.{ .ctx = env.ctx, .arena = arena, .k_cache = k_cache1, .v_cache = v_cache1, .idx_k_cache = ik_cache1, .k_cap = kv_cap, .v_cap = kv_cap, .idx_k_cap = kv_cap, .q = .{ .off = q_off, .stride = heads * dim }, .k = .{ .off = k_off, .stride = dim }, .v = .{ .off = v_off, .stride = dim }, .idx_q = .{ .off = iq_off, .stride = ihs * idim }, .idx_k = .{ .off = ik_off, .stride = idim }, .idx_weights = .{ .off = iw_off, .stride = ihs }, .out = .{ .off = o1_off, .stride = heads * dim }, .op = op, .pos = pos, .row0 = row0, .rows = rows, .use_nax = false });
    try sc_tiny.dispatchBf16(.{ .ctx = env.ctx, .arena = arena, .k_cache = k_cache2, .v_cache = v_cache2, .idx_k_cache = ik_cache2, .k_cap = kv_cap, .v_cap = kv_cap, .idx_k_cap = kv_cap, .q = .{ .off = q_off, .stride = heads * dim }, .k = .{ .off = k_off, .stride = dim }, .v = .{ .off = v_off, .stride = dim }, .idx_q = .{ .off = iq_off, .stride = ihs * idim }, .idx_k = .{ .off = ik_off, .stride = idim }, .idx_weights = .{ .off = iw_off, .stride = ihs }, .out = .{ .off = o2_off, .stride = heads * dim }, .op = op, .pos = pos, .row0 = row0, .rows = rows, .use_nax = false });
    try env.ctx.finish();

    const start = @as(usize, row0) * heads * dim;
    const end = @as(usize, tot_rows) * heads * dim;
    for (start..end) |i| {
        try close(arena.floats()[o1_off + i], arena.floats()[o2_off + i], 1e-4);
    }

    // 2. Engine.reset() shrinks dsa_scores_cap back to initial_seq_cap.
    const gpa = testing.allocator;
    var p_arena = std.heap.ArenaAllocator.init(gpa);
    defer p_arena.deinit();
    const pa = p_arena.allocator();
    const vocab: u32 = 16;
    const hidden: u32 = heads * dim;
    const states = try pa.dupe(ir.State, &.{
        .{ .name = "tokens", .kind = .tokens, .width = 1 },
        .{ .name = "pos", .kind = .position, .width = 1 },
        .{ .name = "x", .kind = .scratch, .width = hidden },
        .{ .name = "k", .kind = .scratch, .width = dim },
        .{ .name = "v", .kind = .scratch, .width = dim },
        .{ .name = "iq", .kind = .scratch, .width = ihs * idim },
        .{ .name = "ik", .kind = .scratch, .width = idim },
        .{ .name = "iw", .kind = .scratch, .width = ihs },
        .{ .name = "out", .kind = .scratch, .width = hidden },
        .{ .name = "logits", .kind = .scratch, .width = vocab },
        .{ .name = "next", .kind = .scratch, .width = 1 },
        .{ .name = "k_cache", .kind = .sequence, .width = dim },
        .{ .name = "v_cache", .kind = .sequence, .width = dim },
        .{ .name = "idx_k_cache", .kind = .sequence, .width = idim },
    });
    const w_defs = try pa.dupe(ir.Weight, &.{
        .{ .name = "emb", .shape = &.{ vocab, hidden } },
        .{ .name = "k_w", .shape = &.{ dim, hidden } },
        .{ .name = "v_w", .shape = &.{ dim, hidden } },
        .{ .name = "iq_w", .shape = &.{ ihs * idim, hidden } },
        .{ .name = "ik_w", .shape = &.{ idim, hidden } },
        .{ .name = "iw_w", .shape = &.{ ihs, hidden } },
        .{ .name = "lm_w", .shape = &.{ vocab, hidden } },
    });
    const ops = try pa.dupe(ir.Op, &.{
        .{ .embed = .{ .table = 0, .tokens = .{ .state = 0, .width = 1 }, .out = .{ .state = 2, .width = hidden } } },
        .{ .linear = .{ .w = 1, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 3, .width = dim } } },
        .{ .linear = .{ .w = 2, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 4, .width = dim } } },
        .{ .linear = .{ .w = 3, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 5, .width = ihs * idim } } },
        .{ .linear = .{ .w = 4, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 6, .width = idim } } },
        .{ .linear = .{ .w = 5, .x = .{ .state = 2, .width = hidden }, .out = .{ .state = 7, .width = ihs } } },
        .{ .dsa_sparse_mqa = .{
            .q = .{ .state = 2, .width = hidden },
            .k = .{ .state = 3, .width = dim },
            .v = .{ .state = 4, .width = dim },
            .idx_q = .{ .state = 5, .width = ihs * idim },
            .idx_k = .{ .state = 6, .width = idim },
            .idx_weights = .{ .state = 7, .width = ihs },
            .out = .{ .state = 8, .width = hidden },
            .k_cache = 11,
            .v_cache = 12,
            .idx_k_cache = 13,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .idx_heads = ihs,
            .idx_dim = idim,
            .topk = 32,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim))),
        } },
        .{ .linear = .{ .w = 6, .x = .{ .state = 8, .width = hidden }, .out = .{ .state = 9, .width = vocab } } },
        .{ .argmax = .{ .x = .{ .state = 9, .width = vocab }, .out = .{ .state = 10, .width = 1 } } },
    });
    const program: ir.Program = .{
        .arena = p_arena,
        .meta = .{ .model_type = "mistral_large5", .vocab = vocab, .eos = &.{0}, .max_context = 16384 },
        .weights = w_defs,
        .states = states,
        .tables = &.{},
        .ops = ops,
        .head_start = 7,
        .traces = &.{},
        .tokens = .{ .state = 0, .width = 1 },
        .logits = .{ .state = 9, .width = vocab },
        .next = .{ .state = 10, .width = 1 },
    };
    try program.validate();
    var tmp = "/tmp/nano-dsa-shrink-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(env.a(), "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(env.a());
    try header.appendSlice(env.a(), "{");
    var data_off: usize = 0;
    for (w_defs, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const len_b = elems * 4;
        if (wi > 0) try header.appendSlice(env.a(), ",");
        try header.print(env.a(), "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ wd.name, wd.shape[0], wd.shape[1], data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(env.a(), "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    for (w_defs) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const buf = try env.a().alloc(f32, elems);
        @memset(buf, 0.01);
        try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
    }
    var store = try weights.Store.init(env.a(), env.ctx, dir, 0);
    defer store.deinit();

    var eng = try exec.Engine.init(gpa, &program, env.ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 16384);
    defer eng.deinit();
    try testing.expect(eng.growable_seq);
    const init_stride = eng.nemo.?.dsa_bf16.?.scores_stride;
    try testing.expectEqual(eng.initial_seq_cap, init_stride);
    try eng.ensureSequenceCapacity(12000);
    try testing.expect(eng.nemo.?.dsa_bf16.?.scores_stride >= 12000);
    const grown_bytes = eng.nemo.?.dsa_bf16.?.scores_bf16.?.len;
    eng.reset();
    try testing.expectEqual(init_stride, eng.nemo.?.dsa_bf16.?.scores_stride);
    try testing.expect(eng.nemo.?.dsa_bf16.?.scores_bf16.?.len < grown_bytes);
}

test "nemo fan-in q8_g64_r1_m2to4 and _al16 parity vs CPU ref" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(0xF1_0804);
    defer e.deinit();
    const m: u32 = 13;
    const n: u32 = 128;
    const group: u32 = 64;
    const n_groups: usize = n / group;
    const wq = try e.randBytes(m * n, 0, 255);
    const sv = try e.a().alloc(f32, m * n_groups);
    const bv = try e.a().alloc(f32, m * n_groups);
    e.fill(sv, 0.05);
    e.fill(bv, 0.1);
    for ([_]usize{ 9, 16 }) |off| {
        const al16 = off % 16 == 0;
        const wb = try e.tightBuf(off, wq);
        for ([_]u32{ 2, 0 }) |dt| {
            const sb = try e.weightBuf(sv, dt, off);
            const bb = try e.weightBuf(bv, dt, off);
            for ([_]u32{ 0, 2 }) |x_mis| {
                const max_rows: u32 = 6;
                const xs: u32 = n + x_mis;
                const row0: u32 = 1;
                const x_base: u32 = x_mis;
                const y_off: u32 = x_base + (row0 + max_rows) * xs + 4;
                const arena = try e.alloc(y_off + (row0 + max_rows) * m);
                const f = arena.floats();
                e.fill(f[0..y_off], 0.5);
                for ([_]u32{ 1, 2, 3, 4, 6 }) |rows| {
                    const p: gpu.Params = .{ .w = off, .s = off, .b = off, .x = x_base, .xs = xs, .y = y_off, .ys = m, .rows = rows, .row0 = row0, .n = n, .m = m, .group = group, .bits = 8, .sdtype = dt, .bdtype = dt };
                    @memset(f[y_off..], -999.0);
                    const kn: [:0]const u8 = if (al16) "mk_nemo_q8_g64_r1_m2to4_al16" else "mk_nemo_q8_g64_r1_m2to4";
                    try e.run(kn, &.{ wb, sb, bb, arena }, &p, @as(usize, m) * 32, @min(@as(usize, m) * 32, 128));
                    for (0..rows) |rl| {
                        const r = row0 + rl;
                        for (0..m) |col| {
                            const ref = q8Dot(f[x_base + r * xs ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], dt, dt, group, false);
                            try close(ref, f[y_off + r * m + col], 1e-4);
                        }
                    }
                }
            }
        }
    }
}

test "nemo fan-in dedup MoE (collisions, dup slots, invalid/-1/NaN, w_al 0/2/1, T=2/4/8)" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(0xF1_DED0);
    defer e.deinit();
    const experts: u32 = 8;
    const top_k: u32 = 4;
    const hidden: u32 = 64;
    const inter: u32 = 64;
    const clamp_scale: f32 = 7.0;
    const up_b = try e.randBytes(experts * inter * (hidden / 2), 0, 255);
    const up_s = try e.randBytes(experts * inter * (hidden / 32), 120, 130);
    const dn_b = try e.randBytes(experts * hidden * (inter / 2), 0, 255);
    const dn_s = try e.randBytes(experts * hidden * (inter / 32), 120, 130);
    const dm = try e.alloc(244);
    const di = try e.alloc(8);
    const yp = try e.alloc(80 * hidden);
    for ([_]usize{ 0, 2, 1 }) |w_al| {
        const up_wb = try e.tightBuf(w_al, up_b);
        const up_sb = try e.tightBuf(w_al, up_s);
        const dn_wb = try e.tightBuf(w_al, dn_b);
        const dn_sb = try e.tightBuf(w_al, dn_s);
        var up_ptrs: [experts]u64 = undefined;
        var up_sptrs: [experts]u64 = undefined;
        var dn_ptrs: [experts]u64 = undefined;
        var dn_sptrs: [experts]u64 = undefined;
        var up_vas: [experts]u64 = undefined;
        var dn_vas: [experts]u64 = undefined;
        for (0..experts) |ei| {
            const uo = w_al + ei * inter * (hidden / 2);
            const uso = w_al + ei * inter * (hidden / 32);
            const dno = w_al + ei * hidden * (inter / 2);
            const dnso = w_al + ei * hidden * (inter / 32);
            up_ptrs[ei] = up_wb.address() + uo;
            up_sptrs[ei] = up_sb.address() + uso;
            up_vas[ei] = up_wb.address() + uo;
            dn_ptrs[ei] = dn_wb.address() + dno;
            dn_sptrs[ei] = dn_sb.address() + dnso;
            dn_vas[ei] = dn_wb.address() + dno;
        }
        const up_ptrs_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&up_ptrs));
        const up_sptrs_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&up_sptrs));
        const up_vas_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&up_vas));
        const dn_ptrs_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&dn_ptrs));
        const dn_sptrs_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&dn_sptrs));
        const dn_vas_buf = try e.tightBuf(0, std.mem.sliceAsBytes(&dn_vas));
        const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
        for ([_]u32{ 2, 4, 8 }) |rows| {
            const r_off = rows * hidden;
            const m_off = r_off + rows * 2 * top_k;
            const y_off = m_off + rows * top_k * inter;
            const ar = try e.alloc(y_off + rows * hidden);
            const f = ar.floats();
            e.fill(f[0..r_off], 0.35);
            for (0..rows) |r| {
                const rr = f[r_off + r * 2 * top_k ..][0 .. 2 * top_k];
                // Force collisions across rows, duplicate expert within row 0, -1 and NaN routes.
                if (r == 0) {
                    rr[0] = 2.0;
                    rr[1] = 2.0; // duplicate in same row
                    rr[2] = -1.0; // invalid negative
                    rr[3] = std.math.nan(f32); // invalid NaN
                } else {
                    rr[0] = @floatFromInt((r * 2) % experts);
                    rr[1] = 2.0; // cross-row collision
                    rr[2] = @floatFromInt((r + 1) % experts);
                    rr[3] = @floatFromInt((r * 3) % experts);
                }
                rr[4] = 0.4;
                rr[5] = 0.25;
                rr[6] = 0.2;
                rr[7] = 0.15;
            }
            @memset(f[m_off..], -77.0);
            @memset(yp.floats(), -88.0);
            const up_p: gpu.NemoParams = .{
                .rows = rows,
                .n = hidden,
                .m = inter,
                .k = experts,
                .topk = top_k,
                .x_stride = hidden,
                .z_off = r_off,
                .z_stride = 2 * top_k,
                .y_off = m_off,
                .y_stride = top_k * inter,
                .flags = 1,
                .aux0 = clamp_scale,
            };
            try e.ctx.resident(up_wb);
            try e.ctx.resident(up_sb);
            try e.ctx.resident(dn_wb);
            try e.ctx.resident(dn_sb);
            try gpu.dispatch(e.ctx, "mk_nemo_moe_dedup_small", &.{ ar, dm, di }, &up_p, 128, 128);
            var seq = e.ctx;
            seq.nano_dispatch_flags = null;
            try gpu.dispatchIndirect(seq, "mk_nemo_mxfp4_up_dedup_t8", &.{ ar, up_ptrs_buf, up_sptrs_buf, up_vas_buf, dm }, &up_p, di, 0, 32);
            const dn_p: gpu.NemoParams = .{
                .rows = rows,
                .n = inter,
                .m = hidden,
                .k = experts,
                .topk = top_k,
                .x_off = m_off,
                .x_stride = top_k * inter,
                .z_off = r_off,
                .z_stride = 2 * top_k,
                .y_off = y_off,
                .y_stride = hidden,
            };
            try gpu.dispatchIndirect(seq, "mk_nemo_mxfp4_down_dedup_t8", &.{ ar, dn_ptrs_buf, dn_sptrs_buf, dn_vas_buf, dm, yp }, &dn_p, di, 16, 32);
            try gpu.dispatch(seq, "mk_nemo_moe_sum_small", &.{ ar, yp }, &dn_p, rows * hidden, @min(rows * hidden, 256));
            try e.ctx.finish();

            // CPU FP64 reference check.
            for (0..rows) |r| {
                const rr = f[r_off + r * 2 * top_k ..][0 .. 2 * top_k];
                var mid_ref: [top_k][inter]f32 = @splat(@splat(0));
                for (0..top_k) |slot| {
                    const rid = rr[slot];
                    if (!(rid >= 0.0 and rid < @as(f32, @floatFromInt(experts)))) continue;
                    const eid: usize = @intFromFloat(rid);
                    for (0..inter) |oi| {
                        var sum: f64 = 0.0;
                        for (0..hidden) |ci| {
                            const wb = up_b[(eid * inter + oi) * (hidden / 2) + (ci / 2)];
                            const nib: usize = if ((ci & 1) == 0) (wb & 15) else (wb >> 4);
                            const sc_b = up_s[(eid * inter + oi) * (hidden / 32) + (ci / 32)];
                            const sc = std.math.ldexp(@as(f64, 1.0), @as(i32, sc_b) - 127);
                            sum += @as(f64, f[r * hidden + ci]) * @as(f64, lut[nib]) * sc;
                        }
                        var z: f64 = @max(sum, 0.0);
                        const tv = std.math.tanh(z / clamp_scale);
                        z = @as(f64, @floatCast(mkBf16(@floatCast(clamp_scale * tv))));
                        mid_ref[slot][oi] = mkBf16(@floatCast(z * z));
                        const mid_gpu = f[m_off + r * top_k * inter + slot * inter + oi];
                        const mid_tol: f64 = @max(@as(f64, 5e-3), @abs(@as(f64, mid_ref[slot][oi])) * 0.02);
                        try close(mid_ref[slot][oi], mid_gpu, mid_tol);
                        mid_ref[slot][oi] = mid_gpu;
                    }
                }
                for (0..hidden) |oh| {
                    var total: f64 = 0.0;
                    for (0..top_k) |slot| {
                        const rid = rr[slot];
                        if (!(rid >= 0.0 and rid < @as(f32, @floatFromInt(experts)))) continue;
                        const eid: usize = @intFromFloat(rid);
                        var sum: f64 = 0.0;
                        for (0..inter) |ci| {
                            const wb = dn_b[(eid * hidden + oh) * (inter / 2) + (ci / 2)];
                            const nib: usize = if ((ci & 1) == 0) (wb & 15) else (wb >> 4);
                            const sc_b = dn_s[(eid * hidden + oh) * (inter / 32) + (ci / 32)];
                            const sc = std.math.ldexp(@as(f64, 1.0), @as(i32, sc_b) - 127);
                            sum += @as(f64, mid_ref[slot][ci]) * @as(f64, lut[nib]) * sc;
                        }
                        total += @as(f64, rr[top_k + slot]) * sum;
                    }
                    try close(total, f[y_off + r * hidden + oh], 5e-3);
                }
            }
        }
    }
}

test "nemo fan-in gdp_conv_wy_verify bit-exact parity + Engine rewind snapshots" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(0xF1_6D90);
    defer e.deinit();
    const khs: u32, const vhs: u32, const dim: u32, const v_dim: u32, const hh: u32, const taps: u32, const cap: u32 = .{ 2, 2, 128, 32, 2, 4, 19 };
    const q_w: u32 = khs * dim;
    const k_w: u32 = khs * hh * dim;
    const v_w: u32 = vhs * hh * v_dim;
    const b_w: u32 = vhs * hh;
    const o_w: u32 = vhs * v_dim;
    const k_off = q_w;
    const v_off = k_off + k_w;
    const b_off = v_off + v_w;
    const d_off = b_off + b_w;
    const g_off = d_off + vhs;
    const o_off = g_off + o_w;
    const tot_row = o_off + o_w;
    const qw = try e.randW(q_w * taps, 0.4, 2, 0);
    const kw = try e.randW(k_w * taps, 0.4, 2, 0);
    const vw = try e.randW(v_w * taps, 0.4, 2, 0);
    const al = try e.randW(vhs, 0.3, 0, 0);
    const db = try e.randW(vhs, 0.2, 2, 0);
    const nw = try e.randW(o_w, 0.5, 2, 0);
    var ptrs: [6]nemo_exec.GdpPtr = .{
        .{ .p = qw.buf.address(), .off = 0 },
        .{ .p = kw.buf.address(), .off = 0 },
        .{ .p = vw.buf.address(), .off = 0 },
        .{ .p = al.buf.address(), .off = 0 },
        .{ .p = db.buf.address(), .off = 0 },
        .{ .p = nw.buf.address(), .off = 0 },
    };
    const w_ptrs = try e.tightBuf(0, std.mem.sliceAsBytes(&ptrs));
    const st_n: usize = vhs * v_dim * dim;
    const tg: usize = v_dim * 8;
    for ([_]u32{ 2, 4, 8 }) |rows| {
        const inputs = try e.a().alloc(f32, rows * tot_row);
        e.fill(inputs, 0.5);
        const st_ref = try e.alloc(st_n);
        const st_ver = try e.alloc(st_n);
        const st_hist = try e.alloc(rows * st_n);
        const rq_ref = try e.alloc(cap * q_w);
        const rk_ref = try e.alloc(cap * k_w);
        const rv_ref = try e.alloc(cap * v_w);
        const rq_ver = try e.alloc(cap * q_w);
        const rk_ver = try e.alloc(cap * k_w);
        const rv_ver = try e.alloc(cap * v_w);
        const ar_ref = try e.alloc(tot_row);
        const ar_ver = try e.alloc(rows * tot_row);
        @memset(st_ref.floats(), 0);
        @memset(st_ver.floats(), 0);
        @memset(st_hist.floats(), 0);
        @memset(rq_ref.floats(), 0);
        @memset(rk_ref.floats(), 0);
        @memset(rv_ref.floats(), 0);
        @memset(rq_ver.floats(), 0);
        @memset(rk_ver.floats(), 0);
        @memset(rv_ver.floats(), 0);
        const saved_hist = try e.a().alloc(f32, rows * st_n);
        const saved_out = try e.a().alloc(f32, rows * o_w);
        for (0..rows) |r| {
            @memcpy(ar_ref.floats()[0..o_off], inputs[r * tot_row ..][0..o_off]);
            @memset(ar_ref.floats()[o_off..], 0);
            const ps: gpu.NemoParams = .{
                .addr0 = cap,
                .addr1 = cap,
                .addr2 = cap,
                .addr3 = (@as(u64, b_w) << 32) | b_off,
                .addr4 = (@as(u64, vhs) << 32) | d_off,
                .addr5 = (@as(u64, o_w) << 32) | g_off,
                .rows = 1,
                .pos = @intCast(r),
                .heads = khs,
                .kv_heads = vhs,
                .dim = dim,
                .v_dim = v_dim,
                .k = hh,
                .x_stride = q_w,
                .y_off = k_off,
                .y_stride = k_w,
                .z_off = v_off,
                .z_stride = v_w,
                .w_off = o_off,
                .w_stride = o_w,
                .u_off = taps,
                .flags = 0 | (2 << 2) | (2 << 4) | (2 << 6) | (2 << 8) | (2 << 10),
                .eps = 1e-6,
                .scale = 1e-6,
                .aux0 = -1e9,
            };
            try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv_step", &.{ ar_ref, st_ref, rq_ref, rk_ref, rv_ref, w_ptrs }, &ps, vhs * tg, tg);
            try e.ctx.finish();
            @memcpy(saved_hist[r * st_n ..][0..st_n], st_ref.floats());
            @memcpy(saved_out[r * o_w ..][0..o_w], ar_ref.floats()[o_off..tot_row]);
        }
        // Pack multi-row arena layout with stride tot_row.
        for (0..rows) |r| {
            @memcpy(ar_ver.floats()[r * tot_row ..][0..o_off], inputs[r * tot_row ..][0..o_off]);
            @memset(ar_ver.floats()[r * tot_row + o_off ..][0..o_w], 0);
        }
        const pv: gpu.NemoParams = .{
            .addr0 = cap,
            .addr1 = cap,
            .addr2 = cap,
            .addr3 = (@as(u64, tot_row) << 32) | b_off,
            .addr4 = (@as(u64, tot_row) << 32) | d_off,
            .addr5 = (@as(u64, tot_row) << 32) | g_off,
            .rows = rows,
            .pos = 0,
            .heads = khs,
            .kv_heads = vhs,
            .dim = dim,
            .v_dim = v_dim,
            .k = hh,
            .x_stride = tot_row,
            .y_off = k_off,
            .y_stride = tot_row,
            .z_off = v_off,
            .z_stride = tot_row,
            .w_off = o_off,
            .w_stride = tot_row,
            .u_off = taps,
            .flags = 0 | (2 << 2) | (2 << 4) | (2 << 6) | (2 << 8) | (2 << 10) | 4096,
            .eps = 1e-6,
            .scale = 1e-6,
            .aux0 = -1e9,
        };
        try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv_wy_verify", &.{ ar_ver, st_ver, rq_ver, rk_ver, rv_ver, w_ptrs, st_hist }, &pv, vhs * tg, tg);
        try e.ctx.finish();
        for (0..rows) |r| {
            const got_out = ar_ver.floats()[r * tot_row + o_off ..][0..o_w];
            const ref_out = saved_out[r * o_w ..][0..o_w];
            for (ref_out, got_out) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            // Final row state is written directly to `st_ver` (checked below), so `state_hist` skips slot `rows - 1`.
            if (r + 1 < rows) {
                const got_st = st_hist.floats()[r * st_n ..][0..st_n];
                const ref_st = saved_hist[r * st_n ..][0..st_n];
                for (ref_st, got_st) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
            }
        }
        for (st_ref.floats(), st_ver.floats()) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
    }
}

test "nemo fan-in Engine rewind snaps validation (n_keep=0 error, n_keep=1..3 exact)" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var p_arena = std.heap.ArenaAllocator.init(gpa);
    defer p_arena.deinit();
    const a = p_arena.allocator();
    const vocab: u32, const hidden: u32, const khs: u32, const vhs: u32, const dim: u32, const v_dim: u32, const hh: u32, const taps: u32 = .{ 16, 128, 1, 1, 128, 32, 1, 4 };
    const w_defs = try a.dupe(ir.Weight, &.{
        .{ .name = "emb", .shape = &.{ vocab, hidden } },
        .{ .name = "qc", .shape = &.{ khs * dim, taps } },
        .{ .name = "kc", .shape = &.{ khs * hh * dim, taps } },
        .{ .name = "vc", .shape = &.{ vhs * hh * v_dim, taps } },
        .{ .name = "al", .shape = &.{vhs} },
        .{ .name = "db", .shape = &.{vhs} },
        .{ .name = "nw", .shape = &.{vhs * v_dim} },
        .{ .name = "head", .shape = &.{ vocab, vhs * v_dim } },
    });
    const states = try a.dupe(ir.State, &.{
        .{ .name = "tokens", .kind = .tokens, .width = 1 },
        .{ .name = "q", .kind = .scratch, .width = hidden },
        .{ .name = "k", .kind = .scratch, .width = khs * hh * dim },
        .{ .name = "v", .kind = .scratch, .width = vhs * hh * v_dim },
        .{ .name = "beta", .kind = .scratch, .width = vhs * hh },
        .{ .name = "decay", .kind = .scratch, .width = vhs },
        .{ .name = "gate", .kind = .scratch, .width = vhs * v_dim },
        .{ .name = "out", .kind = .scratch, .width = vhs * v_dim },
        .{ .name = "logits", .kind = .scratch, .width = vocab },
        .{ .name = "next", .kind = .scratch, .width = 1, .rows = 1 },
        .{ .name = "qr", .kind = .ring, .width = khs * dim, .horizon = taps - 1 },
        .{ .name = "kr", .kind = .ring, .width = khs * hh * dim, .horizon = taps - 1 },
        .{ .name = "vr", .kind = .ring, .width = vhs * hh * v_dim, .horizon = taps - 1 },
        .{ .name = "st", .kind = .recurrent, .width = vhs * v_dim * dim },
        .{ .name = "pos", .kind = .position, .width = 1 },
    });
    const ops = try a.dupe(ir.Op, &.{
        .{ .embed = .{ .table = 0, .tokens = .{ .state = 0, .width = 1 }, .out = .{ .state = 1, .width = hidden } } },
        .{ .gdp_recurrence = .{
            .q = .{ .state = 1, .width = khs * dim },
            .k = .{ .state = 1, .width = khs * hh * dim },
            .v = .{ .state = 1, .col = 0, .width = vhs * hh * v_dim },
            .beta = .{ .state = 1, .col = 32, .width = vhs * hh },
            .decay = .{ .state = 1, .col = 33, .width = vhs },
            .gate = .{ .state = 1, .col = 64, .width = vhs * v_dim },
            .q_conv_ring = 10,
            .k_conv_ring = 11,
            .v_conv_ring = 12,
            .state = 13,
            .q_conv_w = 1,
            .k_conv_w = 2,
            .v_conv_w = 3,
            .a_log = 4,
            .dt_bias = 5,
            .norm_weight = 6,
            .out = .{ .state = 7, .width = vhs * v_dim },
            .k_heads = khs,
            .v_heads = vhs,
            .k_head_dim = dim,
            .v_head_dim = v_dim,
            .num_householder = hh,
            .conv_taps = taps,
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .decay_lb = -1e9,
        } },
        .{ .linear = .{ .w = 7, .x = .{ .state = 7, .width = vhs * v_dim }, .out = .{ .state = 8, .width = vocab } } },
        .{ .argmax = .{ .x = .{ .state = 8, .width = vocab }, .out = .{ .state = 9, .width = 1 } } },
    });
    const program: ir.Program = .{
        .arena = p_arena,
        .meta = .{ .model_type = "mistral_large5", .vocab = vocab, .eos = &.{0}, .max_context = 64 },
        .weights = w_defs,
        .states = states,
        .tables = &.{},
        .ops = ops,
        .head_start = 2,
        .traces = &.{},
        .tokens = .{ .state = 0, .width = 1 },
        .logits = .{ .state = 8, .width = vocab },
        .next = .{ .state = 9, .width = 1 },
    };
    try program.validate();
    var tmp = "/tmp/nano-gdp-rewind-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (w_defs, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const len_b = elems * 4;
        if (wi > 0) try header.appendSlice(a, ",");
        if (wd.shape.len == 1) {
            try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ wd.name, wd.shape[0], data_off, data_off + len_b });
        } else {
            try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ wd.name, wd.shape[0], wd.shape[1], data_off, data_off + len_b });
        }
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0x9911);
    for (w_defs) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const buf = try a.alloc(f32, elems);
        for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.2;
        try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
    }
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    var eng = try exec.Engine.init(gpa, &program, ctx, &store, .{ .batch = 8, .nemo_metal4 = true }, 64);
    defer eng.deinit();
    try eng.enableNemoVerifySnaps();
    const toks = [_]u32{ 1, 3, 5, 7, 9 };
    try eng.forward(&toks, 0);
    try testing.expectError(error.InvalidRewindDistance, eng.rewind(0)); // n_keep == 0 MUST fail loud
    for ([_]u32{ 1, 2, 3 }) |n_keep| {
        eng.reset();
        try eng.forward(toks[0..4], 0);
        try eng.rewind(n_keep);
        try testing.expectEqual(n_keep, eng.position);
        try eng.forward(&.{toks[n_keep]}, 0);
        const got = try a.dupe(f32, try eng.logits(0));
        eng.reset();
        for (0..n_keep + 1) |k| try eng.forward(&.{toks[k]}, 0);
        const ref = try eng.logits(0);
        for (ref, got) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
    }
}

test "nemo fan-in E2M1 FP16 twiddle matches LUT on all 16 nibbles" {
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    for (0..16) |n| {
        const mag: u16 = @intCast(n & 7);
        const sgn: u16 = @intCast((n & 8) << 12);
        const bits: u16 = (if (mag <= 1) mag * 0x3000 else (mag << 9) + 0x3000) | sgn;
        const tw: f32 = @floatCast(@as(f16, @bitCast(bits)));
        try testing.expectEqual(@as(u32, @bitCast(lut[n] * 0.25)), @as(u32, @bitCast(tw)));
    }
}

test "nemo q8 verify coalesced r2/sk2/sk3/h16_r2 m2to4 parity" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(0x5D_0804);
    defer e.deinit();
    const group: u32 = 64;
    const row0: u32 = 1;
    const max_rows: u32 = 5;
    const tot: u32 = row0 + max_rows;
    const fam = [_]struct { kn: [:0]const u8, kn_al16: [:0]const u8, kind: enum { r2, sk2, sk3 } }{
        .{ .kn = "mk_nemo_q8_head_g64_m2to4", .kn_al16 = "mk_nemo_q8_head_g64_m2to4_al16", .kind = .r2 },
        .{ .kn = "mk_nemo_q8_g64_r2_m2to4", .kn_al16 = "mk_nemo_q8_g64_r2_m2to4_al16", .kind = .r2 },
        .{ .kn = "mk_nemo_q8_g64_r1_sk2_m2to4", .kn_al16 = "mk_nemo_q8_g64_r1_sk2_m2to4_al16", .kind = .sk2 },
        .{ .kn = "mk_nemo_q8_g64_r1_sk3_m2to4", .kn_al16 = "mk_nemo_q8_g64_r1_sk3_m2to4_al16", .kind = .sk3 },
        .{ .kn = "mk_nemo_q8_g64_h16_r2_m2to4", .kn_al16 = "mk_nemo_q8_g64_h16_r2_m2to4_al16", .kind = .r2 },
    };

    for ([_]u32{ 768, 1536, 3072 }) |n| {
        const n_groups: usize = n / group;
        for ([_]u32{ 19, 64 }) |m| {
            const wq = try e.randBytes(@as(usize, m) * n, 0, 255);
            const sv = try e.a().alloc(f32, @as(usize, m) * n_groups);
            const bv = try e.a().alloc(f32, @as(usize, m) * n_groups);
            e.fill(sv, 0.04);
            e.fill(bv, 0.08);
            for ([_]usize{ 9, 16 }) |off| {
                const al16 = (off % 16) == 0;
                const wb = try e.tightBuf(off, wq);
                const sb = try e.weightBuf(sv, if (al16) 2 else 0, off);
                const bb = try e.weightBuf(bv, 2, if (al16) 3 else off);
                const sdt: u32 = if (al16) 2 else 0;
                const bdt: u32 = 2;
                const b_off: usize = if (al16) 3 else off;
                for ([_]u32{ 0, 1 }) |x_off| {
                    const y_off: u32 = x_off + tot * n + 4;
                    const arena = try e.alloc(y_off + tot * m + 4);
                    const f = arena.floats();
                    @memset(f[0..x_off], -77.0);
                    e.fill(f[x_off .. x_off + tot * n], 0.35);
                    for ([_]u32{ 1, 2, 3, 4, 5 }) |rows| {
                        for ([_]u32{ 0, gpu.flag_round_out }) |flags| {
                            const ro = (flags & gpu.flag_round_out) != 0;
                            const p: gpu.Params = .{
                                .w = off,
                                .s = off,
                                .b = b_off,
                                .x = x_off,
                                .xs = n,
                                .y = y_off,
                                .ys = m,
                                .rows = rows,
                                .row0 = row0,
                                .n = n,
                                .m = m,
                                .group = group,
                                .bits = 8,
                                .sdtype = sdt,
                                .bdtype = bdt,
                                .flags = flags,
                            };
                            for (fam) |fc| {
                                const grid: usize, const tg: usize = switch (fc.kind) {
                                    .r2 => blk: {
                                        const g = ((@as(usize, m) + 1) / 2) * 32;
                                        break :blk .{ g, @min(g, 128) };
                                    },
                                    .sk2 => .{ @as(usize, m) * 64, 64 },
                                    .sk3 => .{ @as(usize, m) * 96, 96 },
                                };
                                @memset(f[y_off..], -999.0);
                                try e.run(if (al16) fc.kn_al16 else fc.kn, &.{ wb, sb, bb, arena }, &p, grid, tg);
                                for (f[y_off .. y_off + row0 * m]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                                for (0..rows) |rl| {
                                    const r = row0 + rl;
                                    for (0..m) |col| {
                                        const raw = q8Dot(f[x_off + r * n ..][0..n], wq[col * n ..][0..n], sv[col * n_groups ..][0..n_groups], bv[col * n_groups ..][0..n_groups], sdt, bdt, group, false);
                                        const got = f[y_off + r * m + col];
                                        if (ro) {
                                            // Verify output is exact BF16 and lies within the BF16 rounding image of [raw - 1e-4, raw + 1e-4].
                                            try testing.expectEqual(mkBf16(got), got);
                                            const r_lo = mkBf16(@floatCast(raw - 1e-4));
                                            const r_hi = mkBf16(@floatCast(raw + 1e-4));
                                            try testing.expect(got >= r_lo and got <= r_hi);
                                        } else {
                                            try close(raw, got, 1e-3);
                                        }
                                    }
                                }
                                for (f[y_off + (row0 + rows) * m ..]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                            }
                        }
                    }
                }
            }
        }
    }
}

test "nemo bf16 linear multi-row T=1..5 parity (al2 1x1/2x1/4x1 and 1xR_vec8)" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(0x5D_BF16);
    defer e.deinit();
    const n: u32 = 256;
    const m: u32 = 19;
    const row0: u32 = 1;
    const max_rows: u32 = 5;
    const tot: u32 = row0 + max_rows;
    const y_off: u32 = tot * n + 4;
    const arena = try e.alloc(y_off + tot * m + 4);
    const f = arena.floats();
    e.fill(f[0 .. tot * n], 0.4);
    const vals = try e.a().alloc(f32, @as(usize, m) * n);
    e.fill(vals, 0.35);

    const g1: usize = @as(usize, m) * 32;
    const g2: usize = ((@as(usize, m) + 1) / 2) * 32;
    const g4: usize = ((@as(usize, m) + 3) / 4) * 32;
    const al2_kernels = [_]struct { kn: [:0]const u8, grid: usize, tg: usize }{
        .{ .kn = "mk_nemo_bf16_linear_1x1_al2", .grid = g1, .tg = @min(g1, 128) },
        .{ .kn = "mk_nemo_bf16_linear_2x1_al2", .grid = g2, .tg = @min(g2, 128) },
        .{ .kn = "mk_nemo_bf16_linear_4x1_al2", .grid = g4, .tg = @min(g4, 128) },
    };

    for ([_]usize{ 0, 4, 2, 6 }) |boff| {
        const bw = try e.weightBuf(vals, 2, boff);
        for ([_]u32{ 1, 2, 3, 4, 5 }) |rows| {
            for ([_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_out, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
                const ri = (flags & gpu.flag_round_bf16) != 0;
                const ro = (flags & gpu.flag_round_out) != 0;
                const p: gpu.Params = .{ .w = boff, .rows = rows, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .dtype = 2, .flags = flags };
                for (al2_kernels) |kc| {
                    @memset(f[y_off..], -999.0);
                    try e.run(kc.kn, &.{ bw, arena }, &p, kc.grid, kc.tg);
                    for (f[y_off .. y_off + row0 * m]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                    for (0..rows) |rl| {
                        const r = row0 + rl;
                        for (0..m) |col| {
                            try close(bf16Dot(f[r * n ..][0..n], vals[col * n ..][0..n], ri, ro), f[y_off + r * m + col], 1e-3);
                        }
                    }
                    for (f[y_off + (row0 + rows) * m ..]) |v| try testing.expectEqual(@as(f32, -999.0), v);
                }
            }
            // Also verify mk_bf16_linear_1xR_vec8 at 8B-aligned weight offset across T=1..5.
            if (boff == 0) {
                for ([_]u32{ 0, gpu.flag_round_out }) |flags| {
                    const ro = (flags & gpu.flag_round_out) != 0;
                    const p: gpu.Params = .{ .w = 0, .rows = rows, .row0 = row0, .xs = n, .y = y_off, .ys = m, .n = n, .m = m, .dtype = 2, .flags = flags };
                    @memset(f[y_off..], -999.0);
                    try e.run("mk_bf16_linear_1xR_vec8", &.{ bw, arena }, &p, g1, @min(g1, 128));
                    for (0..rows) |rl| {
                        const r = row0 + rl;
                        for (0..m) |col| {
                            try close(bf16Dot(f[r * n ..][0..n], vals[col * n ..][0..n], false, ro), f[y_off + r * m + col], 1e-3);
                        }
                    }
                }
            }
        }
    }
}

fn syntheticHasStacked(_: *const anyopaque, name: []const u8) bool {
    return std.mem.eql(u8, name, "model.layers.0.mlp.switch_mlp.w1.weight") or
        std.mem.eql(u8, name, "model.layers.3.mlp.switch_mlp.w1.weight") or
        std.mem.eql(u8, name, "mtp.eagle_linear.weight");
}

test "nemo Flash 422B geometry lowers and validates at 1024 and 2048 experts" {
    try testing.expectEqual(@as(u32, 2048), nemo_exec.max_route_experts);
    try testing.expectEqual(@as(u32, 2048), nemo_moe_prefill.max_experts_cap);
    const max_tiles_64 = @min(@as(u32, 4096) * 10, (@as(u32, 4096) * 10 + 64 - 1) / 64 + 2048);
    try testing.expectEqual(@as(u32, 2688), max_tiles_64);
    const max_tiles_16 = @min(@as(u32, 4096) * 10, (@as(u32, 4096) * 10 + nemo_moe_prefill.bm - 1) / nemo_moe_prefill.bm + 2048);
    try testing.expectEqual(@as(u32, 4608), max_tiles_16);

    const gpa = testing.allocator;
    const dummy: u8 = 0;
    const cp: mistral5.Checkpoint = .{ .context = &dummy, .has = syntheticHasStacked };
    for ([_]u32{ 1024, 2048 }) |num_experts| {
        const cfg_json = try std.fmt.allocPrint(gpa,
            \\{{
            \\  "model_type": "mistral_large5",
            \\  "text_config": {{
            \\    "hidden_size": 5632,
            \\    "intermediate_size": 16384,
            \\    "num_attention_heads": 32,
            \\    "num_key_value_heads": 1,
            \\    "head_dim": 256,
            \\    "vocab_size": 262144,
            \\    "max_position_embeddings": 1048576,
            \\    "hybrid_layer_pattern": "M-M-M*E",
            \\    "nope": "nope",
            \\    "scoring_func": "sigmoid",
            \\    "router_bias_space": "score",
            \\    "num_residual_streams": 3,
            \\    "wide_residual_max_forget": 0.1,
            \\    "activation_tanh_clamp_scale": 16.0,
            \\    "linear_num_key_heads": 32,
            \\    "linear_num_value_heads": 32,
            \\    "linear_key_head_dim": 128,
            \\    "linear_value_head_dim": 64,
            \\    "linear_conv_kernel_dim": 4,
            \\    "linear_num_householder": 3,
            \\    "index_n_heads": 4,
            \\    "index_head_dim": 128,
            \\    "index_topk": 2048,
            \\    "n_routed_experts": {d},
            \\    "num_experts_per_tok": 10,
            \\    "moe_intermediate_size": 7168,
            \\    "moe_latent_size": 1536,
            \\    "n_shared_experts": 1,
            \\    "routed_scaling_factor": 1.0
            \\  }}
            \\}}
        , .{num_experts});
        defer gpa.free(cfg_json);
        var prog = try mistral5.build(gpa, cfg_json, cp);
        defer prog.deinit();
        try prog.validate();
        var saw_moe_up = false;
        var saw_moe_dn = false;
        for (prog.ops) |op| switch (op) {
            .mxfp4_expert_up => |u| {
                try testing.expectEqual(num_experts, u.experts);
                try testing.expectEqual(@as(u32, 1536), u.hidden);
                try testing.expectEqual(@as(u32, 7168), u.intermediate);
                saw_moe_up = true;
            },
            .mxfp4_expert_down => |d| {
                try testing.expectEqual(num_experts, d.experts);
                try testing.expectEqual(@as(u32, 1536), d.hidden);
                try testing.expectEqual(@as(u32, 7168), d.intermediate);
                saw_moe_dn = true;
            },
            else => {},
        };
        try testing.expect(saw_moe_up and saw_moe_dn);
    }

    if (!metal.is_cuda) {
        const ctx = try gpu.openForModel("mistral_large5");
        defer ctx.deinit();
        var sc = (try nemo_moe_prefill.Scratch.init(ctx, 8, 2048, 10, 64, 64)).?;
        defer sc.deinit();
        try testing.expectEqual(@as(u32, 2048), sc.max_experts);
    }
}

test "nemo SpecEngine stop_token vs eos, mid-draft commit, lazy d=0, and NANOMTP1 cartridge roundtrip" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();

    const cfg_json =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "text_config": {
        \\    "hidden_size": 64,
        \\    "intermediate_size": 64,
        \\    "num_attention_heads": 2,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 32,
        \\    "vocab_size": 32,
        \\    "eos_token_id": 2,
        \\    "tie_word_embeddings": true,
        \\    "max_position_embeddings": 128,
        \\    "hybrid_layer_pattern": "*E",
        \\    "nope": "nope",
        \\    "scoring_func": "sigmoid",
        \\    "router_bias_space": "score",
        \\    "num_residual_streams": 3,
        \\    "wide_residual_max_forget": 0.1,
        \\    "activation_tanh_clamp_scale": 16.0,
        \\    "linear_num_key_heads": 1,
        \\    "linear_num_value_heads": 1,
        \\    "linear_key_head_dim": 32,
        \\    "linear_value_head_dim": 32,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_num_householder": 1,
        \\    "index_n_heads": 2,
        \\    "index_head_dim": 32,
        \\    "index_topk": 8,
        \\    "n_routed_experts": 8,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 32,
        \\    "moe_latent_size": 32,
        \\    "n_shared_experts": 1,
        \\    "routed_scaling_factor": 1.0,
        \\    "num_nextn_predict_layers": 1,
        \\    "mtp_config": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
        \\  }
        \\}
    ;
    const dummy: u8 = 0;
    const cp: mistral5.Checkpoint = .{ .context = &dummy, .has = syntheticHasStacked };
    var trunk = try mistral5.build(gpa, cfg_json, cp);
    defer trunk.deinit();
    try trunk.validate();
    var mtp_prog = try nemo_mtp.buildProgram(gpa, cfg_json, cp);
    defer mtp_prog.deinit();
    try mtp_prog.validate();

    // Write combined safetensors covering every weight in trunk + 1-layer MTP.
    var tmp = "/tmp/nano-mtp-spec-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);

    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var wlist: std.ArrayList(ir.Weight) = .empty;
    for ([_][]const ir.Weight{ trunk.weights, mtp_prog.weights }) |ws| {
        for (ws) |wd| {
            const gop = try seen.getOrPut(a, wd.name);
            if (!gop.found_existing) try wlist.append(a, wd);
        }
    }
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (wlist.items, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const dt_str = if (wd.raw_dtype) |rd| switch (rd) {
            .f32 => "F32",
            .u8 => "U8",
            .u32 => "U32",
            .f8_e4m3 => "F8_E4M3",
            .i64 => "I64",
        } else "F32";
        const elem_bytes: usize = if (wd.raw_dtype) |rd| switch (rd) {
            .f32, .u32 => 4,
            .u8, .f8_e4m3 => 1,
            .i64 => 8,
        } else 4;
        const len_b = elems * elem_bytes;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ wd.name, dt_str });
        for (wd.shape, 0..) |d, di| {
            if (di > 0) try header.appendSlice(a, ",");
            try header.print(a, "{d}", .{d});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");

    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0x5D_0179);
    for (wlist.items) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const raw_dt = wd.raw_dtype orelse .f32;
        switch (raw_dt) {
            .u8, .f8_e4m3 => {
                const buf = try a.alloc(u8, elems);
                const is_scale = std.mem.endsWith(u8, wd.name, ".scales") or std.mem.endsWith(u8, wd.name, ".weight_scale");
                for (buf) |*v| v.* = if (is_scale) prng.random().intRangeAtMost(u8, 125, 128) else prng.random().intRangeAtMost(u8, 0, 0x33);
                try file.writeStreamingAll(std.Options.debug_io, buf);
            },
            .u32 => {
                const buf = try a.alloc(u32, elems);
                for (buf) |*v| v.* = prng.random().int(u32);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .i64 => {
                const buf = try a.alloc(i64, elems);
                @memset(buf, 0);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .f32 => {
                const buf = try a.alloc(f32, elems);
                const is_norm = std.mem.indexOf(u8, wd.name, "norm") != null;
                for (buf) |*v| v.* = if (is_norm) 1.0 + prng.random().floatNorm(f32) * 0.05 else prng.random().floatNorm(f32) * 0.1;
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
        }
    }

    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();

    var eng = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 8, .dsa_nax = true, .nemo_metal4 = true }, 128);
    defer eng.deinit();
    const HookState = struct {
        last_tok: u32 = 999,
        last_is_eos: bool = true,
        calls: usize = 0,
        fn onToken(p: *anyopaque, tok: u32, is_eos: bool) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.last_tok = tok;
            self.last_is_eos = is_eos;
            self.calls += 1;
        }
    };
    const prompt = [_]u32{ 1, 5, 9, 13 };

    {
        var spec = try nemo_spec.SpecEngine.init(gpa, &eng, &store, cfg_json, .{ .fixed_depth = 2, .enable_context_copy = false });
        defer spec.deinit();

        // (a) stop_token breaks decode with res.eos == false and stream.on_token is_eos == false.
        _ = try spec.prefill(&eng, &prompt);
        const first_tok = try eng.next(eng.out_end -| 1);
        var out_a: std.ArrayList(u32) = .empty;
        defer out_a.deinit(gpa);
        var hs_a: HookState = .{};
        const res_a = try spec.decodeWithOptions(&eng, null, first_tok, 12, .{
            .stop_on_eos = false,
            .stop_token = first_tok,
            .commit_all = true,
            .stream = .{ .ctx = &hs_a, .on_token = HookState.onToken },
        }, &out_a);
        try testing.expect(!res_a.eos);
        try testing.expectEqual(@as(usize, 1), res_a.count);
        try testing.expectEqual(@as(usize, 1), hs_a.calls);
        try testing.expectEqual(first_tok, hs_a.last_tok);
        try testing.expect(!hs_a.last_is_eos);

        // (b) Mid-draft stop/commit_all followed by turn 2 matches serial replay.
        spec.reset();
        eng.reset();
        _ = try spec.prefill(&eng, &prompt);
        const t0_first = try eng.next(eng.out_end -| 1);
        var out_b1: std.ArrayList(u32) = .empty;
        defer out_b1.deinit(gpa);
        const res_b1 = try spec.decodeWithOptions(&eng, null, t0_first, 5, .{
            .stop_on_eos = false,
            .commit_all = true,
        }, &out_b1);
        try testing.expectEqual(@as(usize, 5), res_b1.count);
        try testing.expectEqual(@as(u32, @intCast(prompt.len + out_b1.items.len)), eng.position);
        const turn2_prompt = [_]u32{ 3, 7 };
        _ = try spec.prefill(&eng, &turn2_prompt);
        const got_t2_logits = try a.dupe(f32, try eng.logits(eng.out_end -| 1));

        var ref_eng = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 8, .dsa_nax = true, .nemo_metal4 = true }, 128);
        defer ref_eng.deinit();
        var full_seq: std.ArrayList(u32) = .empty;
        defer full_seq.deinit(gpa);
        try full_seq.appendSlice(gpa, &prompt);
        try full_seq.appendSlice(gpa, out_b1.items);
        try full_seq.appendSlice(gpa, &turn2_prompt);
        for (full_seq.items, 0..) |tok, idx| {
            try ref_eng.forward(&.{tok}, if (idx + 1 == full_seq.items.len) 0 else 1);
        }
        const ref_t2_logits = try ref_eng.logits(0);
        for (ref_t2_logits, got_t2_logits) |rv, gv| try close(rv, gv, 1e-4);
    }

    // (c) Lazy d=0 decode works cleanly, probe_interval=16 recovers alpha even when flushed_deferred==true,
    // and 32-row auto-flush maintains valid state for commit_all.
    {
        var eng32 = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 32, .dsa_nax = true, .nemo_metal4 = true }, 128);
        defer eng32.deinit();

        var spec_d0 = try nemo_spec.SpecEngine.init(gpa, &eng32, &store, cfg_json, .{ .fixed_depth = 0, .enable_context_copy = false });
        defer spec_d0.deinit();
        _ = try spec_d0.prefill(&eng32, &prompt);
        const d0_first = try eng32.next(eng32.out_end -| 1);
        var out_d0: std.ArrayList(u32) = .empty;
        defer out_d0.deinit(gpa);
        // Decode 40 tokens (> max_deferred_rows=32) to force the 32-row auto-flush path.
        const res_d0 = try spec_d0.decodeWithOptions(&eng32, null, d0_first, 40, .{ .stop_on_eos = false, .commit_all = true }, &out_d0);
        try testing.expectEqual(@as(usize, 40), res_d0.count);
        try testing.expectEqual(@as(usize, 0), res_d0.proposed);
        try testing.expectEqual(@as(u32, @intCast(prompt.len + 40)), eng32.position);
        try testing.expectEqual(eng32.position - 1, spec_d0.mtp.position());

        // Adaptive probe_interval=16: force controller into d=0 with known (s_ema, n_ema) and verify
        // that the d=0 -> d=1 probe updates n_ema even though deferred rows are flushed (MEDIUM #1).
        var spec_probe = try nemo_spec.SpecEngine.init(gpa, &eng32, &store, cfg_json, .{ .fixed_depth = null, .enable_context_copy = false });
        defer spec_probe.deinit();
        eng32.reset();
        _ = try spec_probe.prefill(&eng32, &prompt);
        const p_first = try eng32.next(eng32.out_end -| 1);
        spec_probe.controller.cur_depth = 0;
        spec_probe.controller.alpha = 0.0;
        spec_probe.controller.s_ema = 0.0;
        spec_probe.controller.n_ema = 10.0;
        spec_probe.controller.tokens_at_zero = 0;
        var out_probe: std.ArrayList(u32) = .empty;
        defer out_probe.deinit(gpa);
        const res_probe = try spec_probe.decodeWithOptions(&eng32, null, p_first, 20, .{ .stop_on_eos = false, .commit_all = true }, &out_probe);
        try testing.expectEqual(@as(usize, 20), res_probe.count);
        try testing.expect(res_probe.proposed >= 1);
        try testing.expect(spec_probe.controller.n_ema != 10.0);

        // First-cycle cold-clock spike must be prior-weighted & clamped (LOW #5).
        var ctrl = nemo_spec.DepthController.init(null);
        ctrl.observe(1, 1, 1000.0);
        try testing.expect(ctrl.cost_ms[1] < nemo_spec.DepthController.prior_cost_ms[1] * nemo_spec.DepthController.spike_ratio);
        // deterministic_cost persists across reset().
        ctrl.deterministic_cost = true;
        ctrl.reset();
        try testing.expect(ctrl.deterministic_cost);
    }

    // (d) NANOMTP1 cartridge serialize -> loadCartridgeFromBytes roundtrip + tamper/pos guards + 2-token decode parity.
    var spec_rt = try nemo_spec.SpecEngine.init(gpa, &eng, &store, cfg_json, .{ .fixed_depth = 2, .enable_context_copy = false });
    defer spec_rt.deinit();
    eng.reset();
    _ = try spec_rt.prefill(&eng, &prompt);
    const rt_first = try eng.next(eng.out_end -| 1);
    var out_rt0: std.ArrayList(u32) = .empty;
    defer out_rt0.deinit(gpa);
    const res_rt0 = try spec_rt.decodeWithOptions(&eng, null, rt_first, 4, .{ .stop_on_eos = false, .commit_all = true }, &out_rt0);
    try testing.expectEqual(@as(usize, 4), res_rt0.count);

    const digest: u64 = 0x1234_5678_9ABC_DEF0;
    const saved_pos = eng.position;
    const cont_first = try eng.next(res_rt0.last_row);
    const nkv_ser = try kv_cartridge.serializeToBytes(&eng, gpa, .f32, "{}");
    defer gpa.free(nkv_ser.bytes);
    const mtp_bytes = try spec_rt.serializeCartridge(&eng, gpa, .f32, digest);
    defer gpa.free(mtp_bytes);
    try testing.expect(std.mem.eql(u8, mtp_bytes[0..8], "NANOMTP1"));

    // Wrong digest rejected with MtpCartridgeDigestMismatch.
    try testing.expectError(error.MtpCartridgeDigestMismatch, spec_rt.loadCartridgeFromBytes(&eng, a, mtp_bytes, saved_pos, digest ^ 1));
    // Tampered digest field rejected with MtpCartridgeDigestMismatch.
    const tampered = try a.dupe(u8, mtp_bytes);
    tampered[40] ^= 0xff;
    try testing.expectError(error.MtpCartridgeDigestMismatch, spec_rt.loadCartridgeFromBytes(&eng, a, tampered, saved_pos, digest));
    // Wrong expected_target_pos rejected.
    try testing.expectError(error.MtpCartridgePositionMismatch, spec_rt.loadCartridgeFromBytes(&eng, a, mtp_bytes, saved_pos + 1, digest));

    // Continue 2 decode tokens without reload as reference.
    var ref_cont: std.ArrayList(u32) = .empty;
    defer ref_cont.deinit(gpa);
    const res_ref_cont = try spec_rt.decodeWithOptions(&eng, null, cont_first, 2, .{ .stop_on_eos = false, .commit_all = true }, &ref_cont);
    try testing.expectEqual(@as(usize, 2), res_ref_cont.count);

    // Clean roundtrip reload restores exact MTP + copier state and matches 2-token decode continuation.
    _ = try kv_cartridge.loadFromBytes(&eng, a, nkv_ser.bytes);
    spec_rt.reset();
    try spec_rt.loadCartridgeFromBytes(&eng, a, mtp_bytes, saved_pos, digest);
    try testing.expectEqual(saved_pos - 1, spec_rt.mtp.position());
    try testing.expect(spec_rt.mtp.has_pending_h);
    try testing.expect(spec_rt.need_seam_prime);

    var got_cont: std.ArrayList(u32) = .empty;
    defer got_cont.deinit(gpa);
    const res_got_cont = try spec_rt.decodeWithOptions(&eng, null, cont_first, 2, .{ .stop_on_eos = false, .commit_all = true }, &got_cont);
    try testing.expectEqual(@as(usize, 2), res_got_cont.count);
    try testing.expectEqualSlices(u32, ref_cont.items, got_cont.items);
}

test "nemo waveA1 lean bf16 linear 1/2/4x2/3/4 al2 parity across offsets 0/2/4/6" {
    if (metal.is_cuda) return error.SkipZigTest;
    var e = try Env.init(1901);
    defer e.deinit();
    const n: u32 = 256;
    const m: u32 = 7;
    const max_rows: u32 = 4;
    const arena = try e.alloc(max_rows * (n + m) + 16);
    const f = arena.floats();
    e.fill(f[0 .. max_rows * n], 0.8);
    const kernels = [_]struct { kn: [:0]const u8, r: u32, rows: u32 }{
        .{ .kn = "mk_nemo_bf16_linear_1x2_al2", .r = 1, .rows = 2 },
        .{ .kn = "mk_nemo_bf16_linear_1x3_al2", .r = 1, .rows = 3 },
        .{ .kn = "mk_nemo_bf16_linear_1x4_al2", .r = 1, .rows = 4 },
        .{ .kn = "mk_nemo_bf16_linear_2x2_al2", .r = 2, .rows = 2 },
        .{ .kn = "mk_nemo_bf16_linear_2x3_al2", .r = 2, .rows = 3 },
        .{ .kn = "mk_nemo_bf16_linear_2x4_al2", .r = 2, .rows = 4 },
        .{ .kn = "mk_nemo_bf16_linear_4x2_al2", .r = 4, .rows = 2 },
        .{ .kn = "mk_nemo_bf16_linear_4x3_al2", .r = 4, .rows = 3 },
        .{ .kn = "mk_nemo_bf16_linear_4x4_al2", .r = 4, .rows = 4 },
    };
    const y_base: u32 = max_rows * n;
    for ([_]usize{ 0, 2, 4, 6 }) |off| {
        const w = try e.randW(m * n, 0.35, 2, off);
        for ([_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_out, gpu.flag_round_bf16 | gpu.flag_round_out }) |flags| {
            const ri = (flags & gpu.flag_round_bf16) != 0;
            const ro = (flags & gpu.flag_round_out) != 0;
            for (kernels) |k| {
                const p: gpu.Params = .{ .w = off, .rows = k.rows, .xs = n, .y = y_base, .ys = m, .n = n, .m = m, .flags = flags };
                const grid = ((@as(usize, m) + k.r - 1) / k.r) * 32;
                try e.run(k.kn, &.{ w.buf, arena }, &p, grid, @min(grid, 128));
                for (0..k.rows) |t| for (0..m) |row| {
                    const ref = bf16Dot(f[t * n ..][0..n], w.vals[row * n ..][0..n], ri, ro);
                    try close(ref, f[y_base + t * m + row], 1e-4);
                };
            }
        }
    }
}

test "nemo waveA1 DSA indexer step pruning stays exact across topk boundary" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();
    const cfg_json =
        \\{"model_type":"mistral_large5","eos_token_id":2,"text_config":{"model_type":"mistral_large5","vocab_size":32,"hidden_size":64,"num_hidden_layers":1,
        \\"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"v_head_dim":32,"intermediate_size":64,"rms_norm_eps":1e-5,"max_position_embeddings":64,
        \\"tie_word_embeddings":true,"hybrid_layer_pattern":"*","nope":"nope","activation_tanh_clamp_scale":16.0,"num_residual_streams":2,"wide_residual_max_forget":0.1,
        \\"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,"linear_num_householder":1,
        \\"n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"moe_latent_size":32,"n_shared_experts":1,"routed_scaling_factor":1.0,
        \\"scoring_func":"sigmoid","router_bias_space":"score",
        \\"index_n_heads":2,"index_head_dim":32,"index_topk":4}}
    ;
    const dummy: u8 = 0;
    var prog = try mistral5.build(gpa, cfg_json, .{ .context = &dummy, .has = syntheticHasStacked });
    defer prog.deinit();
    try prog.validate();
    var tmp = "/tmp/nano-dsa-prune-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (prog.weights, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const len_b = elems * 4;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{wd.name});
        for (wd.shape, 0..) |d, di| {
            if (di > 0) try header.appendSlice(a, ",");
            try header.print(a, "{d}", .{d});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0xD5A_2029);
    for (prog.weights) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const buf = try a.alloc(f32, elems);
        const is_norm = std.mem.indexOf(u8, wd.name, "norm") != null;
        for (buf) |*v| v.* = if (is_norm) 1.0 + prng.random().floatNorm(f32) * 0.05 else prng.random().floatNorm(f32) * 0.1;
        try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
    }
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();
    var knobs = @import("knobs.zig").Knobs{};
    knobs.wide_fuse = true;
    knobs.dsa_nax = false;
    var eng = try exec.Engine.init(gpa, &prog, ctx, &store, knobs, 16);
    defer eng.deinit();
    const ptk = eng.step_dsa_prune_topk orelse return error.MissingPruneTable;
    var pruned_steps: usize = 0;
    for (ptk) |tk| if (tk == 4) {
        pruned_steps += 1;
    };
    try testing.expect(pruned_steps >= 2);
    // Run tokens 0..6 crossing topk=4 (pos 3 -> 4 -> 5) token-by-token and compare with pruning disabled.
    const toks = [_]u32{ 1, 5, 9, 13, 17, 21, 25 };
    var ref_logits: [7 * 32]f32 = undefined;
    var got_logits: [7 * 32]f32 = undefined;
    eng.reset();
    for (toks, 0..) |t, r| {
        try eng.forward(&.{t}, 0);
        @memcpy(got_logits[r * 32 ..][0..32], try eng.logits(0));
    }
    // Disable pruning table in-place and re-run token-by-token so pos 0..3 cross into 4..6 identically.
    @memset(ptk, 0);
    eng.reset();
    for (toks, 0..) |t, r| {
        try eng.forward(&.{t}, 0);
        @memcpy(ref_logits[r * 32 ..][0..32], try eng.logits(0));
    }
    try testing.expectEqualSlices(f32, &ref_logits, &got_logits);
}

test "nemo waveA2 FR-Spec setLogitsVocabCap prefix parity and invalid cap rejection" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();
    const cfg_json =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "text_config": {
        \\    "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        \\    "head_dim": 32, "vocab_size": 256, "eos_token_id": 2, "tie_word_embeddings": true,
        \\    "max_position_embeddings": 64, "hybrid_layer_pattern": "*E", "nope": "nope",
        \\    "scoring_func": "sigmoid", "router_bias_space": "score", "num_residual_streams": 3,
        \\    "wide_residual_max_forget": 0.1, "activation_tanh_clamp_scale": 16.0,
        \\    "linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 32,
        \\    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "linear_num_householder": 1,
        \\    "index_n_heads": 2, "index_head_dim": 32, "index_topk": 8,
        \\    "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        \\    "moe_latent_size": 32, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
        \\    "num_nextn_predict_layers": 1,
        \\    "mtp_config": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
        \\  }
        \\}
    ;
    const dummy: u8 = 0;
    const cp: mistral5.Checkpoint = .{ .context = &dummy, .has = syntheticHasStacked };
    var trunk = try mistral5.build(gpa, cfg_json, cp);
    defer trunk.deinit();
    var mtp_prog = try nemo_mtp.buildProgram(gpa, cfg_json, cp);
    defer mtp_prog.deinit();

    var tmp = "/tmp/nano-a2-vocab-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var wlist: std.ArrayList(ir.Weight) = .empty;
    for ([_][]const ir.Weight{ trunk.weights, mtp_prog.weights }) |ws| for (ws) |wd| {
        const gop = try seen.getOrPut(a, wd.name);
        if (!gop.found_existing) try wlist.append(a, wd);
    };
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (wlist.items, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const dt_str = if (wd.raw_dtype) |rd| switch (rd) {
            .f32 => "F32",
            .u8 => "U8",
            .u32 => "U32",
            .f8_e4m3 => "F8_E4M3",
            .i64 => "I64",
        } else "F32";
        const eb: usize = if (wd.raw_dtype) |rd| switch (rd) {
            .f32, .u32 => 4,
            .u8, .f8_e4m3 => 1,
            .i64 => 8,
        } else 4;
        const len_b = elems * eb;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ wd.name, dt_str });
        for (wd.shape, 0..) |d, di| {
            if (di > 0) try header.appendSlice(a, ",");
            try header.print(a, "{d}", .{d});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0xA2_0001);
    for (wlist.items) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        switch (wd.raw_dtype orelse .f32) {
            .u8, .f8_e4m3 => {
                const buf = try a.alloc(u8, elems);
                const is_scale = std.mem.endsWith(u8, wd.name, ".scales") or std.mem.endsWith(u8, wd.name, ".weight_scale");
                for (buf) |*v| v.* = if (is_scale) prng.random().intRangeAtMost(u8, 125, 128) else prng.random().intRangeAtMost(u8, 0, 0x33);
                try file.writeStreamingAll(std.Options.debug_io, buf);
            },
            .u32 => {
                const buf = try a.alloc(u32, elems);
                for (buf) |*v| v.* = prng.random().int(u32);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .i64 => {
                const buf = try a.alloc(i64, elems);
                @memset(buf, 0);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .f32 => {
                const buf = try a.alloc(f32, elems);
                const is_norm = std.mem.indexOf(u8, wd.name, "norm") != null;
                for (buf) |*v| v.* = if (is_norm) 1.0 + prng.random().floatNorm(f32) * 0.05 else prng.random().floatNorm(f32) * 0.1;
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
        }
    }

    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();
    var eng = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 64);
    defer eng.deinit();

    try testing.expectError(error.InvalidVocabCap, eng.setLogitsVocabCap(63));
    try testing.expectError(error.InvalidVocabCap, eng.setLogitsVocabCap(512));
    try eng.forward(&.{ 1, 5, 9 }, 2);
    const full = try a.dupe(f32, try eng.logits(2));
    for ([_]u32{ 64, 128 }) |cap| {
        eng.reset();
        try eng.setLogitsVocabCap(cap);
        try eng.forward(&.{ 1, 5, 9 }, 2);
        const capped = try eng.logits(2);
        try testing.expectEqualSlices(f32, full[0..cap], capped[0..cap]);
        var ref_best: f32 = -std.math.inf(f32);
        var ref_id: u32 = 0;
        for (full[0..cap], 0..) |v, idx| {
            if (v > ref_best) {
                ref_best = v;
                ref_id = @intCast(idx);
            }
        }
        try testing.expectEqual(ref_id, try eng.next(2));
    }

    // Check MtpHead.setDraftVocab validation and copyDraftLogits -inf tail via foldAndDraft.
    var mtp = try nemo_mtp.MtpHead.init(gpa, &eng, &store, cfg_json, 16, 64);
    defer mtp.deinit();
    try testing.expectError(error.InvalidVocabCap, mtp.setDraftVocab(63));
    try testing.expectError(error.InvalidVocabCap, mtp.setDraftVocab(320));
    eng.reset();
    try eng.setLogitsVocabCap(0);
    const cap_req = try mtp.makeCapture(2);
    eng.capture = &cap_req;
    try eng.forward(&.{ 1, 5 }, 0);
    eng.capture = null;
    try mtp.setDraftVocab(0);
    var full_d: [1]u32 = undefined;
    var full_dl: [256]f32 = undefined;
    _ = try mtp.foldAndDraft(&.{ 1, 5 }, 1, &full_d, &full_dl);
    mtp.reset();
    eng.reset();
    eng.capture = &cap_req;
    try eng.forward(&.{ 1, 5 }, 0);
    eng.capture = null;
    try mtp.setDraftVocab(128);
    var cap_d: [1]u32 = undefined;
    var cap_dl: [256]f32 = undefined;
    _ = try mtp.foldAndDraft(&.{ 1, 5 }, 1, &cap_d, &cap_dl);
    try testing.expectEqualSlices(f32, full_dl[0..128], cap_dl[0..128]);
    for (cap_dl[128..256]) |v| try testing.expect(v == -std.math.inf(f32));
    var expected_tok: u32 = 0;
    var expected_best: f32 = -std.math.inf(f32);
    for (full_dl[0..128], 0..) |v, idx| {
        if (v > expected_best) {
            expected_best = v;
            expected_tok = @intCast(idx);
        }
    }
    try testing.expectEqual(expected_tok, cap_d[0]);
}

test "nemo waveA2 single-CB GPU-chained MTP matches sync foldAndDraft and AR across d=1..3" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();
    const cfg_json =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "text_config": {
        \\    "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        \\    "head_dim": 32, "vocab_size": 64, "eos_token_id": 2, "tie_word_embeddings": true,
        \\    "max_position_embeddings": 128, "hybrid_layer_pattern": "*E", "nope": "nope",
        \\    "scoring_func": "sigmoid", "router_bias_space": "score", "num_residual_streams": 3,
        \\    "wide_residual_max_forget": 0.1, "activation_tanh_clamp_scale": 16.0,
        \\    "linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 32,
        \\    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "linear_num_householder": 1,
        \\    "index_n_heads": 2, "index_head_dim": 32, "index_topk": 8,
        \\    "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        \\    "moe_latent_size": 32, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
        \\    "num_nextn_predict_layers": 1,
        \\    "mtp_config": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
        \\  }
        \\}
    ;
    const dummy: u8 = 0;
    const cp: mistral5.Checkpoint = .{ .context = &dummy, .has = syntheticHasStacked };
    var trunk = try mistral5.build(gpa, cfg_json, cp);
    defer trunk.deinit();
    var mtp_prog = try nemo_mtp.buildProgram(gpa, cfg_json, cp);
    defer mtp_prog.deinit();

    var tmp = "/tmp/nano-a2-scb-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var wlist: std.ArrayList(ir.Weight) = .empty;
    for ([_][]const ir.Weight{ trunk.weights, mtp_prog.weights }) |ws| for (ws) |wd| {
        const gop = try seen.getOrPut(a, wd.name);
        if (!gop.found_existing) try wlist.append(a, wd);
    };
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (wlist.items, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const dt_str = if (wd.raw_dtype) |rd| switch (rd) {
            .f32 => "F32",
            .u8 => "U8",
            .u32 => "U32",
            .f8_e4m3 => "F8_E4M3",
            .i64 => "I64",
        } else "F32";
        const eb: usize = if (wd.raw_dtype) |rd| switch (rd) {
            .f32, .u32 => 4,
            .u8, .f8_e4m3 => 1,
            .i64 => 8,
        } else 4;
        const len_b = elems * eb;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ wd.name, dt_str });
        for (wd.shape, 0..) |d, di| {
            if (di > 0) try header.appendSlice(a, ",");
            try header.print(a, "{d}", .{d});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0xA2_0002);
    for (wlist.items) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        switch (wd.raw_dtype orelse .f32) {
            .u8, .f8_e4m3 => {
                const buf = try a.alloc(u8, elems);
                const is_scale = std.mem.endsWith(u8, wd.name, ".scales") or std.mem.endsWith(u8, wd.name, ".weight_scale");
                for (buf) |*v| v.* = if (is_scale) prng.random().intRangeAtMost(u8, 125, 128) else prng.random().intRangeAtMost(u8, 0, 0x33);
                try file.writeStreamingAll(std.Options.debug_io, buf);
            },
            .u32 => {
                const buf = try a.alloc(u32, elems);
                for (buf) |*v| v.* = prng.random().int(u32);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .i64 => {
                const buf = try a.alloc(i64, elems);
                @memset(buf, 0);
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
            .f32 => {
                const buf = try a.alloc(f32, elems);
                const is_norm = std.mem.indexOf(u8, wd.name, "norm") != null;
                for (buf) |*v| v.* = if (is_norm) 1.0 + prng.random().floatNorm(f32) * 0.05 else prng.random().floatNorm(f32) * 0.1;
                try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
            },
        }
    }

    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();
    var eng = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 128);
    defer eng.deinit();
    const prompt = [_]u32{ 1, 7, 13, 19, 25 };
    const max_tok: u32 = 14;

    // AR reference.
    var ar_ids: std.ArrayList(u32) = .empty;
    defer ar_ids.deinit(gpa);
    eng.reset();
    try eng.forward(&prompt, @intCast(prompt.len - 1));
    var tok = try eng.next(@intCast(prompt.len - 1));
    try ar_ids.append(gpa, tok);
    while (ar_ids.items.len < max_tok) {
        try eng.forward(&.{tok}, 0);
        tok = try eng.next(0);
        try ar_ids.append(gpa, tok);
    }

    // SpecEngine single-CB greedy path across d=1,2,3 and forced rejection at draft index 1.
    for ([_]struct { d: u32, rej: ?u32 }{
        .{ .d = 1, .rej = null },
        .{ .d = 2, .rej = null },
        .{ .d = 3, .rej = null },
        .{ .d = 3, .rej = 1 },
    }) |tc| {
        var spec = try nemo_spec.SpecEngine.init(gpa, &eng, &store, cfg_json, .{ .fixed_depth = tc.d, .enable_context_copy = false, .draft_vocab = 0, .force_reject_at = tc.rej });
        defer spec.deinit();
        eng.reset();
        _ = try spec.prefill(&eng, &prompt);
        const first = try eng.next(eng.out_end -| 1);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(gpa);
        _ = try spec.decodeWithOptions(&eng, null, first, max_tok, .{ .stop_on_eos = false }, &got);
        try testing.expectEqualSlices(u32, ar_ids.items, got.items);

        // Also compare encodeDraftAsync draft IDs bit-for-bit against sync foldAndDraft.
        var sync_ids: [3]u32 = undefined;
        var async_ids: [3]u32 = undefined;
        spec.reset();
        eng.reset();
        _ = try spec.prefill(&eng, &prompt);
        const f_sync = try eng.next(eng.out_end -| 1);
        _ = try spec.mtp.primeSeamAndDraft(f_sync, tc.d, sync_ids[0..tc.d], null);
        spec.reset();
        eng.reset();
        _ = try spec.prefill(&eng, &prompt);
        const f_async = try eng.next(eng.out_end -| 1);
        try testing.expectEqual(f_sync, f_async);
        try eng.d2Release();
        spec.mtp.gpu_verify_toks.structs(u32)[0] = f_async;
        _ = try spec.mtp.encodeDraftAsync(true, &.{f_async}, tc.d);
        try eng.ctx.finish();
        for (0..tc.d) |j| async_ids[j] = spec.mtp.gpu_verify_toks.structs(u32)[1 + j];
        try testing.expectEqualSlices(u32, sync_ids[0..tc.d], async_ids[0..tc.d]);
    }
}

test "nemo waveA2 T=16 gdp_conv_wy_verify bit-exact parity and Engine rewindNoDrain n_keep=1,8,15" {
    if (metal.is_cuda) return error.SkipZigTest;
    const gpa = testing.allocator;
    var p_arena = std.heap.ArenaAllocator.init(gpa);
    defer p_arena.deinit();
    const a = p_arena.allocator();
    const vocab: u32, const hidden: u32, const khs: u32, const vhs: u32, const dim: u32, const v_dim: u32, const hh: u32, const taps: u32 = .{ 16, 128, 1, 1, 128, 32, 1, 4 };
    const w_defs = try a.dupe(ir.Weight, &.{
        .{ .name = "emb", .shape = &.{ vocab, hidden } },
        .{ .name = "qc", .shape = &.{ khs * dim, taps } },
        .{ .name = "kc", .shape = &.{ khs * hh * dim, taps } },
        .{ .name = "vc", .shape = &.{ vhs * hh * v_dim, taps } },
        .{ .name = "al", .shape = &.{vhs} },
        .{ .name = "db", .shape = &.{vhs} },
        .{ .name = "nw", .shape = &.{vhs * v_dim} },
        .{ .name = "head", .shape = &.{ vocab, vhs * v_dim } },
    });
    const states = try a.dupe(ir.State, &.{
        .{ .name = "tokens", .kind = .tokens, .width = 1 },
        .{ .name = "q", .kind = .scratch, .width = hidden },
        .{ .name = "k", .kind = .scratch, .width = khs * hh * dim },
        .{ .name = "v", .kind = .scratch, .width = vhs * hh * v_dim },
        .{ .name = "beta", .kind = .scratch, .width = vhs * hh },
        .{ .name = "decay", .kind = .scratch, .width = vhs },
        .{ .name = "gate", .kind = .scratch, .width = vhs * v_dim },
        .{ .name = "out", .kind = .scratch, .width = vhs * v_dim },
        .{ .name = "logits", .kind = .scratch, .width = vocab },
        .{ .name = "next", .kind = .scratch, .width = 1, .rows = 1 },
        .{ .name = "qr", .kind = .ring, .width = khs * dim, .horizon = taps - 1 },
        .{ .name = "kr", .kind = .ring, .width = khs * hh * dim, .horizon = taps - 1 },
        .{ .name = "vr", .kind = .ring, .width = vhs * hh * v_dim, .horizon = taps - 1 },
        .{ .name = "st", .kind = .recurrent, .width = vhs * v_dim * dim },
        .{ .name = "pos", .kind = .position, .width = 1 },
    });
    const ops = try a.dupe(ir.Op, &.{
        .{ .embed = .{ .table = 0, .tokens = .{ .state = 0, .width = 1 }, .out = .{ .state = 1, .width = hidden } } },
        .{ .gdp_recurrence = .{
            .q = .{ .state = 1, .width = khs * dim },
            .k = .{ .state = 1, .width = khs * hh * dim },
            .v = .{ .state = 1, .col = 0, .width = vhs * hh * v_dim },
            .beta = .{ .state = 1, .col = 32, .width = vhs * hh },
            .decay = .{ .state = 1, .col = 33, .width = vhs },
            .gate = .{ .state = 1, .col = 64, .width = vhs * v_dim },
            .q_conv_ring = 10,
            .k_conv_ring = 11,
            .v_conv_ring = 12,
            .state = 13,
            .q_conv_w = 1,
            .k_conv_w = 2,
            .v_conv_w = 3,
            .a_log = 4,
            .dt_bias = 5,
            .norm_weight = 6,
            .out = .{ .state = 7, .width = vhs * v_dim },
            .k_heads = khs,
            .v_heads = vhs,
            .k_head_dim = dim,
            .v_head_dim = v_dim,
            .num_householder = hh,
            .conv_taps = taps,
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .decay_lb = -1e9,
        } },
        .{ .linear = .{ .w = 7, .x = .{ .state = 7, .width = vhs * v_dim }, .out = .{ .state = 8, .width = vocab } } },
        .{ .argmax = .{ .x = .{ .state = 8, .width = vocab }, .out = .{ .state = 9, .width = 1 } } },
    });
    const program: ir.Program = .{
        .arena = p_arena,
        .meta = .{ .model_type = "mistral_large5", .vocab = vocab, .eos = &.{0}, .max_context = 64 },
        .weights = w_defs,
        .tables = &.{},
        .states = states,
        .ops = ops,
        .traces = &.{},
        .head_start = 2,
        .tokens = .{ .state = 0, .width = 1 },
        .logits = .{ .state = 8, .width = vocab },
        .next = .{ .state = 9, .width = 1 },
    };
    var tmp = "/tmp/nano-a2-t16-XXXXXX".*;
    const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
    defer _ = rmdir(dir);
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer _ = unlink(st_path);
    var header: std.ArrayList(u8) = .empty;
    try header.appendSlice(a, "{");
    var data_off: usize = 0;
    for (w_defs, 0..) |wd, wi| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const len_b = elems * 4;
        if (wi > 0) try header.appendSlice(a, ",");
        try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{wd.name});
        for (wd.shape, 0..) |d, di| {
            if (di > 0) try header.appendSlice(a, ",");
            try header.print(a, "{d}", .{d});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
        data_off += len_b;
    }
    try header.appendSlice(a, "}");
    const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
    defer file.close(std.Options.debug_io);
    var hdr_len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
    try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
    try file.writeStreamingAll(std.Options.debug_io, header.items);
    var prng = std.Random.DefaultPrng.init(0xA2_0016);
    for (w_defs) |wd| {
        var elems: usize = 1;
        for (wd.shape) |d| elems *= d;
        const buf = try a.alloc(f32, elems);
        for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.2;
        try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
    }
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    var store = try weights.Store.init(a, ctx, dir, 0);
    defer store.deinit();
    var prog_mut = program;
    var eng = try exec.Engine.init(gpa, &prog_mut, ctx, &store, .{ .batch = 16 }, 64);
    defer eng.deinit();
    try eng.enableNemoVerifySnaps();
    const prefix = [_]u32{ 1, 2, 3, 4 };
    const batch16 = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4 };
    const cont_tok: u32 = 9;
    for ([_]u32{ 1, 8, 15 }) |n_keep| {
        // Step-by-step reference.
        eng.reset();
        for (prefix) |t| try eng.forward(&.{t}, 0);
        for (batch16[0..n_keep]) |t| try eng.forward(&.{t}, 0);
        try eng.forward(&.{cont_tok}, 0);
        const ref_logits = try a.dupe(f32, try eng.logits(0));
        // T=16 verify + rewindNoDrain(prefix.len + n_keep).
        eng.reset();
        for (prefix) |t| try eng.forward(&.{t}, 0);
        try eng.forward(&batch16, 0);
        try eng.rewindNoDrain(@intCast(prefix.len + n_keep));
        try eng.forward(&.{cont_tok}, 0);
        const got_logits = try eng.logits(0);
        for (ref_logits, got_logits) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
    }
    // Also check direct mk_nemo_gdp_conv_wy_verify kernel at rows=16.
    var e = try Env.init(0xA2_16_16);
    defer e.deinit();
    const q_w: u32 = khs * dim;
    const k_w: u32 = khs * hh * dim;
    const v_w: u32 = vhs * hh * v_dim;
    const b_w: u32 = vhs * hh;
    const o_w: u32 = vhs * v_dim;
    const tot_row: u32 = q_w + k_w + v_w + b_w + vhs + 2 * o_w;
    const qw = try e.randW(q_w * taps, 0.4, 2, 0);
    const kw = try e.randW(k_w * taps, 0.4, 2, 0);
    const vw = try e.randW(v_w * taps, 0.4, 2, 0);
    const al = try e.randW(vhs, 0.3, 0, 0);
    const db = try e.randW(vhs, 0.2, 2, 0);
    const nw = try e.randW(o_w, 0.5, 2, 0);
    var ptrs: [6]nemo_exec.GdpPtr = .{
        .{ .p = qw.buf.address(), .off = 0 }, .{ .p = kw.buf.address(), .off = 0 },
        .{ .p = vw.buf.address(), .off = 0 }, .{ .p = al.buf.address(), .off = 0 },
        .{ .p = db.buf.address(), .off = 0 }, .{ .p = nw.buf.address(), .off = 0 },
    };
    const w_ptrs = try e.tightBuf(0, std.mem.sliceAsBytes(&ptrs));
    const st_n: usize = vhs * v_dim * dim;
    const tg: usize = v_dim * 8;
    const rows: u32 = 16;
    const cap: u32 = 19;
    const inputs = try e.a().alloc(f32, rows * tot_row);
    e.fill(inputs, 0.5);
    const st_ref = try e.alloc(st_n);
    const st_ver = try e.alloc(st_n);
    const st_hist = try e.alloc((rows - 1) * st_n);
    const rq_ref = try e.alloc(cap * q_w);
    const rk_ref = try e.alloc(cap * k_w);
    const rv_ref = try e.alloc(cap * v_w);
    const rq_ver = try e.alloc(cap * q_w);
    const rk_ver = try e.alloc(cap * k_w);
    const rv_ver = try e.alloc(cap * v_w);
    const ar_ref = try e.alloc(tot_row);
    const ar_ver = try e.alloc(rows * tot_row);
    @memset(st_ref.floats(), 0);
    @memset(st_ver.floats(), 0);
    @memset(st_hist.floats(), 0);
    @memset(rq_ref.floats(), 0);
    @memset(rk_ref.floats(), 0);
    @memset(rv_ref.floats(), 0);
    @memset(rq_ver.floats(), 0);
    @memset(rk_ver.floats(), 0);
    @memset(rv_ver.floats(), 0);
    const saved_hist = try e.a().alloc(f32, (rows - 1) * st_n);
    const saved_out = try e.a().alloc(f32, rows * o_w);
    const k_off = q_w;
    const v_off = k_off + k_w;
    const b_off = v_off + v_w;
    const d_off = b_off + b_w;
    const g_off = d_off + vhs;
    const o_off = g_off + o_w;
    for (0..rows) |r| {
        @memcpy(ar_ref.floats()[0..o_off], inputs[r * tot_row ..][0..o_off]);
        @memset(ar_ref.floats()[o_off..], 0);
        const ps: gpu.NemoParams = .{
            .addr0 = cap,
            .addr1 = cap,
            .addr2 = cap,
            .addr3 = (@as(u64, b_w) << 32) | b_off,
            .addr4 = (@as(u64, vhs) << 32) | d_off,
            .addr5 = (@as(u64, o_w) << 32) | g_off,
            .rows = 1,
            .pos = @intCast(r),
            .heads = khs,
            .kv_heads = vhs,
            .dim = dim,
            .v_dim = v_dim,
            .k = hh,
            .x_stride = q_w,
            .y_off = k_off,
            .y_stride = k_w,
            .z_off = v_off,
            .z_stride = v_w,
            .w_off = o_off,
            .w_stride = o_w,
            .u_off = taps,
            .flags = 0 | (2 << 2) | (2 << 4) | (2 << 6) | (2 << 8) | (2 << 10),
            .eps = 1e-6,
            .scale = 1e-6,
            .aux0 = -1e9,
        };
        try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv_step", &.{ ar_ref, st_ref, rq_ref, rk_ref, rv_ref, w_ptrs }, &ps, vhs * tg, tg);
        try e.ctx.finish();
        if (r + 1 < rows) @memcpy(saved_hist[r * st_n ..][0..st_n], st_ref.floats());
        @memcpy(saved_out[r * o_w ..][0..o_w], ar_ref.floats()[o_off..tot_row]);
    }
    for (0..rows) |r| {
        @memcpy(ar_ver.floats()[r * tot_row ..][0..o_off], inputs[r * tot_row ..][0..o_off]);
        @memset(ar_ver.floats()[r * tot_row + o_off ..][0..o_w], 0);
    }
    const pv: gpu.NemoParams = .{
        .addr0 = cap,
        .addr1 = cap,
        .addr2 = cap,
        .addr3 = (@as(u64, tot_row) << 32) | b_off,
        .addr4 = (@as(u64, tot_row) << 32) | d_off,
        .addr5 = (@as(u64, tot_row) << 32) | g_off,
        .rows = rows,
        .pos = 0,
        .heads = khs,
        .kv_heads = vhs,
        .dim = dim,
        .v_dim = v_dim,
        .k = hh,
        .x_stride = tot_row,
        .y_off = k_off,
        .y_stride = tot_row,
        .z_off = v_off,
        .z_stride = tot_row,
        .w_off = o_off,
        .w_stride = tot_row,
        .u_off = taps,
        .flags = 0 | (2 << 2) | (2 << 4) | (2 << 6) | (2 << 8) | (2 << 10) | 4096,
        .eps = 1e-6,
        .scale = 1e-6,
        .aux0 = -1e9,
    };
    try gpu.dispatch(e.ctx, "mk_nemo_gdp_conv_wy_verify", &.{ ar_ver, st_ver, rq_ver, rk_ver, rv_ver, w_ptrs, st_hist }, &pv, vhs * tg, tg);
    try e.ctx.finish();
    for (0..rows) |r| {
        for (saved_out[r * o_w ..][0..o_w], ar_ver.floats()[r * tot_row + o_off ..][0..o_w]) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        if (r + 1 < rows) {
            for (saved_hist[r * st_n ..][0..st_n], st_hist.floats()[r * st_n ..][0..st_n]) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
        }
    }
    for (st_ref.floats(), st_ver.floats()) |rv, gv| try testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
}

test "nemo waveB macOS 27 native fp4_e2m1 ue8m0 NAX ABI, accuracy, and throughput vs zero-TG" {
    if (metal.is_cuda) return error.SkipZigTest;
    const ctx = try gpu.openForModel("mistral_large5");
    defer ctx.deinit();
    if (!gpu.hasMpp(ctx)) {
        std.debug.print("\n[waveB] skipped: MPP disabled\n", .{});
        return error.SkipZigTest;
    }
    const feat_buf = try ctx.alloc(4);
    defer feat_buf.deinit();
    @memset(feat_buf.structs(u32), 0);
    const fp: gpu.NemoParams = .{};
    try gpu.dispatch(ctx, "mk_nemo_mpp_features", &.{feat_buf}, &fp, 1, 1);
    try ctx.finish();
    const feat_mask = feat_buf.structs(u32)[0];
    const msl_ver = feat_buf.structs(u32)[1];
    std.debug.print("\n[waveB] msl_ver={d} features=0x{x} (fp4={} multiplane={} msl41={})\n", .{
        msl_ver,
        feat_mask,
        (feat_mask & 1) != 0,
        (feat_mask & 2) != 0,
        (feat_mask & 4) != 0,
    });
    if ((feat_mask & 3) != 3) {
        try testing.expect(!gpu.hasFp4Mpp(ctx));
        if ((feat_mask & 4) != 0) return error.MissingFp4FeatureOnMsl41;
        return error.SkipZigTest;
    }
    if (!gpu.hasFp4Mpp(ctx)) {
        std.debug.print("\n[waveB] skipped: native FP4 MPP disabled on this GPU\n", .{});
        return error.SkipZigTest;
    }

    const e2m1 = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const e8m0ToF32 = struct {
        fn conv(e: u8) f32 {
            if (e == 0) return @as(f32, @bitCast(@as(u32, 0x00400000))); // 2^-127
            if (e == 255) return std.math.nan(f32);
            return @as(f32, @bitCast(@as(u32, e) << 23));
        }
    }.conv;

    // 1. Accuracy & OCP nibble-order + ue8m0 edge-value verification (M=64, N=64, K=256).
    {
        const M: u32 = 64;
        const N: u32 = 64;
        const K: u32 = 256;
        const pad_off: usize = 256;
        const a_buf = try ctx.allocBytes(pad_off + @as(usize, M) * K * 2);
        defer a_buf.deinit();
        const b_buf = try ctx.allocBytes(pad_off + @as(usize, N) * (K / 2));
        defer b_buf.deinit();
        const s_buf = try ctx.allocBytes(pad_off + @as(usize, N) * (K / 32));
        defer s_buf.deinit();
        const c_buf = try ctx.alloc(@as(usize, M) * N);
        defer c_buf.deinit();

        const edge_scales = [_]u8{ 0, 1, 127, 128, 126, 252, 253, 254 };
        var prng = std.Random.DefaultPrng.init(0xB_E2E1);
        var a_f32: [M * K]f32 = undefined;
        var b_bytes: [N * (K / 2)]u8 = undefined;
        var s_bytes: [N * (K / 32)]u8 = undefined;
        for (0..M) |m| for (0..K) |k| {
            // Keep values small so e=253/254 stay finite in FP32 dot product.
            const blk = k / 32;
            const amp: f32 = if (blk >= 5) 1.0e-38 else 0.5;
            const rv = (prng.random().float(f32) * 2.0 - 1.0) * amp;
            const hv: f16 = @floatCast(rv);
            a_f32[m * K + k] = @floatCast(hv);
            const ptr: [*]f16 = @ptrCast(@alignCast(a_buf.structs(u8).ptr + pad_off));
            ptr[m * K + k] = hv;
        };
        for (0..N) |n| {
            for (0..K / 32) |blk| {
                // First row covers all 16 E2M1 nibbles in order on blk 0..7; edge scales across blocks.
                s_bytes[n * (K / 32) + blk] = if (n < 4) edge_scales[blk] else prng.random().intRangeAtMost(u8, 125, 129);
                for (0..16) |bi| {
                    const lo: u8 = if (n == 0 and blk == 2) @intCast(bi) else prng.random().intRangeAtMost(u8, 0, 15);
                    const hi: u8 = if (n == 0 and blk == 2) @intCast((bi * 3) & 15) else prng.random().intRangeAtMost(u8, 0, 15);
                    b_bytes[n * (K / 2) + blk * 16 + bi] = lo | (hi << 4);
                }
            }
        }
        // Test 128B-aligned (0) and 16B-aligned (16) offsets on B/S.
        for ([_]usize{ 0, 16 }) |off_b| {
            @memset(b_buf.structs(u8), 0);
            @memset(s_buf.structs(u8), 0);
            @memcpy(b_buf.structs(u8)[off_b..][0..b_bytes.len], &b_bytes);
            @memcpy(s_buf.structs(u8)[off_b..][0..s_bytes.len], &s_bytes);
            @memset(c_buf.floats(), -999.0);
            const p: gpu.NemoParams = .{
                .rows = M,
                .m = N,
                .n = K,
                .x_off = @intCast(pad_off),
                .y_off = @intCast(off_b),
                .z_off = @intCast(off_b),
                .flags = 0,
            };
            const n_tgs = ((M + 63) / 64) * ((N + 63) / 64);
            try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_buf, b_buf, s_buf, c_buf }, &p, n_tgs * 128, 128);
            try ctx.finish();
            var max_rel: f64 = 0;
            var max_abs: f64 = 0;
            var worst_m: usize = 0;
            var worst_n: usize = 0;
            for (0..M) |m| for (0..N) |n| {
                var ref: f64 = 0.0;
                for (0..K / 32) |blk| {
                    var bd: f64 = 0.0;
                    for (0..16) |bi| {
                        const byte = b_bytes[n * (K / 2) + blk * 16 + bi];
                        bd += @as(f64, a_f32[m * K + blk * 32 + bi * 2]) * e2m1[byte & 15];
                        bd += @as(f64, a_f32[m * K + blk * 32 + bi * 2 + 1]) * e2m1[byte >> 4];
                    }
                    ref += bd * e8m0ToF32(s_bytes[n * (K / 32) + blk]);
                }
                const got: f64 = c_buf.floats()[m * N + n];
                const abs_e = @abs(got - ref);
                const rel_e = abs_e / @max(@abs(ref), 1e-6);
                if (abs_e > max_abs) max_abs = abs_e;
                if (rel_e > max_rel) {
                    max_rel = rel_e;
                    worst_m = m;
                    worst_n = n;
                }
            };
            std.debug.print("[waveB] fp4_e2m1 off={d}: max_abs={e:.3} max_rel={e:.3} worst=({d},{d}) got0={e:.4}\n", .{ off_b, max_abs, max_rel, worst_m, worst_n, c_buf.floats()[0] });
            try testing.expect(max_rel < 5e-3);
        }
        // Check pure isolated edge scale block (e=0, 1, 127, 252, 253, 254) one scale at a time.
        for (edge_scales) |es| {
            @memset(b_buf.structs(u8), 0);
            @memset(s_buf.structs(u8), 0);
            const ap: [*]f16 = @ptrCast(@alignCast(a_buf.structs(u8).ptr));
            for (0..M * K) |i| ap[i] = 0.0;
            // Put +values (0..7) on row 0, -values (8..15) on row 1 (sum=18.0 / -18.0).
            const a_val: f16 = if (es >= 252) 0.015625 else 1.0;
            for (0..8) |bi| b_buf.structs(u8)[bi] = @intCast((bi * 2) | (((bi * 2) + 1) << 4));
            for (0..8) |k| ap[k] = a_val;
            for (8..16) |k| ap[k] = 0.0;
            for (0..16) |k| ap[K + k] = if (k >= 8) a_val else 0.0;
            s_buf.structs(u8)[0] = es;
            @memset(c_buf.floats(), 0);
            const p: gpu.NemoParams = .{ .rows = M, .m = N, .n = K, .x_off = 0, .y_off = 0, .z_off = 0, .flags = 0 };
            try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_buf, b_buf, s_buf, c_buf }, &p, 128, 128);
            try ctx.finish();
            const exp_pos: f64 = 18.0 * @as(f64, @floatCast(a_val)) * e8m0ToF32(es);
            const exp_neg: f64 = -18.0 * @as(f64, @floatCast(a_val)) * e8m0ToF32(es);
            const got_pos: f64 = c_buf.floats()[0];
            const got_neg: f64 = c_buf.floats()[N];
            const err_pos = @abs(got_pos - exp_pos) / @max(@abs(exp_pos), 1e-45);
            const err_neg = @abs(got_neg - exp_neg) / @max(@abs(exp_neg), 1e-45);
            std.debug.print("[waveB] edge e={d:3}: pos={e:.4}/{e:.4} (rel={e:.2}) neg={e:.4}/{e:.4} (rel={e:.2})\n", .{ es, got_pos, exp_pos, err_pos, got_neg, exp_neg, err_neg });
            if (es == 0) {
                try testing.expect(got_pos == 0.0 and got_neg == 0.0);
            } else {
                try testing.expect(err_pos < 1e-6 and err_neg < 1e-6);
            }
        }
    }

    // 2. Microbenchmark w1 (N=4096, K=768) & w2 (N=768, K=4096) at M=16,32,64,128,256 vs zero-TG grouped NAX.
    const Shape = struct { name: []const u8, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .name = "w1", .n = 4096, .k = 768 },
        .{ .name = "w2", .n = 768, .k = 4096 },
    };
    const ms = [_]u32{ 16, 32, 64, 128, 256 };
    for (shapes) |sh| {
        const w_bytes = @as(usize, sh.n) * (sh.k / 2);
        const s_bytes = @as(usize, sh.n) * (sh.k / 32);
        const w_buf = try ctx.allocBytes(w_bytes);
        defer w_buf.deinit();
        const s_buf = try ctx.allocBytes(s_bytes);
        defer s_buf.deinit();
        var prng = std.Random.DefaultPrng.init(0xB_9999);
        for (w_buf.structs(u8)) |*v| v.* = prng.random().int(u8);
        for (s_buf.structs(u8)) |*v| v.* = prng.random().intRangeAtMost(u8, 125, 128);
        var tbl = try nemo_packed.ExpertTable.initStacked(
            testing.allocator,
            ctx,
            stackedW(w_buf, &.{ 1, sh.n, sh.k / 2 }, 0, w_bytes),
            stackedW(s_buf, &.{ 1, sh.n, sh.k / 32 }, 0, s_bytes),
            1,
            sh.n,
            sh.k,
        );
        defer tbl.deinit();
        try ctx.resident(w_buf);
        try ctx.resident(s_buf);
        try tbl.resident(ctx);

        for (ms) |M| {
            const a_half = try ctx.allocBytes(@as(usize, M) * sh.k * 2);
            defer a_half.deinit();
            const a_bf16 = try ctx.allocBytes(@as(usize, M) * sh.k * 2);
            defer a_bf16.deinit();
            const c_out = try ctx.alloc(@as(usize, M) * sh.n);
            defer c_out.deinit();
            const mid_bf16 = try ctx.allocBytes(@as(usize, M) * sh.n * 2);
            defer mid_bf16.deinit();
            const meta = try ctx.alloc(64 + M * 4);
            defer meta.deinit();
            const row_map = try ctx.alloc(M);
            defer row_map.deinit();
            const ind = try ctx.alloc(16);
            defer ind.deinit();
            @memset(a_half.structs(u8), 0x38); // 0.5h
            @memset(a_bf16.structs(u8), 0x3f);
            const rm = row_map.structs(u32);
            for (0..M) |i| rm[i] = @intCast(i);
            const bm: u32 = if (M <= 16) 16 else if (M <= 32) 32 else 64;
            const m_tiles = (M + bm - 1) / bm;
            const n_tiles = (sh.n + 63) / 64;
            const mw = meta.structs(u32);
            @memset(mw, 0);
            mw[0] = m_tiles; // total_tiles
            mw[1] = bm; // bm
            mw[4] = 0; // offsets[0]
            mw[5] = m_tiles; // cursor[0]
            const tile_base: usize = (4 + 2 * 1 + 3) & ~@as(usize, 3); // 8
            for (0..m_tiles) |mt| {
                const start: u32 = @intCast(mt * bm);
                mw[tile_base + mt * 4 + 0] = start;
                mw[tile_base + mt * 4 + 1] = 0; // eid
                mw[tile_base + mt * 4 + 2] = @min(bm, M - start);
                mw[tile_base + mt * 4 + 3] = 0;
            }
            const iw = ind.structs(u32);
            @memset(iw, 0);
            iw[0] = m_tiles * n_tiles;
            iw[1] = 1;
            iw[2] = 1;
            iw[4] = m_tiles * n_tiles;
            iw[5] = 1;
            iw[6] = 1;
            try ctx.resident(meta);
            try ctx.resident(row_map);
            try ctx.resident(ind);
            try ctx.resident(a_half);
            try ctx.resident(a_bf16);
            try ctx.resident(c_out);
            try ctx.resident(mid_bf16);

            const total_flops = 2.0 * @as(f64, M) * @as(f64, sh.n) * @as(f64, sh.k);
            const flag: u32 = if (bm == 64) 0 else if (bm == 32) 1 else 2;
            const pn: gpu.NemoParams = .{ .rows = M, .m = sh.n, .n = sh.k, .k = 1, .topk = 1, .capacity = m_tiles, .u_off = bm, .flags = flag, .aux0 = 16.0 };
            const grid_fp4 = m_tiles * n_tiles * 128;

            // Native FP4 (median of 9 batches of 50 via wall clock after 5 warmup).
            for (0..5) |_| {
                try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_half, w_buf, s_buf, c_out }, &pn, grid_fp4, 128);
            }
            try ctx.finish();
            var times_fp4: [9]f64 = undefined;
            for (&times_fp4) |*t| {
                const t0 = try @import("io.zig").now();
                for (0..50) |_| {
                    try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_half, w_buf, s_buf, c_out }, &pn, grid_fp4, 128);
                }
                try ctx.finish();
                t.* = ((try @import("io.zig").now()) - t0) * 1e6 / 50.0;
            }
            std.mem.sort(f64, &times_fp4, {}, std.sort.asc(f64));
            const us_fp4 = times_fp4[4];

            // Zero-TG BF16 grouped NAX baseline (same shape, single expert, pre-sorted meta).
            const kn_z: [:0]const u8 = if (std.mem.eql(u8, sh.name, "w1"))
                (if (bm == 16) "mk_nemo_mxfp4_up_grouped_nax_bm16" else if (bm == 32) "mk_nemo_mxfp4_up_grouped_nax_bm32" else "mk_nemo_mxfp4_up_grouped_nax")
            else
                (if (bm == 16) "mk_nemo_mxfp4_down_grouped_nax_bm16" else if (bm == 32) "mk_nemo_mxfp4_down_grouped_nax_bm32" else "mk_nemo_mxfp4_down_grouped_nax");
            const tg_z: usize = if (bm == 64) 128 else 64;
            const p_z: gpu.NemoParams = .{ .rows = M, .m = sh.n, .n = sh.k, .k = 1, .topk = 1, .capacity = m_tiles, .u_off = bm, .flags = 1, .aux0 = 16.0 };
            for (0..5) |_| {
                if (std.mem.eql(u8, sh.name, "w1")) {
                    try gpu.dispatchIndirect(ctx, kn_z, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, row_map, mid_bf16 }, &p_z, ind, 0, tg_z);
                } else {
                    try gpu.dispatchIndirect(ctx, kn_z, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, c_out }, &p_z, ind, 16, tg_z);
                }
            }
            try ctx.finish();
            var times_z: [9]f64 = undefined;
            for (&times_z) |*t| {
                const t0 = try @import("io.zig").now();
                for (0..50) |_| {
                    if (std.mem.eql(u8, sh.name, "w1")) {
                        try gpu.dispatchIndirect(ctx, kn_z, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, row_map, mid_bf16 }, &p_z, ind, 0, tg_z);
                    } else {
                        try gpu.dispatchIndirect(ctx, kn_z, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, c_out }, &p_z, ind, 16, tg_z);
                    }
                }
                try ctx.finish();
                t.* = ((try @import("io.zig").now()) - t0) * 1e6 / 50.0;
            }
            std.mem.sort(f64, &times_z, {}, std.sort.asc(f64));
            const us_z = times_z[4];

            var us_fp4_2sg: f64 = 0;
            if (bm == 64) {
                const p2: gpu.NemoParams = .{ .rows = M, .m = sh.n, .n = sh.k, .flags = 3 };
                for (0..5) |_| try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_half, w_buf, s_buf, c_out }, &p2, m_tiles * n_tiles * 64, 64);
                try ctx.finish();
                var ts2: [9]f64 = undefined;
                for (&ts2) |*t| {
                    const t0 = try @import("io.zig").now();
                    for (0..50) |_| try gpu.dispatch(ctx, "mk_nemo_mpp_probe_fp4_e2m1", &.{ a_half, w_buf, s_buf, c_out }, &p2, m_tiles * n_tiles * 64, 64);
                    try ctx.finish();
                    t.* = ((try @import("io.zig").now()) - t0) * 1e6 / 50.0;
                }
                std.mem.sort(f64, &ts2, {}, std.sort.asc(f64));
                us_fp4_2sg = ts2[4];
            }

            std.debug.print("[waveB bench] {s} (N={d} K={d}) M={d:3} bm={d:2}: fp4_4sg={d:7.2}us ({d:5.1}TF) vs zeroTG={d:7.2}us ({d:5.1}TF) speedup={d:.2}x", .{
                sh.name, sh.n,                         sh.k, M,                          bm,
                us_fp4,  total_flops / (us_fp4 * 1e6), us_z, total_flops / (us_z * 1e6), us_z / us_fp4,
            });
            if (bm == 64) std.debug.print(" | fp4_2sg={d:7.2}us ({d:5.1}TF)", .{ us_fp4_2sg, total_flops / (us_fp4_2sg * 1e6) });
            std.debug.print("\n", .{});
        }
    }
}

test "nemo waveB grouped native fp4_e2m1 MoE up+down parity and throughput" {
    if (metal.is_cuda) return error.SkipZigTest;
    var env = try Env.init(0xB_F940);
    env.ctx.deinit();
    env.ctx = try gpu.openForModel("mistral_large5");
    defer env.deinit();
    if (!gpu.hasFp4Mpp(env.ctx)) {
        std.debug.print("\n[waveB grouped] skipped: native FP4 MPP unavailable\n", .{});
        return error.SkipZigTest;
    }

    const cases = [_]struct {
        name: []const u8,
        experts: u32,
        rows: u32,
        top_k: u32,
        hidden: u32,
        inter: u32,
        up_al: usize,
        dn_al: usize,
        expect_bm: u32,
        expect_gx: bool,
        invalid_routes: bool,
        e8m0_edges: bool,
        partial_mix: bool,
    }{
        .{ .name = "bm16_al0_n64_partial", .experts = 8, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .up_al = 0, .dn_al = 0, .expect_bm = 16, .expect_gx = false, .invalid_routes = false, .e8m0_edges = false, .partial_mix = true },
        .{ .name = "bm16_al16_n96_k96", .experts = 8, .rows = 32, .top_k = 2, .hidden = 96, .inter = 96, .up_al = 16, .dn_al = 16, .expect_bm = 16, .expect_gx = false, .invalid_routes = false, .e8m0_edges = false, .partial_mix = false },
        .{ .name = "bm32_al16_n192_partial", .experts = 4, .rows = 32, .top_k = 2, .hidden = 192, .inter = 64, .up_al = 16, .dn_al = 16, .expect_bm = 32, .expect_gx = false, .invalid_routes = false, .e8m0_edges = false, .partial_mix = true },
        .{ .name = "bm64_gx32_al0_n192", .experts = 64, .rows = 400, .top_k = 4, .hidden = 192, .inter = 64, .up_al = 0, .dn_al = 0, .expect_bm = 64, .expect_gx = true, .invalid_routes = false, .e8m0_edges = false, .partial_mix = true },
        .{ .name = "invalid_routes_al0", .experts = 8, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .up_al = 0, .dn_al = 0, .expect_bm = 16, .expect_gx = false, .invalid_routes = true, .e8m0_edges = false, .partial_mix = false },
        .{ .name = "e8m0_edges_al0", .experts = 8, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .up_al = 0, .dn_al = 0, .expect_bm = 16, .expect_gx = false, .invalid_routes = false, .e8m0_edges = true, .partial_mix = false },
        .{ .name = "mixed_up10_dn0_fp4", .experts = 8, .rows = 32, .top_k = 2, .hidden = 192, .inter = 64, .up_al = 10, .dn_al = 0, .expect_bm = 16, .expect_gx = false, .invalid_routes = false, .e8m0_edges = false, .partial_mix = false },
        .{ .name = "mixed_up0_dn10_fb", .experts = 8, .rows = 32, .top_k = 2, .hidden = 64, .inter = 64, .up_al = 0, .dn_al = 10, .expect_bm = 16, .expect_gx = false, .invalid_routes = false, .e8m0_edges = false, .partial_mix = false },
    };

    for (cases) |tc| {
        const ex = try env.a().alloc(f32, @as(usize, tc.rows) * tc.hidden);
        if (tc.e8m0_edges) {
            for (ex, 0..) |*v, i| {
                const sgn: f32 = if ((i & 1) == 0) 1.0 else -1.0;
                v.* = sgn * 0.015625;
            }
        } else {
            env.fill(ex, 0.25);
            for (ex) |*v| v.* = mkBf16(v.*);
        }

        const er = try env.a().alloc(f32, @as(usize, tc.rows) * tc.top_k * 2);
        const partial_counts = [_]u32{ 1, 3, 7, 13, 19, 31, 63 };
        var pr_idx: usize = 0;
        var pr_rem: u32 = 0;
        var pr_eid: u32 = 0;
        for (0..tc.rows) |r| {
            const base = r * tc.top_k * 2;
            for (0..tc.top_k) |s| {
                var eid_f: f32 = 0.0;
                if (tc.invalid_routes and ((r * tc.top_k + s) % 5 == 0)) {
                    eid_f = switch (((r * tc.top_k + s) / 5) % 3) {
                        0 => -1.0,
                        1 => std.math.nan(f32),
                        else => @floatFromInt(tc.experts),
                    };
                } else if (tc.partial_mix) {
                    if (tc.expect_bm == 64) {
                        const target = partial_counts[pr_idx % partial_counts.len];
                        eid_f = @floatFromInt(pr_eid % tc.experts);
                        pr_rem += 1;
                        if (pr_rem >= target) {
                            pr_rem = 0;
                            pr_idx += 1;
                            pr_eid += 1;
                        }
                    } else if (tc.expect_bm == 32) {
                        // Force expert buckets of sizes 1, 13, 19, 31 (total 64).
                        const pos = r * tc.top_k + s;
                        const eid: u32 = if (pos < 1) 0 else if (pos < 14) 1 else if (pos < 33) 2 else 3;
                        eid_f = @floatFromInt(eid);
                    } else {
                        // Force expert buckets of sizes 1, 3, 7, 13, 19, 21 (total 64).
                        const pos = r * tc.top_k + s;
                        const eid: u32 = if (pos < 1) 0 else if (pos < 4) 1 else if (pos < 11) 2 else if (pos < 24) 3 else if (pos < 43) 4 else 5;
                        eid_f = @floatFromInt(eid);
                    }
                } else if (tc.expect_gx) {
                    eid_f = @floatFromInt((r * tc.top_k + s) % tc.experts);
                } else {
                    eid_f = @floatFromInt((r * 3 + s) % tc.experts);
                }
                er[base + s] = eid_f;
                er[base + tc.top_k + s] = 1.0 / @as(f32, @floatFromInt(tc.top_k));
            }
        }

        const er_off: u32 = @intCast(ex.len);
        const emid_off: u32 = er_off + @as(u32, @intCast(er.len));
        const eref_off: u32 = emid_off + tc.rows * tc.top_k * tc.inter;
        const egot_off: u32 = eref_off + tc.rows * tc.hidden;
        const earena = try env.alloc(egot_off + tc.rows * tc.hidden + 16);
        @memcpy(earena.floats()[0..ex.len], ex);
        @memcpy(earena.floats()[er_off..emid_off], er);

        const ew1 = try env.randBytes(@as(usize, tc.experts) * tc.inter * (tc.hidden / 2), 0, 255);
        const es1 = try env.randBytes(@as(usize, tc.experts) * tc.inter * (tc.hidden / 32), 120, 128);
        const ew2 = try env.randBytes(@as(usize, tc.experts) * tc.hidden * (tc.inter / 2), 0, 255);
        const es2 = try env.randBytes(@as(usize, tc.experts) * tc.hidden * (tc.inter / 32), 120, 128);
        if (tc.e8m0_edges) {
            const edge_vals = [_]u8{ 1, 126, 127, 128, 252, 253, 254 };
            const s1_row = tc.hidden / 32;
            const s2_row = tc.inter / 32;
            const w1_row = tc.hidden / 2;
            const w2_row = tc.inter / 2;
            for (edge_vals, 0..) |ev, ei| {
                @memset(es1[ei * tc.inter * s1_row .. (ei + 1) * tc.inter * s1_row], ev);
                @memset(es2[ei * tc.hidden * s2_row .. (ei + 1) * tc.hidden * s2_row], ev);
                @memset(ew1[ei * tc.inter * w1_row .. (ei + 1) * tc.inter * w1_row], 0x22);
                @memset(ew2[ei * tc.hidden * w2_row .. (ei + 1) * tc.hidden * w2_row], 0x22);
            }
            // Keep expert 7 finite & moderate too.
            @memset(es1[7 * tc.inter * s1_row .. 8 * tc.inter * s1_row], 127);
            @memset(es2[7 * tc.hidden * s2_row .. 8 * tc.hidden * s2_row], 127);
        }

        const ew1_buf = try env.tightBuf(tc.up_al, ew1);
        const es1_buf = try env.tightBuf(tc.up_al, es1);
        const ew2_buf = try env.tightBuf(tc.dn_al, ew2);
        const es2_buf = try env.tightBuf(tc.dn_al, es2);
        var et1 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(ew1_buf, &.{ tc.experts, tc.inter, tc.hidden / 2 }, tc.up_al, ew1.len), stackedW(es1_buf, &.{ tc.experts, tc.inter, tc.hidden / 32 }, tc.up_al, es1.len), tc.experts, tc.inter, tc.hidden);
        defer et1.deinit();
        var et2 = try nemo_packed.ExpertTable.initStacked(env.a(), env.ctx, stackedW(ew2_buf, &.{ tc.experts, tc.hidden, tc.inter / 2 }, tc.dn_al, ew2.len), stackedW(es2_buf, &.{ tc.experts, tc.hidden, tc.inter / 32 }, tc.dn_al, es2.len), tc.experts, tc.hidden, tc.inter);
        defer et2.deinit();
        try env.res(ew1_buf, es1_buf, &et1);
        try env.res(ew2_buf, es2_buf, &et2);

        try testing.expectEqual((tc.up_al & 15) == 0, et1.all_aligned_16);
        try testing.expectEqual((tc.dn_al & 15) == 0, et2.all_aligned_16);

        const clamp_scale: f32 = if (tc.e8m0_edges) 0.01 else 4.0;
        const eup_op: @FieldType(ir.Op, "mxfp4_expert_up") = .{
            .x = .{ .state = 0, .col = 0, .width = tc.hidden },
            .routes = .{ .state = 0, .col = er_off, .width = tc.top_k * 2 },
            .out = .{ .state = 0, .col = emid_off, .width = tc.top_k * tc.inter },
            .source = .{ .per_expert = .{ .prefix = "e", .proj = .w1 } },
            .experts = tc.experts,
            .top_k = tc.top_k,
            .hidden = tc.hidden,
            .intermediate = tc.inter,
            .round_before_square = .bf16,
            .clamp_scale = clamp_scale,
        };
        const edn_op: @FieldType(ir.Op, "mxfp4_expert_down") = .{
            .x = eup_op.out,
            .routes = eup_op.routes,
            .out = .{ .state = 0, .col = egot_off, .width = tc.hidden },
            .source = .{ .per_expert = .{ .prefix = "e", .proj = .w2 } },
            .experts = tc.experts,
            .top_k = tc.top_k,
            .hidden = tc.hidden,
            .intermediate = tc.inter,
        };

        const eup_p: gpu.NemoParams = .{ .rows = tc.rows, .n = tc.hidden, .m = tc.inter, .k = tc.experts, .topk = tc.top_k, .x_off = 0, .x_stride = tc.hidden, .z_off = er_off, .z_stride = tc.top_k * 2, .y_off = emid_off, .y_stride = tc.top_k * tc.inter, .flags = 1, .aux0 = clamp_scale };
        try env.run("mk_nemo_mxfp4_up", &.{ earena, et1.weight_addrs, et1.scale_addrs, et1.weight_addrs }, &eup_p, @as(usize, tc.rows) * tc.top_k * (tc.inter / 4) * 32, 64);
        const edn_p: gpu.NemoParams = .{ .rows = tc.rows, .n = tc.inter, .m = tc.hidden, .k = tc.experts, .topk = tc.top_k, .x_off = emid_off, .x_stride = tc.top_k * tc.inter, .z_off = er_off, .z_stride = tc.top_k * 2, .y_off = eref_off, .y_stride = tc.hidden };
        try env.run("mk_nemo_mxfp4_down_reduce", &.{ earena, et2.weight_addrs, et2.scale_addrs, et2.weight_addrs }, &edn_p, @as(usize, tc.rows) * tc.hidden * tc.top_k * 32, tc.top_k * 32);

        var escratch = (try nemo_moe_prefill.Scratch.init(env.ctx, tc.rows, tc.experts, tc.top_k, tc.inter, tc.hidden)).?;
        defer escratch.deinit();
        try escratch.resident(env.ctx);
        @memset(earena.floats()[egot_off .. egot_off + tc.rows * tc.hidden], -55.0);
        const allow_fp4 = et2.all_aligned_16;
        try escratch.dispatchGroupedUp(env.ctx, earena, &et1, eup_op, .{ .off = 0, .stride = tc.hidden }, .{ .off = er_off, .stride = tc.top_k * 2 }, 0, tc.rows, true, allow_fp4);
        try escratch.dispatchGroupedDown(env.ctx, earena, &et2, edn_op, .{ .off = er_off, .stride = tc.top_k * 2 }, .{ .off = egot_off, .stride = tc.hidden }, 0, tc.rows, true);
        try env.ctx.finish();

        const emeta: []const u32 = @as([*]const u32, @ptrCast(@alignCast(escratch.meta.floats().ptr)))[0..4];
        try testing.expectEqual(tc.expect_bm, emeta[1]);
        if (tc.expect_gx) try testing.expect(emeta[0] >= 64);

        var max_abs: f64 = 0.0;
        var max_rel: f64 = 0.0;
        for (0..tc.rows * tc.hidden) |i| {
            const ref_v = earena.floats()[eref_off + i];
            const got_v = earena.floats()[egot_off + i];
            try testing.expect(std.math.isFinite(got_v));
            const abs_e = @abs(@as(f64, ref_v) - @as(f64, got_v));
            const rel_e = abs_e / @max(@abs(@as(f64, ref_v)), 1e-6);
            if (abs_e > max_abs) max_abs = abs_e;
            if (rel_e > max_rel) max_rel = rel_e;
            const tol = 1e-3 * (1.0 + @abs(@as(f64, ref_v)));
            if (abs_e > tol) {
                std.debug.print("[waveB grouped] {s} mismatch i={d}: ref={e:.6} got={e:.6} abs={e:.3} rel={e:.3}\n", .{ tc.name, i, ref_v, got_v, abs_e, rel_e });
                return error.TestExpectedApproxEq;
            }
        }
        std.debug.print("[waveB grouped] {s}: bm={d} tiles={d} valid={d} max_abs={e:.3} max_rel={e:.3}\n", .{ tc.name, emeta[1], emeta[0], emeta[2], max_abs, max_rel });
    }

    // Grouped w2 BN=128 4sg throughput microbench on M=16/32 vs zero-TG grouped NAX.
    {
        const n: u32 = 768;
        const k: u32 = 4096;
        const w_bytes = @as(usize, n) * (k / 2);
        const s_bytes = @as(usize, n) * (k / 32);
        const w_buf = try env.ctx.allocBytes(w_bytes);
        defer w_buf.deinit();
        const s_buf = try env.ctx.allocBytes(s_bytes);
        defer s_buf.deinit();
        var prng = std.Random.DefaultPrng.init(0xB_7777);
        for (w_buf.structs(u8)) |*v| v.* = prng.random().int(u8);
        for (s_buf.structs(u8)) |*v| v.* = prng.random().intRangeAtMost(u8, 125, 128);
        var tbl = try nemo_packed.ExpertTable.initStacked(testing.allocator, env.ctx, stackedW(w_buf, &.{ 1, n, k / 2 }, 0, w_bytes), stackedW(s_buf, &.{ 1, n, k / 32 }, 0, s_bytes), 1, n, k);
        defer tbl.deinit();
        try env.ctx.resident(w_buf);
        try env.ctx.resident(s_buf);
        try tbl.resident(env.ctx);
        const io = @import("io.zig");
        for ([_]u32{ 16, 32 }) |M| {
            const a_half = try env.ctx.allocBytes(@as(usize, M) * k * 2);
            defer a_half.deinit();
            const a_bf16 = try env.ctx.allocBytes(@as(usize, M) * k * 2);
            defer a_bf16.deinit();
            const y_out = try env.ctx.alloc(@as(usize, M) * n);
            defer y_out.deinit();
            const meta = try env.ctx.alloc(64);
            defer meta.deinit();
            const ind64 = try env.ctx.alloc(16);
            defer ind64.deinit();
            const ind128 = try env.ctx.alloc(16);
            defer ind128.deinit();
            @memset(a_half.structs(u8), 0x38);
            @memset(a_bf16.structs(u8), 0x3f);
            const mw = meta.structs(u32);
            @memset(mw, 0);
            mw[0] = 1;
            mw[1] = M;
            mw[2] = M;
            mw[8] = 0;
            mw[9] = 0;
            mw[10] = M;
            const iw64 = ind64.structs(u32);
            @memset(iw64, 0);
            iw64[4] = (n + 63) / 64;
            iw64[5] = 1;
            iw64[6] = 1;
            const iw128 = ind128.structs(u32);
            @memset(iw128, 0);
            iw128[4] = (n + 127) / 128;
            iw128[5] = 1;
            iw128[6] = 1;
            try env.ctx.resident(a_half);
            try env.ctx.resident(a_bf16);
            try env.ctx.resident(y_out);
            try env.ctx.resident(meta);
            try env.ctx.resident(ind64);
            try env.ctx.resident(ind128);

            const pn: gpu.NemoParams = .{ .rows = M, .m = n, .n = k, .k = 1, .topk = 1, .capacity = 1, .u_off = M };
            const fp4_kn: [:0]const u8 = if (M == 16) "mk_nemo_mxfp4_down_grouped_fp4_bm16" else "mk_nemo_mxfp4_down_grouped_fp4_bm32";
            const z_kn: [:0]const u8 = if (M == 16) "mk_nemo_mxfp4_down_grouped_nax_bm16" else "mk_nemo_mxfp4_down_grouped_nax_bm32";
            for (0..5) |_| try gpu.dispatchIndirect(env.ctx, fp4_kn, &.{ a_half, tbl.weight_addrs, tbl.scale_addrs, meta, y_out }, &pn, ind128, 16, 128);
            try env.ctx.finish();
            var ts_fp4: [9]f64 = undefined;
            for (&ts_fp4) |*t| {
                const t0 = try io.now();
                for (0..50) |_| try gpu.dispatchIndirect(env.ctx, fp4_kn, &.{ a_half, tbl.weight_addrs, tbl.scale_addrs, meta, y_out }, &pn, ind128, 16, 128);
                try env.ctx.finish();
                t.* = ((try io.now()) - t0) * 1e6 / 50.0;
            }
            std.mem.sort(f64, &ts_fp4, {}, std.sort.asc(f64));
            for (0..5) |_| try gpu.dispatchIndirect(env.ctx, z_kn, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, y_out }, &pn, ind64, 16, 64);
            try env.ctx.finish();
            var ts_z: [9]f64 = undefined;
            for (&ts_z) |*t| {
                const t0 = try io.now();
                for (0..50) |_| try gpu.dispatchIndirect(env.ctx, z_kn, &.{ a_bf16, tbl.weight_addrs, tbl.scale_addrs, tbl.weight_addrs, meta, y_out }, &pn, ind64, 16, 64);
                try env.ctx.finish();
                t.* = ((try io.now()) - t0) * 1e6 / 50.0;
            }
            std.mem.sort(f64, &ts_z, {}, std.sort.asc(f64));
            std.debug.print("[waveB w2 bench] M={d}: fp4_bn128_4sg={d:7.2}us vs zeroTG_n64={d:7.2}us speedup={d:.2}x\n", .{ M, ts_fp4[4], ts_z[4], ts_z[4] / ts_fp4[4] });
        }
    }
}

test "nemo stage5 audit regressions (sampled FR-Spec, unprimed reset, copy clamp, wy8 slot15, route2048, inkling route NaN)" {
    if (metal.is_cuda) return error.SkipZigTest;
    const sample = @import("sample.zig");
    const gpa = testing.allocator;
    var aa = std.heap.ArenaAllocator.init(gpa);
    defer aa.deinit();
    const a = aa.allocator();

    // 1. Sampled FR-Spec (temperature=0.7, draft_vocab=64 < vocab=128, repetition_penalty=1.1)
    //    and unprimed decodeWithOptions after reset() with max_d >= 1.
    {
        const cfg_json =
            \\{
            \\  "model_type": "mistral_large5",
            \\  "text_config": {
            \\    "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            \\    "head_dim": 32, "vocab_size": 128, "eos_token_id": 2, "tie_word_embeddings": true,
            \\    "max_position_embeddings": 128, "hybrid_layer_pattern": "*E", "nope": "nope",
            \\    "scoring_func": "sigmoid", "router_bias_space": "score", "num_residual_streams": 3,
            \\    "wide_residual_max_forget": 0.1, "activation_tanh_clamp_scale": 16.0,
            \\    "linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 32,
            \\    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "linear_num_householder": 1,
            \\    "index_n_heads": 2, "index_head_dim": 32, "index_topk": 8,
            \\    "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            \\    "moe_latent_size": 32, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
            \\    "num_nextn_predict_layers": 1,
            \\    "mtp_config": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
            \\  }
            \\}
        ;
        const dummy: u8 = 0;
        const cp: mistral5.Checkpoint = .{ .context = &dummy, .has = syntheticHasStacked };
        var trunk = try mistral5.build(gpa, cfg_json, cp);
        defer trunk.deinit();
        var mtp_prog = try nemo_mtp.buildProgram(gpa, cfg_json, cp);
        defer mtp_prog.deinit();

        var tmp = "/tmp/nano-st5-reg-XXXXXX".*;
        const dir = std.mem.span(mkdtemp(&tmp) orelse return error.TempDirectoryFailed);
        defer _ = rmdir(dir);
        const st_path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
        defer _ = unlink(st_path);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var wlist: std.ArrayList(ir.Weight) = .empty;
        for ([_][]const ir.Weight{ trunk.weights, mtp_prog.weights }) |ws| for (ws) |wd| {
            const gop = try seen.getOrPut(a, wd.name);
            if (!gop.found_existing) try wlist.append(a, wd);
        };
        var header: std.ArrayList(u8) = .empty;
        try header.appendSlice(a, "{");
        var data_off: usize = 0;
        for (wlist.items, 0..) |wd, wi| {
            var elems: usize = 1;
            for (wd.shape) |d| elems *= d;
            const dt_str = if (wd.raw_dtype) |rd| switch (rd) {
                .f32 => "F32",
                .u8 => "U8",
                .u32 => "U32",
                .f8_e4m3 => "F8_E4M3",
                .i64 => "I64",
            } else "F32";
            const eb: usize = if (wd.raw_dtype) |rd| switch (rd) {
                .f32, .u32 => 4,
                .u8, .f8_e4m3 => 1,
                .i64 => 8,
            } else 4;
            const len_b = elems * eb;
            if (wi > 0) try header.appendSlice(a, ",");
            try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ wd.name, dt_str });
            for (wd.shape, 0..) |d, di| {
                if (di > 0) try header.appendSlice(a, ",");
                try header.print(a, "{d}", .{d});
            }
            try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, data_off + len_b });
            data_off += len_b;
        }
        try header.appendSlice(a, "}");
        const file = try std.Io.Dir.createFileAbsolute(std.Options.debug_io, st_path, .{});
        defer file.close(std.Options.debug_io);
        var hdr_len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &hdr_len_buf, header.items.len, .little);
        try file.writeStreamingAll(std.Options.debug_io, &hdr_len_buf);
        try file.writeStreamingAll(std.Options.debug_io, header.items);
        var prng = std.Random.DefaultPrng.init(0x575_0001);
        for (wlist.items) |wd| {
            var elems: usize = 1;
            for (wd.shape) |d| elems *= d;
            switch (wd.raw_dtype orelse .f32) {
                .u8, .f8_e4m3 => {
                    const buf = try a.alloc(u8, elems);
                    const is_scale = std.mem.endsWith(u8, wd.name, ".scales") or std.mem.endsWith(u8, wd.name, ".weight_scale");
                    for (buf) |*v| v.* = if (is_scale) prng.random().intRangeAtMost(u8, 125, 128) else prng.random().intRangeAtMost(u8, 0, 0x33);
                    try file.writeStreamingAll(std.Options.debug_io, buf);
                },
                .u32 => {
                    const buf = try a.alloc(u32, elems);
                    for (buf) |*v| v.* = prng.random().int(u32);
                    try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
                },
                .i64 => {
                    const buf = try a.alloc(i64, elems);
                    @memset(buf, 0);
                    try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
                },
                .f32 => {
                    const buf = try a.alloc(f32, elems);
                    const is_norm = std.mem.indexOf(u8, wd.name, "norm") != null;
                    for (buf) |*v| v.* = if (is_norm) 1.0 + prng.random().floatNorm(f32) * 0.05 else prng.random().floatNorm(f32) * 0.1;
                    try file.writeStreamingAll(std.Options.debug_io, std.mem.sliceAsBytes(buf));
                },
            }
        }

        const ctx = try gpu.openForModel("mistral_large5");
        defer ctx.deinit();
        var store = try weights.Store.init(a, ctx, dir, 0);
        defer store.deinit();
        var eng = try exec.Engine.init(gpa, &trunk, ctx, &store, .{ .batch = 16, .dsa_nax = true, .nemo_metal4 = true }, 128);
        defer eng.deinit();
        var spec = try nemo_spec.SpecEngine.init(gpa, &eng, &store, cfg_json, .{ .fixed_depth = 2, .enable_context_copy = false, .draft_vocab = 64 });
        defer spec.deinit();

        const prompt = [_]u32{ 1, 7, 13, 19, 25 };
        eng.reset();
        spec.reset();
        _ = try spec.prefill(&eng, &prompt);
        const first = try eng.next(eng.out_end -| 1);
        var smp = try sample.Sampler.init(gpa, .{ .temperature = 0.7, .repetition_penalty = 1.1, .seed = 42 }, 128);
        defer smp.deinit(gpa);
        smp.observe(&prompt);
        var got_s: std.ArrayList(u32) = .empty;
        defer got_s.deinit(gpa);
        _ = try spec.decodeWithOptions(&eng, &smp, first, 12, .{ .stop_on_eos = false }, &got_s);
        try testing.expectEqual(@as(usize, 12), got_s.items.len);
        for (got_s.items) |tid| try testing.expect(tid < 128);

        // Unprimed decodeWithOptions after reset() with max_d >= 1 must clamp d=0 cleanly.
        eng.reset();
        spec.reset();
        var got_u: std.ArrayList(u32) = .empty;
        defer got_u.deinit(gpa);
        _ = try spec.decodeWithOptions(&eng, null, 3, 6, .{ .stop_on_eos = false }, &got_u);
        try testing.expectEqual(@as(usize, 6), got_u.items.len);
        try testing.expectEqual(@as(u32, 5), eng.position);
        for (got_u.items) |tid| try testing.expect(tid < 128);
    }

    var env = try Env.init(0x575_0002);
    defer env.deinit();

    // 2. mk_nemo_copy_u32 clamps out-of-range sentinel 0xffffffffu to 0 while keeping src untouched.
    {
        const src = try env.alloc(4);
        const dst = try env.alloc(4);
        src.structs(u32)[0] = 5;
        src.structs(u32)[1] = 0xffffffff;
        src.structs(u32)[2] = 64;
        src.structs(u32)[3] = 63;
        @memset(dst.structs(u32), 99);
        const p: gpu.NemoParams = .{ .rows = 4, .n = 64, .x_off = 0, .y_off = 0, .y_stride = 1 };
        try env.run("mk_nemo_copy_u32", &.{ src, dst }, &p, 4, 4);
        try testing.expectEqualSlices(u32, &.{ 5, 0xffffffff, 64, 63 }, src.structs(u32));
        try testing.expectEqualSlices(u32, &.{ 5, 0, 0, 63 }, dst.structs(u32));
    }

    // 3. mk_nemo_gdp_wy8 rows=16 with 15-slot state_hist must NOT write slot 15.
    {
        const kh: u32 = 1;
        const vh: u32 = 1;
        const dk: u32 = 128;
        const dv: u32 = 32;
        const hh: u32 = 3;
        const rows: u32 = 16;
        const q_w = kh * dk;
        const k_w = kh * hh * dk;
        const v_w = vh * hh * dv;
        const b_w = vh * hh;
        const o_w = vh * dv;
        const row_w = b_w + vh + o_w;
        const arena = try env.alloc(rows * row_w);
        env.fill(arena.floats(), 0.1);
        const conv_tmp = try env.ctx.allocBytes(@as(usize, rows) * (q_w + k_w + v_w) * 2);
        defer conv_tmp.deinit();
        @memset(conv_tmp.structs(u16), 0x3c00);
        const st = try env.alloc(vh * dv * dk);
        @memset(st.floats(), 0);
        const st_hist = try env.alloc(rows * vh * dv * dk); // 16 slots; slot 15 is guard!
        const guard_bits: u32 = 0xDEADBEEF;
        const slot15 = st_hist.structs(u32)[15 * vh * dv * dk .. 16 * vh * dv * dk];
        @memset(slot15, guard_bits);
        const a_log = try env.randW(vh, 0.2, 0, 0);
        const dt_bias = try env.randW(vh, 0.2, 0, 0);
        const p: gpu.NemoParams = .{
            .addr0 = 0,
            .addr1 = 0,
            .addr3 = (@as(u64, row_w) << 32) | 0,
            .addr4 = (@as(u64, row_w) << 32) | b_w,
            .rows = rows,
            .heads = kh,
            .kv_heads = vh,
            .dim = dk,
            .v_dim = dv,
            .k = hh,
            .n = q_w,
            .m = k_w,
            .capacity = v_w,
            .w_off = b_w + vh,
            .w_stride = row_w,
            .flags = 64, // snapshot bit
            .eps = 1e-6,
            .aux0 = -1e9,
        };
        try env.run("mk_nemo_gdp_wy8", &.{ conv_tmp, arena, st, a_log.buf, dt_bias.buf, st_hist }, &p, 256, 256);
        for (slot15) |w| try testing.expectEqual(guard_bits, w);
        // Slot 14 must have been written with non-zero state.
        var slot14_nz = false;
        for (st_hist.structs(u32)[14 * vh * dv * dk .. 15 * vh * dv * dk]) |w| {
            if (w != 0) slot14_nz = true;
        }
        try testing.expect(slot14_nz);
    }

    // 4. mk_nemo_route_topk scans up to 2048 experts (test experts = 1536, winners in [1024, 1536)).
    {
        const n: u32 = 1536;
        const tk: u32 = 4;
        const arena = try env.alloc(n + tk * 2);
        const corr = try env.randW(n, 0.0, 0, 0);
        @memset(corr.buf.floats(), 0);
        for (0..n) |i| arena.floats()[i] = -2.0;
        const expected = [_]u32{ 1400, 1200, 1535, 1025 };
        for (expected, 0..) |eid, k| arena.floats()[eid] = 10.0 - @as(f32, @floatFromInt(k));
        const p: gpu.NemoParams = .{ .rows = 1, .n = n, .topk = tk, .x_off = 0, .x_stride = n, .y_off = n, .y_stride = tk * 2, .flags = 0, .eps = 1e-6, .scale = 1.0 };
        try env.run("mk_nemo_route_topk", &.{ arena, corr.buf }, &p, 256, 256);
        for (expected, 0..) |eid, k| try testing.expectEqual(eid, @as(u32, @intFromFloat(arena.floats()[n + k])));
    }

    // 5. mk_route_topk (inkling_ops.metal) handles all non-finite / -INFINITY biased entries without OOB, NaN, or duplicates.
    {
        const n: u32 = 12;
        const tk: u32 = 4;
        const arena = try env.alloc(n + tk * 2);
        const corr = try env.alloc(n);
        const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = n, .ys = tk * 2, .n = n, .m = tk, .eps = 1e-6, .scale = 1.0 };
        for (0..2) |subcase| {
            for (0..n) |i| {
                if (subcase == 0) {
                    // Subcase A: mixed NaN logit and -inf bias (every biased score is NaN or -inf).
                    arena.floats()[i] = if ((i & 1) == 0) std.math.nan(f32) else 0.0;
                    corr.floats()[i] = if ((i & 1) == 0) 0.0 else -std.math.inf(f32);
                } else {
                    // Subcase B: all-NaN logits with zero correction.
                    arena.floats()[i] = std.math.nan(f32);
                    corr.floats()[i] = 0.0;
                }
            }
            @memset(arena.floats()[n..], -1.0);
            try env.run("mk_route_topk", &.{ arena, corr }, &p, 256, 256);
            for (0..tk) |k| {
                const wid_f = arena.floats()[n + k];
                try testing.expect(std.math.isFinite(wid_f));
                try testing.expectEqual(@as(u32, @intCast(k)), @as(u32, @intFromFloat(wid_f)));
                const wt = arena.floats()[n + tk + k];
                try testing.expect(std.math.isFinite(wt));
                try testing.expectEqual(@as(f32, 0.0), wt);
            }
        }
    }
}
