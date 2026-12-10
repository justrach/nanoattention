//! Cohere Transcribe 2.0 Nano Metal bridge wrapper over shared `src/metal.m`.
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;

extern fn fm_open_fast_hybrid([*:0]const u8, ?[*:0]const u8) ?*anyopaque;
extern fn fm_error() [*:0]const u8;
extern fn fm_is_metal4(*anyopaque) c_int;
extern fn fm_mpp_mode(*anyopaque) c_int;
extern fn fm_is_apple10(*anyopaque) c_int;
extern fn fm_d2_dispatch(*anyopaque, [*:0]const u8, [*]const *anyopaque, usize, *const anyopaque, usize, usize, usize, c_int) c_int;
extern fn fm_d2_dispatch_indirect(*anyopaque, [*:0]const u8, [*]const *anyopaque, usize, *const anyopaque, usize, *anyopaque, usize, usize, c_int) c_int;
extern fn fm_d2_can_spin_async(*anyopaque) c_int;
extern fn fm_d2_commit(*anyopaque) c_int;
extern fn fm_d2_drain(*anyopaque, usize) c_int;

const d2_flag_barrier: c_int = 1;
const d2_flag_no_barrier: c_int = 4;

const source = @embedFile("kernels.metal");
const mpp_source = @embedFile("kernels_mpp.metal");

/// Returns true when the context initialized the Metal 4 runtime command queue.
pub fn isMetal4(ctx: metal.Context) bool {
    return fm_is_metal4(ctx.handle) != 0;
}

/// Returns the active Cohere MPP mode (0 = off, 1 = full rows >= 9, 2 = hybrid rows >= 200).
pub fn mppMode(ctx: metal.Context) u8 {
    const mode = fm_mpp_mode(ctx.handle);
    return if (mode > 0) @intCast(mode) else 0;
}

/// Returns true on Apple10+ GPUs (M5 / NAX tensor hardware).
pub fn isApple10(ctx: metal.Context) bool {
    return fm_is_apple10(ctx.handle) != 0;
}

/// Human-readable active backend identifier for CLI inspection and JSON output.
pub fn backendName(ctx: metal.Context) []const u8 {
    return switch (mppMode(ctx)) {
        0 => if (isMetal4(ctx)) "metal4" else "metal3",
        1 => if (isMetal4(ctx)) "metal4+mpp" else "metal3+mpp",
        else => if (isMetal4(ctx)) "metal4+mpp-hybrid" else "metal3+mpp-hybrid",
    };
}

/// Mirror of `CK` in `kernels.metal`.
pub const Params = extern struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
    bias: u64 = 0,
    w2: u64 = 0,
    s2: u64 = 0,
    b2: u64 = 0,
    bias2: u64 = 0,
    w3: u64 = 0,
    s3: u64 = 0,
    b3: u64 = 0,
    bias3: u64 = 0,
    rows: u32 = 0,
    x: u32 = 0,
    xs: u32 = 0,
    y: u32 = 0,
    ys: u32 = 0,
    n: u32 = 0,
    m: u32 = 0,
    flags: u32 = 0,
    z: u32 = 0,
    zs: u32 = 0,
    v: u32 = 0,
    vs: u32 = 0,
    heads: u32 = 0,
    kv_heads: u32 = 0,
    dim: u32 = 0,
    group_size: u32 = 64,
    pos: u32 = 0,
    y2: u32 = 0,
    y3: u32 = 0,
    m2: u32 = 0,
    m3: u32 = 0,
    scale: f32 = 0,
    eps: f32 = 0,
    theta: f32 = 10000.0,
};

comptime {
    if (@sizeOf(Params) != 192) @compileError("CK / gpu.Params size mismatch");
}

pub const flag_bias: u32 = 1;
pub const flag_silu: u32 = 2;
pub const flag_add: u32 = 4;
pub const flag_scale: u32 = 8;
pub const flag_no_rope: u32 = 16;
pub const flag_indirect_tok: u32 = 32;
pub const flag_mel_norm: u32 = 64;
pub const flag_norm: u32 = 128;
pub const flag_argmax: u32 = 256;
pub const flag_half_out: u32 = 512;

pub const tile_rows = 32;
pub const tile_outputs = 64;
pub const tile_threads = 128;

pub const TileMode = enum { t16x32, t8x32, t32x32, t32x64, t32x64h, t16x32h, t16x32hx, t_tg_auto, t_xs_16x32, t_hx_8x32 };

pub fn q8Tiles8x32(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 7) / 8) * (outputs / 32);
}

pub fn q8Tiles16x32(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 15) / 16) * (outputs / 32);
}

pub fn q8Tiles16x64(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 15) / 16) * (outputs / 64);
}

pub fn q8Tiles32x32(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 31) / 32) * (outputs / 32);
}

pub fn q8Tiles32x64(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 31) / 32) * (outputs / 64);
}

pub fn q8Tiles64x32(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 63) / 64) * (outputs / 32);
}

pub fn mppTiles(rows: u32, outputs: u32, tm: u32, tn: u32) usize {
    return @as(usize, (rows + tm - 1) / tm) * ((outputs + tn - 1) / tn);
}

/// Returns the last thread-local Metal bridge error string.
pub fn lastError() []const u8 {
    return std.mem.span(fm_error());
}

fn failure() error{MetalFailure} {
    std.debug.print("Metal: {s}\n", .{std.mem.span(fm_error())});
    return error.MetalFailure;
}

pub fn open() !metal.Context {
    const handle = fm_open_fast_hybrid(source, mpp_source);
    return .{ .handle = handle orelse return failure() };
}

pub fn dispatch(ctx: metal.Context, kernel: [:0]const u8, buffers: []const metal.Buffer, p: *const Params, threads: usize, group: usize) !void {
    if (buffers.len > 8 or threads == 0) return error.InvalidDispatch;
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_d2_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(Params), threads, group, 0) == 0) return failure();
}

pub fn dispatchNoBarrier(ctx: metal.Context, kernel: [:0]const u8, buffers: []const metal.Buffer, p: *const Params, threads: usize, group: usize) !void {
    if (buffers.len > 8 or threads == 0) return error.InvalidDispatch;
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_d2_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(Params), threads, group, d2_flag_no_barrier) == 0) return failure();
}

pub fn dispatchIndirect(ctx: metal.Context, kernel: [:0]const u8, buffers: []const metal.Buffer, p: *const Params, indirect_buf: metal.Buffer, indirect_off: usize, group: usize) !void {
    if (buffers.len > 8) return error.InvalidDispatch;
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_d2_dispatch_indirect(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(Params), indirect_buf.handle, indirect_off, group, 0) == 0) return failure();
}

pub fn dispatchIndirectWithBarrier(ctx: metal.Context, kernel: [:0]const u8, buffers: []const metal.Buffer, p: *const Params, indirect_buf: metal.Buffer, indirect_off: usize, group: usize) !void {
    if (buffers.len > 8) return error.InvalidDispatch;
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_d2_dispatch_indirect(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(Params), indirect_buf.handle, indirect_off, group, d2_flag_barrier) == 0) return failure();
}

pub fn canAsync(ctx: metal.Context) bool {
    return fm_d2_can_spin_async(ctx.handle) != 0;
}

pub fn commitAsync(ctx: metal.Context) !void {
    if (fm_d2_commit(ctx.handle) == 0) return failure();
}

pub fn drainAsync(ctx: metal.Context, keep: usize) !void {
    if (fm_d2_drain(ctx.handle, keep) == 0) return failure();
}

pub const Lin = struct {
    w: u64,
    s: u64 = 0,
    b: u64 = 0,
    bias: u64 = 0,
    n: u32,
    m: u32,
    group_size: u32 = 0,
    biased: bool = false,
};

pub const Binder = struct {
    store: *const weights.Store,

    pub fn f32s(self: Binder, tensor: []const u8, shape: []const usize) !u64 {
        const w = try self.store.get(tensor, shape);
        if (w.tensor.dtype != .f32 or w.tensor.offset % 4 != 0) return error.UnsupportedTensorLayout;
        return w.tensor.offset;
    }

    pub fn linearQ8(self: Binder, prefix: []const u8, n: usize, m: usize, biased: bool) !Lin {
        var buf: [160]u8 = undefined;
        const w = try self.store.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}), &.{ m, n });
        defer if (w.quant != null) self.store.allocator.free(w.tensor.shape);
        const q = w.quant orelse return error.UnsupportedTensorLayout;
        if (q.bits != 8 or (q.group_size != 32 and q.group_size != 64) or q.scale_dtype != 1 or q.bias_dtype != 1 or
            w.tensor.dtype != .u8 or q.scale_offset % 2 != 0 or q.bias_offset % 2 != 0) return error.UnsupportedTensorLayout;
        var l: Lin = .{
            .w = w.tensor.offset,
            .s = q.scale_offset,
            .b = q.bias_offset,
            .n = @intCast(n),
            .m = @intCast(m),
            .group_size = q.group_size,
            .biased = biased,
        };
        if (biased) l.bias = try self.f32s(try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}), &.{m});
        return l;
    }

    pub fn linearF32(self: Binder, prefix: []const u8, n: usize, m: usize, biased: bool) !Lin {
        var buf: [160]u8 = undefined;
        const w_off = try self.f32s(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}), &.{ m, n });
        return .{
            .w = w_off,
            .n = @intCast(n),
            .m = @intCast(m),
            .biased = biased,
            .bias = if (biased) try self.f32s(try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}), &.{m}) else 0,
        };
    }
};

test "cohere Metal kernel library compiles and executes probe" {
    const ctx = try open();
    defer ctx.deinit();
    const arena = try ctx.alloc(64);
    defer arena.deinit();
    @memset(arena.floats(), -1);
    try dispatch(ctx, "co_probe", &.{arena}, &.{ .rows = 8, .y = 16, .scale = 0.5 }, 32, 32);
    try ctx.finish();
    try std.testing.expectEqual(@as(f32, 3.5), arena.floats()[16 + 7]);
    try std.testing.expectEqual(@as(f32, -1), arena.floats()[16 + 8]);
}
