//! Shared Firelang FP32 greedy argmax + NEON threshold scan/filter used across `flint`, `nano`, `cohere`, and `parakeet`.
const std = @import("std");
const build_options = @import("build_options");

pub const has_fire = build_options.has_fire;
pub const has_fire_filter = build_options.has_fire and !build_options.fire_baseline;

const Extern = struct {
    extern fn fire_greedy_f32(logits: [*]const f32, len: usize) callconv(.c) u64;
};

const FilterExtern = if (has_fire_filter) struct {
    extern fn fire_next_ge_f32(logits: [*]const f32, start: usize, len: usize, thresh_key: u64) callconv(.c) u64;
    extern fn fire_filter_ge_f32(logits: [*]const f32, len: usize, thresh_key: u64, out: [*]u32, cap: usize) callconv(.c) u64;
} else struct {};

var cached_enabled: std.atomic.Value(u8) = .init(0);

/// Returns true when Firelang is compiled in and not explicitly disabled via
/// `NANO_USE_FIRE=0|false` or `FLINT_USE_FIRE=0|false`.
pub fn enabled() bool {
    if (!has_fire) return false;
    const cur = cached_enabled.load(.monotonic);
    if (cur != 0) return cur == 2;
    var on = true;
    for ([_][*:0]const u8{ "NANO_USE_FIRE", "FLINT_USE_FIRE" }) |key| {
        if (std.c.getenv(key)) |raw| {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.mem.eql(u8, val, "0") or std.mem.eql(u8, val, "false")) {
                on = false;
                break;
            }
        }
    }
    cached_enabled.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Returns true when Firelang NEON threshold scan/filter kernels are compiled in and enabled.
pub fn filterEnabled() bool {
    if (!has_fire_filter) return false;
    return enabled();
}

/// Maps any IEEE-754 FP32 value to a strictly order-preserving unsigned key (-0.0 == +0.0).
pub inline fn f32ToKey(v: f32) u64 {
    const bits: u32 = @bitCast(v);
    return if (bits < 0x8000_0000)
        @as(u64, bits) + 0x8000_0000
    else
        @as(u64, 0x1_0000_0000) - @as(u64, bits);
}

/// Computes the earliest index of the maximum finite FP32 value, rejecting any NaN/Inf.
pub fn greedy(logits: []const f32) !u32 {
    if (!has_fire) unreachable;
    if (logits.len == 0) return error.EmptyLogits;
    const res = Extern.fire_greedy_f32(logits.ptr, logits.len);
    if (res == std.math.maxInt(u64) or res >= logits.len) return error.NonFiniteLogits;
    return @intCast(res);
}

/// Returns the Fire argmax index or null when Fire is disabled, input is empty, or non-finite.
pub fn greedyRaw(logits: []const f32) ?u32 {
    if (!has_fire or logits.len == 0) return null;
    const res = Extern.fire_greedy_f32(logits.ptr, logits.len);
    if (res >= logits.len) return null;
    return @intCast(res);
}

/// Returns the first index `>= start` where `logits[idx] >= thresh` (or `logits.len`).
pub fn nextGe(logits: []const f32, start: usize, thresh: f32) usize {
    if (start >= logits.len) return logits.len;
    if (has_fire_filter) {
        if (enabled() and std.math.isFinite(thresh)) {
            const res = FilterExtern.fire_next_ge_f32(logits.ptr, start, logits.len, f32ToKey(thresh));
            return @intCast(@min(res, logits.len));
        }
    }
    for (start..logits.len) |i| {
        if (logits[i] >= thresh) return i;
    }
    return logits.len;
}

/// Returns the first index `>= start` where `logits[idx] > thresh` (or `logits.len`).
pub fn nextGt(logits: []const f32, start: usize, thresh: f32) usize {
    if (start >= logits.len) return logits.len;
    if (has_fire_filter) {
        if (enabled() and std.math.isFinite(thresh)) {
            const res = FilterExtern.fire_next_ge_f32(logits.ptr, start, logits.len, f32ToKey(thresh) + 1);
            return @intCast(@min(res, logits.len));
        }
    }
    for (start..logits.len) |i| {
        if (logits[i] > thresh) return i;
    }
    return logits.len;
}

pub const FilterPrefixResult = struct {
    count: usize,
    overflow: bool,
};

/// Writes up to `out.len` finite indices `>= thresh` into `out`.
/// Returns `null` when disabled, `thresh` is non-finite, or `out.len == 0`.
pub fn filterGePrefix(logits: []const f32, thresh: f32, out: []u32) ?FilterPrefixResult {
    if (logits.len == 0) return .{ .count = 0, .overflow = false };
    if (!has_fire_filter or out.len == 0) return null;
    if (!enabled() or !std.math.isFinite(thresh)) return null;
    const count = FilterExtern.fire_filter_ge_f32(logits.ptr, logits.len, f32ToKey(thresh), out.ptr, out.len);
    if (count > out.len) return .{ .count = out.len, .overflow = true };
    return .{ .count = @intCast(count), .overflow = false };
}

/// Writes all indices with finite `logits[i] >= thresh` into `out[0..cap]`.
/// Returns the written count, or `null` when disabled, `thresh` is non-finite, or `out` overflows.
pub fn filterGe(logits: []const f32, thresh: f32, out: []u32) ?usize {
    const res = filterGePrefix(logits, thresh, out) orelse return null;
    if (res.overflow) return null;
    return res.count;
}
