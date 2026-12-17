//! Shared default checked Firelang FP32 greedy argmax + NEON threshold scan/filter used across `flint`, `nano`, `cohere`, and `parakeet`.
const std = @import("std");
const build_options = @import("build_options");

pub const has_fire = build_options.has_fire;
pub const has_fire_filter = build_options.has_fire and !build_options.fire_baseline;

const fire_greedy = if (has_fire_filter) @import("fire_greedy") else struct {};
const fire_next_ge = if (has_fire_filter) @import("fire_next_ge") else struct {};
const fire_filter_ge = if (has_fire_filter) @import("fire_filter_ge") else struct {};

const BaselineExtern = if (has_fire and build_options.fire_baseline) struct {
    extern fn fire_greedy_f32(logits: [*]const f32, len: usize) callconv(.c) u64;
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

/// Computes the earliest index of the maximum finite FP32 value, rejecting empty slices and NaN/Inf.
pub fn greedy(logits: []const f32) !u32 {
    if (!has_fire) unreachable;
    if (build_options.fire_baseline) {
        if (logits.len == 0) return error.EmptyLogits;
        const res = BaselineExtern.fire_greedy_f32(logits.ptr, logits.len);
        if (res == std.math.maxInt(u64) or res >= logits.len) return error.NonFiniteLogits;
        return @intCast(res);
    }
    const res = fire_greedy.call(fire_greedy.Words.fromF32(logits)) catch return error.NonFiniteLogits;
    if (res == std.math.maxInt(u64) - 1) return error.EmptyLogits;
    if (res == std.math.maxInt(u64) or res >= logits.len) return error.NonFiniteLogits;
    return @intCast(res);
}

/// Returns the Fire argmax index or null when Fire is disabled, input is empty, or non-finite.
pub fn greedyRaw(logits: []const f32) ?u32 {
    if (!has_fire) return null;
    if (build_options.fire_baseline) {
        if (logits.len == 0) return null;
        const res = BaselineExtern.fire_greedy_f32(logits.ptr, logits.len);
        if (res >= logits.len) return null;
        return @intCast(res);
    }
    const res = fire_greedy.call(fire_greedy.Words.fromF32(logits)) catch return null;
    if (res >= logits.len) return null;
    return @intCast(res);
}

/// Returns the first index `>= start` where `logits[idx] >= thresh` (or `logits.len`).
pub fn nextGe(logits: []const f32, start: usize, thresh: f32) usize {
    if (has_fire_filter and enabled()) {
        const thresh_bits: u64 = @as(u32, @bitCast(thresh));
        const res = fire_next_ge.call(fire_next_ge.Words.fromF32(logits), start, thresh_bits, false) catch logits.len;
        return @intCast(res);
    }
    for (@min(start, logits.len)..logits.len) |i| {
        if (logits[i] >= thresh) return i;
    }
    return logits.len;
}

/// Returns the first index `>= start` where `logits[idx] > thresh` (or `logits.len`).
pub fn nextGt(logits: []const f32, start: usize, thresh: f32) usize {
    if (has_fire_filter and enabled()) {
        const thresh_bits: u64 = @as(u32, @bitCast(thresh));
        const res = fire_next_ge.call(fire_next_ge.Words.fromF32(logits), start, thresh_bits, true) catch logits.len;
        return @intCast(res);
    }
    for (@min(start, logits.len)..logits.len) |i| {
        if (logits[i] > thresh) return i;
    }
    return logits.len;
}

pub const FilterPrefixResult = struct {
    count: usize,
    overflow: bool,
};

/// Writes up to `out.len` finite indices `>= thresh` into `out`.
/// Returns `null` when disabled, `out.len == 0` overflows, or slices alias/fail validation.
pub fn filterGePrefix(logits: []const f32, thresh: f32, out: []u32) ?FilterPrefixResult {
    if (!has_fire_filter or !enabled()) return null;
    const thresh_bits: u64 = @as(u32, @bitCast(thresh));
    const count = fire_filter_ge.call(
        fire_filter_ge.Words.fromF32(logits),
        thresh_bits,
        fire_filter_ge.MutWords.fromSlice(out),
    ) catch return null;
    if (count > out.len) {
        if (out.len == 0) return null;
        return .{ .count = out.len, .overflow = true };
    }
    return .{ .count = @intCast(count), .overflow = false };
}

/// Writes all indices with finite `logits[i] >= thresh` into `out[0..cap]`.
/// Returns the written count, or `null` when disabled or `out` overflows / fails validation.
pub fn filterGe(logits: []const f32, thresh: f32, out: []u32) ?usize {
    const res = filterGePrefix(logits, thresh, out) orelse return null;
    if (res.overflow) return null;
    return res.count;
}
