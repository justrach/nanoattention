//! Shared Firelang FP32 greedy argmax + finiteness check used by both `flint` and `nano`.
const std = @import("std");
const build_options = @import("build_options");

pub const has_fire = build_options.has_fire;

const Extern = struct {
    extern fn fire_greedy_f32(logits: [*]const f32, len: usize) callconv(.c) u64;
};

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
