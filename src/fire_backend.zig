//! Firelang backend bindings and dispatch plan for nanoattention inference.
//! Only linked when built with `-Dfirec=...`; default pure-Zig builds keep zero Fire dependency.
const std = @import("std");
const build_options = @import("build_options");
const metal = @import("metal.zig");
const sampling = @import("sampling.zig");
const speculative = @import("speculative.zig");
const fire_sampling = @import("fire_sampling");

pub const has_fire = build_options.has_fire;
pub const resident_plan = if (has_fire) @import("fire_resident_plan") else struct {};
const fire_propose_mod = if (has_fire and !build_options.fire_baseline) @import("fire_propose") else struct {};
const fire_accept_mod = if (has_fire and !build_options.fire_baseline) @import("fire_accept") else struct {};

pub const FireDispatch = extern struct {
    kernel_name: u64 = 0,
    buffers: [8]u64 = @splat(0),
    buf_count: u64 = 0,
    threads: u64 = 0,
    group: u64 = 0,
    params: metal.Params = .{},
};

pub const FireLayer = extern struct {
    pre_ops: [4]FireDispatch = @splat(.{}),
    pre_count: u64 = 0,
    qk_op: FireDispatch = .{},
    attn0: FireDispatch = .{},
    attn1: FireDispatch = .{},
    post_ops: [10]FireDispatch = @splat(.{}),
    post_count: u64 = 0,
    attn_mode: u64 = 0,
    window: u64 = 0,
    capacity: u64 = 0,
    heads: u64 = 0,
    kv_heads: u64 = 0,
    chunk_size: u64 = 0,
    mlx_flags: u64 = 0,
    mlx_gqa_reuse: u64 = 0,
    mlx_gqa_blocks: u64 = 0,
    mlx_bf16_blocks: u64 = 0,
    split_threads_gqa1: u64 = 0,
    split_threads_gqa2: u64 = 0,
    split_threads_gqa4: u64 = 0,
    k_attn_serial: u64 = 0,
    k_attn_parallel: u64 = 0,
    k_chunk_scores: u64 = 0,
    k_chunk_values: u64 = 0,
    k_mlx_single: u64 = 0,
    k_mlx_single_ring: u64 = 0,
    k_mlx_split: u64 = 0,
    k_mlx_split_fixed: u64 = 0,
    k_mlx_split_gqa2: u64 = 0,
    k_mlx_split_gqa4: u64 = 0,
    k_mlx_merge: u64 = 0,
    mlx_single_group: u64 = 0,
    chunk_threads: u64 = 0,
    q_buf: u64 = 0,
    keys_buf: u64 = 0,
    values_buf: u64 = 0,
    sink_buf: u64 = 0,
    attn_scores_buf: u64 = 0,
    attn_out_buf: u64 = 0,
};

pub const ForwardPlan = extern struct {
    ctx: u64 = 0,
    shards_ptr: u64 = 0,
    shard_count: u64 = 0,
    route_error_ptr: u64 = 0,
    layers_ptr: u64 = 0,
    layer_count: u64 = 0,
    tail_count: u64 = 0,
    embed_op: FireDispatch = .{},
    tail_ops: [2]FireDispatch = @splat(.{}),
};

comptime {
    if (@sizeOf(metal.Params) != 88) @compileError("metal.Params size mismatch");
    if (@offsetOf(metal.Params, "k") != 32) @compileError("metal.Params.k offset mismatch");
    if (@offsetOf(metal.Params, "pos") != 40) @compileError("metal.Params.pos offset mismatch");
    if (@offsetOf(metal.Params, "bits") != 64) @compileError("metal.Params.bits offset mismatch");

    if (@sizeOf(FireDispatch) != 184) @compileError("FireDispatch size mismatch");
    if (@offsetOf(FireDispatch, "kernel_name") != 0) @compileError("FireDispatch.kernel_name mismatch");
    if (@offsetOf(FireDispatch, "buffers") != 8) @compileError("FireDispatch.buffers mismatch");
    if (@offsetOf(FireDispatch, "buf_count") != 72) @compileError("FireDispatch.buf_count mismatch");
    if (@offsetOf(FireDispatch, "threads") != 80) @compileError("FireDispatch.threads mismatch");
    if (@offsetOf(FireDispatch, "group") != 88) @compileError("FireDispatch.group mismatch");
    if (@offsetOf(FireDispatch, "params") != 96) @compileError("FireDispatch.params mismatch");

    if (@sizeOf(FireLayer) != 3400) @compileError("FireLayer size mismatch");
    if (@offsetOf(FireLayer, "pre_count") != 736) @compileError("FireLayer.pre_count mismatch");
    if (@offsetOf(FireLayer, "qk_op") != 744) @compileError("FireLayer.qk_op mismatch");
    if (@offsetOf(FireLayer, "attn0") != 928) @compileError("FireLayer.attn0 mismatch");
    if (@offsetOf(FireLayer, "attn1") != 1112) @compileError("FireLayer.attn1 mismatch");
    if (@offsetOf(FireLayer, "post_ops") != 1296) @compileError("FireLayer.post_ops mismatch");
    if (@offsetOf(FireLayer, "post_count") != 3136) @compileError("FireLayer.post_count mismatch");
    if (@offsetOf(FireLayer, "attn_mode") != 3144) @compileError("FireLayer.attn_mode mismatch");
    if (@offsetOf(FireLayer, "window") != 3152) @compileError("FireLayer.window mismatch");
    if (@offsetOf(FireLayer, "capacity") != 3160) @compileError("FireLayer.capacity mismatch");
    if (@offsetOf(FireLayer, "heads") != 3168) @compileError("FireLayer.heads mismatch");
    if (@offsetOf(FireLayer, "kv_heads") != 3176) @compileError("FireLayer.kv_heads mismatch");
    if (@offsetOf(FireLayer, "chunk_size") != 3184) @compileError("FireLayer.chunk_size mismatch");
    if (@offsetOf(FireLayer, "mlx_flags") != 3192) @compileError("FireLayer.mlx_flags mismatch");
    if (@offsetOf(FireLayer, "mlx_gqa_reuse") != 3200) @compileError("FireLayer.mlx_gqa_reuse mismatch");
    if (@offsetOf(FireLayer, "mlx_gqa_blocks") != 3208) @compileError("FireLayer.mlx_gqa_blocks mismatch");
    if (@offsetOf(FireLayer, "mlx_bf16_blocks") != 3216) @compileError("FireLayer.mlx_bf16_blocks mismatch");
    if (@offsetOf(FireLayer, "split_threads_gqa1") != 3224) @compileError("FireLayer.split_threads_gqa1 mismatch");
    if (@offsetOf(FireLayer, "split_threads_gqa2") != 3232) @compileError("FireLayer.split_threads_gqa2 mismatch");
    if (@offsetOf(FireLayer, "split_threads_gqa4") != 3240) @compileError("FireLayer.split_threads_gqa4 mismatch");
    if (@offsetOf(FireLayer, "k_attn_serial") != 3248) @compileError("FireLayer.k_attn_serial mismatch");
    if (@offsetOf(FireLayer, "k_attn_parallel") != 3256) @compileError("FireLayer.k_attn_parallel mismatch");
    if (@offsetOf(FireLayer, "k_chunk_scores") != 3264) @compileError("FireLayer.k_chunk_scores mismatch");
    if (@offsetOf(FireLayer, "k_chunk_values") != 3272) @compileError("FireLayer.k_chunk_values mismatch");
    if (@offsetOf(FireLayer, "k_mlx_single") != 3280) @compileError("FireLayer.k_mlx_single mismatch");
    if (@offsetOf(FireLayer, "k_mlx_single_ring") != 3288) @compileError("FireLayer.k_mlx_single_ring mismatch");
    if (@offsetOf(FireLayer, "k_mlx_split") != 3296) @compileError("FireLayer.k_mlx_split mismatch");
    if (@offsetOf(FireLayer, "k_mlx_split_fixed") != 3304) @compileError("FireLayer.k_mlx_split_fixed mismatch");
    if (@offsetOf(FireLayer, "k_mlx_split_gqa2") != 3312) @compileError("FireLayer.k_mlx_split_gqa2 mismatch");
    if (@offsetOf(FireLayer, "k_mlx_split_gqa4") != 3320) @compileError("FireLayer.k_mlx_split_gqa4 mismatch");
    if (@offsetOf(FireLayer, "k_mlx_merge") != 3328) @compileError("FireLayer.k_mlx_merge mismatch");
    if (@offsetOf(FireLayer, "mlx_single_group") != 3336) @compileError("FireLayer.mlx_single_group mismatch");
    if (@offsetOf(FireLayer, "chunk_threads") != 3344) @compileError("FireLayer.chunk_threads mismatch");
    if (@offsetOf(FireLayer, "q_buf") != 3352) @compileError("FireLayer.q_buf mismatch");
    if (@offsetOf(FireLayer, "keys_buf") != 3360) @compileError("FireLayer.keys_buf mismatch");
    if (@offsetOf(FireLayer, "values_buf") != 3368) @compileError("FireLayer.values_buf mismatch");
    if (@offsetOf(FireLayer, "sink_buf") != 3376) @compileError("FireLayer.sink_buf mismatch");
    if (@offsetOf(FireLayer, "attn_scores_buf") != 3384) @compileError("FireLayer.attn_scores_buf mismatch");
    if (@offsetOf(FireLayer, "attn_out_buf") != 3392) @compileError("FireLayer.attn_out_buf mismatch");

    if (@sizeOf(ForwardPlan) != 608) @compileError("ForwardPlan size mismatch");
    if (@offsetOf(ForwardPlan, "embed_op") != 56) @compileError("ForwardPlan.embed_op mismatch");
    if (@offsetOf(ForwardPlan, "tail_ops") != 240) @compileError("ForwardPlan.tail_ops mismatch");
}

const Symbols = if (has_fire) struct {
    extern fn fire_propose(history: [*]const u32, len: usize, out: [*]u32, out_len: usize) callconv(.c) usize;
    extern fn fire_accept(
        proposed: [*]const u32,
        a1: usize,
        a2: u32,
        a3: [*]const u32,
        a4: u64,
        a5: usize,
        a6: *[4]u64,
    ) callconv(.c) u64;
    extern fn fire_forward_token(plan: *ForwardPlan, token: u32, pos: u32, emit_logits: u64) callconv(.c) u64;
} else struct {};

pub fn defaultEnabled() bool {
    return fire_sampling.enabled();
}

pub fn envEnabled() bool {
    return defaultEnabled();
}

pub fn greedy(logits: []const f32) !u32 {
    if (!has_fire) return error.FireDisabled;
    return fire_sampling.greedy(logits);
}

pub fn propose(history: []const u32, out: []u32) usize {
    if (!has_fire) unreachable;
    if (build_options.fire_baseline) {
        return Symbols.fire_propose(history.ptr, history.len, out.ptr, out.len);
    }
    const count = fire_propose_mod.call(fire_propose_mod.Words.fromSlice(history), fire_propose_mod.MutWords.fromSlice(out)) catch return 0;
    return @intCast(count);
}

pub fn accept(
    proposed: []const u32,
    first: u32,
    after_each: []const u32,
    eos: ?u32,
    budget: usize,
) error{ DraftTooLong, InvalidPredictionCount }!speculative.Acceptance {
    if (!has_fire) unreachable;
    const eos_enc: u64 = if (eos) |e| e else std.math.maxInt(u64);
    if (build_options.fire_baseline) {
        if (proposed.len > speculative.max_draft) return error.DraftTooLong;
        if (after_each.len != proposed.len) return error.InvalidPredictionCount;
        var raw: [4]u64 = undefined;
        _ = Symbols.fire_accept(proposed.ptr, proposed.len, first, after_each.ptr, eos_enc, budget, &raw);
        return .{
            .accepted = @intCast(raw[0]),
            .next = if (raw[1] != 0) @as(u32, @intCast(raw[2])) else null,
            .eos = raw[3] != 0,
        };
    }
    const packed_res = fire_accept_mod.call(
        fire_accept_mod.Words.fromSlice(proposed),
        fire_accept_mod.Words.fromSlice(after_each),
        eos_enc,
        budget,
        first,
    ) catch return error.DraftTooLong;
    if (packed_res == std.math.maxInt(u64) - 1) return error.DraftTooLong;
    if (packed_res == std.math.maxInt(u64) - 2) return error.InvalidPredictionCount;
    return .{
        .accepted = @intCast((packed_res >> 32) & 0xff),
        .next = if ((packed_res & (@as(u64, 1) << 40)) != 0) @as(u32, @truncate(packed_res)) else null,
        .eos = (packed_res & (@as(u64, 1) << 41)) != 0,
    };
}

pub fn forwardToken(plan: *ForwardPlan, token: u32, pos: u32, emit_logits: bool) !void {
    if (!has_fire) return error.FireDisabled;
    const status = Symbols.fire_forward_token(plan, token, pos, @intFromBool(emit_logits));
    if (status == 1) return error.MetalFailure;
    if (status == 2) return error.NonFiniteLogits;
    if (status != 0) return error.FireForwardFailed;
}

pub fn makeDispatch(kernel: [:0]const u8, buffers: []const metal.Buffer, p: metal.Params, threads: usize, group: usize) !FireDispatch {
    if (buffers.len > 8 or threads == 0) return error.InvalidDispatch;
    var op: FireDispatch = .{
        .kernel_name = @intFromPtr(kernel.ptr),
        .buf_count = buffers.len,
        .threads = threads,
        .group = group,
        .params = p,
    };
    for (buffers, 0..) |buf, i| op.buffers[i] = @intFromPtr(buf.handle);
    return op;
}

test "Fire resident_plan contracts match Zig resident_plan" {
    if (!has_fire) return;
    const zig_plan = @import("resident_plan.zig");
    for ([_]u32{ 0, 1, 2, 3, 4, 8, 16 }) |t| {
        try std.testing.expectEqual(zig_plan.validRowTile(t), try resident_plan.validRowTile(t));
    }
    for ([_]u32{ 0, 64, 128, 256, 512, 1024, 2048 }) |c| {
        try std.testing.expectEqual(zig_plan.validAttentionChunk(c), try resident_plan.validAttentionChunk(c));
        try std.testing.expectEqual(zig_plan.validMlxAttentionBlocks(c), try resident_plan.validMlxAttentionBlocks(c));
    }
    for ([_]u32{ 1, 1024, 16383, 16384, 65535, 65536, 131072 }) |l| {
        try std.testing.expectEqual(@as(u64, zig_plan.mlxLargeDeviceBlocks(l)), try resident_plan.mlxLargeDeviceBlocks(l));
    }
    try std.testing.expectEqual(@as(u64, zig_plan.stagedQkvProjection(5, 4, 2)), try resident_plan.stagedQkvProjection(5, 4, 2));
    try std.testing.expectEqual(@as(u64, zig_plan.stagedQkvLocalTile(5, 4, 2)), try resident_plan.stagedQkvLocalTile(5, 4, 2));
    try std.testing.expectEqual(@as(u64, 512), try resident_plan.ringSlot(1025, 513));
    try std.testing.expectEqual(@as(u64, 48096), try resident_plan.tiledThreads(3005, 2));
    try std.testing.expectEqual(@as(u64, 100), try resident_plan.melFrames(16000, 160));
    try std.testing.expectEqual(@as(u64, 25), try resident_plan.ctcSubsampledFrames(200, 8));
    try std.testing.expectEqual(@as(u64, 15), try resident_plan.ctcStates(7));
}

test "Fire nextGe, nextGt, and filterGe match scalar across edges and vocab size" {
    if (!fire_sampling.has_fire_filter) return;
    var values: [97]f32 = undefined;
    var state: u32 = 0x51a7beef;
    var out_buf: [128]u32 = undefined;
    for (0..values.len + 1) |len| {
        for (values[0..len]) |*value| {
            state = state *% 1664525 +% 1013904223;
            var bits = state;
            if (bits & 0x7f800000 == 0x7f800000) bits ^= 0x00800000;
            value.* = @as(f32, @floatFromInt(@as(i32, @bitCast(bits)))) * 1e-8;
        }
        const slice = values[0..len];
        const thresh: f32 = if (len > 0) slice[len / 2] else 0.0;
        var s_ge: usize = len;
        for (slice, 0..) |v, idx| {
            if (v >= thresh) {
                s_ge = idx;
                break;
            }
        }
        try std.testing.expectEqual(s_ge, fire_sampling.nextGe(slice, 0, thresh));

        var s_gt: usize = len;
        for (slice, 0..) |v, idx| {
            if (v > thresh) {
                s_gt = idx;
                break;
            }
        }
        try std.testing.expectEqual(s_gt, fire_sampling.nextGt(slice, 0, thresh));

        if (fire_sampling.filterGe(slice, thresh, &out_buf)) |cnt| {
            var expected_cnt: usize = 0;
            for (slice, 0..) |v, idx| {
                if (v >= thresh) {
                    try std.testing.expectEqual(@as(u32, @intCast(idx)), out_buf[expected_cnt]);
                    expected_cnt += 1;
                }
            }
            try std.testing.expectEqual(expected_cnt, cnt);
        } else return error.UnexpectedFilterOverflow;
    }

    // Signed zero parity and overflow reporting.
    var ties: [65]f32 = @splat(-1.0);
    ties[32] = -0.0;
    ties[40] = 0.0;
    ties[64] = 1.0;
    try std.testing.expectEqual(@as(usize, 32), fire_sampling.nextGe(&ties, 0, 0.0));
    try std.testing.expectEqual(@as(usize, 64), fire_sampling.nextGt(&ties, 0, -0.0));
    var small_out: [2]u32 = undefined;
    try std.testing.expectEqual(@as(?usize, null), fire_sampling.filterGe(&ties, 0.0, &small_out));
    try std.testing.expectEqual(@as(?usize, 3), fire_sampling.filterGe(&ties, 0.0, out_buf[0..3]));
    try std.testing.expectEqualSlices(u32, &.{ 32, 40, 64 }, out_buf[0..3]);

    // Fire-owned IEEE-754 edges, bounds, and checked MutWords aliasing defenses.
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    var edge_vals = [_]f32{ -10.0, nan, -0.0, 0.0, 1.5, inf };
    try std.testing.expectEqual(@as(usize, 6), fire_sampling.nextGe(&edge_vals, 0, nan));
    try std.testing.expectEqual(@as(usize, 6), fire_sampling.nextGt(&edge_vals, 0, nan));
    try std.testing.expectEqual(@as(usize, 5), fire_sampling.nextGe(&edge_vals, 0, inf));
    try std.testing.expectEqual(@as(usize, 6), fire_sampling.nextGt(&edge_vals, 0, inf));
    try std.testing.expectEqual(@as(usize, 0), fire_sampling.nextGe(&edge_vals, 0, -inf));
    try std.testing.expectEqual(@as(usize, 2), fire_sampling.nextGe(&edge_vals, 1, -inf)); // skips NaN!
    try std.testing.expectEqual(@as(usize, 6), fire_sampling.nextGe(&edge_vals, 100, 0.0));
    try std.testing.expectEqual(@as(?usize, 0), fire_sampling.filterGe(&edge_vals, nan, &out_buf));
    var cap0: [0]u32 = .{};
    try std.testing.expectEqual(@as(?fire_sampling.FilterPrefixResult, null), fire_sampling.filterGePrefix(&edge_vals, 0.0, &cap0));
    try std.testing.expectEqual(@as(?usize, 0), fire_sampling.filterGe(edge_vals[0..1], 0.0, &cap0));
    const alias_out: [*]u32 = @ptrCast(&edge_vals);
    try std.testing.expectEqual(@as(?fire_sampling.FilterPrefixResult, null), fire_sampling.filterGePrefix(&edge_vals, 0.0, alias_out[0..edge_vals.len]));

    const vocab = try std.testing.allocator.alloc(f32, 150144);
    defer std.testing.allocator.free(vocab);
    @memset(vocab, -20.0);
    vocab[0] = 1.0;
    vocab[31] = 2.0;
    vocab[32] = 3.0;
    vocab[131072] = 4.0;
    vocab[150143] = 5.0;
    try std.testing.expectEqual(@as(usize, 31), fire_sampling.nextGt(vocab, 0, 1.0));
    try std.testing.expectEqual(@as(usize, 131072), fire_sampling.nextGe(vocab, 33, 4.0));
    const n = fire_sampling.filterGe(vocab, 1.0, &out_buf).?;
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqualSlices(u32, &.{ 0, 31, 32, 131072, 150143 }, out_buf[0..n]);
}

test "Fire greedy matches Zig greedy across edges, NaNs, and vocab size" {
    if (!has_fire) return;
    try std.testing.expectError(error.EmptyLogits, greedy(&.{}));
    var values: [97]f32 = undefined;
    var state: u32 = 0x12345678;
    for (1..values.len + 1) |len| {
        for (values[0..len]) |*value| {
            state = state *% 1664525 +% 1013904223;
            var bits = state;
            if (bits & 0x7f800000 == 0x7f800000) bits ^= 0x00800000;
            value.* = @bitCast(bits);
        }
        try std.testing.expectEqual(try sampling.greedy(values[0..len]), try greedy(values[0..len]));
        for (0..len) |winner| {
            @memset(values[0..len], -100);
            values[winner] = -1;
            try std.testing.expectEqual(@as(u32, @intCast(winner)), try greedy(values[0..len]));
        }
    }
    var nans: [65]f32 = undefined;
    const invalid = [_]f32{ std.math.nan(f32), -std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), @bitCast(@as(u32, 0x7f800001)), @bitCast(@as(u32, 0xff800001)) };
    for (invalid) |bad| {
        for (1..nans.len + 1) |len| {
            for (0..len) |idx| {
                @memset(nans[0..len], 10);
                nans[idx] = bad;
                try std.testing.expectError(error.NonFiniteLogits, greedy(nans[0..len]));
            }
        }
    }
    var ties: [49]f32 = undefined;
    @memset(&ties, -7);
    try std.testing.expectEqual(@as(u32, 0), try greedy(&ties));
    ties[15] = -1;
    ties[16] = -1;
    ties[48] = -1;
    try std.testing.expectEqual(@as(u32, 15), try greedy(&ties));
    ties[0] = -0.0;
    ties[16] = 0.0;
    ties[48] = 0.0;
    try std.testing.expectEqual(@as(u32, 0), try greedy(&ties));
    ties[0] = 0.0;
    ties[16] = -0.0;
    try std.testing.expectEqual(@as(u32, 0), try greedy(&ties));
    @memset(&ties, -std.math.floatMax(f32));
    try std.testing.expectEqual(@as(u32, 0), try greedy(&ties));
    ties[31] = std.math.floatMax(f32);
    ties[32] = std.math.floatMax(f32);
    try std.testing.expectEqual(@as(u32, 31), try greedy(&ties));
    @memset(&ties, -std.math.floatTrueMin(f32));
    ties[32] = std.math.floatTrueMin(f32);
    try std.testing.expectEqual(@as(u32, 32), try greedy(&ties));

    const vocab = try std.testing.allocator.alloc(f32, 150144);
    defer std.testing.allocator.free(vocab);
    @memset(vocab, -20);
    vocab[131071] = 5;
    vocab[131072] = 5;
    vocab[vocab.len - 1] = 5;
    try std.testing.expectEqual(try sampling.greedy(vocab), try greedy(vocab));
    vocab[vocab.len - 1] = 6;
    try std.testing.expectEqual(try sampling.greedy(vocab), try greedy(vocab));
}

test "Fire speculative propose and accept match Zig speculative" {
    if (!has_fire) return;
    var zig_out: [32]u32 = undefined;
    var fire_out: [32]u32 = undefined;
    const cases = [_][]const u32{
        &.{},
        &.{1},
        &.{ 1, 2, 3 },
        &.{ 1, 2, 1, 2, 1 },
        &.{ 7, 7, 7, 7 },
        &.{ 1, 2, 8, 9, 2, 7, 1, 2 },
        &.{ 1, 2, 8, 1, 2, 9, 1, 2 },
        &.{ 42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 42 },
    };
    for (cases) |hist| {
        for ([_]usize{ 0, 1, 3, 8, 16, 32 }) |cap| {
            @memset(&zig_out, 99);
            @memset(&fire_out, 99);
            const zn = speculative.propose(hist, zig_out[0..cap]);
            const fn_ = propose(hist, fire_out[0..cap]);
            try std.testing.expectEqual(zn, fn_);
            try std.testing.expectEqualSlices(u32, zig_out[0..cap], fire_out[0..cap]);
        }
    }
    var rhist: [256]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(2026);
    for (&rhist) |*t| t.* = prng.random().intRangeLessThan(u32, 0, 16);
    for (1..rhist.len + 1) |hlen| {
        const zn = speculative.propose(rhist[0..hlen], &zig_out);
        const fn_ = propose(rhist[0..hlen], &fire_out);
        try std.testing.expectEqual(zn, fn_);
        try std.testing.expectEqualSlices(u32, zig_out[0..zn], fire_out[0..fn_]);
    }

    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 4, &.{ 2, 3, 9 }, null, 9), try accept(&.{ 1, 2, 3 }, 4, &.{ 2, 3, 9 }, null, 9));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 7, 3, 9 }, null, 9), try accept(&.{ 1, 2, 3 }, 1, &.{ 7, 3, 9 }, null, 9));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 8, 9 }, null, 9), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 8, 9 }, null, 9));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 9), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 9));
    try std.testing.expectEqual(try speculative.accept(&.{}, 1, &.{}, null, 9), try accept(&.{}, 1, &.{}, null, 9));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 0), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 0));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 3), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 3));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, 2, 9), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, 2, 9));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, 9, 9), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, 9, 9));
    try std.testing.expectEqual(try speculative.accept(&.{}, 9, &.{}, 9, 1), try accept(&.{}, 9, &.{}, 9, 1));
    try std.testing.expectEqual(try speculative.accept(&.{9}, 4, &.{9}, 9, 1), try accept(&.{9}, 4, &.{9}, 9, 1));
    try std.testing.expectEqual(try speculative.accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 10000), try accept(&.{ 1, 2, 3 }, 1, &.{ 2, 3, 9 }, null, 10000));

    // Fire-owned speculative guards & overlapping MutWords rejection.
    var over_hist = [_]u32{ 1, 2, 3, 1, 2, 3, 4 };
    try std.testing.expectEqual(@as(usize, 0), propose(&over_hist, over_hist[0..4]));
    var draft33: [33]u32 = @splat(1);
    try std.testing.expectError(error.DraftTooLong, accept(&draft33, 1, &draft33, null, 33));
    try std.testing.expectError(error.InvalidPredictionCount, accept(&.{ 1, 2 }, 1, &.{2}, null, 2));
}
