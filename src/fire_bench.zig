//! Rotated paired benchmark and bitwise parity gate for Firelang vs Zig inference.
//! Measures CPU kernels (greedy, speculative propose/accept) and full Metal decode.
const std = @import("std");
const metal = @import("metal.zig");
const resident = @import("resident.zig");
const Model = @import("model.zig").Model;
const sampling = @import("sampling.zig");
const speculative = @import("speculative.zig");
const fire_backend = @import("fire_backend.zig");

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(c_int, *Timespec) c_int;
extern "c" fn clock() c_ulong;
extern "c" fn write(c_int, [*]const u8, usize) isize;

const clocks_per_sec: f64 = 1_000_000.0;
const clock_monotonic: c_int = 6;

fn now() !f64 {
    var ts: Timespec = undefined;
    if (clock_gettime(clock_monotonic, &ts) != 0) return error.ClockFailed;
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

fn cpuNow() f64 {
    return @as(f64, @floatFromInt(clock())) / clocks_per_sec;
}

fn output(bytes: []const u8) !void {
    var pos: usize = 0;
    while (pos < bytes.len) {
        const n = write(1, bytes[pos..].ptr, bytes.len - pos);
        if (n <= 0) return error.OutputFailed;
        pos += @intCast(n);
    }
}

fn printFmt(comptime fmt: []const u8, args: anytype) !void {
    var buf: [2048]u8 = undefined;
    const slice = try std.fmt.bufPrint(&buf, fmt, args);
    try output(slice);
}

const Prefix = struct {
    position: u32,
    caches: []const struct { keys: []u8, values: []u8 },

    fn save(a: std.mem.Allocator, model: *Model) !Prefix {
        const caches = try a.alloc(@typeInfo(@FieldType(Prefix, "caches")).pointer.child, model.layers.len);
        for (model.layers, caches) |layer, *cache| {
            const bytes = try std.math.mul(usize, @min(model.position, layer.capacity), layer.keys.len / layer.capacity);
            cache.* = .{
                .keys = try a.dupe(u8, layer.keys.structs(u8)[0..bytes]),
                .values = try a.dupe(u8, layer.values.structs(u8)[0..bytes]),
            };
        }
        return .{ .position = model.position, .caches = caches };
    }

    fn restore(self: Prefix, model: *Model) void {
        for (model.layers, self.caches) |layer, cache| {
            @memcpy(layer.keys.structs(u8)[0..cache.keys.len], cache.keys);
            @memcpy(layer.values.structs(u8)[0..cache.values.len], cache.values);
        }
        model.position = self.position;
        model.failed = false;
    }
};

const Options = struct {
    cpu_only: bool = false,
    checkpoint: ?[]const u8 = null,
    prompt: []const u32 = &.{ 1, 2, 3, 4 },
    decode: []const u32 = &.{ 5, 6, 7, 8, 9, 10, 11, 12 },
    repeats: u32 = 5,
    cpu_rounds: u32 = 7,
    cpu_iters: u32 = 500,
    staged_row_tile: u32 = 2,
    mlx_attention: bool = true,
    attention_chunk: u32 = 0,
    kv_bf16: bool = false,
};

fn parseCsvU32(a: std.mem.Allocator, raw: []const u8) ![]const u32 {
    var list: std.ArrayList(u32) = .empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        if (part.len == 0) continue;
        try list.append(a, try std.fmt.parseInt(u32, part, 10));
    }
    if (list.items.len == 0) return error.EmptyTokenList;
    return try list.toOwnedSlice(a);
}

fn parseArgs(a: std.mem.Allocator, minimal: std.process.Args) !Options {
    var opts: Options = .{};
    var it = std.process.Args.Iterator.init(minimal);
    _ = it.skip();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--cpu-only")) {
            opts.cpu_only = true;
        } else if (std.mem.eql(u8, arg, "--checkpoint")) {
            opts.checkpoint = it.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            opts.prompt = try parseCsvU32(a, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--decode")) {
            opts.decode = try parseCsvU32(a, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--repeats")) {
            opts.repeats = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--cpu-rounds")) {
            opts.cpu_rounds = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--cpu-iters")) {
            opts.cpu_iters = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--staged-row-tile")) {
            opts.staged_row_tile = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--no-mlx-attention")) {
            opts.mlx_attention = false;
        } else if (std.mem.eql(u8, arg, "--mlx-attention")) {
            opts.mlx_attention = true;
        } else if (std.mem.eql(u8, arg, "--attention-chunk")) {
            opts.attention_chunk = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--kv-bf16")) {
            opts.kv_bf16 = true;
        } else {
            return error.UnknownArgument;
        }
    }
    return opts;
}

var bench_sink: u64 = 0;

fn sinkWrite(v: u64) void {
    const p: *volatile u64 = @ptrCast(&bench_sink);
    p.* +%= v;
}

fn emitCpuSample(name: []const u8, engine: []const u8, round: u32, iters: u32, wall: f64, checksum: u64) !void {
    try printFmt(
        "{{\"kind\":\"cpu\",\"bench\":\"{s}\",\"engine\":\"{s}\",\"round\":{d},\"iters\":{d},\"seconds\":{d:.9},\"ns_per_op\":{d:.2},\"checksum\":{d}}}\n",
        .{ name, engine, round, iters, wall, (wall * 1e9) / @as(f64, @floatFromInt(iters)), checksum },
    );
}

fn runGreedyCase(
    name: []const u8,
    logits: []const f32,
    rounds: u32,
    iters: u32,
) !void {
    const zig_tok = try sampling.greedy(logits);
    if (fire_backend.has_fire) {
        const fire_tok = try fire_backend.greedy(logits);
        if (zig_tok != fire_tok) return error.GreedyParityMismatch;
    }

    // Warmup
    var warm: u64 = 0;
    for (0..@min(iters, 64)) |_| warm +%= try sampling.greedy(logits);
    if (fire_backend.has_fire) {
        for (0..@min(iters, 64)) |_| warm +%= try fire_backend.greedy(logits);
    }
    sinkWrite(warm);

    for (0..rounds) |r| {
        const fire_first = fire_backend.has_fire and (r % 2 == 1);
        if (fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| sum +%= try fire_backend.greedy(logits);
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }

        {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| sum +%= try sampling.greedy(logits);
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "zig", @intCast(r), iters, t1 - t0, sum);
        }

        if (fire_backend.has_fire and !fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| sum +%= try fire_backend.greedy(logits);
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }
    }
}

fn runProposeCase(
    name: []const u8,
    history: []const u32,
    rounds: u32,
    iters: u32,
) !void {
    var z_out: [32]u32 = undefined;
    var f_out: [32]u32 = undefined;
    const zn = speculative.propose(history, &z_out);
    if (fire_backend.has_fire) {
        const fn_ = fire_backend.propose(history, &f_out);
        if (zn != fn_ or !std.mem.eql(u32, z_out[0..zn], f_out[0..fn_])) {
            return error.ProposeParityMismatch;
        }
    }

    var warm: u64 = 0;
    for (0..@min(iters, 16)) |_| {
        const n = speculative.propose(history, &z_out);
        warm +%= n;
        if (n > 0) warm +%= z_out[0];
    }
    if (fire_backend.has_fire) {
        for (0..@min(iters, 16)) |_| {
            const n = fire_backend.propose(history, &f_out);
            warm +%= n;
            if (n > 0) warm +%= f_out[0];
        }
    }
    sinkWrite(warm);

    for (0..rounds) |r| {
        const fire_first = fire_backend.has_fire and (r % 2 == 1);
        if (fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| {
                const n = fire_backend.propose(history, &f_out);
                sum +%= n;
                if (n > 0) sum +%= f_out[0];
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }

        {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| {
                const n = speculative.propose(history, &z_out);
                sum +%= n;
                if (n > 0) sum +%= z_out[0];
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "zig", @intCast(r), iters, t1 - t0, sum);
        }

        if (fire_backend.has_fire and !fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |_| {
                const n = fire_backend.propose(history, &f_out);
                sum +%= n;
                if (n > 0) sum +%= f_out[0];
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }
    }
}

fn runAcceptCase(
    a: std.mem.Allocator,
    name: []const u8,
    rounds: u32,
    iters: u32,
) !void {
    const proposed = try a.alloc(u32, 24);
    const after = try a.alloc(u32, 24);
    for (proposed, after, 0..) |*p, *af, idx| {
        p.* = @intCast((idx + 1) * 10);
        af.* = if (idx == 15) 999 else @intCast((idx + 2) * 10);
    }
    var first_tok: u32 = 10;
    const volatile_first: *volatile u32 = &first_tok;
    const za = try speculative.accept(proposed, volatile_first.*, after, 2, 32);
    if (fire_backend.has_fire) {
        const fa = try fire_backend.accept(proposed, volatile_first.*, after, 2, 32);
        if (!std.meta.eql(za, fa)) return error.AcceptParityMismatch;
    }

    for (0..rounds) |r| {
        const fire_first = fire_backend.has_fire and (r % 2 == 1);
        if (fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |k| {
                after[15] = if ((k & 1) == 0) 999 else 998;
                const a_res = try fire_backend.accept(proposed, volatile_first.*, after, 2, 32);
                sum +%= a_res.accepted +% (a_res.next orelse 0);
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }

        {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |k| {
                after[15] = if ((k & 1) == 0) 999 else 998;
                const a_res = try speculative.accept(proposed, volatile_first.*, after, 2, 32);
                sum +%= a_res.accepted +% (a_res.next orelse 0);
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "zig", @intCast(r), iters, t1 - t0, sum);
        }

        if (fire_backend.has_fire and !fire_first) {
            const t0 = try now();
            var sum: u64 = 0;
            for (0..iters) |k| {
                after[15] = if ((k & 1) == 0) 999 else 998;
                const a_res = try fire_backend.accept(proposed, volatile_first.*, after, 2, 32);
                sum +%= a_res.accepted +% (a_res.next orelse 0);
            }
            const t1 = try now();
            sinkWrite(sum);
            try emitCpuSample(name, "fire", @intCast(r), iters, t1 - t0, sum);
        }
    }
}

fn runCpuSuite(a: std.mem.Allocator, opts: Options) !void {
    const vocab_len: usize = 150_144;
    const logits_rand = try a.alloc(f32, vocab_len);
    var state: u32 = 0x9E3779B9;
    for (logits_rand, 0..) |*slot, i| {
        state = state *% 1664525 +% 1013904223;
        const unit = @as(f32, @floatFromInt(state >> 8)) / 16777216.0;
        slot.* = -15.0 + unit * 25.0;
        if (i == vocab_len - 17) slot.* = 12.5;
    }
    try runGreedyCase("greedy_150144_rand", logits_rand, opts.cpu_rounds, opts.cpu_iters);

    const logits_ties = try a.alloc(f32, vocab_len);
    for (logits_ties, 0..) |*slot, i| {
        const block: f32 = @floatFromInt(i / 4096);
        slot.* = -20.0 + block;
    }
    try runGreedyCase("greedy_150144_monotone_ties", logits_ties, opts.cpu_rounds, opts.cpu_iters);

    const h4k = try a.alloc(u32, 4096);
    var pstate: u32 = 0x13579BDF;
    for (h4k) |*t| {
        pstate = pstate *% 1664525 +% 1013904223;
        t.* = 100 + (pstate % 64);
    }
    for (0..32) |j| {
        h4k[512 + j] = 700 + @as(u32, @intCast(j));
        h4k[4096 - 32 + j] = 700 + @as(u32, @intCast(j));
    }
    h4k[512 + 32] = 9999;
    try runProposeCase("propose_4096_hit", h4k, opts.cpu_rounds, @max(50, opts.cpu_iters / 4));

    const h16k_hit = try a.alloc(u32, 16384);
    for (h16k_hit) |*t| {
        pstate = pstate *% 1664525 +% 1013904223;
        t.* = 100 + (pstate % 64);
    }
    for (0..32) |j| {
        h16k_hit[1024 + j] = 700 + @as(u32, @intCast(j));
        h16k_hit[16384 - 32 + j] = 700 + @as(u32, @intCast(j));
    }
    h16k_hit[1024 + 32] = 8888;
    try runProposeCase("propose_16384_hit", h16k_hit, opts.cpu_rounds, @max(20, opts.cpu_iters / 10));

    const h16k_miss = try a.alloc(u32, 16384);
    for (h16k_miss, 0..) |*t, i| {
        pstate = pstate *% 1664525 +% 1013904223;
        t.* = 1000 + (pstate % 100_000) + @as(u32, @intCast(i));
    }
    h16k_miss[h16k_miss.len - 1] = 149_999;
    try runProposeCase("propose_16384_miss", h16k_miss, opts.cpu_rounds, @max(40, opts.cpu_iters / 4));

    try runAcceptCase(a, "accept_24", opts.cpu_rounds, opts.cpu_iters * 400);
}

fn runModelTrial(model: *Model, use_fire: bool, prefix: Prefix, decode: []const u32, engine: []const u8, round: u32) !void {
    prefix.restore(model);
    model.use_fire = use_fire;
    const gpu0 = model.ctx.stats().gpu_seconds;
    const cpu0 = cpuNow();
    const t0 = try now();
    var checksum: u64 = 0;
    for (decode) |tok| {
        const logits = try model.forward(tok);
        const pred = if (use_fire) try fire_backend.greedy(logits) else try sampling.greedy(logits);
        checksum +%= pred;
    }
    const t1 = try now();
    const cpu1 = cpuNow();
    const gpu1 = model.ctx.stats().gpu_seconds;
    const wall = t1 - t0;
    const gpu = gpu1 - gpu0;
    const cpu = cpu1 - cpu0;
    const host = if (wall > gpu) wall - gpu else 0.0;
    const tps = @as(f64, @floatFromInt(decode.len)) / wall;
    try printFmt(
        "{{\"kind\":\"model\",\"engine\":\"{s}\",\"round\":{d},\"tokens\":{d},\"wall_seconds\":{d:.9},\"gpu_seconds\":{d:.9},\"host_seconds\":{d:.9},\"cpu_seconds\":{d:.9},\"tokens_per_sec\":{d:.4},\"dispatches_per_token\":{d},\"checksum\":{d}}}\n",
        .{ engine, round, decode.len, wall, gpu, host, cpu, tps, model.last_execution.dispatches, checksum },
    );
}

fn runModelSuite(a: std.mem.Allocator, opts: Options) !void {
    const ckpt = opts.checkpoint orelse return;
    if (opts.kv_bf16 and !opts.mlx_attention) return error.InvalidBf16KvBenchmark;
    if (opts.attention_chunk != 0 and !resident.certified.validAttentionChunk(opts.attention_chunk)) return error.InvalidAttentionChunk;

    const required = try std.math.add(usize, opts.prompt.len, opts.decode.len);
    const context = std.math.cast(u32, @max(1, required)) orelse return error.ContextExhausted;
    const ctx = try metal.Context.initMatched(opts.mlx_attention);
    defer ctx.deinit();

    var model = try Model.initWithKv(a, ctx, ckpt, context, opts.kv_bf16);
    defer model.deinit();
    model.use_fire = false;
    try model.setStagedRowTile(opts.staged_row_tile);
    if (opts.attention_chunk != 0) try model.setAttentionChunk(opts.attention_chunk);
    if (opts.mlx_attention) try model.enableMlxAttention();

    for (opts.prompt) |t| if (t >= model.cfg.vocab_size) return error.InvalidToken;
    for (opts.decode) |t| if (t >= model.cfg.vocab_size) return error.InvalidToken;

    _ = try model.prefill(opts.prompt);
    const prefix = try Prefix.save(a, &model);

    if (fire_backend.has_fire) {
        // Strict bitwise FP32 parity gate across every decoded token before timing.
        const vocab = model.cfg.vocab_size;
        const zig_bits = try a.alloc(u32, try std.math.mul(usize, opts.decode.len, vocab));
        const zig_preds = try a.alloc(u32, opts.decode.len);

        prefix.restore(&model);
        model.use_fire = false;
        for (opts.decode, 0..) |tok, ti| {
            const logits = try model.forward(tok);
            const raw: []const u32 = @ptrCast(logits);
            @memcpy(zig_bits[ti * vocab ..][0..vocab], raw);
            zig_preds[ti] = try sampling.greedy(logits);
        }
        const zig_dispatches = model.last_execution.dispatches;

        prefix.restore(&model);
        model.fire_plan = null;
        model.use_fire = true;
        var mismatches: usize = 0;
        for (opts.decode, 0..) |tok, ti| {
            const logits = try model.forward(tok);
            const raw: []const u32 = @ptrCast(logits);
            const ref = zig_bits[ti * vocab ..][0..vocab];
            for (raw, ref) |b_fire, b_zig| {
                if (b_fire != b_zig) mismatches += 1;
            }
            const fpred = try fire_backend.greedy(logits);
            if (fpred != zig_preds[ti]) return error.ModelGreedyMismatch;
        }
        if (mismatches != 0) return error.ModelBitwiseLogitMismatch;
        if (model.last_execution.dispatches != zig_dispatches) return error.DispatchCountMismatch;
        try printFmt(
            "{{\"kind\":\"parity\",\"status\":\"ok\",\"tokens\":{d},\"vocab\":{d},\"bitwise_mismatches\":0,\"dispatches_per_token\":{d}}}\n",
            .{ opts.decode.len, vocab, zig_dispatches },
        );

        // Untimed warmup for both engines
        prefix.restore(&model);
        model.use_fire = false;
        for (opts.decode[0..@min(4, opts.decode.len)]) |tok| _ = try sampling.greedy(try model.forward(tok));
        prefix.restore(&model);
        model.use_fire = true;
        for (opts.decode[0..@min(4, opts.decode.len)]) |tok| _ = try fire_backend.greedy(try model.forward(tok));

        for (0..opts.repeats) |r| {
            const fire_first = (r % 2 == 1);
            if (fire_first) {
                try runModelTrial(&model, true, prefix, opts.decode, "fire", @intCast(r));
                try runModelTrial(&model, false, prefix, opts.decode, "zig", @intCast(r));
            } else {
                try runModelTrial(&model, false, prefix, opts.decode, "zig", @intCast(r));
                try runModelTrial(&model, true, prefix, opts.decode, "fire", @intCast(r));
            }
        }
    } else {
        prefix.restore(&model);
        model.use_fire = false;
        for (opts.decode[0..@min(4, opts.decode.len)]) |tok| _ = try sampling.greedy(try model.forward(tok));
        for (0..opts.repeats) |r| {
            try runModelTrial(&model, false, prefix, opts.decode, "zig", @intCast(r));
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const opts = try parseArgs(a, init.minimal.args);
    try runCpuSuite(a, opts);
    if (!opts.cpu_only) try runModelSuite(a, opts);
}
