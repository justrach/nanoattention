//! Host sampler over the logits read back from the GPU, in the order Hugging
//! Face's generate applies them: repetition penalty (over every token in the
//! sequence so far, prompt included), then temperature, top-k, top-p, then a
//! draw from the softmax with a seeded generator. Temperature 0 with no
//! penalty is greedy, which the CLI serves from the engine's GPU argmax and
//! never through this file.
const std = @import("std");
const fire_sampling = @import("fire_sampling");
const Allocator = std.mem.Allocator;

pub const Params = struct {
    temperature: f32 = 0,
    /// 0 = off.
    top_k: u32 = 0,
    /// 1 = off.
    top_p: f32 = 1,
    /// 0 = off. Drops tokens with prob < min_p * max_prob after softmax.
    min_p: f32 = 0,
    /// 0 = off. OpenAI-style flat subtraction from logits of tokens generated in this turn.
    presence_penalty: f32 = 0,
    /// 0 = off. OpenAI-style count-scaled subtraction (`frequency_penalty * gen_count[id]`).
    frequency_penalty: f32 = 0,
    /// 1 = off. Logits of seen tokens: positive divided by it, negative multiplied.
    repetition_penalty: f32 = 1,
    seed: u64 = 0,

    pub fn greedy(self: Params) bool {
        return self.temperature == 0 and self.repetition_penalty == 1 and self.presence_penalty == 0 and self.frequency_penalty == 0;
    }

    pub fn validate(self: Params) !void {
        if (!(self.temperature >= 0) or !std.math.isFinite(self.temperature)) return error.InvalidTemperature;
        if (!(self.top_p > 0 and self.top_p <= 1)) return error.InvalidTopP;
        if (!(self.min_p >= 0 and self.min_p <= 1) or !std.math.isFinite(self.min_p)) return error.InvalidMinP;
        if (!std.math.isFinite(self.presence_penalty)) return error.InvalidPresencePenalty;
        if (!std.math.isFinite(self.frequency_penalty)) return error.InvalidFrequencyPenalty;
        if (!(self.repetition_penalty > 0) or !std.math.isFinite(self.repetition_penalty)) return error.InvalidRepetitionPenalty;
    }

    /// Fields of a generation_config.json (do_sample false means greedy).
    pub fn fromGenerationConfig(a: Allocator, bytes: []const u8) !Params {
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
        if (v != .object) return error.InvalidGenerationConfig;
        const o = v.object;
        var p: Params = .{};
        const do_sample = if (o.get("do_sample")) |d| d == .bool and d.bool else false;
        if (do_sample) {
            p.temperature = if (o.get("temperature")) |t| try number(t) else 1;
            if (o.get("top_k")) |t| p.top_k = @intFromFloat(try number(t));
            if (o.get("top_p")) |t| p.top_p = try number(t);
        }
        if (o.get("repetition_penalty")) |t| p.repetition_penalty = try number(t);
        try p.validate();
        return p;
    }
};

fn number(v: std.json.Value) !f32 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| @floatCast(f),
        else => error.InvalidGenerationConfig,
    };
}

const Candidate = struct { id: u32, logit: f32 };

pub const Sampler = struct {
    params: Params,
    rng: std.Random.DefaultPrng,
    seen: std.DynamicBitSetUnmanaged,
    gen_seen: std.DynamicBitSetUnmanaged,
    gen_counts: []u16,
    scratch: []f32,
    candidates: std.ArrayList(Candidate) = .empty,

    pub fn init(gpa: Allocator, params: Params, vocab: u32) !Sampler {
        try params.validate();
        const scratch = try gpa.alloc(f32, vocab);
        errdefer gpa.free(scratch);
        var seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, vocab);
        errdefer seen.deinit(gpa);
        var gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, vocab);
        errdefer gen_seen.deinit(gpa);
        const gen_counts = try gpa.alloc(u16, vocab);
        @memset(gen_counts, 0);
        return .{ .params = params, .rng = .init(params.seed), .seen = seen, .gen_seen = gen_seen, .gen_counts = gen_counts, .scratch = scratch };
    }
    pub fn deinit(self: *Sampler, gpa: Allocator) void {
        self.seen.deinit(gpa);
        self.gen_seen.deinit(gpa);
        gpa.free(self.gen_counts);
        gpa.free(self.scratch);
        self.candidates.deinit(gpa);
    }
    /// Tokens entering the sequence (prompt and generated), for repetition_penalty.
    pub fn observe(self: *Sampler, ids: []const u32) void {
        for (ids) |id| if (id < self.seen.bit_length) self.seen.set(id);
    }
    /// Tokens generated in the current completion turn (updates repetition, presence, and frequency penalties).
    pub fn observeGenerated(self: *Sampler, ids: []const u32) void {
        for (ids) |id| if (id < self.seen.bit_length) {
            self.seen.set(id);
            self.gen_seen.set(id);
            self.gen_counts[id] +|= 1;
        };
    }
    pub fn reset(self: *Sampler) void {
        self.seen.unsetAll();
        self.gen_seen.unsetAll();
        @memset(self.gen_counts, 0);
    }

    pub fn sample(self: *Sampler, gpa: Allocator, logits: []const f32) !u32 {
        if (logits.len == 0) return 0;
        const p = self.params;
        const x = self.scratch[0..logits.len];
        const has_penalty = p.repetition_penalty != 1 or p.presence_penalty != 0 or p.frequency_penalty != 0;
        var max_raw: f32 = -std.math.inf(f32);
        var best_idx: u32 = 0;
        if (fire_sampling.enabled()) {
            const raw_best = try fire_sampling.greedy(logits);
            if (!has_penalty and p.temperature == 0) return raw_best;
            @memcpy(x, logits);
            best_idx = raw_best;
            max_raw = x[raw_best];
        } else {
            for (logits, 0..) |v, i| {
                if (!std.math.isFinite(v)) return error.NonFiniteLogits;
                x[i] = v;
                if (v > max_raw) {
                    max_raw = v;
                    best_idx = @intCast(i);
                }
            }
        }
        if (p.repetition_penalty != 1) {
            var it = self.seen.iterator(.{});
            while (it.next()) |id| {
                if (id >= x.len) break;
                x[id] = if (x[id] < 0) x[id] * p.repetition_penalty else x[id] / p.repetition_penalty;
            }
        }
        if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
            var it = self.gen_seen.iterator(.{});
            while (it.next()) |id| {
                if (id >= x.len) break;
                if (p.presence_penalty != 0) x[id] -= p.presence_penalty;
                if (p.frequency_penalty != 0) x[id] -= p.frequency_penalty * @as(f32, @floatFromInt(self.gen_counts[id]));
            }
        }
        if (has_penalty) {
            if (fire_sampling.enabled()) {
                if (fire_sampling.greedyRaw(x)) |idx| {
                    best_idx = idx;
                    max_raw = x[idx];
                } else {
                    max_raw = -std.math.inf(f32);
                    best_idx = 0;
                    for (x, 0..) |v, i| {
                        if (v > max_raw) {
                            max_raw = v;
                            best_idx = @intCast(i);
                        }
                    }
                }
            } else {
                max_raw = -std.math.inf(f32);
                best_idx = 0;
                for (x, 0..) |v, i| {
                    if (v > max_raw) {
                        max_raw = v;
                        best_idx = @intCast(i);
                    }
                }
            }
        }
        if (p.temperature == 0) return best_idx;
        // Pre-filter logits on raw scores before dividing/exponentiating, avoiding full-vocab scaling + exp.
        const min_p_cut: f32 = if (p.min_p > 0)
            @floatCast(@as(f64, max_raw) + @as(f64, p.temperature) * (@log(@as(f64, p.min_p)) - 1e-3))
        else
            -std.math.inf(f32);
        const c = &self.candidates;
        c.clearRetainingCapacity();
        var total: f64 = 0;
        if (p.top_k > 0 and p.top_k < x.len) {
            const kth = try kthLargest(gpa, x, p.top_k);
            const thresh = @max(kth, min_p_cut);
            for (x, 0..) |v, i| if (v >= thresh) {
                const w: f32 = @exp((v - max_raw) / p.temperature);
                try c.append(gpa, .{ .id = @intCast(i), .logit = w });
                total += w;
            };
        } else {
            const base_cut: f32 = @floatCast(@as(f64, max_raw) - 30.0 * @as(f64, p.temperature));
            const cutoff_raw = @max(base_cut, min_p_cut);
            for (x, 0..) |v, i| if (v >= cutoff_raw) {
                const w: f32 = @exp((v - max_raw) / p.temperature);
                try c.append(gpa, .{ .id = @intCast(i), .logit = w });
                total += w;
            };
        }
        if (p.min_p > 0) {
            // After exp(logit - max), max element has e.logit == 1.0, so p_i >= min_p * p_max <=> e.logit >= min_p.
            var n_keep: usize = 0;
            var new_total: f64 = 0;
            for (c.items) |e| if (e.logit >= p.min_p) {
                c.items[n_keep] = e;
                new_total += e.logit;
                n_keep += 1;
            };
            if (n_keep > 0) {
                c.items.len = n_keep;
                total = new_total;
            }
        }
        if (p.top_p < 1) {
            // HF: in ascending order, drop tokens while the cumulative probability is <= 1 - top_p; keep at least one.
            // Tokens below a cutoff whose total mass is itself <= 1 - top_p come first in that order and are all
            // dropped, so only the rest is sorted (the whole vocabulary otherwise: ~10 ms a token).
            var below: f64 = 0;
            var cutoff: f32 = 1.0 / 1024.0;
            while (cutoff > 1e-30) : (cutoff /= 1024.0) {
                below = 0;
                for (c.items) |e| if (e.logit < cutoff) {
                    below += e.logit;
                };
                if (below / total <= 1 - p.top_p) break;
            } else {
                cutoff = 0;
                below = 0;
            }
            if (cutoff > 0) {
                var n: usize = 0;
                for (c.items) |e| if (e.logit >= cutoff) {
                    c.items[n] = e;
                    n += 1;
                };
                c.items.len = n;
            }
            std.sort.pdq(Candidate, c.items, {}, struct {
                fn lt(_: void, l: Candidate, r: Candidate) bool {
                    return l.logit < r.logit or (l.logit == r.logit and l.id > r.id);
                }
            }.lt);
            var cum: f64 = below / total;
            var drop: usize = 0;
            while (drop + 1 < c.items.len) : (drop += 1) {
                cum += c.items[drop].logit / total;
                if (cum > 1 - p.top_p) break;
            }
            var kept: f64 = 0;
            for (c.items[drop..]) |e| kept += e.logit;
            std.mem.copyForwards(Candidate, c.items[0 .. c.items.len - drop], c.items[drop..]);
            c.items.len -= drop;
            total = kept;
        }
        var r = self.rng.random().float(f64) * total;
        for (c.items) |e| {
            r -= e.logit;
            if (r < 0) return e.id;
        }
        return c.items[c.items.len - 1].id;
    }
};

/// Lowest index of the maximum.
pub fn argmax(x: []const f32) u32 {
    if (fire_sampling.enabled() and x.len > 0) {
        if (fire_sampling.greedyRaw(x)) |idx| return idx;
    }
    var best: u32 = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = @intCast(i);
    };
    return best;
}

/// The k-th largest value, through a size-k min-heap.
fn kthLargest(gpa: Allocator, x: []const f32, k: u32) !f32 {
    var h: std.ArrayList(f32) = .empty;
    defer h.deinit(gpa);
    try h.ensureTotalCapacity(gpa, k);
    for (x) |v| {
        if (h.items.len < k) {
            h.appendAssumeCapacity(v);
            var i = h.items.len - 1;
            while (i > 0) {
                const parent = (i - 1) / 2;
                if (h.items[parent] <= h.items[i]) break;
                std.mem.swap(f32, &h.items[parent], &h.items[i]);
                i = parent;
            }
        } else if (v > h.items[0]) {
            h.items[0] = v;
            var i: usize = 0;
            while (true) {
                const l = 2 * i + 1;
                if (l >= k) break;
                var m = l;
                if (l + 1 < k and h.items[l + 1] < h.items[l]) m = l + 1;
                if (h.items[i] <= h.items[m]) break;
                std.mem.swap(f32, &h.items[i], &h.items[m]);
                i = m;
            }
        }
    }
    return h.items[0];
}

test "sampler: penalty, top-k, top-p, seeded determinism" {
    const gpa = std.testing.allocator;
    var s = try Sampler.init(gpa, .{ .temperature = 0, .repetition_penalty = 2 }, 4);
    defer s.deinit(gpa);
    s.observe(&.{0});
    // 3.0 / 2 = 1.5 < 2.0: the penalty moves the argmax.
    try std.testing.expectEqual(@as(u32, 1), try s.sample(gpa, &.{ 3.0, 2.0, -1.0, 0.0 }));
    var k1 = try Sampler.init(gpa, .{ .temperature = 1, .top_k = 1, .seed = 7 }, 5);
    defer k1.deinit(gpa);
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 3), try k1.sample(gpa, &.{ 0, 1, 2, 9, 3 }));
    var p = try Sampler.init(gpa, .{ .temperature = 1, .top_p = 0.5, .seed = 1 }, 3);
    defer p.deinit(gpa);
    // Probabilities about 0.84 / 0.11 / 0.04: top-p 0.5 keeps only the first.
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 0), try p.sample(gpa, &.{ 4, 2, 1 }));
    // Many tiny tokens below the cutoff: still only the first survives top-p 0.5.
    var wide = try Sampler.init(gpa, .{ .temperature = 1, .top_p = 0.5, .seed = 2 }, 3000);
    defer wide.deinit(gpa);
    var many: [3000]f32 = @splat(-20);
    many[1234] = 10;
    many[7] = 9;
    for (0..20) |_| try std.testing.expectEqual(@as(u32, 1234), try wide.sample(gpa, &many));
    var a = try Sampler.init(gpa, .{ .temperature = 1, .seed = 42 }, 8);
    defer a.deinit(gpa);
    var b = try Sampler.init(gpa, .{ .temperature = 1, .seed = 42 }, 8);
    defer b.deinit(gpa);
    const logits = [_]f32{ 0.1, 0.5, 0.2, 0.9, 0.3, 0.0, 0.4, 0.8 };
    for (0..50) |_| try std.testing.expectEqual(try a.sample(gpa, &logits), try b.sample(gpa, &logits));
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const g = try Params.fromGenerationConfig(arena.allocator(), "{\"do_sample\":true,\"temperature\":0.1,\"top_k\":50,\"repetition_penalty\":1.1}");
    try std.testing.expectEqual(@as(u32, 50), g.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), g.temperature, 1e-7);
    try std.testing.expect(!g.greedy());
    try std.testing.expect((try Params.fromGenerationConfig(arena.allocator(), "{\"do_sample\":false}")).greedy());
}

fn bruteForceSampleRef(gpa: Allocator, p: Params, rng: *std.Random.DefaultPrng, seen: *std.DynamicBitSetUnmanaged, gen_seen: *std.DynamicBitSetUnmanaged, gen_counts: []const u16, logits: []const f32) !u32 {
    const x = try gpa.alloc(f32, logits.len);
    defer gpa.free(x);
    @memcpy(x, logits);
    for (x) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
    if (p.repetition_penalty != 1) {
        var it = seen.iterator(.{});
        while (it.next()) |id| {
            if (id >= x.len) break;
            x[id] = if (x[id] < 0) x[id] * p.repetition_penalty else x[id] / p.repetition_penalty;
        }
    }
    if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
        var it = gen_seen.iterator(.{});
        while (it.next()) |id| {
            if (id >= x.len) break;
            if (p.presence_penalty != 0) x[id] -= p.presence_penalty;
            if (p.frequency_penalty != 0) x[id] -= p.frequency_penalty * @as(f32, @floatFromInt(gen_counts[id]));
        }
    }
    if (p.temperature == 0) return argmax(x);
    for (x) |*v| v.* /= p.temperature;
    var c: std.ArrayList(Candidate) = .empty;
    defer c.deinit(gpa);
    if (p.top_k > 0 and p.top_k < x.len) {
        const kth = try kthLargest(gpa, x, p.top_k);
        for (x, 0..) |v, i| if (v >= kth) try c.append(gpa, .{ .id = @intCast(i), .logit = v });
    } else {
        try c.ensureTotalCapacity(gpa, x.len);
        for (x, 0..) |v, i| c.appendAssumeCapacity(.{ .id = @intCast(i), .logit = v });
    }
    var max: f32 = -std.math.inf(f32);
    for (c.items) |e| max = @max(max, e.logit);
    var total: f64 = 0;
    for (c.items) |*e| {
        e.logit = @exp(e.logit - max);
        total += e.logit;
    }
    if (p.min_p > 0) {
        var n_keep: usize = 0;
        var new_total: f64 = 0;
        for (c.items) |e| if (e.logit >= p.min_p) {
            c.items[n_keep] = e;
            new_total += e.logit;
            n_keep += 1;
        };
        if (n_keep > 0) {
            c.items.len = n_keep;
            total = new_total;
        }
    }
    if (p.top_p < 1) {
        var below: f64 = 0;
        var cutoff: f32 = 1.0 / 1024.0;
        while (cutoff > 1e-30) : (cutoff /= 1024.0) {
            below = 0;
            for (c.items) |e| if (e.logit < cutoff) {
                below += e.logit;
            };
            if (below / total <= 1 - p.top_p) break;
        } else {
            cutoff = 0;
            below = 0;
        }
        if (cutoff > 0) {
            var n: usize = 0;
            for (c.items) |e| if (e.logit >= cutoff) {
                c.items[n] = e;
                n += 1;
            };
            c.items.len = n;
        }
        std.sort.pdq(Candidate, c.items, {}, struct {
            fn lt(_: void, l: Candidate, r: Candidate) bool {
                return l.logit < r.logit or (l.logit == r.logit and l.id > r.id);
            }
        }.lt);
        var cum: f64 = below / total;
        var drop: usize = 0;
        while (drop + 1 < c.items.len) : (drop += 1) {
            cum += c.items[drop].logit / total;
            if (cum > 1 - p.top_p) break;
        }
        var kept: f64 = 0;
        for (c.items[drop..]) |e| kept += e.logit;
        std.mem.copyForwards(Candidate, c.items[0 .. c.items.len - drop], c.items[drop..]);
        c.items.len -= drop;
        total = kept;
    }
    var r = rng.random().float(f64) * total;
    for (c.items) |e| {
        r -= e.logit;
        if (r < 0) return e.id;
    }
    return c.items[c.items.len - 1].id;
}

test "sampler: logit-cutoff pre-filter matches brute-force reference across regimes" {
    const gpa = std.testing.allocator;
    const V = 4096;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);
    var gen_rng = std.Random.DefaultPrng.init(123456);
    for (logits, 0..) |*v, i| {
        // Long tail of low logits + realistic multi-modal top logits.
        v.* = -25.0 + 30.0 * gen_rng.random().float(f32);
        if (i % 97 == 0) v.* += 10.0;
    }
    logits[77] = 16.5;
    logits[512] = 16.5; // tie test
    logits[1234] = 15.8;
    logits[3999] = 14.9;

    const configs = [_]Params{
        .{ .temperature = 0.8, .top_p = 0.95, .seed = 11 },
        .{ .temperature = 0.8, .min_p = 0.05, .seed = 22 },
        .{ .temperature = 0.7, .top_k = 20, .top_p = 0.9, .min_p = 0.02, .seed = 33 },
        .{ .temperature = 0.7, .top_k = 0, .top_p = 1.0, .seed = 44 },
        .{ .temperature = 1e-5, .top_p = 0.95, .min_p = 0.05, .seed = 55 },
        .{ .temperature = 0.8, .top_p = 0.95, .repetition_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.4, .seed = 66 },
    };

    for (configs) |cfg| {
        var s = try Sampler.init(gpa, cfg, V);
        defer s.deinit(gpa);
        var ref_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_seen.deinit(gpa);
        var ref_gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_gen_seen.deinit(gpa);
        const ref_gen_counts = try gpa.alloc(u16, V);
        defer gpa.free(ref_gen_counts);
        @memset(ref_gen_counts, 0);
        var ref_rng = std.Random.DefaultPrng.init(cfg.seed);

        if (cfg.repetition_penalty != 1) {
            const prompt_ids = [_]u32{ 77, 512, 1234 };
            s.observe(&prompt_ids);
            for (prompt_ids) |id| ref_seen.set(id);
            const gen_ids = [_]u32{ 77, 77, 3999 };
            s.observeGenerated(&gen_ids);
            for (gen_ids) |id| {
                ref_seen.set(id);
                ref_gen_seen.set(id);
                ref_gen_counts[id] +|= 1;
            }
        }

        for (0..32) |_| {
            const got = try s.sample(gpa, logits);
            const want = try bruteForceSampleRef(gpa, cfg, &ref_rng, &ref_seen, &ref_gen_seen, ref_gen_counts, logits);
            try std.testing.expectEqual(want, got);
        }
    }

    // Tiny T near 0 never produces NaN/Inf even with very negative tail (tied max draws 77 or 512).
    var s_tiny = try Sampler.init(gpa, .{ .temperature = 1e-5, .top_k = 5, .min_p = 1.0, .seed = 99 }, V);
    defer s_tiny.deinit(gpa);
    for (0..8) |_| {
        const id = try s_tiny.sample(gpa, logits);
        try std.testing.expect(id == 77 or id == 512);
    }
    logits[77] = 17.5;
    for (0..8) |_| {
        try std.testing.expectEqual(@as(u32, 77), try s_tiny.sample(gpa, logits));
    }
    logits[77] = 16.5;

    // Penalties shift argmax / max_raw at T=0 and T>0.
    var s_pen = try Sampler.init(gpa, .{ .temperature = 0, .repetition_penalty = 2.0, .presence_penalty = 5.0 }, V);
    defer s_pen.deinit(gpa);
    s_pen.observeGenerated(&.{77});
    try std.testing.expectEqual(@as(u32, 512), try s_pen.sample(gpa, logits));
}

test "Sampler matches bruteForceSampleRef with Fire NEON enabled across vocab ties, penalties, and NaNs" {
    const gpa = std.testing.allocator;
    const V = 151_936;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);
    var gen_rng = std.Random.DefaultPrng.init(987654);
    for (logits, 0..) |*v, i| {
        v.* = -30.0 + 35.0 * gen_rng.random().float(f32);
        if (i % 257 == 0) v.* += 10.0;
    }
    logits[131_071] = 18.25;
    logits[131_072] = 18.25; // cross-32-block tie test (earliest wins)
    logits[V - 17] = 17.5;

    const cfgs = [_]Params{
        .{ .temperature = 0 },
        .{ .temperature = 0, .repetition_penalty = 1.4, .presence_penalty = 2.0, .frequency_penalty = 1.0 },
        .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05, .seed = 123 },
        .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05, .repetition_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.4, .seed = 456 },
    };
    for (cfgs) |cfg| {
        var s = try Sampler.init(gpa, cfg, V);
        defer s.deinit(gpa);
        var ref_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_seen.deinit(gpa);
        var ref_gen_seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, V);
        defer ref_gen_seen.deinit(gpa);
        const ref_gen_counts = try gpa.alloc(u16, V);
        defer gpa.free(ref_gen_counts);
        @memset(ref_gen_counts, 0);
        var ref_rng = std.Random.DefaultPrng.init(cfg.seed);

        if (cfg.repetition_penalty != 1) {
            const prompt_ids = [_]u32{ 131_071, 131_072 };
            s.observe(&prompt_ids);
            for (prompt_ids) |id| ref_seen.set(id);
            const gen_ids = [_]u32{ 131_071, 131_071, V - 17 };
            s.observeGenerated(&gen_ids);
            for (gen_ids) |id| {
                ref_seen.set(id);
                ref_gen_seen.set(id);
                ref_gen_counts[id] +|= 1;
            }
        }
        const steps: usize = if (cfg.temperature == 0) 1 else 8;
        for (0..steps) |_| {
            const got = try s.sample(gpa, logits);
            const want = try bruteForceSampleRef(gpa, cfg, &ref_rng, &ref_seen, &ref_gen_seen, ref_gen_counts, logits);
            try std.testing.expectEqual(want, got);
        }
        if (cfg.temperature == 0 and cfg.repetition_penalty == 1) {
            try std.testing.expectEqual(@as(u32, 131_071), argmax(logits));
        }
    }

    var bad_logits: [65]f32 = @splat(1.0);
    var s_nan = try Sampler.init(gpa, .{ .temperature = 0 }, bad_logits.len);
    defer s_nan.deinit(gpa);
    for ([_]f32{ std.math.nan(f32), -std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        bad_logits[33] = bad;
        try std.testing.expectError(error.NonFiniteLogits, s_nan.sample(gpa, &bad_logits));
    }
}
