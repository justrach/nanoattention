//! Adaptive Lightning MTP + O(1) 3-gram `context_copy` speculative decoding
//! orchestrator for Mistral 5 (NemoChonk), with Leviathan/Chen stochastic
//! verification and deterministic forced-rejection rollback hooks.
const std = @import("std");
const dflash2 = @import("dflash2.zig");
const exec = @import("exec.zig");
const io = @import("io.zig");
const kv_cartridge = @import("kv_cartridge.zig");
const nemo_mtp = @import("nemo_mtp.zig");
const sample = @import("sample.zig");
const weights = @import("weights");
const metal = weights.metal;

const Allocator = std.mem.Allocator;

pub const mtp_cartridge_magic = "NANOMTP1";
pub const mtp_cartridge_version: u32 = 1;
const mtp_header_bytes: usize = 48;

pub const PrefillResult = dflash2.PrefillResult;
pub const DecodeResult = dflash2.DecodeResult;
pub const StreamHook = dflash2.StreamHook;
pub const max_copy_tokens: u32 = nemo_mtp.max_verify_rows - 1; // 15 (block_size <= 16)

pub const Options = struct {
    fixed_depth: ?u32 = null,
    enable_context_copy: bool = true,
    context_copy_min_match: u32 = 8,
    /// Draft lm_head contiguous prefix vocab cap (`null` = auto 65536 for vocab >= 131072, `0` = full vocab).
    draft_vocab: ?u32 = null,
    /// Test-only: rejects draft at `force_reject_at` on the first speculative verify cycle.
    force_reject_at: ?u32 = null,
};

pub const DecodeOptions = struct {
    stop_on_eos: bool = true,
    commit_all: bool = false,
    stop_token: ?u32 = null,
    stream: ?StreamHook = null,
};

/// Adaptive EWMA cost-per-token controller over MTP depths `d in {0, 1, 2, 3}`.
pub const DepthController = struct {
    pub const num_depths: usize = nemo_mtp.max_mtp_depth + 1;
    pub const alpha_lambda: f64 = 0.20;
    pub const init_s_ema: f64 = 2.6;
    pub const init_n_ema: f64 = 4.0;
    pub const tau_ms: f64 = 120.0;
    pub const spike_ratio: f64 = 2.0;
    pub const spike_damp: f64 = 0.25;
    pub const hysteresis: f64 = 1.03;
    pub const probe_interval: u32 = 16;
    pub const prior_cost_ms: [num_depths]f64 = .{ 8.1, 10.2, 12.4, 14.8 };

    fixed_depth: ?u32 = null,
    deterministic_cost: bool = false,
    s_ema: f64 = init_s_ema,
    n_ema: f64 = init_n_ema,
    alpha: f64 = init_s_ema / init_n_ema,
    cost_ms: [num_depths]f64 = prior_cost_ms,
    cost_samples: [num_depths]u32 = @splat(0),
    cur_depth: u32 = 1,
    tokens_at_zero: u32 = 0,

    pub fn init(fixed_depth: ?u32) DepthController {
        return .{ .fixed_depth = fixed_depth };
    }

    pub fn reset(self: *DepthController) void {
        self.* = .{
            .fixed_depth = self.fixed_depth,
            .deterministic_cost = self.deterministic_cost,
            .cur_depth = if (self.fixed_depth) |fd| @min(fd, nemo_mtp.max_mtp_depth) else 1,
        };
    }

    pub fn expectedTokens(d: u32, a: f64) f64 {
        var total: f64 = 1.0;
        var p: f64 = 1.0;
        for (0..d) |_| {
            p *= a;
            total += p;
        }
        return total;
    }

    pub fn score(self: *const DepthController, d: u32) f64 {
        return expectedTokens(d, self.alpha) / @max(self.cost_ms[d], 1e-6);
    }

    pub fn choose(self: *DepthController, max_depth: u32) u32 {
        const cap: u32 = @min(max_depth, nemo_mtp.max_mtp_depth);
        if (self.fixed_depth) |fd| return @min(fd, cap);
        if (cap == 0) {
            self.cur_depth = 0;
            return 0;
        }
        // Strict `>` ascending scan breaks exact ties toward the shallower depth.
        var best_d: u32 = 0;
        var best_score = self.score(0);
        var d: u32 = 1;
        while (d <= cap) : (d += 1) {
            const s = self.score(d);
            if (s > best_score) {
                best_score = s;
                best_d = d;
            }
        }
        const cur = @min(self.cur_depth, cap);
        if (best_d != cur and best_score > self.score(cur) * hysteresis) {
            self.cur_depth = best_d;
            self.tokens_at_zero = 0;
            return best_d;
        }
        self.cur_depth = cur;
        if (cur == 0 and self.tokens_at_zero >= probe_interval) {
            self.tokens_at_zero = 0;
            return 1;
        }
        return cur;
    }

    pub fn observe(self: *DepthController, d: u32, accepted: u32, cycle_ms: f64) void {
        if (d >= num_depths) return;
        if (cycle_ms > 0.0 and std.math.isFinite(cycle_ms)) {
            const prev = self.cost_ms[d];
            const n = self.cost_samples[d];
            const max_ms = (if (n == 0) prior_cost_ms[d] else prev) * spike_ratio;
            const clamped_ms = @min(cycle_ms, max_ms);
            if (n < 4) {
                self.cost_samples[d] = n + 1;
                const w: f64 = @floatFromInt(n + 1);
                self.cost_ms[d] = (prev * w + clamped_ms) / (w + 1.0);
            } else {
                var a = 1.0 - @exp(-clamped_ms / tau_ms);
                if (cycle_ms > spike_ratio * prev) a *= spike_damp;
                self.cost_ms[d] = (1.0 - a) * prev + a * clamped_ms;
            }
        }
        if (d >= 1) {
            const acc = @min(accepted, d);
            self.s_ema = (1.0 - alpha_lambda) * self.s_ema + @as(f64, @floatFromInt(acc));
            self.n_ema = (1.0 - alpha_lambda) * self.n_ema + @as(f64, @floatFromInt(@min(acc + 1, d)));
            self.alpha = std.math.clamp(self.s_ema / self.n_ema, 0.0, 0.999);
            if (self.cur_depth != 0) self.tokens_at_zero = 0;
        } else if (self.cur_depth == 0) {
            self.tokens_at_zero +|= 1;
        }
    }
};

/// Fixed-memory O(1) 3-gram 2-way hash-table suffix matcher (`512 KiB`, zero alloc per token).
pub const SamCopier = struct {
    pub const table_buckets: usize = 65536;
    pub const table_ways: usize = 2;
    pub const bucket_mask: u32 = table_buckets - 1;
    pub const max_match_len: usize = 64;
    pub const misses_before_quiet: u32 = 4;
    pub const quiet_cycles: u32 = 8;

    gpa: Allocator,
    min_match: u32,
    tokens: std.ArrayList(u32) = .empty,
    table: *[table_buckets][table_ways]u32,
    misses: u32 = 0,
    quiet_remaining: u32 = 0,
    cur_burst_cap: u32 = 3,

    pub fn init(gpa: Allocator, min_match: u32) !SamCopier {
        const table = try gpa.create([table_buckets][table_ways]u32);
        @memset(std.mem.asBytes(table), 0);
        return .{ .gpa = gpa, .min_match = min_match, .table = table };
    }

    pub fn deinit(self: *SamCopier) void {
        self.tokens.deinit(self.gpa);
        self.gpa.destroy(self.table);
    }

    pub fn reset(self: *SamCopier) void {
        self.tokens.clearRetainingCapacity();
        @memset(std.mem.asBytes(self.table), 0);
        self.misses = 0;
        self.quiet_remaining = 0;
        self.cur_burst_cap = 3;
    }

    fn hash3(a: u32, b: u32, c: u32) u32 {
        var h: u32 = 0x517cc1b7;
        h = (h ^ a) *% 0x9e3779b1;
        h = (h ^ b) *% 0x85ebca77;
        h = (h ^ c) *% 0xc2b2ae3d;
        return (h ^ (h >> 16)) & bucket_mask;
    }

    fn indexAt(self: *SamCopier, idx: usize) void {
        if (idx < 2) return;
        const pos1 = std.math.cast(u32, idx + 1) orelse return;
        const toks = self.tokens.items;
        const bucket = &self.table[hash3(toks[idx - 2], toks[idx - 1], toks[idx])];
        if (bucket[0] == pos1) return;
        bucket[1] = bucket[0];
        bucket[0] = pos1;
    }

    pub fn append(self: *SamCopier, tok: u32) !void {
        const idx = self.tokens.items.len;
        try self.tokens.append(self.gpa, tok);
        self.indexAt(idx);
    }

    pub fn appendSlice(self: *SamCopier, slice: []const u32) !void {
        try self.tokens.ensureUnusedCapacity(self.gpa, slice.len);
        for (slice) |tok| {
            const idx = self.tokens.items.len;
            self.tokens.appendAssumeCapacity(tok);
            self.indexAt(idx);
        }
    }

    pub fn truncate(self: *SamCopier, new_len: usize) void {
        if (new_len >= self.tokens.items.len) return;
        self.tokens.items.len = new_len;
        @memset(std.mem.asBytes(self.table), 0);
        if (new_len > 2) for (2..new_len) |idx| self.indexAt(idx);
    }

    /// Proposes up to `min(max_copy, cur_burst_cap, 15)` continuation tokens strictly
    /// inside committed history (`idx + 1 + n <= tokens.len`).
    pub fn propose(self: *SamCopier, anchor: u32, max_copy: u32, out: []u32) u32 {
        if (self.quiet_remaining > 0) {
            self.quiet_remaining -= 1;
            return 0;
        }
        const toks = self.tokens.items;
        const len = toks.len;
        const cap: usize = @min(out.len, @min(@as(usize, max_copy), @min(@as(usize, self.cur_burst_cap), max_copy_tokens)));
        if (cap == 0 or len < 2) return 0;
        const req_match: usize = @max(@as(usize, self.min_match), 3);
        var best_idx: usize = 0;
        var best_match: usize = 0;
        for (self.table[hash3(toks[len - 2], toks[len - 1], anchor)]) |pos1| {
            if (pos1 == 0) continue;
            const idx: usize = pos1 - 1;
            if (idx < 2 or idx + 1 >= len) continue;
            if (toks[idx] != anchor or toks[idx - 1] != toks[len - 1] or toks[idx - 2] != toks[len - 2]) continue;
            var match_len: usize = 3;
            const max_back = @min(max_match_len, @min(idx + 1, len + 1));
            while (match_len < max_back and toks[idx - match_len] == toks[len - match_len]) : (match_len += 1) {}
            if (match_len >= req_match and match_len > best_match) {
                best_match = match_len;
                best_idx = idx;
            }
        }
        if (best_match == 0) return 0;
        const n = @min(cap, len - (best_idx + 1));
        if (n == 0) return 0;
        @memcpy(out[0..n], toks[best_idx + 1 .. best_idx + 1 + n]);
        return @intCast(n);
    }

    pub fn observe(self: *SamCopier, accepted: u32, proposed: u32) void {
        if (proposed == 0) return;
        if (accepted == 0) {
            self.cur_burst_cap = 3;
            self.misses += 1;
            if (self.misses >= misses_before_quiet) {
                self.quiet_remaining = quiet_cycles;
                self.misses = 0;
            }
            return;
        }
        self.misses = 0;
        if (@as(u64, accepted) * 5 >= @as(u64, proposed) * 4) {
            self.cur_burst_cap = if (self.cur_burst_cap < 5) 5 else max_copy_tokens;
        }
    }
};

const ProbEntry = struct { id: u32, prob: f64 };
const CandEntry = struct { id: u32, w: f32 };

const SampleWorkspace = struct {
    gpa: Allocator,
    has_penalty: bool,
    penalty_buf: []f32 = &.{},
    draft_logits: []f32 = &.{},
    heap: std.ArrayList(f32) = .empty,
    cands: std.ArrayList(CandEntry) = .empty,
    target_dist: std.ArrayList(ProbEntry) = .empty,
    draft_dist: std.ArrayList(ProbEntry) = .empty,
    residual: std.ArrayList(ProbEntry) = .empty,

    fn init(gpa: Allocator, vocab: usize, p: sample.Params, max_depth: u32) !SampleWorkspace {
        const has_penalty = p.repetition_penalty != 1 or p.presence_penalty != 0 or p.frequency_penalty != 0;
        var ws: SampleWorkspace = .{ .gpa = gpa, .has_penalty = has_penalty };
        errdefer ws.deinit();
        if (has_penalty) ws.penalty_buf = try gpa.alloc(f32, vocab);
        if (p.temperature > 0 and max_depth > 0) ws.draft_logits = try gpa.alloc(f32, @as(usize, max_depth) * vocab);
        return ws;
    }

    fn deinit(self: *SampleWorkspace) void {
        if (self.penalty_buf.len > 0) self.gpa.free(self.penalty_buf);
        if (self.draft_logits.len > 0) self.gpa.free(self.draft_logits);
        self.heap.deinit(self.gpa);
        self.cands.deinit(self.gpa);
        self.target_dist.deinit(self.gpa);
        self.draft_dist.deinit(self.gpa);
        self.residual.deinit(self.gpa);
    }

    fn isFirst(extra: []const u32, i: usize) bool {
        for (extra[0..i]) |prev| if (prev == extra[i]) return false;
        return true;
    }

    fn applyPenalties(self: *SampleWorkspace, logits: []const f32, smp: *const sample.Sampler, extra: []const u32) ![]const f32 {
        if (!self.has_penalty) {
            for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            return logits;
        }
        const p = smp.params;
        const xm = self.penalty_buf[0..logits.len];
        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            xm[i] = v;
        }
        if (p.repetition_penalty != 1) {
            var it = smp.seen.iterator(.{});
            while (it.next()) |id| if (id < xm.len) {
                xm[id] = if (xm[id] < 0) xm[id] * p.repetition_penalty else xm[id] / p.repetition_penalty;
            };
        }
        if (p.presence_penalty != 0 or p.frequency_penalty != 0) {
            var it = smp.gen_seen.iterator(.{});
            while (it.next()) |id| if (id < xm.len) {
                if (p.presence_penalty != 0) xm[id] -= p.presence_penalty;
                if (p.frequency_penalty != 0) xm[id] -= p.frequency_penalty * @as(f32, @floatFromInt(smp.gen_counts[id]));
            };
        }
        for (extra, 0..) |id, i| {
            if (id >= xm.len or !isFirst(extra, i)) continue;
            if (p.repetition_penalty != 1 and !smp.seen.isSet(id)) {
                xm[id] = if (xm[id] < 0) xm[id] * p.repetition_penalty else xm[id] / p.repetition_penalty;
            }
            if (p.presence_penalty != 0 and !smp.gen_seen.isSet(id)) xm[id] -= p.presence_penalty;
            if (p.frequency_penalty != 0) {
                var cnt: u32 = 0;
                for (extra[i..]) |e| if (e == id) {
                    cnt += 1;
                };
                xm[id] -= p.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
        return xm;
    }

    fn kthLargest(self: *SampleWorkspace, x: []const f32, k: u32) !f32 {
        const h = &self.heap;
        h.clearRetainingCapacity();
        try h.ensureTotalCapacity(self.gpa, k);
        for (x[0..k]) |v| {
            h.appendAssumeCapacity(v);
            var idx = h.items.len - 1;
            while (idx > 0) : (idx = (idx - 1) / 2) {
                const parent = (idx - 1) / 2;
                if (h.items[parent] <= h.items[idx]) break;
                std.mem.swap(f32, &h.items[parent], &h.items[idx]);
            }
        }
        for (x[k..]) |v| {
            if (v <= h.items[0]) continue;
            h.items[0] = v;
            var i: usize = 0;
            while (2 * i + 1 < k) {
                const l = 2 * i + 1;
                const m = if (l + 1 < k and h.items[l + 1] < h.items[l]) l + 1 else l;
                if (h.items[i] <= h.items[m]) break;
                std.mem.swap(f32, &h.items[i], &h.items[m]);
                i = m;
            }
        }
        return h.items[0];
    }

    fn buildDist(self: *SampleWorkspace, out: *std.ArrayList(ProbEntry), logits: []const f32, smp: *const sample.Sampler, extra: []const u32) !void {
        const p = smp.params;
        const x = try self.applyPenalties(logits, smp, extra);
        out.clearRetainingCapacity();
        if (x.len == 0) return;
        var max_raw: f32 = -std.math.inf(f32);
        for (x) |v| max_raw = @max(max_raw, v);
        const min_p_cut: f32 = if (p.min_p > 0)
            @floatCast(@as(f64, max_raw) + @as(f64, p.temperature) * (@log(@as(f64, p.min_p)) - 1e-3))
        else
            -std.math.inf(f32);
        const base_cut: f32 = if (p.top_k > 0 and p.top_k < x.len)
            try self.kthLargest(x, p.top_k)
        else
            @floatCast(@as(f64, max_raw) - 30.0 * @as(f64, p.temperature));
        const thresh = @max(base_cut, min_p_cut);

        const c = &self.cands;
        c.clearRetainingCapacity();
        var total: f64 = 0;
        for (x, 0..) |v, i| if (v >= thresh) {
            const w: f32 = @exp((v - max_raw) / p.temperature);
            try c.append(self.gpa, .{ .id = @intCast(i), .w = w });
            total += w;
        };
        if (p.min_p > 0) {
            var n_keep: usize = 0;
            var new_total: f64 = 0;
            for (c.items) |e| if (e.w >= p.min_p) {
                c.items[n_keep] = e;
                new_total += e.w;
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
                for (c.items) |e| if (e.w < cutoff) {
                    below += e.w;
                };
                if (below / total <= 1.0 - p.top_p) break;
            } else {
                cutoff = 0;
                below = 0;
            }
            if (cutoff > 0) {
                var n: usize = 0;
                for (c.items) |e| if (e.w >= cutoff) {
                    c.items[n] = e;
                    n += 1;
                };
                c.items.len = n;
            }
            std.sort.pdq(CandEntry, c.items, {}, struct {
                fn lt(_: void, l: CandEntry, r: CandEntry) bool {
                    return l.w < r.w or (l.w == r.w and l.id > r.id);
                }
            }.lt);
            var cum: f64 = below / total;
            var drop: usize = 0;
            while (drop + 1 < c.items.len) : (drop += 1) {
                cum += c.items[drop].w / total;
                if (cum > 1.0 - p.top_p) break;
            }
            total = 0;
            for (c.items[drop..]) |e| total += e.w;
            std.mem.copyForwards(CandEntry, c.items[0 .. c.items.len - drop], c.items[drop..]);
            c.items.len -= drop;
        }
        try out.ensureTotalCapacity(self.gpa, c.items.len);
        const inv = 1.0 / @max(total, 1e-300);
        for (c.items) |e| out.appendAssumeCapacity(.{ .id = e.id, .prob = @as(f64, e.w) * inv });
    }

    fn distProb(dist: []const ProbEntry, id: u32) f64 {
        for (dist) |e| if (e.id == id) return e.prob;
        return 0.0;
    }

    fn drawDist(dist: []const ProbEntry, rng: *std.Random.DefaultPrng, exclude: ?u32) u32 {
        var total: f64 = 0;
        for (dist) |e| if (exclude == null or e.id != exclude.?) {
            total += e.prob;
        };
        if (total <= 0.0) {
            if (exclude != null) return drawDist(dist, rng, null);
            return dist[dist.len - 1].id;
        }
        var r = rng.random().float(f64) * total;
        var last = dist[dist.len - 1].id;
        for (dist) |e| if (exclude == null or e.id != exclude.?) {
            last = e.id;
            r -= e.prob;
            if (r < 0) return e.id;
        };
        return last;
    }

    fn drawResidual(self: *SampleWorkspace, p: []const ProbEntry, q: []const ProbEntry, rng: *std.Random.DefaultPrng) !u32 {
        self.residual.clearRetainingCapacity();
        var total: f64 = 0;
        for (p) |pe| {
            const diff = pe.prob - distProb(q, pe.id);
            if (diff > 0.0) {
                try self.residual.append(self.gpa, .{ .id = pe.id, .prob = diff });
                total += diff;
            }
        }
        return if (total <= 0.0 or self.residual.items.len == 0) drawDist(p, rng, null) else drawDist(self.residual.items, rng, null);
    }
};

/// Top-level Lightning MTP + `context_copy` speculative decoding engine.
pub const SpecEngine = struct {
    gpa: Allocator,
    mtp: nemo_mtp.MtpHead,
    controller: DepthController,
    copier: SamCopier,
    opts: Options,
    need_seam_prime: bool = false,
    prev_committed: [nemo_mtp.max_verify_rows]u32 = undefined,
    prev_n_keep: u32 = 0,

    pub fn init(gpa: Allocator, target: *exec.Engine, store: *weights.Store, config_bytes: []const u8, options: Options) !*SpecEngine {
        if (options.fixed_depth) |fd| if (fd > nemo_mtp.max_mtp_depth) return error.InvalidFixedDepth;
        try target.enableNemoVerifySnaps();
        const self = try gpa.create(SpecEngine);
        errdefer gpa.destroy(self);
        var mtp = try nemo_mtp.MtpHead.init(gpa, target, store, config_bytes, target.batch, target.context);
        errdefer mtp.deinit();
        const eff_draft_vocab: u32 = if (options.draft_vocab) |dv| dv else if (mtp.vocab >= 131072) nemo_mtp.default_draft_vocab else 0;
        try mtp.setDraftVocab(eff_draft_vocab);
        var copier = try SamCopier.init(gpa, options.context_copy_min_match);
        errdefer copier.deinit();
        self.* = .{ .gpa = gpa, .mtp = mtp, .controller = DepthController.init(options.fixed_depth), .copier = copier, .opts = options };
        return self;
    }

    pub fn deinit(self: *SpecEngine) void {
        self.copier.deinit();
        self.mtp.deinit();
        self.gpa.destroy(self);
    }

    pub fn reset(self: *SpecEngine) void {
        self.mtp.reset();
        self.controller.reset();
        self.copier.reset();
        self.need_seam_prime = false;
        self.prev_n_keep = 0;
    }

    pub fn setDeterministicCost(self: *SpecEngine, v: bool) void {
        self.controller.deterministic_cost = v;
    }

    fn isEos(target: *const exec.Engine, tok: u32) bool {
        return std.mem.indexOfScalar(u32, target.program.meta.eos, tok) != null;
    }

    fn shouldStop(hook: ?StreamHook) bool {
        const sh = hook orelse return false;
        return if (sh.should_stop) |f| f(sh.ctx) else false;
    }

    pub fn prefill(self: *SpecEngine, target: *exec.Engine, prompt: []const u32) !PrefillResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        const pos0 = target.position;
        try target.ensureSequenceCapacity(try std.math.add(u32, pos0, std.math.cast(u32, prompt.len) orelse return error.InvalidBatchLength));
        var dispatches: u64 = 0;
        if (pos0 == 0) {
            self.copier.reset();
        } else {
            if (self.prev_n_keep > 0) return error.MtpCacheOutOfSync;
            if (self.mtp.deferredCount() > 0) dispatches += try self.mtp.flushDeferred();
            if (self.mtp.hist_offset + @intFromBool(self.mtp.has_pending_h) != pos0) return error.MtpCacheOutOfSync;
            if (self.copier.tokens.items.len > pos0) self.copier.truncate(pos0);
        }
        var forwards: usize = 0;
        var last_row: u32 = 0;
        var i: usize = 0;
        while (i < prompt.len) : (forwards += 1) {
            const n = @min(target.batch, prompt.len - i);
            const chunk = prompt[i..][0..n];
            const out_first: u32 = if (i + n == prompt.len) @intCast(n - 1) else @intCast(n);
            {
                const cap = try self.mtp.makeCapture(@intCast(n));
                target.capture = &cap;
                defer target.capture = null;
                try target.forward(chunk, out_first);
            }
            dispatches += target.last.dispatches + try self.mtp.primeChunk(chunk);
            try self.copier.appendSlice(chunk);
            last_row = target.out_end -| 1;
            i += n;
        }
        self.need_seam_prime = true;
        self.prev_n_keep = 0;
        return .{ .last_row = last_row, .dispatches = dispatches, .forwards = forwards };
    }

    pub fn decodeGreedy(self: *SpecEngine, target: *exec.Engine, first_token: u32, max_tokens: u32, stop_on_eos: bool, hook: ?StreamHook, out: *std.ArrayList(u32)) !DecodeResult {
        return self.decodeWithOptions(target, null, first_token, max_tokens, .{ .stop_on_eos = stop_on_eos, .stream = hook }, out);
    }

    pub fn decodeSampled(self: *SpecEngine, target: *exec.Engine, sampler: *sample.Sampler, first_token: u32, max_tokens: u32, stop_on_eos: bool, hook: ?StreamHook, out: *std.ArrayList(u32)) !DecodeResult {
        return self.decodeWithOptions(target, sampler, first_token, max_tokens, .{ .stop_on_eos = stop_on_eos, .stream = hook }, out);
    }

    pub fn commitSingle(self: *SpecEngine, target: *exec.Engine, tok: u32) !u64 {
        if (target.position >= target.context) return 0;
        var dispatches: u64 = 0;
        if (self.prev_n_keep > 0) {
            dispatches += try self.mtp.foldAndDraft(self.prev_committed[0..self.prev_n_keep], 0, &.{}, null);
            self.prev_n_keep = 0;
        }
        {
            const cap = try self.mtp.makeCapture(1);
            target.capture = &cap;
            defer target.capture = null;
            try target.forward(&.{tok}, 0);
        }
        dispatches += target.last.dispatches;
        dispatches += try self.mtp.primeChunk(&.{tok});
        try self.copier.append(tok);
        self.need_seam_prime = true;
        return dispatches;
    }

    fn verifyAccept(target: *exec.Engine, smp_opt: ?*sample.Sampler, ws_opt: ?*SampleWorkspace, vocab: usize, draft_v: usize, drafts: []const u32, sampled: []const bool, d: u32, forced_k: ?u32) !struct { accept: u32, bonus: u32 } {
        var acc: u32 = 0;
        if (smp_opt) |smp| {
            const ws = ws_opt.?;
            if (smp.params.temperature == 0) {
                while (acc < d) : (acc += 1) {
                    const pred = sample.argmax(try ws.applyPenalties(try target.logits(acc), smp, drafts[0..acc]));
                    if (forced_k == acc or pred != drafts[acc]) return .{ .accept = acc, .bonus = pred };
                }
                return .{ .accept = d, .bonus = sample.argmax(try ws.applyPenalties(try target.logits(d), smp, drafts[0..d])) };
            }
            while (acc < d) : (acc += 1) {
                try ws.buildDist(&ws.target_dist, try target.logits(acc), smp, drafts[0..acc]);
                if (forced_k == acc) return .{ .accept = acc, .bonus = SampleWorkspace.drawDist(ws.target_dist.items, &smp.rng, null) };
                const x = drafts[acc];
                const px = SampleWorkspace.distProb(ws.target_dist.items, x);
                if (sampled[acc]) {
                    try ws.buildDist(&ws.draft_dist, ws.draft_logits[acc * vocab .. acc * vocab + draft_v], smp, drafts[0..acc]);
                    const qx = SampleWorkspace.distProb(ws.draft_dist.items, x);
                    if (smp.rng.random().float(f64) >= (if (px >= qx) 1.0 else px / qx)) {
                        return .{ .accept = acc, .bonus = try ws.drawResidual(ws.target_dist.items, ws.draft_dist.items, &smp.rng) };
                    }
                } else if (smp.rng.random().float(f64) >= px) {
                    return .{ .accept = acc, .bonus = SampleWorkspace.drawDist(ws.target_dist.items, &smp.rng, x) };
                }
            }
            try ws.buildDist(&ws.target_dist, try target.logits(d), smp, drafts[0..d]);
            return .{ .accept = d, .bonus = SampleWorkspace.drawDist(ws.target_dist.items, &smp.rng, null) };
        }
        while (acc < d) : (acc += 1) {
            const pred = try target.next(acc);
            if (forced_k == acc or pred != drafts[acc]) return .{ .accept = acc, .bonus = pred };
        }
        return .{ .accept = d, .bonus = try target.next(d) };
    }

    pub fn decodeWithOptions(self: *SpecEngine, target: *exec.Engine, sampler_opt: ?*sample.Sampler, first_token: u32, max_tokens: u32, dopts: DecodeOptions, out: *std.ArrayList(u32)) !DecodeResult {
        const stop_on_eos = dopts.stop_on_eos;
        const hook = dopts.stream;
        var res: DecodeResult = .{ .count = 0, .eos = false, .last_row = target.out_end -| 1, .next_token = first_token, .batches = 0, .proposed = 0, .accepted = 0, .dispatches = 0, .draft_seconds = 0, .verify_seconds = 0 };
        if (max_tokens == 0 or shouldStop(hook)) {
            res.interrupted = max_tokens > 0;
            try target.ctx.finish();
            return res;
        }
        const vocab: usize = target.program.logits.width;
        const draft_v: usize = if (self.mtp.draftVocab() > 0) @min(@as(usize, self.mtp.draftVocab()), vocab) else vocab;
        const mtp_max_d = @min(self.mtp.maxDepth(), nemo_mtp.max_mtp_depth);
        var ws_opt: ?SampleWorkspace = if (sampler_opt) |smp| try SampleWorkspace.init(self.gpa, vocab, smp.params, mtp_max_d) else null;
        defer if (ws_opt) |*ws| ws.deinit();

        const first_is_eos = stop_on_eos and isEos(target, first_token);
        const first_is_stop = dopts.stop_token != null and first_token == dopts.stop_token.?;
        try out.append(self.gpa, first_token);
        if (sampler_opt) |smp| smp.observeGenerated(&.{first_token});
        if (hook) |sh| try sh.on_token(sh.ctx, first_token, first_is_eos);
        res.count = 1;
        res.eos = first_is_eos;
        var hit_stop = first_is_stop;

        var anchor = first_token;
        var force_reject = self.opts.force_reject_at;
        var prev_was_copy = false;
        var drafts: [nemo_mtp.max_verify_rows]u32 = undefined;
        var raw_drafts: [nemo_mtp.max_verify_rows]u32 = undefined;
        var verify_buf: [nemo_mtp.max_verify_rows]u32 = undefined;

        while (!res.eos and !hit_stop and res.count < max_tokens) {
            if (target.position >= target.context) {
                res.context_full = true;
                break;
            }
            if (shouldStop(hook)) {
                res.interrupted = true;
                break;
            }
            const remaining = max_tokens - @as(u32, @intCast(res.count));
            const ctx_rem = target.context - target.position;
            const batch_max_d: u32 = if (target.batch > 1) @min(target.batch - 1, nemo_mtp.max_verify_rows - 1) else 0;
            const max_d = @min(@min(remaining - 1, ctx_rem - 1), batch_max_d);

            var used_copy = false;
            var d: u32 = 0;
            if (self.opts.enable_context_copy and max_d >= 2) {
                const copy_max = @min(max_d, max_copy_tokens);
                const k = self.copier.propose(anchor, copy_max, drafts[0..copy_max]);
                if (k >= 2) {
                    d = k;
                    used_copy = true;
                }
            }
            var chosen_d: u32 = 0;
            var flushed_deferred = false;
            const td0 = try io.now();
            if (!used_copy) {
                chosen_d = if (max_d == 0) 0 else self.controller.choose(mtp_max_d);
                d = @min(chosen_d, max_d);
            }
            const draft_logits_opt: ?[]f32 = if (!used_copy and d > 0)
                if (ws_opt) |*ws| (if (ws.draft_logits.len >= @as(usize, d) * vocab) ws.draft_logits[0 .. @as(usize, d) * vocab] else null) else null
            else
                null;
            const use_single_cb = !metal.is_cuda and !used_copy and d >= 1 and sampler_opt == null and self.mtp.deferredCount() == 0 and (self.need_seam_prime or self.prev_n_keep > 0);
            const pos_before = target.position;
            var draft_dt: f64 = 0;
            var tv0: f64 = 0;
            var draft_sampled: [nemo_mtp.max_verify_rows]bool = @splat(false);

            if (use_single_cb) {
                const T: u32 = 1 + d;
                try target.ensureSequenceCapacity(pos_before + T);
                try target.d2Release();
                verify_buf[0] = anchor;
                if (d > 0) @memset(verify_buf[1 .. 1 + d], 0);
                self.mtp.gpu_verify_toks.structs(u32)[0] = anchor;
                const from_pending = self.need_seam_prime;
                const committed_slice: []const u32 = if (from_pending) &.{anchor} else self.prev_committed[0..self.prev_n_keep];
                res.dispatches += try self.mtp.encodeDraftAsync(from_pending, committed_slice, d);
                self.need_seam_prime = false;
                self.prev_n_keep = 0;
                draft_dt = (try io.now()) - td0;
                res.draft_seconds += draft_dt;

                tv0 = try io.now();
                {
                    errdefer target.ctx.finish() catch {};
                    const cap = try self.mtp.makeCapture(T);
                    target.capture = &cap;
                    defer target.capture = null;
                    target.gpu_tokens = .{ .buf = self.mtp.gpu_verify_toks, .off_words = 0 };
                    try target.forward(verify_buf[0..T], 0);
                }
                const vt = self.mtp.gpu_verify_toks.structs(u32);
                for (0..d) |j| {
                    const dt = vt[1 + j];
                    if (dt >= vocab) return error.NonFiniteLogits;
                    drafts[j] = dt;
                }
            } else {
                if (!used_copy and d == 0) {
                    if (self.need_seam_prime) {
                        const fd = try self.mtp.deferPendingSeam(anchor);
                        res.dispatches += fd;
                        flushed_deferred = fd > 0;
                        self.need_seam_prime = false;
                    } else if (self.prev_n_keep > 0) {
                        const fd = try self.mtp.deferFromCapture(self.prev_committed[0..self.prev_n_keep]);
                        res.dispatches += fd;
                        flushed_deferred = fd > 0;
                        self.prev_n_keep = 0;
                    }
                } else if (self.need_seam_prime) {
                    flushed_deferred = self.mtp.deferredCount() > 0;
                    res.dispatches += try self.mtp.primeSeamAndDraft(anchor, if (used_copy) 0 else d, if (used_copy) &.{} else drafts[0..d], draft_logits_opt);
                    self.need_seam_prime = false;
                } else if (self.prev_n_keep > 0) {
                    flushed_deferred = self.mtp.deferredCount() > 0;
                    res.dispatches += try self.mtp.foldAndDraft(self.prev_committed[0..self.prev_n_keep], if (used_copy) 0 else d, if (used_copy) &.{} else drafts[0..d], draft_logits_opt);
                    self.prev_n_keep = 0;
                } else if (!used_copy) {
                    d = 0;
                }
                draft_dt = (try io.now()) - td0;
                res.draft_seconds += draft_dt;

                if (!used_copy and d > 0) {
                    @memcpy(raw_drafts[0..d], drafts[0..d]);
                    if (sampler_opt) |smp| if (smp.params.temperature > 0) {
                        const ws = &ws_opt.?;
                        for (0..d) |j| {
                            // Diverged tail drafts stay valid one-hot proposals (exact Leviathan/Chen).
                            if (j > 0 and drafts[j - 1] != raw_drafts[j - 1]) break;
                            try ws.buildDist(&ws.draft_dist, ws.draft_logits[j * vocab .. j * vocab + draft_v], smp, drafts[0..j]);
                            if (ws.draft_dist.items.len > 0) {
                                drafts[j] = SampleWorkspace.drawDist(ws.draft_dist.items, &smp.rng, null);
                                draft_sampled[j] = true;
                            }
                        }
                    };
                }

                const T: u32 = 1 + d;
                verify_buf[0] = anchor;
                if (d > 0) @memcpy(verify_buf[1 .. 1 + d], drafts[0..d]);
                try target.ensureSequenceCapacity(pos_before + T);

                tv0 = try io.now();
                {
                    const cap = try self.mtp.makeCapture(T);
                    target.capture = &cap;
                    defer target.capture = null;
                    try target.forward(verify_buf[0..T], 0);
                }
            }
            res.dispatches += target.last.dispatches;
            res.verify_gpu_seconds += target.last.gpu_seconds;
            res.batches += 1;
            res.proposed += d;

            const forced_k: ?u32 = if (d >= 1 and force_reject != null) blk: {
                const k = force_reject.?;
                if (k < d) {
                    force_reject = null;
                    break :blk k;
                }
                break :blk null;
            } else null;
            const va = try verifyAccept(target, sampler_opt, if (ws_opt) |*ws| ws else null, vocab, draft_v, &drafts, &draft_sampled, d, forced_k);

            var stopped_mid_draft = false;
            for (0..va.accept) |ju| {
                const j: u32 = @intCast(ju);
                const tok = drafts[j];
                const tok_eos = stop_on_eos and isEos(target, tok);
                const tok_stop = dopts.stop_token != null and tok == dopts.stop_token.?;
                try out.append(self.gpa, tok);
                res.count += 1;
                res.accepted += 1;
                if (sampler_opt) |smp| smp.observeGenerated(&.{tok});
                if (tok_eos or tok_stop or res.count >= max_tokens) {
                    try target.rewindNoDrain(pos_before + j + 1);
                    try self.copier.append(anchor);
                    if (j > 0) try self.copier.appendSlice(drafts[0..j]);
                    @memcpy(self.prev_committed[0 .. j + 1], drafts[0 .. j + 1]);
                    self.prev_n_keep = j + 1;
                    res.eos = tok_eos;
                    hit_stop = tok_stop;
                    res.last_row = j;
                    res.next_token = tok;
                    if (hook) |sh| try sh.on_token(sh.ctx, tok, tok_eos);
                    stopped_mid_draft = true;
                    break;
                }
                if (hook) |sh| try sh.on_token(sh.ctx, tok, false);
                if (shouldStop(hook)) {
                    try target.rewindNoDrain(pos_before + j + 1);
                    try self.copier.append(anchor);
                    if (j > 0) try self.copier.appendSlice(drafts[0..j]);
                    @memcpy(self.prev_committed[0 .. j + 1], drafts[0 .. j + 1]);
                    self.prev_n_keep = j + 1;
                    res.interrupted = true;
                    res.last_row = j;
                    res.next_token = tok;
                    stopped_mid_draft = true;
                    break;
                }
            }
            if (!stopped_mid_draft) {
                const bonus_eos = stop_on_eos and isEos(target, va.bonus);
                const bonus_stop = dopts.stop_token != null and va.bonus == dopts.stop_token.?;
                try out.append(self.gpa, va.bonus);
                res.count += 1;
                if (sampler_opt) |smp| smp.observeGenerated(&.{va.bonus});
                if (va.accept < d) try target.rewindNoDrain(pos_before + va.accept + 1);
                try self.copier.append(anchor);
                if (va.accept > 0) try self.copier.appendSlice(drafts[0..va.accept]);
                res.last_row = va.accept;
                res.next_token = va.bonus;
                res.eos = bonus_eos;
                hit_stop = bonus_stop;
                if (va.accept > 0) @memcpy(self.prev_committed[0..va.accept], drafts[0..va.accept]);
                self.prev_committed[va.accept] = va.bonus;
                self.prev_n_keep = va.accept + 1;
                anchor = va.bonus;
                if (hook) |sh| try sh.on_token(sh.ctx, va.bonus, bonus_eos);
            }
            const verify_dt = (try io.now()) - tv0;
            res.verify_seconds += verify_dt;
            const clamped_d = !used_copy and d < chosen_d;
            if (used_copy) {
                self.copier.observe(va.accept, d);
            } else {
                const obs_ms: f64 = if (clamped_d or prev_was_copy or flushed_deferred or self.controller.deterministic_cost) 0.0 else (draft_dt + verify_dt) * 1000.0;
                self.controller.observe(d, va.accept, obs_ms);
            }
            prev_was_copy = used_copy;
            if (stopped_mid_draft) break;
        }
        if (dopts.commit_all and res.count > 0 and target.position < target.context) {
            res.dispatches += try self.commitSingle(target, res.next_token);
            res.last_row = 0;
        }
        try target.ctx.finish();
        return res;
    }

    pub fn serializeCartridge(self: *SpecEngine, target: *exec.Engine, gpa: Allocator, dtype: kv_cartridge.DType, nkv_digest: u64) ![]u8 {
        if (self.prev_n_keep > 0) return error.UncommittedMtpState;
        if (self.mtp.deferredCount() > 0) _ = try self.mtp.flushDeferred();
        if (self.mtp.engine.position != self.mtp.hist_offset) try self.mtp.engine.rewindNoDrain(self.mtp.hist_offset);
        try target.d2Settle();
        try target.ctx.finish();
        if (self.mtp.has_pending_h) {
            if (target.position == 0 or self.mtp.hist_offset != target.position - 1) return error.MtpCacheOutOfSync;
        } else {
            if (target.position != 0 or self.mtp.hist_offset != 0) return error.MtpCacheOutOfSync;
        }
        const embedded = try kv_cartridge.serializeToBytes(&self.mtp.engine, gpa, dtype, "{}");
        defer gpa.free(embedded.bytes);

        const pending_bytes = try std.math.mul(usize, self.mtp.hidden, @sizeOf(f32));
        const copier_len = std.math.cast(u32, self.copier.tokens.items.len) orelse return error.InvalidCartridgeSize;
        const copier_bytes = try std.math.mul(usize, self.copier.tokens.items.len, @sizeOf(u32));
        const total_bytes = try std.math.add(usize, try std.math.add(usize, try std.math.add(usize, mtp_header_bytes, pending_bytes), copier_bytes), embedded.bytes.len);
        const out = try gpa.alloc(u8, total_bytes);
        errdefer gpa.free(out);

        @memcpy(out[0..8], mtp_cartridge_magic);
        std.mem.writeInt(u32, out[8..12], mtp_cartridge_version, .little);
        std.mem.writeInt(u32, out[12..16], target.position, .little);
        std.mem.writeInt(u32, out[16..20], self.mtp.hist_offset, .little);
        std.mem.writeInt(u32, out[20..24], self.mtp.hidden, .little);
        std.mem.writeInt(u32, out[24..28], @intFromBool(self.mtp.has_pending_h), .little);
        std.mem.writeInt(u32, out[28..32], copier_len, .little);
        std.mem.writeInt(u64, out[32..40], embedded.bytes.len, .little);
        std.mem.writeInt(u64, out[40..48], nkv_digest, .little);

        const pending_dst = out[mtp_header_bytes..][0..pending_bytes];
        if (self.mtp.has_pending_h) {
            if (metal.is_cuda) {
                try self.mtp.pending_h.download(target.ctx, 0, pending_dst);
            } else {
                @memcpy(pending_dst, self.mtp.pending_h.structs(u8)[0..pending_bytes]);
            }
        } else {
            @memset(pending_dst, 0);
        }

        const copier_off = mtp_header_bytes + pending_bytes;
        for (self.copier.tokens.items, 0..) |tok, idx| {
            std.mem.writeInt(u32, out[copier_off + idx * 4 ..][0..4], tok, .little);
        }
        @memcpy(out[copier_off + copier_bytes ..][0..embedded.bytes.len], embedded.bytes);
        return out;
    }

    pub fn saveCartridge(self: *SpecEngine, target: *exec.Engine, gpa: Allocator, a: Allocator, path: []const u8, dtype: kv_cartridge.DType, nkv_digest: u64) !u64 {
        const bytes = try self.serializeCartridge(target, gpa, dtype, nkv_digest);
        defer gpa.free(bytes);
        try kv_cartridge.writeFileAtomic(a, path, bytes);
        return bytes.len;
    }

    pub fn loadCartridgeFromBytes(self: *SpecEngine, target: *exec.Engine, a: Allocator, raw: []const u8, expected_target_pos: u32, expected_nkv_digest: ?u64) !void {
        if (raw.len < mtp_header_bytes) return error.TruncatedMtpCartridge;
        if (!std.mem.eql(u8, raw[0..8], mtp_cartridge_magic)) return error.InvalidMtpCartridgeMagic;
        const version = std.mem.readInt(u32, raw[8..12], .little);
        if (version != mtp_cartridge_version) return error.UnsupportedMtpCartridgeVersion;
        const target_pos = std.mem.readInt(u32, raw[12..16], .little);
        const hist_offset = std.mem.readInt(u32, raw[16..20], .little);
        const hidden = std.mem.readInt(u32, raw[20..24], .little);
        const has_pending_raw = std.mem.readInt(u32, raw[24..28], .little);
        const copier_len = std.mem.readInt(u32, raw[28..32], .little);
        const embedded_nkv_u64 = std.mem.readInt(u64, raw[32..40], .little);
        const nkv_digest = std.mem.readInt(u64, raw[40..48], .little);

        if (target_pos != expected_target_pos) return error.MtpCartridgePositionMismatch;
        if (hidden != self.mtp.hidden) return error.MtpCartridgeHiddenMismatch;
        if (has_pending_raw > 1) return error.InvalidMtpCartridgeHeader;
        if (expected_nkv_digest) |d| if (nkv_digest != d) return error.MtpCartridgeDigestMismatch;
        const has_pending = has_pending_raw == 1;
        const sync_ok = if (has_pending) (target_pos >= 1 and hist_offset == target_pos - 1) else (target_pos == 0 and hist_offset == 0);
        if (!sync_ok) return error.MtpCacheOutOfSync;

        const pending_bytes = std.math.mul(usize, hidden, @sizeOf(f32)) catch return error.TruncatedMtpCartridge;
        const copier_bytes = std.math.mul(usize, copier_len, @sizeOf(u32)) catch return error.TruncatedMtpCartridge;
        const embedded_nkv_bytes = std.math.cast(usize, embedded_nkv_u64) orelse return error.TruncatedMtpCartridge;
        const with_pending = std.math.add(usize, mtp_header_bytes, pending_bytes) catch return error.TruncatedMtpCartridge;
        const with_copier = std.math.add(usize, with_pending, copier_bytes) catch return error.TruncatedMtpCartridge;
        const payload_end = std.math.add(usize, with_copier, embedded_nkv_bytes) catch return error.TruncatedMtpCartridge;
        if (payload_end != raw.len) return error.InvalidMtpCartridgeSize;

        const pending_slice = raw[mtp_header_bytes..with_pending];
        const copier_slice = raw[with_pending..with_copier];
        const embedded_slice = raw[with_copier..payload_end];

        const copier_tmp = try a.alloc(u32, copier_len);
        defer a.free(copier_tmp);
        for (0..copier_len) |i| {
            copier_tmp[i] = std.mem.readInt(u32, copier_slice[i * 4 ..][0..4], .little);
        }
        try self.copier.tokens.ensureTotalCapacity(self.gpa, copier_len);

        if (embedded_slice.len < 20 or std.mem.readInt(u32, embedded_slice[16..20], .little) != hist_offset) return error.MtpCacheOutOfSync;
        try target.ctx.finish();
        const sum = try kv_cartridge.loadFromBytes(&self.mtp.engine, a, embedded_slice);
        if (sum.position != hist_offset) return error.MtpCacheOutOfSync;
        if (metal.is_cuda) {
            try self.mtp.pending_h.upload(target.ctx, 0, pending_slice);
        } else {
            @memcpy(self.mtp.pending_h.structs(u8)[0..pending_bytes], pending_slice);
        }
        self.mtp.hist_offset = hist_offset;
        self.mtp.has_pending_h = has_pending;
        self.mtp.deferred_len = 0;
        self.need_seam_prime = has_pending;
        self.prev_n_keep = 0;
        self.controller.reset();
        self.copier.reset();
        try self.copier.appendSlice(copier_tmp);
    }

    pub fn loadCartridge(self: *SpecEngine, target: *exec.Engine, a: Allocator, path: []const u8, expected_target_pos: u32, expected_nkv_digest: ?u64) !void {
        const map = try metal.Mapping.open(a, path);
        defer map.deinit();
        try self.loadCartridgeFromBytes(target, a, map.bytes, expected_target_pos, expected_nkv_digest);
    }
};

test "DepthController regime selection, hysteresis, and d=0 probe" {
    const testing = std.testing;
    var low = DepthController.init(null);
    for (0..32) |_| low.observe(2, 0, 13.7);
    try testing.expect(low.alpha < 0.30);
    try testing.expectEqual(@as(u32, 0), low.choose(3));
    for (0..15) |_| {
        low.observe(0, 0, 8.1);
        try testing.expectEqual(@as(u32, 0), low.choose(3));
    }
    low.observe(0, 0, 8.1);
    try testing.expectEqual(@as(u32, 1), low.choose(3));
    try testing.expectEqual(@as(u32, 0), low.choose(3));

    var prose = DepthController.init(null);
    prose.alpha = 0.55;
    try testing.expectEqual(@as(u32, 1), prose.choose(3));
    var code = DepthController.init(null);
    code.alpha = 0.85;
    try testing.expectEqual(@as(u32, 3), code.choose(3));

    var hyst = DepthController.init(null);
    hyst.cur_depth = 1;
    hyst.alpha = 0.65;
    hyst.cost_ms = .{ 8.1, 10.9, 13.5, 16.4 }; // score(2) ~= 1.014 * score(1) (<= 1.03)
    try testing.expectEqual(@as(u32, 1), hyst.choose(3));
    hyst.cost_ms[2] = 13.0; // score(2) ~= 1.053 * score(1) (> 1.03)
    try testing.expectEqual(@as(u32, 2), hyst.choose(3));
    var fixed = DepthController.init(2);
    fixed.alpha = 0.1;
    try testing.expectEqual(@as(u32, 2), fixed.choose(3));
}

test "SamCopier matching, no-extrapolation, min_match, backoff, and burst ramp" {
    const testing = std.testing;
    var c = try SamCopier.init(testing.allocator, 8);
    defer c.deinit();
    const phrase = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    try c.appendSlice(&phrase);
    try c.appendSlice(&.{ 101, 102, 103, 104, 105, 106, 107, 108 });
    try c.appendSlice(phrase[0..9]);
    var out: [7]u32 = undefined;
    try testing.expectEqual(@as(u32, 3), c.propose(10, 7, &out));
    try testing.expectEqualSlices(u32, &.{ 101, 102, 103 }, out[0..3]);
    c.observe(3, 3);
    try testing.expectEqual(@as(u32, 5), c.propose(10, 7, &out));
    c.observe(4, 5);
    try testing.expectEqual(@as(u32, 7), c.propose(10, 7, &out));
    for (0..4) |_| c.observe(0, 3);
    try testing.expectEqual(@as(u32, 3), c.cur_burst_cap);
    for (0..8) |_| try testing.expectEqual(@as(u32, 0), c.propose(10, 7, &out));
    try testing.expectEqual(@as(u32, 3), c.propose(10, 7, &out));

    c.reset();
    try c.appendSlice(&.{ 90, 91, 92, 93, 201, 202, 203, 204, 205, 50, 90, 91, 92 });
    try testing.expectEqual(@as(u32, 0), c.propose(93, 7, &out));
    c.reset();
    c.cur_burst_cap = 7;
    try c.appendSlice(&.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 });
    try testing.expectEqual(@as(u32, 1), c.propose(1, 7, &out));
    try testing.expectEqual(@as(u32, 1), out[0]);
}
