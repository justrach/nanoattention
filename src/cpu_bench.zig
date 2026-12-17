//! Standalone CPU microbenchmark harness for Firelang NEON filters, Sampler, Tokenizer, Parakeet, and Cohere paths.
const std = @import("std");
const fire_sampling = @import("fire_sampling");
const sample = @import("mega/sample.zig");
const tokenizer = @import("mega/tokenizer.zig");
const cohere_cfg = @import("cohere/config.zig");
const cohere_mel = @import("cohere/mel.zig");
const cohere_stream = @import("cohere/stream.zig");
const cohere_heads = @import("cohere/heads.zig");
const parakeet_cfg = @import("parakeet/config.zig");
const parakeet_mel = @import("parakeet/mel.zig");

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(c_int, *Timespec) c_int;
extern "c" fn write(c_int, [*]const u8, usize) isize;

fn nowNs() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(6, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn outStr(s: []const u8) void {
    var pos: usize = 0;
    while (pos < s.len) {
        const n = write(1, s[pos..].ptr, s.len - pos);
        if (n <= 0) break;
        pos += @intCast(n);
    }
}

fn printFmt(comptime fmt: []const u8, args: anytype) !void {
    var buf: [2048]u8 = undefined;
    outStr(try std.fmt.bufPrint(&buf, fmt, args));
}

fn medianF64(vals: []f64) f64 {
    std.sort.pdq(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn scalarNextGe(x: []const f32, start: usize, thresh: f32) usize {
    for (start..x.len) |i| if (x[i] >= thresh) return i;
    return x.len;
}

fn scalarFilterGe(x: []const f32, thresh: f32, out: []u32) usize {
    var c: usize = 0;
    for (x, 0..) |v, i| if (v >= thresh) {
        if (c < out.len) out[c] = @intCast(i);
        c += 1;
    };
    return c;
}

fn scalarArgmax(x: []const f32) u32 {
    var best: u32 = 0;
    for (x, 0..) |v, i| if (v > x[best]) {
        best = @intCast(i);
    };
    return best;
}

fn scalarDecodeS16(raw: []const u8, dst: []f32) void {
    for (dst, 0..) |*d, i| {
        const s = std.mem.readInt(i16, raw[i * 2 ..][0..2], .little);
        d.* = @as(f32, @floatFromInt(s)) / 32768.0;
    }
}

fn scalarSplitRms(pcm: []const f32, c: *const cohere_cfg.Config, gpa: std.mem.Allocator) ![]cohere_mel.Chunk {
    const sr: f64 = @floatFromInt(c.sample_rate);
    const chunk_size: usize = @max(1, @as(usize, @intFromFloat(@round(c.max_audio_clip_s * sr))));
    const overlap_size: usize = @max(1, @as(usize, @intFromFloat(@round(c.overlap_chunk_second * sr))));
    var chunks: std.ArrayList(cohere_mel.Chunk) = .empty;
    const win: usize = @max(1, c.min_energy_window_samples);
    var idx: usize = 0;
    while (idx < pcm.len) {
        if (idx + chunk_size >= pcm.len) {
            try chunks.append(gpa, .{ .start = idx, .end = pcm.len });
            break;
        }
        const ss_pos = @max(idx, idx + chunk_size -| overlap_size);
        const se_pos = @min(idx + chunk_size, pcm.len);
        var best_e = std.math.inf(f64);
        var split_pt = ss_pos;
        var pos = ss_pos;
        while (pos + win < se_pos) : (pos += win) {
            var ss: f64 = 0;
            for (pcm[pos..][0..win]) |v| ss += @as(f64, v) * v;
            const rms = @sqrt(ss / @as(f64, @floatFromInt(win)));
            if (rms < best_e) {
                best_e = rms;
                split_pt = pos;
            }
        }
        split_pt = @max(idx + 1, @min(split_pt, pcm.len));
        try chunks.append(gpa, .{ .start = idx, .end = split_pt });
        idx = split_pt;
    }
    return chunks.toOwnedSlice(gpa);
}

fn scalarGroupNorm1(x: []const f32, F: usize, C: usize, w: []const f32, b: []const f32, eps: f32, out: []f32) void {
    const n = F * C;
    var sum: f64 = 0;
    for (x[0..n]) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(n));
    var sq: f64 = 0;
    for (x[0..n]) |v| {
        const dv = v - mean;
        sq += dv * dv;
    }
    const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(n)) + eps));
    const m: f32 = @floatCast(mean);
    for (0..F) |f| for (out[f * C ..][0..C], x[f * C ..][0..C], w, b) |*o, v, wc, bc| {
        o.* = (v - m) * inv * wc + bc;
    };
}

fn scalarValidUtf8(bytes: []const u8) bool {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const need: usize, const lo: u8, const hi: u8 = switch (b) {
            0xC2...0xDF => .{ 1, 0x80, 0xBF },
            0xE0 => .{ 2, 0xA0, 0xBF },
            0xE1...0xEC, 0xEE, 0xEF => .{ 2, 0x80, 0xBF },
            0xED => .{ 2, 0x80, 0x9F },
            0xF0 => .{ 3, 0x90, 0xBF },
            0xF1...0xF3 => .{ 3, 0x80, 0xBF },
            0xF4 => .{ 3, 0x80, 0x8F },
            else => return false,
        };
        if (i + need >= bytes.len) return false;
        if (bytes[i + 1] < lo or bytes[i + 1] > hi) return false;
        for (bytes[i + 2 ..][0 .. need - 1]) |c| if (c < 0x80 or c > 0xBF) return false;
        i += need + 1;
    }
    return true;
}

fn scalarAppendLossy(gpa: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            try out.append(gpa, b);
            i += 1;
            continue;
        }
        try out.appendSlice(gpa, "\u{FFFD}");
        i += 1;
    }
    return i;
}

fn runSamplerBench(gpa: std.mem.Allocator) !void {
    const V = 150_144;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);
    const peaked = try gpa.alloc(f32, V);
    defer gpa.free(peaked);
    var prng = std.Random.DefaultPrng.init(424242);
    for (logits, 0..) |*v, i| {
        v.* = -28.0 + 30.0 * prng.random().float(f32);
        if (i % 2333 == 0) v.* += 9.5;
    }
    logits[1234] = 12.0;
    logits[7777] = 11.4;
    logits[99999] = 10.9;

    for (peaked, 0..) |*v, i| {
        v.* = -40.0 + 25.0 * prng.random().float(f32);
        if (i % 2500 == 0) v.* = 5.0 + @as(f32, @floatFromInt(i % 7));
    }
    peaked[1234] = 12.0;
    peaked[7777] = 11.4;

    const specs = [_]struct { name: []const u8, buf: []const f32, params: sample.Params, use_pen: bool }{
        .{ .name = "sample_150k_top_p_dense", .buf = logits, .params = .{ .temperature = 0.6, .top_p = 0.95, .seed = 42 }, .use_pen = false },
        .{ .name = "sample_150k_top_p_peaked", .buf = peaked, .params = .{ .temperature = 0.6, .top_p = 0.95, .seed = 42 }, .use_pen = false },
        .{ .name = "sample_150k_top_p_rep", .buf = peaked, .params = .{ .temperature = 0.6, .top_p = 0.95, .repetition_penalty = 1.1, .seed = 42 }, .use_pen = true },
        .{ .name = "sample_150k_top_k50_p", .buf = logits, .params = .{ .temperature = 0.6, .top_k = 50, .top_p = 0.95, .seed = 42 }, .use_pen = false },
        .{ .name = "sample_150k_min_p", .buf = logits, .params = .{ .temperature = 0.6, .min_p = 0.05, .seed = 42 }, .use_pen = false },
    };

    try printFmt("MODE fire_enabled={} filter_enabled={}\n", .{ fire_sampling.enabled(), fire_sampling.filterEnabled() });
    for (specs) |sp| {
        var s = try sample.Sampler.init(gpa, sp.params, V);
        defer s.deinit(gpa);
        if (sp.use_pen) {
            var prompt: [64]u32 = undefined;
            for (&prompt, 0..) |*id, k| id.* = @intCast(k * 777 + 1);
            s.observe(&prompt);
        }
        // Warmup
        _ = try s.sample(gpa, sp.buf);

        const rounds = 9;
        const draws = 20;
        var times: [rounds]f64 = undefined;
        var hash: u64 = 0xcbf29ce484222325;
        s.rng = .init(sp.params.seed);
        for (0..rounds) |r| {
            const t0 = nowNs();
            for (0..draws) |d| {
                const tok = try s.sample(gpa, sp.buf);
                std.mem.doNotOptimizeAway(tok);
                if (sp.use_pen and d < 4) s.observeGenerated(&.{tok});
                hash = (hash ^ tok) *% 0x100000001b3;
            }
            const dt = nowNs() - t0;
            times[r] = @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(draws));
        }
        try printFmt("{s}: median_ns={d:.1} hash=0x{x:0>16}\n", .{ sp.name, medianF64(&times), hash });
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 1 and std.mem.eql(u8, args[1], "--sampler")) {
        return runSamplerBench(gpa);
    }

    const rounds = 9;
    try printFmt("=== cpu-bench (fire_enabled={}, filter_enabled={}) ===\n", .{ fire_sampling.enabled(), fire_sampling.filterEnabled() });

    // 1. fire_next_ge_f32 & fire_filter_ge_f32 on 150,144 vocab
    {
        const V = 150_144;
        const x = try gpa.alloc(f32, V);
        defer gpa.free(x);
        const out_f = try gpa.alloc(u32, 2048);
        defer gpa.free(out_f);
        const out_z = try gpa.alloc(u32, 2048);
        defer gpa.free(out_z);
        for ([_]struct { name: []const u8, stride: usize, iters: usize }{
            .{ .name = "ge_late_hit", .stride = 200_000, .iters = 200 },
            .{ .name = "ge_64_hits", .stride = 2345, .iters = 200 },
            .{ .name = "ge_512_hits", .stride = 293, .iters = 200 },
        }) |case| {
            @memset(x, -10.0);
            var idx: usize = if (case.stride >= V) V - 17 else 17;
            while (idx < V) : (idx += case.stride) x[idx] = 2.5;
            try std.testing.expectEqual(fire_sampling.nextGe(x, 0, 1.0), scalarNextGe(x, 0, 1.0));
            const cf = fire_sampling.filterGe(x, 1.0, out_f).?;
            const cz = scalarFilterGe(x, 1.0, out_z);
            try std.testing.expectEqual(cz, cf);
            try std.testing.expectEqualSlices(u32, out_z[0..cz], out_f[0..cf]);

            var nf_times: [rounds]f64 = undefined;
            var nz_times: [rounds]f64 = undefined;
            var ff_times: [rounds]f64 = undefined;
            var fz_times: [rounds]f64 = undefined;
            for (0..rounds) |r| {
                const fire_first = (r % 2 == 0);
                inline for (0..2) |phase| {
                    const do_fire = (phase == 0) == fire_first;
                    if (do_fire) {
                        const t0 = nowNs();
                        for (0..case.iters) |_| std.mem.doNotOptimizeAway(fire_sampling.nextGe(x, 0, 1.0));
                        nf_times[r] = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(case.iters));
                        const t1 = nowNs();
                        for (0..case.iters) |_| std.mem.doNotOptimizeAway(fire_sampling.filterGe(x, 1.0, out_f));
                        ff_times[r] = @as(f64, @floatFromInt(nowNs() - t1)) / @as(f64, @floatFromInt(case.iters));
                    } else {
                        const t0 = nowNs();
                        for (0..case.iters) |_| std.mem.doNotOptimizeAway(scalarNextGe(x, 0, 1.0));
                        nz_times[r] = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(case.iters));
                        const t1 = nowNs();
                        for (0..case.iters) |_| std.mem.doNotOptimizeAway(scalarFilterGe(x, 1.0, out_z));
                        fz_times[r] = @as(f64, @floatFromInt(nowNs() - t1)) / @as(f64, @floatFromInt(case.iters));
                    }
                }
            }
            const nf = medianF64(&nf_times);
            const nz = medianF64(&nz_times);
            const ff = medianF64(&ff_times);
            const fz = medianF64(&fz_times);
            try printFmt("next_{s}: fire={d:.1}ns zig={d:.1}ns ({d:.2}x)\n", .{ case.name, nf, nz, nz / nf });
            try printFmt("filter_{s}: fire={d:.1}ns zig={d:.1}ns ({d:.2}x) hits={d}\n", .{ case.name, ff, fz, fz / ff, cf });
        }
    }

    // 2. Parakeet argmax (V = 1025 and V = 8193) + mel.compute (10s)
    {
        for ([_]struct { name: []const u8, v: usize, iters: usize }{
            .{ .name = "parakeet_argmax_1025", .v = 1025, .iters = 2000 },
            .{ .name = "parakeet_argmax_8193", .v = 8193, .iters = 1000 },
        }) |case| {
            const x = try gpa.alloc(f32, case.v);
            defer gpa.free(x);
            for (x, 0..) |*p, i| p.* = -20.0 + @as(f32, @floatFromInt(i % 137)) * 0.1;
            x[case.v - 3] = 9.0;
            try std.testing.expectEqual(scalarArgmax(x), fire_sampling.greedyRaw(x).?);
            var ft: [rounds]f64 = undefined;
            var zt: [rounds]f64 = undefined;
            for (0..rounds) |r| {
                const t0 = nowNs();
                for (0..case.iters) |_| std.mem.doNotOptimizeAway(fire_sampling.greedyRaw(x));
                ft[r] = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(case.iters));
                const t1 = nowNs();
                for (0..case.iters) |_| std.mem.doNotOptimizeAway(scalarArgmax(x));
                zt[r] = @as(f64, @floatFromInt(nowNs() - t1)) / @as(f64, @floatFromInt(case.iters));
            }
            const f = medianF64(&ft);
            const z = medianF64(&zt);
            try printFmt("{s}: fire={d:.1}ns zig={d:.1}ns ({d:.2}x)\n", .{ case.name, f, z, z / f });
        }

        var pc = try parakeet_cfg.Config.parse(gpa, parakeet_cfg.test_json);
        defer pc.deinit();
        var pfe = try parakeet_mel.Frontend.init(gpa, &pc);
        defer pfe.deinit();
        const pcm10 = try gpa.alloc(f32, 160_000);
        defer gpa.free(pcm10);
        for (pcm10, 0..) |*s, i| s.* = @sin(@as(f32, @floatFromInt(i)) * 0.05) * 0.3;
        var mt: [rounds]f64 = undefined;
        for (0..rounds) |r| {
            const t0 = nowNs();
            const mel = try pfe.compute(gpa, pcm10);
            std.mem.doNotOptimizeAway(mel.ptr);
            gpa.free(mel);
            mt[r] = @as(f64, @floatFromInt(nowNs() - t0));
        }
        try printFmt("parakeet_mel_10s: median={d:.3}ms\n", .{medianF64(&mt) / 1e6});
    }

    // 3. Cohere decodePcmBytes (30s s16le), splitChunksEnergy (60s), groupNorm1 (3000x256)
    {
        const n_samples = 480_000;
        const raw = try gpa.alloc(u8, n_samples * 2);
        defer gpa.free(raw);
        for (0..n_samples) |i| std.mem.writeInt(i16, raw[i * 2 ..][0..2], @intCast(@mod(@as(isize, @intCast(i * 131)), 60000) - 30000), .little);
        const dst_ref = try gpa.alloc(f32, n_samples);
        defer gpa.free(dst_ref);
        var st: [rounds]f64 = undefined;
        var vt: [rounds]f64 = undefined;
        var list: std.ArrayList(f32) = .empty;
        defer list.deinit(gpa);
        var carry: [4]u8 = @splat(0);
        var carry_len: usize = 0;
        for (0..rounds) |r| {
            list.clearRetainingCapacity();
            carry_len = 0;
            const t0 = nowNs();
            try cohere_stream.decodePcmBytes(.s16le, raw, &carry, &carry_len, &list, gpa);
            vt[r] = @as(f64, @floatFromInt(nowNs() - t0));

            const t1 = nowNs();
            scalarDecodeS16(raw, dst_ref);
            st[r] = @as(f64, @floatFromInt(nowNs() - t1));
            std.mem.doNotOptimizeAway(dst_ref[0]);
            std.mem.doNotOptimizeAway(list.items[0]);
        }
        try std.testing.expectEqualSlices(f32, dst_ref, list.items);
        const vf = medianF64(&vt);
        const sf = medianF64(&st);
        try printFmt("cohere_decode_pcm_30s: simd={d:.3}ms scalar={d:.3}ms ({d:.2}x)\n", .{ vf / 1e6, sf / 1e6, sf / vf });

        var cc = try cohere_cfg.Config.parse(gpa, cohere_cfg.test_json);
        defer cc.deinit();
        const pcm60 = try gpa.alloc(f32, 960_000);
        defer gpa.free(pcm60);
        for (pcm60, 0..) |*s, i| s.* = if (i % 160000 < 2000) 0.01 else 0.5;
        var ct_s: [rounds]f64 = undefined;
        var ct_v: [rounds]f64 = undefined;
        for (0..rounds) |r| {
            const t0 = nowNs();
            const ch0 = try cohere_mel.splitChunksEnergy(gpa, pcm60, &cc);
            std.mem.doNotOptimizeAway(ch0[0].end);
            gpa.free(ch0);
            ct_v[r] = @as(f64, @floatFromInt(nowNs() - t0));

            const t1 = nowNs();
            const ch1 = try scalarSplitRms(pcm60, &cc, gpa);
            std.mem.doNotOptimizeAway(ch1[0].end);
            gpa.free(ch1);
            ct_s[r] = @as(f64, @floatFromInt(nowNs() - t1));
        }
        try printFmt("cohere_split_60s: simd={d:.3}ms scalar={d:.3}ms ({d:.2}x)\n", .{ medianF64(&ct_v) / 1e6, medianF64(&ct_s) / 1e6, medianF64(&ct_s) / medianF64(&ct_v) });

        const F = 3000;
        const C = 256;
        const gx = try gpa.alloc(f32, F * C);
        defer gpa.free(gx);
        const go = try gpa.alloc(f32, F * C);
        defer gpa.free(go);
        const gwt = try gpa.alloc(f32, C);
        defer gpa.free(gwt);
        const gb = try gpa.alloc(f32, C);
        defer gpa.free(gb);
        for (gx, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.01);
        @memset(gwt, 1.1);
        @memset(gb, -0.2);
        var gt_v: [rounds]f64 = undefined;
        var gt_s: [rounds]f64 = undefined;
        for (0..rounds) |r| {
            const t0 = nowNs();
            cohere_heads.groupNorm1(gx, F, C, gwt, gb, 1e-5, go);
            std.mem.doNotOptimizeAway(go[0]);
            gt_v[r] = @as(f64, @floatFromInt(nowNs() - t0));

            const t1 = nowNs();
            scalarGroupNorm1(gx, F, C, gwt, gb, 1e-5, go);
            std.mem.doNotOptimizeAway(go[0]);
            gt_s[r] = @as(f64, @floatFromInt(nowNs() - t1));
        }
        try printFmt("cohere_groupnorm_3000x256: simd={d:.3}ms scalar={d:.3}ms ({d:.2}x)\n", .{ medianF64(&gt_v) / 1e6, medianF64(&gt_s) / 1e6, medianF64(&gt_s) / medianF64(&gt_v) });
    }

    // 4. Tokenizer validUtf8 + appendLossy on 16 KB ASCII (SIMD vs scalar)
    {
        const txt = try gpa.alloc(u8, 16384);
        defer gpa.free(txt);
        @memset(txt, 'k');
        var obuf: std.ArrayList(u8) = .empty;
        defer obuf.deinit(gpa);
        var tt_v: [rounds]f64 = undefined;
        var tt_s: [rounds]f64 = undefined;
        for (0..rounds) |r| {
            const t0 = nowNs();
            for (0..200) |_| {
                std.mem.doNotOptimizeAway(tokenizer.validUtf8(txt));
                obuf.clearRetainingCapacity();
                std.mem.doNotOptimizeAway(try tokenizer.appendLossy(gpa, &obuf, txt, true));
            }
            tt_v[r] = @as(f64, @floatFromInt(nowNs() - t0)) / 200.0;

            const t1 = nowNs();
            for (0..200) |_| {
                std.mem.doNotOptimizeAway(scalarValidUtf8(txt));
                obuf.clearRetainingCapacity();
                std.mem.doNotOptimizeAway(try scalarAppendLossy(gpa, &obuf, txt));
            }
            tt_s[r] = @as(f64, @floatFromInt(nowNs() - t1)) / 200.0;
        }
        const tv = medianF64(&tt_v);
        const ts = medianF64(&tt_s);
        try printFmt("tokenizer_utf8_16kb: simd={d:.1}ns scalar={d:.1}ns ({d:.2}x)\n", .{ tv, ts, ts / tv });
    }
}
