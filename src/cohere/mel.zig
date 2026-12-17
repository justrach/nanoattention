//! Cohere Transcribe 2.0 Nano audio frontend:
//! 1. Energy-based long-audio splitter (> max_audio_clip_s - overlap_chunk_second)
//!    matching transformers `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
//! 2. Log-mel filterbank frontend (0.97 preemphasis, 512-FFT, 400 symmetric Hann window,
//!    160 hop, 128 Slaney mel bins, ln(x + 2^-24), per-bin unbiased normalization).
const std = @import("std");
const metal = @import("weights").metal;
const Config = @import("config.zig").Config;
const gpu = @import("gpu.zig");

const n_fft = 512;
const half_fft = n_fft / 2;
const bins = half_fft + 1;
const HalfIndex = std.math.IntFittingRange(0, half_fft - 1);

pub const GpuTables = struct {
    buf: metal.Buffer,
    win_off: u64,
    tw_off: u64,
    filters_off: u64,
    spans_off: u64,
    win_len: u32,
};

pub const Frontend = struct {
    gpa: std.mem.Allocator,
    mels: usize,
    hop: usize,
    win_length: usize,
    pre_emphasis: f64,
    window: [n_fft]f64,
    filters: []f64,
    spans: [][2]u16,
    cos_table: [n_fft]f64,
    sin_table: [n_fft]f64,
    gpu: ?GpuTables = null,

    pub fn init(gpa: std.mem.Allocator, c: *const Config) !Frontend {
        var f: Frontend = .{
            .gpa = gpa,
            .mels = c.mels,
            .hop = c.hop,
            .win_length = c.win_length,
            .pre_emphasis = c.pre_emphasis,
            .window = @splat(0),
            .filters = try gpa.alloc(f64, c.mels * bins),
            .spans = try gpa.alloc([2]u16, c.mels),
            .cos_table = undefined,
            .sin_table = undefined,
            .gpu = null,
        };
        const win = c.win_length;
        const lead = (n_fft - win) / 2;
        for (0..win) |i| f.window[lead + i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(win - 1)));
        var half: usize = 1;
        while (half < n_fft) : (half *= 2) {
            const step = n_fft / (2 * half);
            for (0..half) |i| {
                const angle = -2.0 * std.math.pi * @as(f64, @floatFromInt(i * step)) / n_fft;
                f.cos_table[half + i] = @cos(angle);
                f.sin_table[half + i] = @sin(angle);
            }
        }
        slaney(f.filters, c.mels, @floatFromInt(c.sample_rate), c.f_min, c.f_max);
        for (f.spans, 0..) |*span, m| {
            const row = f.filters[m * bins ..][0..bins];
            var from: u16 = 0;
            while (from < bins and row[from] == 0) from += 1;
            var to: u16 = bins;
            while (to > from and row[to - 1] == 0) to -= 1;
            span.* = .{ from, to };
        }
        return f;
    }

    pub fn canRunGpu(f: *const Frontend) bool {
        return f.hop == 160 and f.win_length == 400 and f.mels > 0;
    }

    pub fn initGpu(f: *Frontend, ctx: metal.Context) !void {
        if (f.gpu != null) return;
        const win_words = (f.win_length + 1) & ~@as(usize, 1);
        const tw_words = half_fft * 2;
        const filt_words = (f.mels * bins + 1) & ~@as(usize, 1);
        const span_words = f.mels * 2;
        const total_words = win_words + tw_words + filt_words + span_words;
        const buf = try ctx.alloc(total_words);
        errdefer buf.deinit();

        const floats = buf.floats();
        const u32s: [*]u32 = @ptrCast(floats.ptr);
        const lead = (n_fft - f.win_length) / 2;
        for (0..f.win_length) |i| floats[i] = @floatCast(f.window[lead + i]);

        const tw_word_off = win_words;
        for (0..half_fft) |k| {
            const angle = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, n_fft);
            floats[tw_word_off + k * 2] = @floatCast(@cos(angle));
            floats[tw_word_off + k * 2 + 1] = @floatCast(@sin(angle));
        }

        const filt_word_off = tw_word_off + tw_words;
        for (f.filters, 0..) |v, i| floats[filt_word_off + i] = @floatCast(v);

        const span_word_off = filt_word_off + filt_words;
        for (f.spans, 0..) |sp, i| {
            u32s[span_word_off + i * 2] = sp[0];
            u32s[span_word_off + i * 2 + 1] = sp[1];
        }

        f.gpu = .{
            .buf = buf,
            .win_off = 0,
            .tw_off = @intCast(tw_word_off * 4),
            .filters_off = @intCast(filt_word_off * 4),
            .spans_off = @intCast(span_word_off * 4),
            .win_len = @intCast(f.win_length),
        };
    }

    pub fn dispatchGpu(
        f: *const Frontend,
        ctx: metal.Context,
        arena: metal.Buffer,
        audio_off: usize,
        pcm_len: usize,
        frame_count: usize,
        mel_off: usize,
        stats_off: usize,
    ) !void {
        try f.dispatchGpuCommon(ctx, arena, null, audio_off, pcm_len, frame_count, mel_off, stats_off);
    }

    pub fn dispatchGpuExt(
        f: *const Frontend,
        ctx: metal.Context,
        arena: metal.Buffer,
        audio_buf: metal.Buffer,
        pcm_len: usize,
        frame_count: usize,
        mel_off: usize,
        stats_off: usize,
    ) !void {
        try f.dispatchGpuCommon(ctx, arena, audio_buf, 0, pcm_len, frame_count, mel_off, stats_off);
    }

    fn dispatchGpuCommon(
        f: *const Frontend,
        ctx: metal.Context,
        arena: metal.Buffer,
        audio_buf: ?metal.Buffer,
        audio_off: usize,
        pcm_len: usize,
        frame_count: usize,
        mel_off: usize,
        stats_off: usize,
    ) !void {
        const g = f.gpu orelse return error.MissingGpuTables;
        const frame_groups = (frame_count + 3) / 4;
        const params: gpu.Params = .{
            .w = g.win_off,
            .s = g.tw_off,
            .b = g.filters_off,
            .bias = g.spans_off,
            .rows = @intCast(frame_count),
            .x = @intCast(if (audio_buf != null) 0 else audio_off),
            .y = @intCast(mel_off),
            .n = @intCast(pcm_len),
            .m = @intCast(f.mels),
            .scale = @floatCast(f.pre_emphasis),
            .eps = 0x1p-24,
        };
        if (audio_buf) |abuf| {
            try gpu.dispatch(ctx, "co_mel_frames_ext", &.{ g.buf, arena, abuf }, &params, frame_groups * 128, 128);
        } else {
            try gpu.dispatch(ctx, "co_mel_frames", &.{ g.buf, arena }, &params, frame_groups * 128, 128);
        }

        const stat_groups = (f.mels + 7) / 8;
        try gpu.dispatch(ctx, "co_mel_stats", &.{arena}, &.{
            .rows = @intCast(frame_count),
            .x = @intCast(mel_off),
            .y = @intCast(stats_off),
            .n = @intCast(f.mels),
            .eps = 1e-5,
        }, stat_groups * 256, 256);
    }

    pub fn deinit(f: *Frontend) void {
        if (f.gpu) |g| g.buf.deinit();
        f.gpa.free(f.spans);
        f.gpa.free(f.filters);
    }

    pub fn frames(f: *const Frontend, samples: usize) usize {
        return samples / f.hop;
    }

    pub fn compute(f: *const Frontend, gpa: std.mem.Allocator, pcm: []const f32) ![]f32 {
        const count = f.frames(pcm.len);
        if (count < 2) return error.AudioTooShort;
        const out = try gpa.alloc(f32, count * f.mels);
        errdefer gpa.free(out);
        const padded = try gpa.alloc(f64, pcm.len + n_fft);
        defer gpa.free(padded);
        @memset(padded[0 .. n_fft / 2], 0);
        @memset(padded[n_fft / 2 + pcm.len ..], 0);
        for (pcm, 0..) |s, i| padded[n_fft / 2 + i] = @as(f64, s) - (if (i == 0) 0 else f.pre_emphasis * @as(f64, pcm[i - 1]));

        var power: [bins]f64 = undefined;
        for (0..count) |t| {
            f.powerSpectrum(padded[t * f.hop ..][0..n_fft], &power);
            for (0..f.mels) |m| {
                var sum: f64 = 0;
                const span = f.spans[m];
                for (f.filters[m * bins ..][span[0]..span[1]], power[span[0]..span[1]]) |w, p| sum += w * p;
                out[t * f.mels + m] = @floatCast(@log(@as(f64, @as(f32, @floatCast(sum))) + 0x1p-24));
            }
        }
        const stats = try gpa.alloc(f64, 2 * f.mels);
        defer gpa.free(stats);
        @memset(stats, 0);
        const means = stats[0..f.mels];
        const deviations = stats[f.mels..];
        const V8f = @Vector(8, f32);
        const V8d = @Vector(8, f64);
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                means[m..][0..8].* = @as(V8d, means[m..][0..8].*) + v;
            }
            while (m < f.mels) : (m += 1) means[m] += row[m];
        }
        for (means) |*mean| mean.* /= @floatFromInt(count);
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                const delta = v - @as(V8d, means[m..][0..8].*);
                deviations[m..][0..8].* = @mulAdd(V8d, delta, delta, deviations[m..][0..8].*);
            }
            while (m < f.mels) : (m += 1) {
                const delta = @as(f64, row[m]) - means[m];
                deviations[m] += delta * delta;
            }
        }
        for (deviations) |*sq| sq.* = @sqrt(sq.* / @as(f64, @floatFromInt(count - 1))) + 1e-5;
        for (0..count) |t| {
            const row = out[t * f.mels ..][0..f.mels];
            var m: usize = 0;
            while (m + 8 <= f.mels) : (m += 8) {
                const v: V8d = @floatCast(@as(V8f, row[m..][0..8].*));
                const normed = (v - @as(V8d, means[m..][0..8].*)) / @as(V8d, deviations[m..][0..8].*);
                row[m..][0..8].* = @as(V8f, @floatCast(normed));
            }
            while (m < f.mels) : (m += 1) {
                row[m] = @floatCast((@as(f64, row[m]) - means[m]) / deviations[m]);
            }
        }
        return out;
    }

    fn powerSpectrum(f: *const Frontend, frame: *const [n_fft]f64, power: *[bins]f64) void {
        var re: [half_fft]f64 = undefined;
        var im: [half_fft]f64 = undefined;
        for (0..half_fft) |i| {
            const j: usize = @bitReverse(@as(HalfIndex, @intCast(i)));
            re[j] = frame[2 * i] * f.window[2 * i];
            im[j] = frame[2 * i + 1] * f.window[2 * i + 1];
        }
        f.fftButterflies(&re, &im);
        const dc = re[0] + im[0];
        const nyquist = re[0] - im[0];
        power[0] = @as(f32, @floatCast(dc * dc));
        power[half_fft] = @as(f32, @floatCast(nyquist * nyquist));
        const mid = half_fft / 2;
        power[mid] = @as(f32, @floatCast(re[mid] * re[mid] + im[mid] * im[mid]));
        for (1..mid) |k| {
            const mirror = half_fft - k;
            const even_re = (re[k] + re[mirror]) * 0.5;
            const even_im = (im[k] - im[mirror]) * 0.5;
            const odd_re = (im[k] + im[mirror]) * 0.5;
            const odd_im = (re[mirror] - re[k]) * 0.5;
            const wr = f.cos_table[half_fft + k];
            const wi = f.sin_table[half_fft + k];
            const tr = odd_re * wr - odd_im * wi;
            const ti = odd_im * wr + odd_re * wi;
            const low_re = even_re + tr;
            const low_im = even_im + ti;
            const high_re = even_re - tr;
            const high_im = even_im - ti;
            power[k] = @as(f32, @floatCast(low_re * low_re + low_im * low_im));
            power[mirror] = @as(f32, @floatCast(high_re * high_re + high_im * high_im));
        }
    }

    fn fftButterflies(f: *const Frontend, re: *[half_fft]f64, im: *[half_fft]f64) void {
        inline for (1..@bitSizeOf(HalfIndex) + 1) |level| {
            const len = 1 << level;
            var start: usize = 0;
            while (start < half_fft) : (start += len) {
                for (0..len / 2) |k| {
                    const wr = f.cos_table[len / 2 + k];
                    const wi = f.sin_table[len / 2 + k];
                    const a = start + k;
                    const b = a + len / 2;
                    const tr = re[b] * wr - im[b] * wi;
                    const ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
    }
};

fn slaney(out: []f64, mels: usize, sr: f64, f_min: f64, f_max: f64) void {
    var hz: [bins]f64 = undefined;
    for (&hz, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i)) * (sr / 2.0) / (bins - 1);
    const low = hzToMel(f_min);
    const step = (hzToMel(f_max) - low) / @as(f64, @floatFromInt(mels + 1));
    var pts: [256]f64 = undefined;
    std.debug.assert(mels + 2 <= pts.len);
    for (pts[0 .. mels + 2], 0..) |*v, i| v.* = melToHz(low + step * @as(f64, @floatFromInt(i)));
    for (0..mels) |m| {
        const left = pts[m];
        const center = pts[m + 1];
        const right = pts[m + 2];
        const scale = 2.0 / (right - left);
        for (hz, out[m * bins ..][0..bins]) |f, *w| {
            const up = (f - left) / (center - left);
            const down = (right - f) / (right - center);
            w.* = @max(0.0, @min(up, down)) * scale;
        }
    }
}

fn hzToMel(f: f64) f64 {
    const lin = 1000.0;
    const sp = 200.0 / 3.0;
    const log_step = @log(6.4) / 27.0;
    return if (f < lin) f / sp else lin / sp + @log(f / lin) / log_step;
}

fn melToHz(m: f64) f64 {
    const lin = 1000.0;
    const br = lin / (200.0 / 3.0);
    const log_step = @log(6.4) / 27.0;
    return if (m < br) m * (200.0 / 3.0) else lin * @exp((m - br) * log_step);
}

pub const Chunk = struct { start: usize, end: usize };

/// Splits audio longer than `max_clip_s - overlap_s` (default 30s) at the quietest
/// `min_win` sample window within `[idx + max_clip - overlap, idx + max_clip]`.
pub fn splitChunksEnergy(gpa: std.mem.Allocator, pcm: []const f32, c: *const Config) ![]Chunk {
    const sr: f64 = @floatFromInt(c.sample_rate);
    const chunk_size: usize = @max(1, @as(usize, @intFromFloat(@round(c.max_audio_clip_s * sr))));
    const overlap_size: usize = @max(1, @as(usize, @intFromFloat(@round(c.overlap_chunk_second * sr))));
    const thresh_s = @max(0.0, c.max_audio_clip_s - c.overlap_chunk_second);
    if (@as(f64, @floatFromInt(pcm.len)) / sr <= thresh_s or pcm.len <= chunk_size) {
        const one = try gpa.alloc(Chunk, 1);
        one[0] = .{ .start = 0, .end = pcm.len };
        return one;
    }

    var chunks: std.ArrayList(Chunk) = .empty;
    errdefer chunks.deinit(gpa);
    const win: usize = @max(1, c.min_energy_window_samples);
    var idx: usize = 0;
    while (idx < pcm.len) {
        if (idx + chunk_size >= pcm.len) {
            try chunks.append(gpa, .{ .start = idx, .end = pcm.len });
            break;
        }
        const search_start = @max(idx, idx + chunk_size -| overlap_size);
        const search_end = @min(idx + chunk_size, pcm.len);
        var split_pt = search_start;
        if (search_end - search_start <= win) {
            split_pt = (search_start + search_end) / 2;
        } else {
            var best_e = std.math.inf(f64);
            var pos = search_start;
            while (pos + win < search_end) : (pos += win) {
                const slice = pcm[pos..][0..win];
                var sv: @Vector(8, f64) = @splat(0);
                var j: usize = 0;
                while (j + 8 <= win) : (j += 8) {
                    const vf: @Vector(8, f64) = @floatCast(@as(@Vector(8, f32), slice[j..][0..8].*));
                    sv = @mulAdd(@Vector(8, f64), vf, vf, sv);
                }
                var ss: f64 = @reduce(.Add, sv);
                while (j < win) : (j += 1) ss += @as(f64, slice[j]) * @as(f64, slice[j]);
                const rms = @sqrt(ss / @as(f64, @floatFromInt(win)));
                if (rms < best_e) {
                    best_e = rms;
                    split_pt = pos;
                }
            }
        }
        split_pt = @max(idx + 1, @min(split_pt, pcm.len));
        try chunks.append(gpa, .{ .start = idx, .end = split_pt });
        idx = split_pt;
    }
    return chunks.toOwnedSlice(gpa);
}

test "frontend energy splitter picks quiet boundary and mel produces finite normalized frames" {
    const gpa = std.testing.allocator;
    const cfg_mod = @import("config.zig");
    var c = try cfg_mod.Config.parse(gpa, cfg_mod.test_json);
    defer c.deinit();
    var fe = try Frontend.init(gpa, &c);
    defer fe.deinit();

    // 2s sine tone
    const pcm = try gpa.alloc(f32, 32000);
    defer gpa.free(pcm);
    for (pcm, 0..) |*s, i| s.* = @floatCast(0.2 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 16000.0));
    const mel = try fe.compute(gpa, pcm);
    defer gpa.free(mel);
    try std.testing.expectEqual(@as(usize, 200 * 128), mel.len);
    for (mel) |v| try std.testing.expect(std.math.isFinite(v));

    // Long buffer > 30s with a quiet gap near 32s
    const long = try gpa.alloc(f32, 16000 * 40);
    defer gpa.free(long);
    for (long, 0..) |*s, i| s.* = if (i >= 16000 * 32 and i < 16000 * 32 + 3200) 0.0 else 0.5;
    const chunks = try splitChunksEnergy(gpa, long, &c);
    defer gpa.free(chunks);
    try std.testing.expectEqual(@as(usize, 2), chunks.len);
    try std.testing.expectEqual(@as(usize, 16000 * 32), chunks[0].end);
    try std.testing.expectEqual(@as(usize, 16000 * 32), chunks[1].start);
}
