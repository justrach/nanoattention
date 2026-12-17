//! Live PCM streaming segmentation for Cohere Transcribe 2.0 Nano.
//!
//! Cohere Transcribe is not a frame-streaming model, so live input is handled by
//! adaptive energy VAD segmentation over 30 ms frames (`480` samples at 16 kHz):
//!   - 510 ms pre-roll before speech onset,
//!   - optional periodic in-progress `.partial` hypotheses during speech,
//!   - `.final` utterance commits on trailing silence (`end_silence_s`),
//!   - forced commits (`max_segment_s`) up to a word boundary (with `--timestamps`)
//!     or quietest 150 ms window (`commit_holdback_s`), preserving sentence continuity,
//!   - EOF / interrupt `finish()` flush of any active speech segment.
const std = @import("std");
const builtin = @import("builtin");
const asr = @import("asr.zig");

pub const PcmFormat = enum {
    s16le,
    f32le,

    pub fn parse(s: []const u8) ?PcmFormat {
        if (std.mem.eql(u8, s, "s16le") or std.mem.eql(u8, s, "s16")) return .s16le;
        if (std.mem.eql(u8, s, "f32le") or std.mem.eql(u8, s, "f32")) return .f32le;
        return null;
    }

    pub fn sampleBytes(f: PcmFormat) usize {
        return switch (f) {
            .s16le => 2,
            .f32le => 4,
        };
    }
};

pub const StreamConfig = struct {
    sample_rate: usize = asr.sample_rate,
    frame_samples: usize = 480,
    preroll_frames: usize = 17,
    end_silence_s: f64 = 1.0,
    min_speech_s: f64 = 0.25,
    partial_interval_s: f64 = 0.3,
    max_segment_s: f64 = 20.0,
    commit_holdback_s: f64 = 2.0,
    vad_min_rms: f64 = 0.006,
    vad_noise_mult: f64 = 3.0,
    recent_frames: usize = 100,
    emit_partials: bool = true,
};

pub const Event = struct {
    kind: enum { partial, final },
    text: []u8,
    start_s: f64,
    end_s: f64,
    elapsed_s: f64 = 0,
    words: []asr.Word = &.{},

    pub fn deinit(e: Event, gpa: std.mem.Allocator) void {
        gpa.free(e.text);
        for (e.words) |w| gpa.free(w.text);
        gpa.free(e.words);
    }
};

pub fn freeEvents(gpa: std.mem.Allocator, events: *std.ArrayList(Event)) void {
    for (events.items) |e| e.deinit(gpa);
    events.clearRetainingCapacity();
}

pub const Transcriber = struct {
    ctx: *anyopaque,
    supports_timestamps: *const fn (ctx: *anyopaque) bool,
    transcribe: *const fn (ctx: *anyopaque, gpa: std.mem.Allocator, pcm: []const f32, timestamps: bool) anyerror!asr.Result,
};

pub const ModelTranscriber = struct {
    model: *asr.Model,
    opts: asr.Options,
    cached_ts: ?bool = null,

    pub fn transcriber(self: *ModelTranscriber) Transcriber {
        return .{
            .ctx = self,
            .supports_timestamps = supportsTimestampsFn,
            .transcribe = transcribeFn,
        };
    }

    fn supportsTimestampsFn(raw: *anyopaque) bool {
        const self: *ModelTranscriber = @ptrCast(@alignCast(raw));
        if (!self.opts.timestamps) return false;
        if (self.cached_ts == null) self.cached_ts = self.model.supportsTimestamps();
        return self.cached_ts.?;
    }

    fn transcribeFn(raw: *anyopaque, gpa: std.mem.Allocator, pcm: []const f32, timestamps: bool) anyerror!asr.Result {
        const self: *ModelTranscriber = @ptrCast(@alignCast(raw));
        var o = self.opts;
        o.timestamps = timestamps;
        return self.model.transcribe(gpa, pcm, o);
    }
};

fn decodeOneSample(format: PcmFormat, bytes: []const u8) f32 {
    return switch (format) {
        .s16le => @as(f32, @floatFromInt(std.mem.readInt(i16, bytes[0..2], .little))) / 32768.0,
        .f32le => @bitCast(std.mem.readInt(u32, bytes[0..4], .little)),
    };
}

/// Decodes raw little-endian PCM bytes (`s16le` or `f32le`) into normalized `f32`
/// samples, buffering incomplete trailing sample bytes across arbitrary chunk boundaries.
pub fn decodePcmBytes(
    format: PcmFormat,
    raw: []const u8,
    carry_bytes: *[4]u8,
    carry_len: *usize,
    out: *std.ArrayList(f32),
    gpa: std.mem.Allocator,
) !void {
    const sb = format.sampleBytes();
    var idx: usize = 0;
    if (carry_len.* > 0) {
        const need = sb - carry_len.*;
        if (raw.len < need) {
            @memcpy(carry_bytes[carry_len.*..][0..raw.len], raw);
            carry_len.* += raw.len;
            return;
        }
        @memcpy(carry_bytes[carry_len.*..][0..need], raw[0..need]);
        try out.append(gpa, decodeOneSample(format, carry_bytes[0..sb]));
        carry_len.* = 0;
        idx = need;
    }
    const rem_bytes = raw.len - idx;
    const full = rem_bytes / sb;
    if (full > 0) {
        const dst = try out.addManyAsSlice(gpa, full);
        if (comptime builtin.cpu.arch.endian() == .little) {
            switch (format) {
                .s16le => {
                    const Vi16 = @Vector(8, i16);
                    const Vf32 = @Vector(8, f32);
                    const inv_scale: Vf32 = @splat(1.0 / 32768.0);
                    var i: usize = 0;
                    while (i + 8 <= full) : (i += 8) {
                        const raw16: *const [16]u8 = @ptrCast(raw[idx + i * 2 ..].ptr);
                        const iv: Vi16 = @bitCast(raw16.*);
                        dst[i..][0..8].* = @as(Vf32, @floatFromInt(iv)) * inv_scale;
                    }
                    while (i < full) : (i += 1) {
                        dst[i] = decodeOneSample(.s16le, raw[idx + i * 2 ..][0..2]);
                    }
                },
                .f32le => @memcpy(std.mem.sliceAsBytes(dst), raw[idx..][0 .. full * 4]),
            }
        } else {
            for (dst, 0..) |*d, i| {
                d.* = decodeOneSample(format, raw[idx + i * sb ..][0..sb]);
            }
        }
        idx += full * sb;
    }
    const left = raw.len - idx;
    if (left > 0) {
        @memcpy(carry_bytes[0..left], raw[idx..]);
        carry_len.* = left;
    }
}

/// Decodes an entire in-memory raw PCM buffer into `f32` samples.
pub fn decodeAllPcm(gpa: std.mem.Allocator, format: PcmFormat, raw: []const u8) ![]f32 {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    var carry: [4]u8 = @splat(0);
    var carry_len: usize = 0;
    try decodePcmBytes(format, raw, &carry, &carry_len, &out, gpa);
    return out.toOwnedSlice(gpa);
}

pub const Session = struct {
    gpa: std.mem.Allocator,
    transcriber: Transcriber,
    cfg: StreamConfig,
    wants_timestamps: bool,

    pcm_carry: [4]u8 = @splat(0),
    pcm_carry_len: usize = 0,
    pending: std.ArrayList(f32) = .empty,
    carry: std.ArrayList(f32) = .empty,
    total_samples: u64 = 0,
    preroll: std.ArrayList(f32) = .empty,
    recent_rms: []f64,
    sorted_rms: []f64,
    recent_len: usize = 0,
    recent_pos: usize = 0,
    in_seg: bool = false,
    seg: std.ArrayList(f32) = .empty,
    seg_start_sample: u64 = 0,
    silence_frames: usize = 0,
    speech_frames: usize = 0,
    last_partial_samples: usize = 0,
    continuing: bool = false,
    finished: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        transcriber: Transcriber,
        cfg_in: StreamConfig,
        wants_timestamps: bool,
    ) !Session {
        if (cfg_in.sample_rate == 0 or cfg_in.frame_samples == 0) return error.InvalidStreamConfig;
        var cfg = cfg_in;
        cfg.recent_frames = @max(@as(usize, 1), cfg.recent_frames);
        const recent = try gpa.alloc(f64, cfg.recent_frames);
        errdefer gpa.free(recent);
        const sorted = try gpa.alloc(f64, cfg.recent_frames);
        return .{
            .gpa = gpa,
            .transcriber = transcriber,
            .cfg = cfg,
            .wants_timestamps = wants_timestamps,
            .recent_rms = recent,
            .sorted_rms = sorted,
        };
    }

    pub fn deinit(s: *Session) void {
        s.pending.deinit(s.gpa);
        s.carry.deinit(s.gpa);
        s.preroll.deinit(s.gpa);
        s.seg.deinit(s.gpa);
        s.gpa.free(s.recent_rms);
        s.gpa.free(s.sorted_rms);
    }

    pub fn feedBytes(s: *Session, format: PcmFormat, raw: []const u8) !void {
        try decodePcmBytes(format, raw, &s.pcm_carry, &s.pcm_carry_len, &s.pending, s.gpa);
    }

    pub fn feedSamples(s: *Session, samples: []const f32) !void {
        try s.pending.appendSlice(s.gpa, samples);
    }

    pub fn audioTime(s: *const Session) f64 {
        return @as(f64, @floatFromInt(s.total_samples)) / @as(f64, @floatFromInt(s.cfg.sample_rate));
    }

    pub fn step(s: *Session, events: *std.ArrayList(Event)) !void {
        return s.stepInternal(events, true);
    }

    pub fn finish(s: *Session, events: *std.ArrayList(Event)) !void {
        if (s.finished) return;
        try s.stepInternal(events, false);
        if (s.in_seg) {
            if (s.carry.items.len > 0) {
                try s.seg.appendSlice(s.gpa, s.carry.items);
                s.total_samples += s.carry.items.len;
                s.carry.clearRetainingCapacity();
            }
            try s.endUtterance(events);
        } else {
            s.carry.clearRetainingCapacity();
        }
        s.finished = true;
    }

    fn stepInternal(s: *Session, events: *std.ArrayList(Event), allow_partials: bool) !void {
        if (s.pending.items.len > 0) {
            try s.carry.appendSlice(s.gpa, s.pending.items);
            s.pending.clearRetainingCapacity();
        }
        const frame_len = s.cfg.frame_samples;
        const sr: f64 = @floatFromInt(s.cfg.sample_rate);
        const data = s.carry.items;
        const n = data.len / frame_len;
        for (0..n) |i| {
            const frame = data[i * frame_len ..][0..frame_len];
            const speech = s.isSpeech(frame);
            const frame_start = s.total_samples;
            s.total_samples += frame_len;
            if (!s.in_seg) {
                if (speech) {
                    s.in_seg = true;
                    s.seg.clearRetainingCapacity();
                    try s.seg.appendSlice(s.gpa, s.preroll.items);
                    try s.seg.appendSlice(s.gpa, frame);
                    s.seg_start_sample = frame_start - s.preroll.items.len;
                    s.preroll.clearRetainingCapacity();
                    s.speech_frames = 1;
                    s.silence_frames = 0;
                    s.last_partial_samples = 0;
                } else if (s.cfg.preroll_frames > 0) {
                    const max_preroll = s.cfg.preroll_frames * frame_len;
                    if (s.preroll.items.len >= max_preroll) {
                        std.mem.copyForwards(f32, s.preroll.items, s.preroll.items[frame_len..]);
                        s.preroll.shrinkRetainingCapacity(s.preroll.items.len - frame_len);
                    }
                    try s.preroll.appendSlice(s.gpa, frame);
                }
                continue;
            }
            try s.seg.appendSlice(s.gpa, frame);
            if (speech) {
                s.speech_frames += 1;
                s.silence_frames = 0;
            } else {
                s.silence_frames += 1;
                if (@as(f64, @floatFromInt(s.silence_frames * frame_len)) >= s.cfg.end_silence_s * sr) {
                    try s.endUtterance(events);
                    continue;
                }
            }
            if (s.in_seg and @as(f64, @floatFromInt(s.seg.items.len)) >= s.cfg.max_segment_s * sr) {
                try s.forceCommit(events);
            }
        }
        const rest = data.len - n * frame_len;
        if (rest > 0) std.mem.copyForwards(f32, s.carry.items[0..rest], data[n * frame_len ..]);
        s.carry.shrinkRetainingCapacity(rest);

        if (allow_partials and s.in_seg and s.cfg.emit_partials) {
            const seg_len = s.seg.items.len;
            if (seg_len > s.last_partial_samples and
                @as(f64, @floatFromInt(seg_len - s.last_partial_samples)) >= s.cfg.partial_interval_s * sr and
                @as(f64, @floatFromInt(s.speech_frames * frame_len)) >= s.cfg.min_speech_s * sr)
            {
                const r = try s.transcriber.transcribe(s.transcriber.ctx, s.gpa, s.seg.items, false);
                defer r.deinit(s.gpa);
                s.last_partial_samples = seg_len;
                const trimmed = strip(r.text);
                if (trimmed.len > 0) {
                    try events.append(s.gpa, .{
                        .kind = .partial,
                        .text = try s.fix(trimmed),
                        .start_s = milli(@as(f64, @floatFromInt(s.seg_start_sample)) / sr),
                        .end_s = milli(@as(f64, @floatFromInt(s.seg_start_sample + seg_len)) / sr),
                        .elapsed_s = resultElapsed(r),
                    });
                }
            }
        }
    }

    fn currentNoiseThreshold(s: *const Session) f64 {
        if (s.recent_len == 0) return s.cfg.vad_min_rms;
        const v = s.sorted_rms[0..s.recent_len];
        @memcpy(v, s.recent_rms[0..s.recent_len]);
        std.mem.sort(f64, v, {}, std.sort.asc(f64));
        const pos = 0.1 * @as(f64, @floatFromInt(v.len - 1));
        const lo: usize = @intFromFloat(@floor(pos));
        const hi = @min(lo + 1, v.len - 1);
        const noise = v[lo] + (v[hi] - v[lo]) * (pos - @floor(pos));
        return @max(s.cfg.vad_min_rms, noise * s.cfg.vad_noise_mult);
    }

    fn isSpeech(s: *Session, frame: []const f32) bool {
        var sv: @Vector(8, f64) = @splat(0);
        var i: usize = 0;
        while (i + 8 <= frame.len) : (i += 8) {
            const vf: @Vector(8, f64) = @floatCast(@as(@Vector(8, f32), frame[i..][0..8].*));
            sv = @mulAdd(@Vector(8, f64), vf, vf, sv);
        }
        var sum: f64 = @reduce(.Add, sv);
        while (i < frame.len) : (i += 1) sum += @as(f64, frame[i]) * frame[i];
        const rms = @sqrt(sum / @as(f64, @floatFromInt(frame.len)));
        const thresh = if (s.recent_len >= 10) s.currentNoiseThreshold() else s.cfg.vad_min_rms;
        const speech = rms > thresh;
        if (!s.in_seg or !speech or rms < thresh * 1.5) {
            s.recent_rms[s.recent_pos] = rms;
            s.recent_pos = (s.recent_pos + 1) % s.recent_rms.len;
            s.recent_len = @min(s.recent_len + 1, s.recent_rms.len);
        }
        return speech;
    }

    fn fix(s: *const Session, t: []const u8) ![]u8 {
        return if (s.continuing) decapitalize(s.gpa, t) else s.gpa.dupe(u8, t);
    }

    fn offsetWords(s: *const Session, words: []const asr.Word) ![]asr.Word {
        const offset = @as(f64, @floatFromInt(s.seg_start_sample)) / @as(f64, @floatFromInt(s.cfg.sample_rate));
        const out = try s.gpa.alloc(asr.Word, words.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |w| s.gpa.free(w.text);
            s.gpa.free(out);
        }
        for (words, out, 0..) |w, *o, i| {
            o.* = .{
                .text = if (i == 0) try s.fix(w.text) else try s.gpa.dupe(u8, w.text),
                .start = milli(w.start + offset),
                .end = milli(w.end + offset),
            };
            done += 1;
        }
        return out;
    }

    fn endUtterance(s: *Session, events: *std.ArrayList(Event)) !void {
        const sr: f64 = @floatFromInt(s.cfg.sample_rate);
        if (@as(f64, @floatFromInt(s.speech_frames * s.cfg.frame_samples)) >= s.cfg.min_speech_s * sr and s.seg.items.len > 0) {
            const r = try s.transcriber.transcribe(s.transcriber.ctx, s.gpa, s.seg.items, s.wants_timestamps);
            defer r.deinit(s.gpa);
            const t = strip(r.text);
            if (t.len > 0) {
                const words: []asr.Word = if (s.wants_timestamps and r.words.len > 0)
                    try s.offsetWords(r.words)
                else
                    &.{};
                errdefer if (words.len > 0) {
                    for (words) |w| s.gpa.free(w.text);
                    s.gpa.free(words);
                };
                const fixed = try s.fix(t);
                errdefer s.gpa.free(fixed);
                try events.append(s.gpa, .{
                    .kind = .final,
                    .text = fixed,
                    .start_s = milli(@as(f64, @floatFromInt(s.seg_start_sample)) / sr),
                    .end_s = milli(@as(f64, @floatFromInt(s.seg_start_sample + s.seg.items.len)) / sr),
                    .elapsed_s = resultElapsed(r),
                    .words = words,
                });
            }
        }
        s.in_seg = false;
        s.seg.clearRetainingCapacity();
        s.speech_frames = 0;
        s.silence_frames = 0;
        s.last_partial_samples = 0;
        s.continuing = false;
    }

    fn forceCommit(s: *Session, events: *std.ArrayList(Event)) !void {
        if (!s.wants_timestamps or !s.transcriber.supports_timestamps(s.transcriber.ctx)) {
            return s.forceCommitAtQuietest(events);
        }
        const sr: f64 = @floatFromInt(s.cfg.sample_rate);
        const frame_len = s.cfg.frame_samples;
        const audio = s.seg.items;
        const r = try s.transcriber.transcribe(s.transcriber.ctx, s.gpa, audio, true);
        defer r.deinit(s.gpa);
        const cutoff = @as(f64, @floatFromInt(audio.len)) / sr - s.cfg.commit_holdback_s;
        var keep: usize = 0;
        for (r.words) |w| {
            if (w.end <= cutoff) keep += 1 else break;
        }
        var cut: usize = undefined;
        if (keep > 0) {
            const raw_cut: usize = @intFromFloat(@round(@max(0.0, r.words[keep - 1].end) * sr));
            cut = @min(audio.len, @max(frame_len, raw_cut));
            const words = try s.offsetWords(r.words[0..keep]);
            errdefer {
                for (words) |w| s.gpa.free(w.text);
                s.gpa.free(words);
            }
            const joined = try joinWords(s.gpa, words);
            errdefer s.gpa.free(joined);
            try events.append(s.gpa, .{
                .kind = .final,
                .text = joined,
                .start_s = milli(@as(f64, @floatFromInt(s.seg_start_sample)) / sr),
                .end_s = milli(@as(f64, @floatFromInt(s.seg_start_sample + cut)) / sr),
                .elapsed_s = resultElapsed(r),
                .words = words,
            });
            s.continuing = !endsSentence(joined);
        } else {
            const holdback: usize = @intFromFloat(@round(s.cfg.commit_holdback_s * sr));
            cut = if (audio.len > holdback + frame_len) audio.len - holdback else @max(frame_len, audio.len / 2);
            cut = @min(audio.len, cut);
        }
        s.keepAfter(cut);
    }

    fn forceCommitAtQuietest(s: *Session, events: *std.ArrayList(Event)) !void {
        const sr: f64 = @floatFromInt(s.cfg.sample_rate);
        const frame_len = s.cfg.frame_samples;
        const audio = s.seg.items;
        const frames = audio.len / frame_len;
        if (frames < 2) {
            try s.endUtterance(events);
            return;
        }
        const hold_frames: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(@round(s.cfg.commit_holdback_s * sr))) / frame_len);
        const last = frames -| hold_frames;
        const first = frames -| (2 * hold_frames);
        var cut: usize = undefined;
        if (first >= last) {
            cut = @min(audio.len, @max(frame_len, audio.len -| hold_frames * frame_len));
        } else {
            const energy = try s.gpa.alloc(f64, frames);
            defer s.gpa.free(energy);
            for (energy, 0..) |*e, i| {
                var sum: f64 = 0;
                for (audio[i * frame_len ..][0..frame_len]) |x| sum += @as(f64, x) * x;
                e.* = sum / @as(f64, @floatFromInt(frame_len));
            }
            var best: usize = first;
            var best_v: f64 = std.math.inf(f64);
            for (first..last) |i| {
                var w: f64 = 0;
                const lo = if (i >= 2) i - 2 else 0;
                for (lo..@min(i + 3, frames)) |j| w += energy[j];
                if (w < best_v) {
                    best_v = w;
                    best = i;
                }
            }
            cut = @min(audio.len, @max(frame_len, best * frame_len + frame_len / 2));
        }

        const head = try s.transcriber.transcribe(s.transcriber.ctx, s.gpa, audio[0..cut], false);
        defer head.deinit(s.gpa);
        var t: []const u8 = strip(head.text);
        var elapsed = resultElapsed(head);
        var matched: ?[]u8 = null;
        defer if (matched) |m| s.gpa.free(m);
        var whole_text: ?[]u8 = null;
        defer if (whole_text) |w| s.gpa.free(w);
        if (t.len > 0 and !hasCjk(t)) {
            const whole = try s.transcriber.transcribe(s.transcriber.ctx, s.gpa, audio, false);
            whole_text = whole.text;
            s.gpa.free(whole.tokens);
            for (whole.words) |w| s.gpa.free(w.text);
            s.gpa.free(whole.words);
            if (whole.alignment_error) |ae| s.gpa.free(ae);
            elapsed += resultElapsed(whole);
            matched = try matchingPrefix(s.gpa, whole.text, t);
            if (matched) |m| t = m;
        }
        if (t.len > 0) {
            try events.append(s.gpa, .{
                .kind = .final,
                .text = try s.fix(t),
                .start_s = milli(@as(f64, @floatFromInt(s.seg_start_sample)) / sr),
                .end_s = milli(@as(f64, @floatFromInt(s.seg_start_sample + cut)) / sr),
                .elapsed_s = elapsed,
            });
            s.continuing = !endsSentence(t);
        }
        s.keepAfter(cut);
    }

    fn keepAfter(s: *Session, cut: usize) void {
        const audio = s.seg.items;
        const rest = audio.len - cut;
        if (rest > 0) std.mem.copyForwards(f32, s.seg.items[0..rest], audio[cut..]);
        s.seg.shrinkRetainingCapacity(rest);
        s.seg_start_sample += cut;
        s.last_partial_samples = 0;
        const thresh = s.currentNoiseThreshold();
        const frame_len = s.cfg.frame_samples;
        const n_rem = rest / frame_len;
        s.speech_frames = 0;
        s.silence_frames = 0;
        for (0..n_rem) |i| {
            var sum: f64 = 0;
            for (s.seg.items[i * frame_len ..][0..frame_len]) |x| sum += @as(f64, x) * x;
            const rms = @sqrt(sum / @as(f64, @floatFromInt(frame_len)));
            if (rms > thresh) {
                s.speech_frames += 1;
                s.silence_frames = 0;
            } else {
                s.silence_frames += 1;
            }
        }
        if (rest == 0) {
            s.in_seg = false;
            s.continuing = false;
        }
    }
};

fn resultElapsed(r: asr.Result) f64 {
    return r.mel_s + r.encode_s + r.decode_s + r.heads_wait_s + r.align_s;
}

fn milli(x: f64) f64 {
    return @round(x * 1000.0) / 1000.0;
}

// ---- text helpers (ported from live/text.zig) ----

pub fn strip(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

fn isUpper(cp: u21) bool {
    return switch (cp) {
        'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A9, 0x410...0x42F => true,
        else => false,
    };
}

fn isLower(cp: u21) bool {
    return switch (cp) {
        'a'...'z', 0xDF...0xF6, 0xF8...0xFF, 0x3AC...0x3CE, 0x430...0x44F => true,
        else => false,
    };
}

fn toLower(cp: u21) u21 {
    return switch (cp) {
        'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A9, 0x410...0x42F => cp + 32,
        else => cp,
    };
}

fn isCjk(cp: u21) bool {
    return (cp >= 0x3040 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x9FFF);
}

fn isWordChar(cp: u21) bool {
    if (cp < 0x80) return std.ascii.isAlphanumeric(@intCast(cp)) or cp == '_' or cp == '\'';
    return switch (cp) {
        0xA0...0xBF, 0xD7, 0xF7, 0x2000...0x206F, 0x3000...0x303F, 0xFF01...0xFF0F, 0xFF1A...0xFF20 => false,
        else => true,
    };
}

pub fn hasCjk(s: []const u8) bool {
    var it = (std.unicode.Utf8View.init(s) catch return false).iterator();
    while (it.nextCodepoint()) |cp| if (isCjk(cp)) return true;
    return false;
}

fn firstCp(s: []const u8) ?u21 {
    var it = (std.unicode.Utf8View.init(s) catch return null).iterator();
    return it.nextCodepoint();
}

fn lastCp(s: []const u8) ?u21 {
    var i = s.len;
    while (i > 0) {
        i -= 1;
        if (s[i] & 0xC0 != 0x80) return firstCp(s[i..]);
    }
    return null;
}

pub fn joinWords(gpa: std.mem.Allocator, words: []const asr.Word) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (words) |w| {
        if (out.items.len > 0) {
            const a = firstCp(w.text);
            const b = lastCp(out.items);
            if (!(a != null and b != null and isCjk(a.?) and isCjk(b.?))) try out.append(gpa, ' ');
        }
        try out.appendSlice(gpa, w.text);
    }
    return out.toOwnedSlice(gpa);
}

pub fn endsSentence(s: []const u8) bool {
    for ([_][]const u8{ ".", "!", "?", "。", "？", "！" }) |p| if (std.mem.endsWith(u8, s, p)) return true;
    return false;
}

fn appendCp(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return;
    try out.appendSlice(gpa, buf[0..n]);
}

pub fn bare(gpa: std.mem.Allocator, word: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var it = (std.unicode.Utf8View.init(word) catch return out.toOwnedSlice(gpa)).iterator();
    while (it.nextCodepoint()) |cp| if (isWordChar(cp)) try appendCp(gpa, &out, toLower(cp));
    return out.toOwnedSlice(gpa);
}

pub fn decapitalize(gpa: std.mem.Allocator, text: []const u8) ![]u8 {
    const first = if (std.mem.indexOfScalar(u8, text, ' ')) |i| text[0..i] else text;
    const view = std.unicode.Utf8View.init(first) catch return gpa.dupe(u8, text);
    var it = view.iterator();
    const c0 = it.nextCodepoint() orelse return gpa.dupe(u8, text);
    const len0 = it.i;
    const c1 = it.nextCodepoint() orelse return gpa.dupe(u8, text);
    if (isUpper(c0) and isLower(c1) and !std.mem.startsWith(u8, first, "I'")) {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try appendCp(gpa, &out, toLower(c0));
        try out.appendSlice(gpa, text[len0..]);
        return out.toOwnedSlice(gpa);
    }
    return gpa.dupe(u8, text);
}

pub fn matchingPrefix(gpa: std.mem.Allocator, whole_text: []const u8, head_text: []const u8) !?[]u8 {
    var whole: std.ArrayList([]const u8) = .empty;
    defer whole.deinit(gpa);
    var head: std.ArrayList([]const u8) = .empty;
    defer head.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, whole_text, " \t\r\n\x0b\x0c");
    while (it.next()) |w| try whole.append(gpa, w);
    it = std.mem.tokenizeAny(u8, head_text, " \t\r\n\x0b\x0c");
    while (it.next()) |w| try head.append(gpa, w);
    if (head.items.len == 0) return null;

    const last = try bare(gpa, head.items[head.items.len - 1]);
    defer gpa.free(last);
    const h: isize = @intCast(head.items.len);
    for ([_]isize{ 0, -1, 1, -2, 2 }) |d| {
        const n = h + d;
        if (n <= 0 or n > @as(isize, @intCast(whole.items.len))) continue;
        const nu: usize = @intCast(n);
        const w = try bare(gpa, whole.items[nu - 1]);
        defer gpa.free(w);
        if (std.mem.eql(u8, w, last)) return try std.mem.join(gpa, " ", whole.items[0..nu]);
    }
    return null;
}

// ---- unit tests ----

const MockTranscriber = struct {
    supports_ts: bool = false,
    calls: usize = 0,
    last_len: usize = 0,
    prefix_whole: ?[]const u8 = null,
    fixed_text: []const u8 = "Hello world.",

    fn iface(self: *MockTranscriber) Transcriber {
        return .{
            .ctx = self,
            .supports_timestamps = supportsTs,
            .transcribe = transcribe,
        };
    }

    fn supportsTs(raw: *anyopaque) bool {
        const self: *MockTranscriber = @ptrCast(@alignCast(raw));
        return self.supports_ts;
    }

    fn transcribe(raw: *anyopaque, gpa: std.mem.Allocator, pcm: []const f32, timestamps: bool) anyerror!asr.Result {
        const self: *MockTranscriber = @ptrCast(@alignCast(raw));
        self.calls += 1;
        self.last_len = pcm.len;
        const txt = if (self.prefix_whole != null and pcm.len > 16000 * 6)
            self.prefix_whole.?
        else
            self.fixed_text;
        var words: []asr.Word = &.{};
        if (timestamps and self.supports_ts) {
            words = try gpa.alloc(asr.Word, 2);
            words[0] = .{ .text = try gpa.dupe(u8, "Hello"), .start = 0.2, .end = 0.8 };
            words[1] = .{ .text = try gpa.dupe(u8, "world"), .start = 1.0, .end = 2.5 };
        }
        return .{
            .text = try gpa.dupe(u8, txt),
            .tokens = try gpa.alloc(u32, 0),
            .frames = pcm.len / 160,
            .mel_s = 0.001,
            .encode_s = 0.01,
            .decode_s = 0.01,
            .words = words,
        };
    }
};

fn makeConstantSamples(gpa: std.mem.Allocator, count: usize, amp: f32) ![]f32 {
    const buf = try gpa.alloc(f32, count);
    @memset(buf, amp);
    return buf;
}

test "decodePcmBytes handles unaligned s16le and f32le chunks" {
    const gpa = std.testing.allocator;
    // s16le across 1-byte and odd splits
    const s16_vals = [_]i16{ 0, 16384, -16384, 32767 };
    var s16_bytes: [8]u8 = undefined;
    for (s16_vals, 0..) |v, i| std.mem.writeInt(i16, s16_bytes[i * 2 ..][0..2], v, .little);
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);
    var carry: [4]u8 = @splat(0);
    var carry_len: usize = 0;
    try decodePcmBytes(.s16le, s16_bytes[0..1], &carry, &carry_len, &out, gpa);
    try decodePcmBytes(.s16le, s16_bytes[1..4], &carry, &carry_len, &out, gpa);
    try decodePcmBytes(.s16le, s16_bytes[4..8], &carry, &carry_len, &out, gpa);
    try std.testing.expectEqual(@as(usize, 0), carry_len);
    try std.testing.expectEqual(@as(usize, 4), out.items.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out.items[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out.items[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), out.items[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 32767.0 / 32768.0), out.items[3], 1e-6);

    // f32le across 3-byte splits
    out.clearRetainingCapacity();
    const f32_vals = [_]f32{ 0.25, -0.75 };
    var f32_bytes: [8]u8 = undefined;
    for (f32_vals, 0..) |v, i| std.mem.writeInt(u32, f32_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    try decodePcmBytes(.f32le, f32_bytes[0..3], &carry, &carry_len, &out, gpa);
    try decodePcmBytes(.f32le, f32_bytes[3..5], &carry, &carry_len, &out, gpa);
    try decodePcmBytes(.f32le, f32_bytes[5..8], &carry, &carry_len, &out, gpa);
    try std.testing.expectEqual(@as(usize, 0), carry_len);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), out.items[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), out.items[1], 1e-6);
}

test "Session drops short spikes, emits partials and finals, and flushes on finish" {
    const gpa = std.testing.allocator;
    var mock = MockTranscriber{ .fixed_text = "Testing one two." };
    var sess = try Session.init(gpa, mock.iface(), .{
        .preroll_frames = 2,
        .end_silence_s = 0.15, // 5 frames
        .min_speech_s = 0.09, // 3 frames
        .partial_interval_s = 0.12, // 4 frames
        .emit_partials = true,
    }, false);
    defer sess.deinit();

    var events: std.ArrayList(Event) = .empty;
    defer {
        freeEvents(gpa, &events);
        events.deinit(gpa);
    }

    const silence = try makeConstantSamples(gpa, 480 * 5, 0.0);
    defer gpa.free(silence);
    const short_spike = try makeConstantSamples(gpa, 480 * 2, 0.2); // 60ms < min_speech_s
    defer gpa.free(short_spike);
    const speech = try makeConstantSamples(gpa, 480 * 6, 0.2); // 180ms >= min_speech_s
    defer gpa.free(speech);

    // 1. Short spike followed by end silence -> dropped (0 calls)
    try sess.feedSamples(silence);
    try sess.feedSamples(short_spike);
    try sess.feedSamples(silence);
    try sess.step(&events);
    try std.testing.expectEqual(@as(usize, 0), events.items.len);
    try std.testing.expectEqual(@as(usize, 0), mock.calls);

    // 2. Speech triggers partial, silence triggers final
    try sess.feedSamples(speech);
    try sess.step(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expect(events.items[0].kind == .partial);
    try std.testing.expectEqualStrings("Testing one two.", events.items[0].text);
    freeEvents(gpa, &events);

    try sess.feedSamples(silence);
    try sess.step(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expect(events.items[0].kind == .final);
    try std.testing.expectEqualStrings("Testing one two.", events.items[0].text);
    try std.testing.expect(events.items[0].end_s > events.items[0].start_s);
    freeEvents(gpa, &events);

    // 3. Active speech flushed by finish()
    try sess.feedSamples(speech);
    try sess.step(&events);
    freeEvents(gpa, &events);
    try sess.finish(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expect(events.items[0].kind == .final);
}

test "Session forceCommit splits long speech with timeline continuity and decapitalization" {
    const gpa = std.testing.allocator;
    var mock = MockTranscriber{
        .supports_ts = true,
        .fixed_text = "First part",
    };
    var sess = try Session.init(gpa, mock.iface(), .{
        .preroll_frames = 0,
        .end_silence_s = 1.0,
        .min_speech_s = 0.09,
        .max_segment_s = 4.0,
        .commit_holdback_s = 1.0,
        .emit_partials = false,
    }, true);
    defer sess.deinit();

    var events: std.ArrayList(Event) = .empty;
    defer {
        freeEvents(gpa, &events);
        events.deinit(gpa);
    }

    // 4.2s speech triggers forceCommit at 4.0s (cutoff=3.0s; mock words end at 0.8s & 2.5s)
    const long_speech = try makeConstantSamples(gpa, 16000 * 4 + 480 * 7, 0.2);
    defer gpa.free(long_speech);
    try sess.feedSamples(long_speech);
    try sess.step(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expect(events.items[0].kind == .final);
    try std.testing.expectEqualStrings("Hello world", events.items[0].text);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), events.items[0].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), events.items[0].end_s, 1e-6);
    freeEvents(gpa, &events);

    // Continuation starts at 2.5s and decapitalizes first word since previous didn't end sentence
    mock.fixed_text = "Second part.";
    try sess.finish(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), events.items[0].start_s, 1e-6);
    try std.testing.expectEqualStrings("hello", events.items[0].words[0].text);
    try std.testing.expectApproxEqAbs(@as(f64, 2.7), events.items[0].words[0].start, 1e-6);
}

test "Session forceCommitAtQuietest matches prefix without sentence punctuation" {
    const gpa = std.testing.allocator;
    var mock = MockTranscriber{
        .supports_ts = false,
        .fixed_text = "Some dive to catch their prey.",
        .prefix_whole = "Some dive to catch their prey, while others swim.",
    };
    var sess = try Session.init(gpa, mock.iface(), .{
        .preroll_frames = 0,
        .end_silence_s = 1.0,
        .min_speech_s = 0.09,
        .max_segment_s = 7.0,
        .commit_holdback_s = 1.5,
        .emit_partials = false,
    }, false);
    defer sess.deinit();

    var events: std.ArrayList(Event) = .empty;
    defer {
        freeEvents(gpa, &events);
        events.deinit(gpa);
    }

    const long_speech = try makeConstantSamples(gpa, 480 * 234, 0.2);
    defer gpa.free(long_speech);
    try sess.feedSamples(long_speech);
    try sess.step(&events);
    try std.testing.expectEqual(@as(usize, 1), events.items.len);
    try std.testing.expectEqualStrings("Some dive to catch their prey,", events.items[0].text);
}

test "decodePcmBytes SIMD matches scalar across unaligned lengths and s16le extremes" {
    const gpa = std.testing.allocator;
    const vals = [_]i16{ -32768, -12345, -1, 0, 1, 16384, 32767, -32768, 42, -99, 1000, -1000, 777, -777, 3, -3, 127 };
    var raw: [vals.len * 2]u8 = undefined;
    for (vals, 0..) |v, i| std.mem.writeInt(i16, raw[i * 2 ..][0..2], v, .little);

    for (0..raw.len + 1) |byte_len| {
        const out = try decodeAllPcm(gpa, .s16le, raw[0..byte_len]);
        defer gpa.free(out);
        try std.testing.expectEqual(byte_len / 2, out.len);
        for (out, 0..) |got, i| {
            try std.testing.expectEqual(decodeOneSample(.s16le, raw[i * 2 ..][0..2]), got);
        }
    }

    const fvals = [_]f32{ -1.0, -0.25, 0.0, 0.5, 1.0, -0.75, 0.125, -0.001, 0.99 };
    var fraw: [fvals.len * 4]u8 = undefined;
    for (fvals, 0..) |v, i| std.mem.writeInt(u32, fraw[i * 4 ..][0..4], @bitCast(v), .little);
    const fout = try decodeAllPcm(gpa, .f32le, &fraw);
    defer gpa.free(fout);
    try std.testing.expectEqualSlices(f32, &fvals, fout);
}
