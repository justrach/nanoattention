//! Speech to text with a Parakeet checkpoint: the library other programs
//! use, and what `parakeet transcribe` runs.
//!
//!     var model = try asr.Model.load(gpa, io, "/path/to/parakeet-unified-en-0.6b");
//!     defer model.deinit();
//!     const result = try model.transcribe(gpa, pcm, .{});   // 16 kHz, one channel, f32
//!     defer result.deinit(gpa);
//!
//! A checkpoint is a directory: config.json and model.safetensors, as
//! tools/parakeet_convert.py writes them. Weights stay memory-mapped and are
//! read in place. One clip at a time: a `Model` is not for concurrent calls.
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
pub const Config = @import("config.zig").Config;
const Frontend = @import("mel.zig").Frontend;
const Decoder = @import("decoder.zig").Decoder;
const reference = @import("reference.zig");
const gpu = @import("gpu.zig");
const Encoder = @import("encoder.zig").Encoder;
pub const wav = @import("wav");
/// Makes a checkpoint from a published transcribe.cpp Parakeet GGUF.
pub const convert = @import("convert.zig").convert;

pub const sample_rate = 16000;

pub const Options = struct {
    /// Run the encoder on the host (reference.zig) instead of Metal.
    reference: bool = false,
    /// Run both and report how far Metal's encoder output is from the
    /// host's (`Result.encoder_error`); the transcript is Metal's.
    compare: bool = false,
};

pub const Result = struct {
    /// The transcript: cased and punctuated, as the model writes it.
    text: []u8,
    tokens: []u32,
    /// Encoder frames (80 ms each).
    frames: usize,
    /// Seconds spent on features, the encoder and the decoder.
    mel_s: f64,
    encode_s: f64,
    decode_s: f64,
    /// With `Options.compare`: the largest absolute difference between the
    /// two encoders' outputs, and the largest magnitude in the host's.
    encoder_error: f32 = 0,
    encoder_peak: f32 = 0,

    pub fn deinit(r: Result, gpa: std.mem.Allocator) void {
        gpa.free(r.text);
        gpa.free(r.tokens);
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: metal.Context,
    store: weights.Store,
    config: Config,
    frontend: Frontend,
    decoder: Decoder,
    encoder: Encoder,

    /// Maps the checkpoint in `dir` and readies the frontend and decoder.
    /// The model is allocated: its parts point at one another.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const config_bytes = std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(16 << 20)) catch return error.MissingConfig;
        defer gpa.free(config_bytes);
        m.gpa = gpa;
        m.io = io;
        m.config = try Config.parse(gpa, config_bytes);
        errdefer m.config.deinit();
        m.ctx = try gpu.open();
        errdefer m.ctx.deinit();
        m.store = try weights.Store.init(gpa, m.ctx, dir, m.config.group_size);
        errdefer m.store.deinit();
        m.frontend = try Frontend.init(gpa, &m.config);
        errdefer m.frontend.deinit();
        m.decoder = try Decoder.init(gpa, io, &m.store, &m.config);
        errdefer m.decoder.deinit();
        m.decoder.pool.start();
        m.encoder = try Encoder.init(gpa, m.ctx, &m.store, &m.config);
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.encoder.deinit();
        m.decoder.deinit();
        m.frontend.deinit();
        m.store.deinit();
        m.ctx.deinit();
        m.config.deinit();
        m.gpa.destroy(m);
    }

    /// The words in `pcm` (16 kHz, one channel). A clip shorter than a
    /// second and a half is padded with silence up to it, and every clip
    /// gets 400 ms of silence after it: the model was trained to see where
    /// speech ends.
    pub fn transcribe(m: *Model, gpa: std.mem.Allocator, pcm: []const f32, opts: Options) !Result {
        const padded = try pad(gpa, pcm);
        defer gpa.free(padded);

        var clock = std.Io.Clock.awake.now(m.io);
        const frames = m.frontend.frames(padded.len);
        const mel = try m.frontend.compute(gpa, padded);
        defer gpa.free(mel);
        const mel_s = lap(m.io, &clock);

        const T = reference.encodedFrames(frames);
        const ref: reference.Reference = .{ .gpa = gpa, .store = &m.store, .c = &m.config };
        var encoder_error: f32 = 0;
        var encoder_peak: f32 = 0;
        const enc = if (opts.reference) try ref.encode(mel, frames) else try m.encoder.encode(gpa, mel, frames);
        defer gpa.free(enc);
        const encode_s = lap(m.io, &clock);
        if (opts.compare and !opts.reference) {
            const want = try ref.encode(mel, frames);
            defer gpa.free(want);
            for (want, enc) |a, b| {
                encoder_error = @max(encoder_error, @abs(a - b));
                encoder_peak = @max(encoder_peak, @abs(a));
            }
            _ = lap(m.io, &clock);
        }

        const tokens = try m.decoder.decode(gpa, enc, T);
        errdefer gpa.free(tokens);
        const text = try m.decoder.text(gpa, tokens);
        const decode_s = lap(m.io, &clock);
        return .{ .text = text, .tokens = tokens, .frames = T, .mel_s = mel_s, .encode_s = encode_s, .decode_s = decode_s, .encoder_error = encoder_error, .encoder_peak = encoder_peak };
    }
};

/// The shortest clip the model is given, and the silence added after every one.
const min_samples = 24000;
const tail_samples = 6400;

fn pad(gpa: std.mem.Allocator, pcm: []const f32) ![]f32 {
    const body = @max(pcm.len, min_samples);
    const out = try gpa.alloc(f32, body + tail_samples);
    @memcpy(out[0..pcm.len], pcm);
    @memset(out[pcm.len..], 0);
    return out;
}

fn lap(io: std.Io, clock: *std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    const ns = clock.durationTo(now).toNanoseconds();
    clock.* = now;
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

test "a short clip is padded to a second and a half, plus the tail" {
    const gpa = std.testing.allocator;
    const short = try pad(gpa, &.{ 0.5, -0.5 });
    defer gpa.free(short);
    try std.testing.expectEqual(@as(usize, min_samples + tail_samples), short.len);
    try std.testing.expectEqual(@as(f32, -0.5), short[1]);
    try std.testing.expectEqual(@as(f32, 0), short[2]);
    const long = try gpa.alloc(f32, 40000);
    defer gpa.free(long);
    @memset(long, 0.25);
    const padded = try pad(gpa, long);
    defer gpa.free(padded);
    try std.testing.expectEqual(@as(usize, 46400), padded.len);
    try std.testing.expectEqual(@as(f32, 0), padded[40000]);
}

test {
    _ = @import("config.zig");
    _ = @import("mel.zig");
    _ = @import("host.zig");
    _ = @import("reference.zig");
    _ = @import("decoder.zig");
    _ = @import("gpu.zig");
    _ = @import("encoder.zig");
    _ = @import("convert.zig");
    _ = @import("kernel_tests.zig");
    _ = @import("wav");
}
