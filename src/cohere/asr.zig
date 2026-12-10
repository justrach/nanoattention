//! Cohere Transcribe 2.0 Nano public speech-to-text API (macOS & iOS).
//!
//!     var model = try asr.Model.load(gpa, io, "/path/to/cohere-transcribe-2.0-nano-q8");
//!     defer model.deinit();
//!     const result = try model.transcribe(gpa, pcm, .{});
//!     defer result.deinit(gpa);
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const ios_io = @import("io.zig");
pub const io = ios_io;
pub const Config = @import("config.zig").Config;
pub const tok = @import("tokenizer.zig");
const Frontend = @import("mel.zig").Frontend;
const mel_mod = @import("mel.zig");
const gpu = @import("gpu.zig");
const Encoder = @import("encoder.zig").Encoder;
const Decoder = @import("decoder.zig").Decoder;
const reference = @import("reference.zig");
pub const convert = @import("convert.zig").convert;
pub const ConvertOptions = @import("convert.zig").ConvertOptions;
pub const wav = @import("wav");

pub const sample_rate = 16000;
pub const Language = tok.Language;
pub const TranscriptMode = tok.TranscriptMode;

pub const Options = struct {
    language: Language = .auto,
    mode: TranscriptMode = .clean,
    punctuation: bool = true,
    reference: bool = false,
    compare: bool = false,
    sync_encode: bool = false,
    decode_batch: usize = 8,
    tile_mode: gpu.TileMode = .t16x32hx,
    use_gemv_multi: bool = true,
    use_split_attn: bool = true,
    use_fast_norm_qkv: bool = true,
};

pub const Result = struct {
    text: []u8,
    tokens: []u32,
    frames: usize,
    mel_s: f64,
    encode_s: f64,
    decode_s: f64,
    encoder_error: f32 = 0,
    encoder_peak: f32 = 0,

    pub fn deinit(r: Result, gpa: std.mem.Allocator) void {
        gpa.free(r.text);
        gpa.free(r.tokens);
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    store: weights.Store,
    config: Config,
    frontend: Frontend,
    encoder: Encoder,
    decoder: Decoder,
    arena: ?metal.Buffer = null,
    arena_words: usize = 0,
    arena_private: ?metal.Buffer = null,
    arena_private_words: usize = 0,
    audio_buf: ?metal.Buffer = null,
    audio_buf_words: usize = 0,
    use_private_arena: bool = true,

    pub fn load(gpa: std.mem.Allocator, dir: []const u8) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const map = metal.Mapping.open(gpa, config_path) catch return error.MissingConfig;
        defer map.deinit();

        m.gpa = gpa;
        m.arena = null;
        m.arena_words = 0;
        m.arena_private = null;
        m.arena_private_words = 0;
        m.audio_buf = null;
        m.audio_buf_words = 0;
        m.use_private_arena = if (std.c.getenv("NANO_COHERE_PRIVATE_ARENA")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.config = try Config.parse(gpa, map.bytes);
        errdefer m.config.deinit();
        m.ctx = try gpu.open();
        errdefer m.ctx.deinit();
        m.store = try weights.Store.init(gpa, m.ctx, dir, m.config.group_size);
        errdefer m.store.deinit();
        m.frontend = try Frontend.init(gpa, &m.config);
        errdefer m.frontend.deinit();
        if (m.frontend.canRunGpu()) try m.frontend.initGpu(m.ctx);
        m.encoder = try Encoder.init(gpa, m.ctx, &m.store, &m.config);
        errdefer m.encoder.deinit();
        m.decoder = try Decoder.init(gpa, m.ctx, &m.store, &m.config);
        return m;
    }

    fn ensureBuffer(ctx: metal.Context, slot: *?metal.Buffer, cap: *usize, need_words: usize, private: bool) !metal.Buffer {
        if (slot.* == null or cap.* < need_words) {
            if (slot.*) |b| b.deinit();
            slot.* = null;
            slot.* = if (private) try ctx.allocPrivate(need_words) else try ctx.alloc(need_words);
            cap.* = need_words;
        }
        return slot.*.?;
    }

    pub fn backendName(m: *const Model) []const u8 {
        if (m.encoder.fp16_buf == null) {
            return if (gpu.isMetal4(m.ctx)) "metal4" else "metal3";
        }
        return gpu.backendName(m.ctx);
    }

    pub fn deinit(m: *Model) void {
        if (m.arena) |a| a.deinit();
        if (m.arena_private) |a| a.deinit();
        if (m.audio_buf) |a| a.deinit();
        m.decoder.deinit();
        m.encoder.deinit();
        m.frontend.deinit();
        m.store.deinit();
        m.ctx.deinit();
        m.config.deinit();
        m.gpa.destroy(m);
    }

    pub fn transcribe(m: *Model, gpa: std.mem.Allocator, pcm: []const f32, opts: Options) !Result {
        if (pcm.len < 320) {
            return .{
                .text = try gpa.dupe(u8, ""),
                .tokens = try gpa.alloc(u32, 0),
                .frames = 0,
                .mel_s = 0,
                .encode_s = 0,
                .decode_s = 0,
            };
        }
        const chunks = try mel_mod.splitChunksEnergy(gpa, pcm, &m.config);
        defer gpa.free(chunks);

        var chunk_texts = try gpa.alloc([]u8, chunks.len);
        defer {
            for (chunk_texts) |t| gpa.free(t);
            gpa.free(chunk_texts);
        }
        @memset(chunk_texts, &.{});

        var all_tokens: std.ArrayList(u32) = .empty;
        errdefer all_tokens.deinit(gpa);
        var total_frames: usize = 0;
        var mel_s: f64 = 0;
        var encode_s: f64 = 0;
        var decode_s: f64 = 0;
        var enc_err: f32 = 0;
        var enc_peak: f32 = 0;

        m.encoder.tile_mode = opts.tile_mode;
        m.decoder.tile_mode = opts.tile_mode;
        m.decoder.decode_batch = opts.decode_batch;
        m.decoder.use_gemv_multi = opts.use_gemv_multi;
        m.decoder.use_split_attn = opts.use_split_attn;
        m.decoder.use_fast_norm_qkv = opts.use_fast_norm_qkv;
        const prompt = tok.promptTokens(opts.mode, opts.language, opts.punctuation);

        for (chunks, 0..) |ch, ci| {
            const sub = pcm[ch.start..ch.end];
            var clock = ios_io.now() catch 0;
            const frames = m.frontend.frames(sub.len);
            if (frames < 2) continue;

            const T = reference.encodedFrames(frames);
            if (!opts.reference and T > @import("encoder.zig").max_frames) return error.UtteranceTooLong;
            total_frames += T;
            const ref: reference.Reference = .{ .gpa = gpa, .store = &m.store, .c = &m.config };

            var tokens: []u32 = undefined;
            if (!opts.reference and !opts.compare and m.frontend.canRunGpu()) {
                try m.frontend.initGpu(m.ctx);
                const arena, const lay = if (m.use_private_arena) blk: {
                    const need_words = @max(Encoder.requiredWords(&m.config, frames), Decoder.requiredWords(&m.config, T));
                    const priv = try ensureBuffer(m.ctx, &m.arena_private, &m.arena_private_words, need_words, true);
                    const abuf = try ensureBuffer(m.ctx, &m.audio_buf, &m.audio_buf_words, @max(sub.len, 1), false);
                    if (sub.len > 0) @memcpy(abuf.floats()[0..sub.len], sub);
                    const lay_p = try m.encoder.preparePrivateArena(priv, frames);
                    try m.frontend.dispatchGpuExt(m.ctx, priv, abuf, sub.len, frames, lay_p.MEL, lay_p.STATS);
                    break :blk .{ priv, lay_p };
                } else blk: {
                    const need_words = @max(Encoder.requiredWordsWithAudio(&m.config, frames, sub.len), Decoder.requiredWords(&m.config, T));
                    const sh = try ensureBuffer(m.ctx, &m.arena, &m.arena_words, need_words, false);
                    const lay_s = Encoder.prepareArenaAndAudio(&m.config, sh, frames, sub);
                    try m.frontend.dispatchGpu(m.ctx, sh, lay_s.AUDIO, sub.len, frames, lay_s.MEL, lay_s.STATS);
                    break :blk .{ sh, lay_s };
                };
                if (opts.sync_encode) try m.ctx.finish();
                mel_s += lap(&clock);

                _ = try m.encoder.encodeFromArena(arena, lay, true, opts.sync_encode);
                encode_s += lap(&clock);

                const enc_half_off: ?usize = if (m.config.enc_hidden % 64 == 0 and T > 8) lay.Hn else null;
                tokens = try m.decoder.decodeWithHalfEnc(gpa, arena, T, enc_half_off, &prompt);
                decode_s += lap(&clock);
            } else {
                const mel = try m.frontend.compute(gpa, sub);
                defer gpa.free(mel);
                mel_s += lap(&clock);

                if (opts.reference) {
                    const enc = try ref.encode(mel, frames);
                    defer gpa.free(enc);
                    encode_s += lap(&clock);
                    tokens = try ref.decodeGreedy(enc, T, &prompt, m.config.max_length - prompt.len);
                    decode_s += lap(&clock);
                } else {
                    const need_words = @max(Encoder.requiredWords(&m.config, frames), Decoder.requiredWords(&m.config, T));
                    if (m.arena == null or m.arena_words < need_words) {
                        if (m.arena) |a| a.deinit();
                        m.arena = null;
                        m.arena = try m.ctx.alloc(need_words);
                        m.arena_words = need_words;
                    }
                    const arena = m.arena.?;
                    _ = try m.encoder.encodeIntoArena(arena, mel, frames, opts.compare or opts.sync_encode);
                    encode_s += lap(&clock);
                    if (opts.compare) {
                        const want = try ref.encode(mel, frames);
                        defer gpa.free(want);
                        const got = arena.floats()[0 .. T * m.config.enc_hidden];
                        for (want, got) |a_v, b_v| {
                            enc_err = @max(enc_err, @abs(a_v - b_v));
                            enc_peak = @max(enc_peak, @abs(a_v));
                        }
                        _ = lap(&clock);
                    }
                    const enc_half_off: ?usize = if (m.config.enc_hidden % 64 == 0 and T > 8) Encoder.layout(&m.config, frames, 0).Hn else null;
                    tokens = try m.decoder.decodeWithHalfEnc(gpa, arena, T, enc_half_off, &prompt);
                    decode_s += lap(&clock);
                }
            }
            defer gpa.free(tokens);
            try all_tokens.appendSlice(gpa, tokens);
            chunk_texts[ci] = try tok.decode(gpa, m.config.vocab, tokens);
        }

        const text = try tok.joinChunks(gpa, opts.language, chunk_texts);
        return .{
            .text = text,
            .tokens = try all_tokens.toOwnedSlice(gpa),
            .frames = total_frames,
            .mel_s = mel_s,
            .encode_s = encode_s,
            .decode_s = decode_s,
            .encoder_error = enc_err,
            .encoder_peak = enc_peak,
        };
    }
};

fn lap(clock: *f64) f64 {
    const now = ios_io.now() catch clock.*;
    const dt = now - clock.*;
    clock.* = now;
    return @max(0, dt);
}

test {
    _ = @import("config.zig");
    _ = @import("tokenizer.zig");
    _ = @import("mel.zig");
    _ = @import("reference.zig");
    _ = @import("convert.zig");
    _ = @import("gpu.zig");
    _ = @import("kernel_tests.zig");
}
