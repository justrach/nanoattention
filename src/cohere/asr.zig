//! Cohere Transcribe 2.0 public speech-to-text API (macOS & iOS).
//!
//!     var model = try asr.Model.load(gpa, "/path/to/cohere-transcribe-2.0-nano-q8");
//!     defer model.deinit();
//!     const result = try model.transcribe(gpa, pcm, .{});
//!     defer result.deinit(gpa);
//!
//! With `.timestamps = true`, `result.words` holds each word's start and end in seconds,
//! from the model's alignment heads (see `heads.zig`, `align.zig`).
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
const heads_mod = @import("heads.zig");
pub const align_mod = @import("align.zig");
pub const align_text = @import("align_text.zig");
pub const stream = @import("stream.zig");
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
    /// Time each word (`Result.words`). Needs a checkpoint converted with the alignment heads.
    timestamps: bool = false,
    /// Debug: the transcript's words and CTC labels to align, instead of the alignment
    /// tokenizer's (`CohereAsrV2Processor._alignment_targets(text, language)[0]`).
    word_labels: ?[]const align_text.Word = null,
};

pub const Word = struct {
    text: []u8,
    /// Seconds from the start of the audio.
    start: f64,
    end: f64,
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
    /// Timed words (with `Options.timestamps`); words without CTC labels (punctuation only)
    /// and words that could not be aligned are left out.
    words: []Word = &.{},
    /// Words with CTC labels that could not be timed, and why (`alignment_error`).
    unaligned_words: usize = 0,
    alignment_error: ?[]u8 = null,
    /// Host time in the alignment heads (per chunk, on a worker thread while the GPU decodes),
    /// the part of it the transcription waited for, and the alignment (whole audio).
    heads_s: f64 = 0,
    heads_wait_s: f64 = 0,
    align_s: f64 = 0,

    pub fn deinit(r: Result, gpa: std.mem.Allocator) void {
        gpa.free(r.text);
        gpa.free(r.tokens);
        for (r.words) |w| gpa.free(w.text);
        gpa.free(r.words);
        if (r.alignment_error) |e| gpa.free(e);
    }
};

/// What the alignment needs from one chunk, kept until the transcript is complete.
const ChunkAlign = struct {
    /// Output of block `ctc_layer` [T][d], for the CTC log-probabilities of the transcript's labels.
    hidden: []f32 = &.{},
    T: usize = 0,
    /// Per-frame log-sum-exp of the CTC logits.
    lse: []f32 = &.{},
    /// Word boundary logits [mel_frames][2].
    boundary: []f32 = &.{},
    mel_frames: usize = 0,
    start_s: f64 = 0,

    fn deinit(c: ChunkAlign, gpa: std.mem.Allocator) void {
        gpa.free(c.hidden);
        gpa.free(c.lse);
        gpa.free(c.boundary);
    }
};

/// The alignment heads on one chunk: outputs allocated up front (caller's allocator), so that
/// `run` can go on a worker thread; its temporaries use the C allocator (thread-safe).
const HeadsJob = struct {
    heads: *const heads_mod.Heads,
    scratch: *std.ArrayList(f32),
    mels: usize,
    in: Inputs,
    result: ChunkAlign,
    err: ?anyerror = null,
    seconds: f64 = 0,

    const Inputs = struct {
        ctc_hidden: []const f32,
        boundary_hidden: []const f32,
        /// [F][mels] log-mel the encoder read; raw, normalized with `stats` (mean, 1/std per bin)
        /// when the encoder normalizes inline, else already normalized.
        mel: []const f32,
        stats: ?[]const f32,
    };

    fn init(gpa: std.mem.Allocator, heads: *const heads_mod.Heads, c: *const Config, scratch: *std.ArrayList(f32), T: usize, F: usize, start_sample: usize, in: Inputs) !HeadsJob {
        const hidden = try gpa.alloc(f32, T * c.enc_hidden);
        errdefer gpa.free(hidden);
        const lse = try gpa.alloc(f32, T);
        errdefer gpa.free(lse);
        const boundary = try gpa.alloc(f32, F * 2);
        return .{ .heads = heads, .scratch = scratch, .mels = c.mels, .in = in, .result = .{
            .hidden = hidden,
            .T = T,
            .lse = lse,
            .boundary = boundary,
            .mel_frames = F,
            .start_s = @as(f64, @floatFromInt(start_sample)) / @as(f64, @floatFromInt(c.sample_rate)),
        } };
    }

    fn deinit(j: *HeadsJob, gpa: std.mem.Allocator) void {
        j.result.deinit(gpa);
    }

    fn run(j: *HeadsJob) void {
        const t0 = ios_io.now() catch 0;
        j.compute() catch |err| {
            j.err = err;
        };
        j.seconds = @max(0, (ios_io.now() catch t0) - t0);
    }

    fn compute(j: *HeadsJob) !void {
        const tmp = std.heap.c_allocator;
        const r = &j.result;
        @memcpy(r.hidden, j.in.ctc_hidden[0..r.hidden.len]);
        try j.heads.ctcLogSumExp(tmp, r.hidden, r.T, j.scratch, r.lse);
        var mel = j.in.mel;
        var normed: ?[]f32 = null;
        defer if (normed) |nm| tmp.free(nm);
        if (j.in.stats) |stats| {
            // the normalization the encoder applies inline (co_sub_conv0*)
            const nm = try tmp.alloc(f32, r.mel_frames * j.mels);
            for (0..r.mel_frames) |f| for (0..j.mels) |b| {
                nm[f * j.mels + b] = (mel[f * j.mels + b] - stats[2 * b]) * stats[2 * b + 1];
            };
            normed = nm;
            mel = nm;
        }
        try j.heads.boundaryLogits(tmp, j.in.boundary_hidden, r.T, mel, r.mel_frames, r.boundary);
        if (std.c.getenv("NANO_COHERE_DUMP_ALIGN") != null) {
            // keep what the dump needs past the taps buffer's reuse
            j.in.boundary_hidden = try tmp.dupe(f32, j.in.boundary_hidden[0 .. r.T * j.heads.d]);
            j.in.mel = try tmp.dupe(f32, mel[0 .. r.mel_frames * j.mels]);
            j.in.stats = null;
        }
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
    // Word timestamps (bound on first use)
    dir: []u8 = &.{},
    heads: ?heads_mod.Heads = null,
    align_tokenizer: ?align_text.Tokenizer = null,
    taps_buf: ?metal.Buffer = null,
    taps_words: usize = 0,
    ctc_scratch: std.ArrayList(f32) = .empty,

    pub fn load(gpa: std.mem.Allocator, dir: []const u8) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const map = metal.Mapping.open(gpa, config_path) catch return error.MissingConfig;
        defer map.deinit();

        m.gpa = gpa;
        m.dir = try gpa.dupe(u8, dir);
        errdefer gpa.free(m.dir);
        m.heads = null;
        m.align_tokenizer = null;
        m.taps_buf = null;
        m.taps_words = 0;
        m.ctc_scratch = .empty;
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
        if (m.heads) |*h| h.deinit();
        if (m.align_tokenizer) |*t| t.deinit();
        if (m.taps_buf) |b| b.deinit();
        m.ctc_scratch.deinit(std.heap.c_allocator);
        m.gpa.free(m.dir);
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

    /// Returns true when the checkpoint includes word-timestamp alignment heads and
    /// alignment tokenizer files (`supportsTimestamps` binds them on first probe).
    pub fn supportsTimestamps(m: *Model) bool {
        if (m.config.alignment == null) return false;
        m.prepareTimestamps(.{}) catch return false;
        return true;
    }

    /// Binds the alignment heads and (unless `opts.word_labels`) loads the alignment tokenizer.
    /// `error.CheckpointLacksAlignmentHeads` / `error.CheckpointLacksAlignmentTokenizer` for
    /// checkpoints converted before word timestamps: re-convert them.
    pub fn prepareTimestamps(m: *Model, opts: Options) !void {
        if (m.heads == null) m.heads = try heads_mod.Heads.init(m.gpa, &m.store, &m.config);
        if (opts.word_labels == null and m.align_tokenizer == null) {
            const tok_json = try readCheckpointFile(m.gpa, m.dir, "tokenizer.json");
            defer m.gpa.free(tok_json);
            const align_json = try readCheckpointFile(m.gpa, m.dir, "alignment_tokenizer.json");
            defer m.gpa.free(align_json);
            m.align_tokenizer = try align_text.Tokenizer.load(m.gpa, tok_json, align_json);
        }
    }

    /// The words of the transcript and their CTC labels: the one place that picks their source.
    fn transcriptWords(m: *Model, gpa: std.mem.Allocator, text: []const u8, opts: Options) ![]align_text.Word {
        if (opts.word_labels) |given| {
            const out = try gpa.alloc(align_text.Word, given.len);
            var done: usize = 0;
            errdefer align_text.Tokenizer.freeWords(gpa, out[0..done]);
            for (given, out) |w, *o| {
                const t = try gpa.dupe(u8, w.text);
                errdefer gpa.free(t);
                o.* = .{ .text = t, .labels = try gpa.dupe(u32, w.labels) };
                done += 1;
            }
            return out;
        }
        // As the processor: the language of the prompt, none (script-based) with --lang=auto.
        const language: ?[]const u8 = if (opts.language == .auto) null else opts.language.code();
        return m.align_tokenizer.?.words(gpa, text, language);
    }

    const TimedWords = struct { words: []Word = &.{}, unaligned: usize = 0, err: ?[]u8 = null };

    fn alignWords(m: *Model, gpa: std.mem.Allocator, text: []const u8, opts: Options, chunks: []const ChunkAlign) !TimedWords {
        const al = m.config.alignment.?;
        const h = &m.heads.?;
        const words = try m.transcriptWords(gpa, text, opts);
        defer align_text.Tokenizer.freeWords(gpa, words);
        if (chunks.len == 0) return .{};

        // the classes the labels use, and the blank (the largest id, so last)
        var classes: std.ArrayList(u32) = .empty;
        defer classes.deinit(gpa);
        for (words) |w| for (w.labels) |l| {
            if (l >= al.ctc_vocab or l == al.blank_id) return error.InvalidWordLabels;
            try classes.append(gpa, l);
        };
        try classes.append(gpa, al.blank_id);
        std.mem.sort(u32, classes.items, {}, std.sort.asc(u32));
        var unique: usize = 0;
        for (classes.items) |c| {
            if (unique == 0 or classes.items[unique - 1] != c) {
                classes.items[unique] = c;
                unique += 1;
            }
        }
        classes.shrinkRetainingCapacity(unique);
        const K = classes.items.len;
        const blank_class: u32 = @intCast(std.mem.indexOfScalar(u32, classes.items, al.blank_id).?);

        const word_classes = try gpa.alloc([]u32, words.len);
        var made: usize = 0;
        defer {
            for (word_classes[0..made]) |wc| gpa.free(wc);
            gpa.free(word_classes);
        }
        for (words, word_classes) |w, *wc| {
            wc.* = try gpa.alloc(u32, w.labels.len);
            made += 1;
            for (w.labels, wc.*) |l, *c| c.* = @intCast(std.sort.binarySearch(u32, classes.items, l, struct {
                fn order(a: u32, b: u32) std.math.Order {
                    return std.math.order(a, b);
                }
            }.order).?);
        }

        const emissions = try gpa.alloc(align_mod.Chunk, chunks.len);
        var filled: usize = 0;
        defer {
            for (emissions[0..filled]) |e| gpa.free(e.log_probs);
            gpa.free(emissions);
        }
        for (chunks, emissions) |c, *e| {
            e.* = .{
                .log_probs = try h.ctcLogProbs(gpa, c.hidden, c.T, c.lse, classes.items),
                .mel_frames = c.mel_frames,
                .boundary = c.boundary,
                .start_s = c.start_s,
            };
            filled += 1;
        }
        const result = try align_mod.alignWords(gpa, @ptrCast(word_classes), emissions, K, blank_class, .{
            .subsampling = al.subsampling,
            .window = al.window_frames,
            .penalty = al.penalty,
            .min_duration = @intCast(al.min_duration_frames),
            .hop_s = @as(f64, @floatFromInt(m.config.hop)) / @as(f64, @floatFromInt(m.config.sample_rate)),
        });
        defer {
            gpa.free(result.timed);
            gpa.free(result.unaligned);
        }
        errdefer if (result.err) |e| gpa.free(e);
        const out = try gpa.alloc(Word, result.timed.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |w| gpa.free(w.text);
            gpa.free(out);
        }
        for (result.timed, out) |t, *o| {
            o.* = .{ .text = try gpa.dupe(u8, words[t.word].text), .start = t.start, .end = t.end };
            done += 1;
        }
        return .{ .words = out, .unaligned = result.unaligned.len, .err = result.err };
    }

    /// Debug (`NANO_COHERE_DUMP_ALIGN=DIR`): the taps, normalized mel and both heads' logits of a chunk.
    fn dumpChunk(m: *Model, gpa: std.mem.Allocator, dir: []const u8, ci: usize, job: *const HeadsJob) !void {
        const h = &m.heads.?;
        const r = job.result;
        const logits = try h.ctcLogits(gpa, r.hidden, r.T);
        defer gpa.free(logits);
        try dumpFloats(gpa, dir, "ctc_hidden", ci, r.hidden);
        try dumpFloats(gpa, dir, "boundary_hidden", ci, job.in.boundary_hidden[0 .. r.T * h.d]);
        try dumpFloats(gpa, dir, "mel", ci, job.in.mel[0 .. r.mel_frames * m.config.mels]);
        try dumpFloats(gpa, dir, "ctc", ci, logits);
        try dumpFloats(gpa, dir, "boundary", ci, r.boundary);
        // `compute` copied these for the dump
        std.heap.c_allocator.free(job.in.boundary_hidden);
        std.heap.c_allocator.free(job.in.mel);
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
        if (opts.timestamps) try m.prepareTimestamps(opts);
        const chunks = try mel_mod.splitChunksEnergy(gpa, pcm, &m.config);
        defer gpa.free(chunks);
        var aligns: std.ArrayList(ChunkAlign) = .empty;
        defer {
            for (aligns.items) |c| c.deinit(gpa);
            aligns.deinit(gpa);
        }
        var heads_s: f64 = 0;
        var heads_wait_s: f64 = 0;
        const tap_layers: [2]u32 = if (m.config.alignment) |al| .{ al.ctc_layer, al.boundary_layer } else .{ 0, 0 };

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

            var taps: ?Encoder.Taps = null;
            if (opts.timestamps and !opts.reference) {
                const buf = try ensureBuffer(m.ctx, &m.taps_buf, &m.taps_words, Encoder.Taps.words(&m.config, frames), false);
                taps = Encoder.Taps.init(buf, &m.config, tap_layers, frames);
            }
            var job_slot: ?HeadsJob = null;
            var worker: ?std.Thread = null;
            defer {
                if (worker) |th| th.join();
                if (job_slot) |*j| j.deinit(gpa);
            }
            var ref_taps: ?[2][]f32 = null;
            defer if (ref_taps) |rt| for (rt) |t| gpa.free(t);
            var ref_mel: ?[]f32 = null;
            defer if (ref_mel) |rm| gpa.free(rm);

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

                _ = try m.encoder.encodeFromArena(arena, lay, true, opts.sync_encode, if (taps) |*tp| tp else null);
                if (taps) |tp| {
                    // the taps are complete once the encoder is: the heads run on a worker
                    // thread while the GPU decodes this chunk
                    try m.ctx.finish();
                    const fl = tp.buf.floats();
                    job_slot = try HeadsJob.init(gpa, &m.heads.?, &m.config, &m.ctc_scratch, T, frames, ch.start, .{
                        .ctc_hidden = fl[tp.block_off[0]..][0 .. T * m.config.enc_hidden],
                        .boundary_hidden = fl[tp.block_off[1]..][0 .. T * m.config.enc_hidden],
                        .mel = fl[tp.mel_off..][0 .. frames * m.config.mels],
                        .stats = fl[tp.stats_off..][0 .. 2 * m.config.mels],
                    });
                    worker = std.Thread.spawn(.{}, HeadsJob.run, .{&job_slot.?}) catch blk: {
                        job_slot.?.run();
                        break :blk null;
                    };
                }
                encode_s += lap(&clock);

                const enc_half_off: ?usize = if (m.config.enc_hidden % 64 == 0 and T > 8) lay.Hn else null;
                tokens = try m.decoder.decodeWithHalfEnc(gpa, arena, T, enc_half_off, &prompt);
                decode_s += lap(&clock);
            } else {
                const mel = try m.frontend.compute(gpa, sub);
                defer gpa.free(mel);
                mel_s += lap(&clock);

                if (opts.reference) {
                    if (opts.timestamps) {
                        const d: usize = m.config.enc_hidden;
                        ref_taps = .{ try gpa.alloc(f32, T * d), try gpa.alloc(f32, T * d) };
                        ref_mel = try gpa.dupe(f32, mel);
                    }
                    const enc = try ref.encodeTaps(mel, frames, if (ref_taps) |rt| .{ .layers = tap_layers, .out = rt } else null);
                    defer gpa.free(enc);
                    encode_s += lap(&clock);
                    tokens = try ref.decodeGreedy(enc, T, &prompt, m.config.max_length - prompt.len);
                    decode_s += lap(&clock);
                    if (ref_taps) |rt| {
                        job_slot = try HeadsJob.init(gpa, &m.heads.?, &m.config, &m.ctc_scratch, T, frames, ch.start, .{
                            .ctc_hidden = rt[0],
                            .boundary_hidden = rt[1],
                            .mel = ref_mel.?,
                            .stats = null,
                        });
                        job_slot.?.run();
                    }
                } else {
                    const need_words = @max(Encoder.requiredWords(&m.config, frames), Decoder.requiredWords(&m.config, T));
                    if (m.arena == null or m.arena_words < need_words) {
                        if (m.arena) |a| a.deinit();
                        m.arena = null;
                        m.arena = try m.ctx.alloc(need_words);
                        m.arena_words = need_words;
                    }
                    const arena = m.arena.?;
                    _ = try m.encoder.encodeIntoArena(arena, mel, frames, opts.compare or opts.sync_encode, if (taps) |*tp| tp else null);
                    if (taps) |tp| {
                        try m.ctx.finish();
                        const fl = tp.buf.floats();
                        job_slot = try HeadsJob.init(gpa, &m.heads.?, &m.config, &m.ctc_scratch, T, frames, ch.start, .{
                            .ctc_hidden = fl[tp.block_off[0]..][0 .. T * m.config.enc_hidden],
                            .boundary_hidden = fl[tp.block_off[1]..][0 .. T * m.config.enc_hidden],
                            .mel = fl[tp.mel_off..][0 .. frames * m.config.mels],
                            .stats = null, // the host mel is already normalized
                        });
                        job_slot.?.run();
                    }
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
            if (opts.timestamps) {
                const t_wait = ios_io.now() catch 0;
                if (worker) |th| th.join();
                worker = null;
                heads_wait_s += @max(0, (ios_io.now() catch t_wait) - t_wait);
                const job = &job_slot.?;
                if (job.err) |err| return err;
                heads_s += job.seconds;
                if (std.c.getenv("NANO_COHERE_DUMP_ALIGN")) |dump_dir| try m.dumpChunk(gpa, std.mem.span(dump_dir), ci, job);
                try aligns.append(gpa, job.result);
                job.result = .{};
                _ = lap(&clock);
            }
            try all_tokens.appendSlice(gpa, tokens);
            chunk_texts[ci] = try tok.decode(gpa, m.config.vocab, tokens);
        }

        const text = try tok.joinChunks(gpa, opts.language, chunk_texts);
        errdefer gpa.free(text);
        var timed: TimedWords = .{};
        const t_align = ios_io.now() catch 0;
        if (opts.timestamps) timed = try m.alignWords(gpa, text, opts, aligns.items);
        const align_s = if (opts.timestamps) @max(0, (ios_io.now() catch t_align) - t_align) else 0;
        return .{
            .words = timed.words,
            .unaligned_words = timed.unaligned,
            .alignment_error = timed.err,
            .heads_s = heads_s,
            .heads_wait_s = heads_wait_s,
            .align_s = align_s,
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

/// Debug (`NANO_COHERE_DUMP_ALIGN=DIR`): raw little-endian float32 `DIR/NAME_CHUNK.f32`.
fn dumpFloats(gpa: std.mem.Allocator, dir: []const u8, name: []const u8, chunk: usize, data: []const f32) !void {
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}_{d}.f32", .{ dir, name, chunk }, 0);
    defer gpa.free(path);
    const f = std.c.fopen(path.ptr, "wb") orelse return error.DumpFailed;
    defer _ = std.c.fclose(f);
    if (std.c.fwrite(@ptrCast(data.ptr), 4, data.len, f) != data.len) return error.DumpFailed;
}

fn readCheckpointFile(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(path);
    const map = metal.Mapping.open(gpa, path) catch return error.CheckpointLacksAlignmentTokenizer;
    defer map.deinit();
    return gpa.dupe(u8, map.bytes);
}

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
    _ = @import("align.zig");
    _ = @import("heads.zig");
    _ = @import("gpu.zig");
    _ = @import("kernel_tests.zig");
    _ = @import("stream.zig");
}
