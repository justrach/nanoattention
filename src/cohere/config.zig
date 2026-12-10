//! Cohere Transcribe 2.0 Nano configuration parser & validator.
//! Parses converted checkpoint `config.json` (model_type = "cohere_asr_v2")
//! and fails closed on any unsupported shape, quantization, or frontend setting.
const std = @import("std");

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    // Encoder
    enc_layers: u32,
    enc_hidden: u32,
    enc_heads: u32,
    enc_head_dim: u32,
    enc_ff: u32,
    conv_kernel: u32,
    sub_channels: u32,
    sub_factor: u32,
    enc_rms_eps: f32,
    enc_rope_theta: f32,
    // Decoder
    dec_layers: u32,
    dec_hidden: u32,
    dec_heads: u32,
    dec_kv_heads: u32,
    dec_head_dim: u32,
    dec_ff: u32,
    dec_rms_eps: f32,
    dec_rope_theta: f32,
    max_position_embeddings: u32,
    max_length: u32,
    // Vocab / special tokens
    vocab_size: u32,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    decoder_start_token_id: u32,
    // Frontend
    sample_rate: u32,
    mels: u32,
    n_fft: u32,
    win_length: u32,
    hop: u32,
    pre_emphasis: f64,
    f_min: f64,
    f_max: f64,
    max_audio_clip_s: f64,
    overlap_chunk_second: f64,
    min_energy_window_samples: u32,
    // Quantization
    bits: u32,
    group_size: u32,
    vocab: []const []const u8,
    /// Word-timestamp alignment heads; null for checkpoints converted before they were kept.
    alignment: ?Alignment = null,

    pub const Alignment = struct {
        /// Encoder block whose output the word timestamp (CTC) head reads.
        ctc_layer: u32,
        /// Encoder block whose output the word boundary head reads.
        boundary_layer: u32,
        /// CTC classes, the blank included.
        ctc_vocab: u32,
        blank_id: u32,
        hidden: u32,
        kernel: u32,
        dilations: []const u32,
        subsampling: u32,
        window_frames: f64,
        penalty: f64,
        min_duration_frames: u32,
    };

    pub fn deinit(c: *Config) void {
        c.arena.deinit();
    }

    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .allocate = .alloc_always });
        if (root != .object) return error.InvalidConfig;
        const o = root.object;
        if (!std.mem.eql(u8, try str(o, "model_type"), "cohere_asr_v2")) return error.UnsupportedModelType;

        const q = try obj(o, "quantization");
        const bits = try int(q, "bits");
        const group_size = try int(q, "group_size");
        if (bits != 8 or (group_size != 32 and group_size != 64)) return error.UnsupportedQuantization;

        const enc = try obj(o, "encoder_config");
        const dec = try obj(o, "decoder_config");
        const fe = try obj(o, "frontend");

        if (!std.mem.eql(u8, try str(enc, "hidden_act"), "silu")) return error.UnsupportedEncoder;
        if (!std.mem.eql(u8, try str(enc, "subsampling_act"), "silu")) return error.UnsupportedEncoder;
        if (try int(enc, "subsampling_factor") != 8) return error.UnsupportedEncoder;
        if (try int(enc, "subsampling_conv_kernel_size") != 3 or try int(enc, "subsampling_conv_stride") != 2)
            return error.UnsupportedEncoder;
        if (!try flag(enc, "qk_norm") or try flag(enc, "attention_bias") or !try flag(enc, "attention_output_bias") or
            !try flag(enc, "mlp_bias") or !try flag(enc, "convolution_bias")) return error.UnsupportedEncoder;

        if (!std.mem.eql(u8, try str(dec, "hidden_act"), "silu")) return error.UnsupportedDecoder;
        if (try flag(dec, "attention_bias") or try flag(dec, "mlp_bias")) return error.UnsupportedDecoder;
        if (!try flag(o, "tie_word_embeddings")) return error.UnsupportedDecoder;

        const enc_rope = try obj(enc, "rope_parameters");
        const dec_rope = try obj(dec, "rope_parameters");
        if (!std.mem.eql(u8, try str(enc_rope, "rope_type"), "default") or
            !std.mem.eql(u8, try str(dec_rope, "rope_type"), "default")) return error.UnsupportedRope;

        const list = o.get("vocab") orelse return error.InvalidConfig;
        if (list != .array) return error.InvalidConfig;
        const vocab = try a.alloc([]const u8, list.array.items.len);
        for (vocab, list.array.items) |*piece, v| {
            if (v != .string) return error.InvalidConfig;
            piece.* = v.string;
        }

        const enc_hidden = try int(enc, "hidden_size");
        const enc_heads = try int(enc, "num_attention_heads");
        if (enc_heads == 0 or enc_hidden % enc_heads != 0) return error.UnsupportedEncoder;

        var c: Config = .{
            .arena = arena,
            .enc_layers = try int(enc, "num_hidden_layers"),
            .enc_hidden = enc_hidden,
            .enc_heads = enc_heads,
            .enc_head_dim = enc_hidden / enc_heads,
            .enc_ff = try int(enc, "intermediate_size"),
            .conv_kernel = try int(enc, "conv_kernel_size"),
            .sub_channels = try int(enc, "subsampling_conv_channels"),
            .sub_factor = try int(enc, "subsampling_factor"),
            .enc_rms_eps = @floatCast(try float(enc, "rms_norm_eps")),
            .enc_rope_theta = @floatCast(try float(enc_rope, "rope_theta")),
            .dec_layers = try int(dec, "num_hidden_layers"),
            .dec_hidden = try int(dec, "hidden_size"),
            .dec_heads = try int(dec, "num_attention_heads"),
            .dec_kv_heads = try int(dec, "num_key_value_heads"),
            .dec_head_dim = try int(dec, "head_dim"),
            .dec_ff = try int(dec, "intermediate_size"),
            .dec_rms_eps = @floatCast(try float(dec, "rms_norm_eps")),
            .dec_rope_theta = @floatCast(try float(dec_rope, "rope_theta")),
            .max_position_embeddings = try int(dec, "max_position_embeddings"),
            .max_length = (optInt(o, "max_length") catch null) orelse 512,
            .vocab_size = try int(o, "vocab_size"),
            .pad_token_id = try int(o, "pad_token_id"),
            .bos_token_id = try int(o, "bos_token_id"),
            .eos_token_id = try int(o, "eos_token_id"),
            .decoder_start_token_id = try int(o, "decoder_start_token_id"),
            .sample_rate = try int(fe, "sampling_rate"),
            .mels = try int(enc, "num_mel_bins"),
            .n_fft = try int(fe, "n_fft"),
            .win_length = try int(fe, "win_length"),
            .hop = try int(fe, "hop_length"),
            .pre_emphasis = try float(fe, "preemphasis"),
            .f_min = try float(fe, "f_min"),
            .f_max = try float(fe, "f_max"),
            .max_audio_clip_s = try float(fe, "max_audio_clip_s"),
            .overlap_chunk_second = try float(fe, "overlap_chunk_second"),
            .min_energy_window_samples = try int(fe, "min_energy_window_samples"),
            .bits = bits,
            .group_size = group_size,
            .vocab = vocab,
        };

        if (c.enc_layers == 0 or c.enc_hidden % 64 != 0 or c.enc_ff % 64 != 0 or c.enc_head_dim % 2 != 0)
            return error.UnsupportedEncoder;
        if (c.conv_kernel % 2 != 1 or c.sub_channels == 0 or c.sub_channels % 64 != 0 or c.mels % 8 != 0)
            return error.UnsupportedShape;
        if (c.dec_layers == 0 or c.dec_heads == 0 or c.dec_kv_heads == 0 or c.dec_heads % c.dec_kv_heads != 0 or
            c.dec_hidden != c.dec_heads * c.dec_head_dim or c.dec_hidden % 64 != 0 or c.dec_ff % 64 != 0 or
            c.dec_head_dim % 2 != 0) return error.UnsupportedDecoder;
        if (o.get("alignment_head_config")) |ahv| {
            if (ahv != .object) return error.InvalidConfig;
            const ah = ahv.object;
            const al = try obj(o, "alignment");
            if (optStr(ah, "hidden_act")) |act| if (!std.mem.eql(u8, act, "gelu")) return error.UnsupportedAlignmentHead;
            const dl = ah.get("word_boundary_dilations") orelse return error.InvalidConfig;
            if (dl != .array or dl.array.items.len == 0) return error.InvalidConfig;
            const dilations = try a.alloc(u32, dl.array.items.len);
            for (dilations, dl.array.items) |*d, v| {
                if (v != .integer or v.integer <= 0) return error.InvalidConfig;
                d.* = @intCast(v.integer);
            }
            const head: Alignment = .{
                .ctc_layer = try int(ah, "word_timestamp_layer"),
                .boundary_layer = try int(ah, "word_boundary_layer"),
                .ctc_vocab = try int(ah, "vocab_size"),
                .blank_id = try int(al, "blank_id"),
                .hidden = try int(ah, "hidden_size"),
                .kernel = try int(ah, "kernel_size"),
                .dilations = dilations,
                .subsampling = try int(al, "subsampling_factor"),
                .window_frames = try float(al, "word_boundary_window_frames"),
                .penalty = try float(al, "word_boundary_penalty"),
                .min_duration_frames = try int(al, "word_boundary_min_duration_frames"),
            };
            if (head.ctc_layer >= c.enc_layers or head.boundary_layer >= c.enc_layers or head.blank_id >= head.ctc_vocab or
                head.kernel % 2 != 1 or head.hidden == 0 or head.subsampling != c.sub_factor) return error.UnsupportedAlignmentHead;
            c.alignment = head;
        }
        if (c.vocab.len != c.vocab_size or c.eos_token_id >= c.vocab_size or
            c.decoder_start_token_id >= c.vocab_size) return error.InvalidVocabulary;
        if (c.sample_rate != 16000 or c.n_fft != 512 or c.win_length > c.n_fft or c.hop == 0)
            return error.UnsupportedFrontend;
        c.arena = arena;
        return c;
    }
};

const Object = std.json.ObjectMap;

fn obj(o: Object, key: []const u8) !Object {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .object) v.object else error.InvalidConfig;
}

fn str(o: Object, key: []const u8) ![]const u8 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .string) v.string else error.InvalidConfig;
}

fn optStr(o: Object, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn signed(o: Object, key: []const u8) !i64 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .integer) v.integer else error.InvalidConfig;
}

fn int(o: Object, key: []const u8) !u32 {
    return std.math.cast(u32, try signed(o, key)) orelse error.InvalidConfig;
}

fn optInt(o: Object, key: []const u8) !?u32 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn flag(o: Object, key: []const u8) !bool {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .bool) v.bool else error.InvalidConfig;
}

fn float(o: Object, key: []const u8) !f64 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidConfig,
    };
}

pub const test_json =
    \\{"model_type":"cohere_asr_v2","quantization":{"bits":8,"group_size":64},
    \\ "vocab_size":8,"tie_word_embeddings":true,"pad_token_id":2,"bos_token_id":4,"eos_token_id":3,"decoder_start_token_id":1,"max_length":512,
    \\ "encoder_config":{"hidden_size":768,"num_hidden_layers":2,"num_attention_heads":8,"intermediate_size":2304,
    \\  "hidden_act":"silu","subsampling_act":"silu","attention_bias":false,"attention_output_bias":true,"mlp_bias":true,"convolution_bias":true,
    \\  "conv_kernel_size":9,"subsampling_factor":8,"subsampling_conv_channels":256,"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,
    \\  "num_mel_bins":128,"qk_norm":true,"rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000.0}},
    \\ "decoder_config":{"vocab_size":8,"hidden_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":128,
    \\  "intermediate_size":3072,"hidden_act":"silu","rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000.0},
    \\  "attention_bias":false,"mlp_bias":false,"max_position_embeddings":4096},
    \\ "frontend":{"sampling_rate":16000,"n_fft":512,"win_length":400,"hop_length":160,"preemphasis":0.97,"f_min":0.0,"f_max":8000.0,
    \\  "max_audio_clip_s":35.0,"overlap_chunk_second":5.0,"min_energy_window_samples":1600},
    \\ "vocab":["<unk>","▁","<pad>","<|endoftext|>","<|startoftranscript|>","<|pnc|>","<|clean|>","▁hi"]}
;

test "cohere config parses and rejects unsupported layouts" {
    const gpa = std.testing.allocator;
    var c = try Config.parse(gpa, test_json);
    defer c.deinit();
    try std.testing.expectEqual(@as(u32, 768), c.enc_hidden);
    try std.testing.expectEqual(@as(u32, 96), c.enc_head_dim);
    try std.testing.expectEqual(@as(u32, 1024), c.dec_hidden);
    try std.testing.expectEqual(@as(u32, 64), c.group_size);
    try std.testing.expectApproxEqAbs(@as(f32, 2.44140625e-10), c.enc_rms_eps, 1e-13);

    const bad_type = try std.mem.replaceOwned(u8, gpa, test_json, "\"cohere_asr_v2\"", "\"parakeet\"");
    defer gpa.free(bad_type);
    try std.testing.expectError(error.UnsupportedModelType, Config.parse(gpa, bad_type));

    try std.testing.expect(c.alignment == null);
    const with_heads = try std.mem.replaceOwned(u8, gpa, test_json, "\"vocab\":[",
        \\"alignment_head_config":{"word_timestamp_layer":0,"word_boundary_layer":1,"vocab_size":5,"hidden_size":256,"kernel_size":5,"word_boundary_dilations":[1,2,4,8]},
        \\"alignment":{"blank_id":4,"subsampling_factor":8,"word_boundary_window_frames":48,"word_boundary_penalty":0.05,"word_boundary_min_duration_frames":6},"vocab":[
    );
    defer gpa.free(with_heads);
    var ch = try Config.parse(gpa, with_heads);
    defer ch.deinit();
    try std.testing.expectEqual(@as(u32, 4), ch.alignment.?.blank_id);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4, 8 }, ch.alignment.?.dilations);
    try std.testing.expectEqual(@as(f64, 0.05), ch.alignment.?.penalty);

    const bad_q = try std.mem.replaceOwned(u8, gpa, test_json, "\"bits\":8", "\"bits\":4");
    defer gpa.free(bad_q);
    try std.testing.expectError(error.UnsupportedQuantization, Config.parse(gpa, bad_q));
}
