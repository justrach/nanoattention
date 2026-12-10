//! Cohere Transcribe 2.0 Nano FastConformer encoder on Metal.
//! Runs subsampling + 24 Conformer blocks + final_norm in one command buffer,
//! leaving `enc_out` [T, 768] at word offset `0` in the shared `arena`.
const std = @import("std");
const builtin = @import("builtin");
const weights = @import("weights");
const metal = weights.metal;
const Config = @import("config.zig").Config;
const gpu = @import("gpu.zig");
const reference = @import("reference.zig");

pub const max_frames = 512; // max 35s chunk emits ~438 frames

const Subsample = struct {
    conv0_w: u64,
    conv0_b: u64,
    dw2_w: u64,
    dw2_b: u64,
    pw3: gpu.Lin,
    dw5_w: u64,
    dw5_b: u64,
    pw6: gpu.Lin,
    out: gpu.Lin,
};

const Layer = struct {
    norm_ff1: u64,
    ff1_gate: gpu.Lin,
    ff1_up: gpu.Lin,
    ff1_down: gpu.Lin,
    norm_attn: u64,
    q: gpu.Lin,
    k: gpu.Lin,
    v: gpu.Lin,
    q_norm: u64,
    k_norm: u64,
    out: gpu.Lin,
    norm_conv: u64,
    pw1: gpu.Lin,
    dw_w: u64,
    dw_t_off: u64,
    dw_b: u64,
    pw2: gpu.Lin,
    norm_ff2: u64,
    ff2_gate: gpu.Lin,
    ff2_up: gpu.Lin,
    ff2_down: gpu.Lin,
    fp16_ff1_gu: u64 = 0,
    fp16_ff1_down: u64 = 0,
    fp16_qkv: u64 = 0,
    fp16_out: u64 = 0,
    fp16_pw1: u64 = 0,
    fp16_pw2: u64 = 0,
    fp16_ff2_gu: u64 = 0,
    fp16_ff2_down: u64 = 0,
};

pub const Encoder = struct {
    pub const HxTile = enum { h8, h16 };

    gpa: std.mem.Allocator,
    ctx: metal.Context,
    c: *const Config,
    wbuf: metal.Buffer,
    fp16_buf: ?metal.Buffer = null,
    sub_conv_w: metal.Buffer,
    rope_cs: metal.Buffer,
    sub_conv0_t_off: u64,
    sub_dw2_t_off: u64,
    sub_dw5_t_off: u64,
    sub: Subsample,
    layers: []Layer,
    final_norm: u64,
    // Configurable dispatch strategy for hill-climbing
    tile_mode: gpu.TileMode = .t16x32hx,
    use_fused_swiglu: bool = true,
    use_fused_glu: bool = true,

    pub fn init(gpa: std.mem.Allocator, ctx: metal.Context, store: *const weights.Store, c: *const Config) !Encoder {
        if (store.shards.items.len != 1) return error.UnsupportedCheckpointLayout;
        if (c.enc_head_dim != 96 and c.enc_head_dim != 160) return error.UnsupportedEncoder;
        const d: usize = c.enc_hidden;
        const ff: usize = c.enc_ff;
        const D: usize = c.enc_head_dim;
        const C: usize = c.sub_channels;
        const K: usize = c.conv_kernel;
        const b: gpu.Binder = .{ .store = store };

        const sub: Subsample = .{
            .conv0_w = try b.f32s("encoder.pre_encode.conv.0.weight", &.{ C, 1, 3, 3 }),
            .conv0_b = try b.f32s("encoder.pre_encode.conv.0.bias", &.{C}),
            .dw2_w = try b.f32s("encoder.pre_encode.conv.2.weight", &.{ C, 1, 3, 3 }),
            .dw2_b = try b.f32s("encoder.pre_encode.conv.2.bias", &.{C}),
            .pw3 = try b.linearF32("encoder.pre_encode.conv.3", C, C, true),
            .dw5_w = try b.f32s("encoder.pre_encode.conv.5.weight", &.{ C, 1, 3, 3 }),
            .dw5_b = try b.f32s("encoder.pre_encode.conv.5.bias", &.{C}),
            .pw6 = try b.linearF32("encoder.pre_encode.conv.6", C, C, true),
            .out = try b.linearQ8("encoder.pre_encode.out", C * (c.mels / 8), d, true),
        };
        const wbuf = store.shards.items[0].buffer;
        const sub_stride_words = C * 9;
        const dw_stride_words = d * K;
        const total_conv_words = 3 * sub_stride_words + (if (K == 9) c.enc_layers * dw_stride_words else 0);
        const sub_conv_w = try ctx.alloc(total_conv_words);
        errdefer sub_conv_w.deinit();
        const conv_floats = sub_conv_w.floats();
        transposeConv3x3(wbuf, sub.conv0_w, conv_floats[0..sub_stride_words], C);
        transposeConv3x3(wbuf, sub.dw2_w, conv_floats[sub_stride_words .. 2 * sub_stride_words], C);
        transposeConv3x3(wbuf, sub.dw5_w, conv_floats[2 * sub_stride_words .. 3 * sub_stride_words], C);

        const rope_cs = try ctx.alloc(@as(usize, max_frames) * D);
        errdefer rope_cs.deinit();
        {
            const cs_floats = rope_cs.floats();
            const half_d: usize = D / 2;
            const ftheta: f64 = @floatCast(c.enc_rope_theta);
            const fdim: f64 = @floatFromInt(D);
            for (0..half_d) |i| {
                const inv = 1.0 / std.math.pow(f64, ftheta, @as(f64, @floatFromInt(2 * i)) / fdim);
                for (0..max_frames) |p_i| {
                    const angle = @as(f64, @floatFromInt(p_i)) * inv;
                    cs_floats[(p_i * half_d + i) * 2] = @floatCast(@cos(angle));
                    cs_floats[(p_i * half_d + i) * 2 + 1] = @floatCast(@sin(angle));
                }
            }
        }

        var e: Encoder = .{
            .gpa = gpa,
            .ctx = ctx,
            .c = c,
            .wbuf = wbuf,
            .sub_conv_w = sub_conv_w,
            .rope_cs = rope_cs,
            .sub_conv0_t_off = 0,
            .sub_dw2_t_off = @intCast(sub_stride_words * 4),
            .sub_dw5_t_off = @intCast(2 * sub_stride_words * 4),
            .layers = try gpa.alloc(Layer, c.enc_layers),
            .final_norm = try b.f32s("encoder.final_norm.weight", &.{d}),
            .sub = sub,
        };
        errdefer gpa.free(e.layers);

        var buf: [160]u8 = undefined;
        for (e.layers, 0..) |*l, i| {
            const p = try std.fmt.bufPrint(&buf, "encoder.layers.{d}", .{i});
            var name_buf: [192]u8 = undefined;
            const dw_w_off = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.conv.depthwise_conv.weight", .{p}), &.{ d, K });
            const dw_t_word_off = 3 * sub_stride_words + i * dw_stride_words;
            if (K == 9) {
                transposeConvK(wbuf, dw_w_off, conv_floats[dw_t_word_off..][0..dw_stride_words], d, K);
            }
            l.* = .{
                .norm_ff1 = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.norm_feed_forward1.weight", .{p}), &.{d}),
                .ff1_gate = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward1.gate_proj", .{p}), d, ff, true),
                .ff1_up = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward1.up_proj", .{p}), d, ff, true),
                .ff1_down = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward1.down_proj", .{p}), ff, d, true),
                .norm_attn = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.norm_self_att.weight", .{p}), &.{d}),
                .q = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.linear_q", .{p}), d, d, false),
                .k = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.linear_k", .{p}), d, d, false),
                .v = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.linear_v", .{p}), d, d, false),
                .q_norm = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.q_norm.weight", .{p}), &.{D}),
                .k_norm = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.k_norm.weight", .{p}), &.{D}),
                .out = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.self_attn.linear_out", .{p}), d, d, true),
                .norm_conv = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.norm_conv.weight", .{p}), &.{d}),
                .pw1 = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.conv.pointwise_conv1", .{p}), d, 2 * d, true),
                .dw_w = dw_w_off,
                .dw_t_off = @intCast(dw_t_word_off * 4),
                .dw_b = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.conv.depthwise_conv.bias", .{p}), &.{d}),
                .pw2 = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.conv.pointwise_conv2", .{p}), d, d, true),
                .norm_ff2 = try b.f32s(try std.fmt.bufPrint(&name_buf, "{s}.norm_feed_forward2.weight", .{p}), &.{d}),
                .ff2_gate = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward2.gate_proj", .{p}), d, ff, true),
                .ff2_up = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward2.up_proj", .{p}), d, ff, true),
                .ff2_down = try b.linearQ8(try std.fmt.bufPrint(&name_buf, "{s}.feed_forward2.down_proj", .{p}), ff, d, true),
            };
        }
        if (gpu.mppMode(ctx) > 0 and d % 32 == 0 and ff % 32 == 0) {
            var fp16_off: u64 = 0;
            for (e.layers) |*l| {
                l.fp16_ff1_gu = takeByteAligned(&fp16_off, @as(u64, 2) * ff * d * 2);
                l.fp16_ff1_down = takeByteAligned(&fp16_off, @as(u64, d) * ff * 2);
                l.fp16_qkv = takeByteAligned(&fp16_off, @as(u64, 3) * d * d * 2);
                l.fp16_out = takeByteAligned(&fp16_off, @as(u64, d) * d * 2);
                l.fp16_pw1 = takeByteAligned(&fp16_off, @as(u64, 2) * d * d * 2);
                l.fp16_pw2 = takeByteAligned(&fp16_off, @as(u64, d) * d * 2);
                l.fp16_ff2_gu = takeByteAligned(&fp16_off, @as(u64, 2) * ff * d * 2);
                l.fp16_ff2_down = takeByteAligned(&fp16_off, @as(u64, d) * ff * 2);
            }
            const mpp_raw = if (std.c.getenv("NANO_COHERE_MPP")) |r| std.mem.span(r) else "";
            const force_mpp = std.mem.eql(u8, mpp_raw, "1");
            const need_bytes = if (builtin.os.tag == .ios)
                fp16_off + @as(u64, store.bytes) + (@as(u64, 1) << 30)
            else
                fp16_off * 2 + @as(u64, store.bytes) + (@as(u64, 1) << 30);
            if (force_mpp or ctx.availableMemoryBytes() >= need_bytes) {
                const fb = try ctx.allocPrivate(@as(usize, @intCast(fp16_off)) / 4);
                errdefer fb.deinit();
                for (e.layers) |*l| {
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff1_gate, l.fp16_ff1_gu);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff1_up, l.fp16_ff1_gu + @as(u64, ff) * d * 2);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff1_down, l.fp16_ff1_down);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.q, l.fp16_qkv);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.k, l.fp16_qkv + @as(u64, d) * d * 2);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.v, l.fp16_qkv + @as(u64, 2) * d * d * 2);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.out, l.fp16_out);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.pw1, l.fp16_pw1);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.pw2, l.fp16_pw2);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff2_gate, l.fp16_ff2_gu);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff2_up, l.fp16_ff2_gu + @as(u64, ff) * d * 2);
                    try unpackQ8ToFp16(ctx, wbuf, fb, l.ff2_down, l.fp16_ff2_down);
                }
                e.fp16_buf = fb;
                if (gpu.canAsync(ctx)) {
                    try gpu.commitAsync(ctx);
                } else {
                    try ctx.finish();
                }
            }
        }
        return e;
    }

    pub fn deinit(e: *Encoder) void {
        if (e.fp16_buf) |b| {
            if (gpu.canAsync(e.ctx)) gpu.drainAsync(e.ctx, 0) catch {};
            b.deinit();
        }
        e.rope_cs.deinit();
        e.sub_conv_w.deinit();
        e.gpa.free(e.layers);
    }

    pub const ArenaLayout = struct {
        X: usize,
        Hn: usize,
        MID: usize,
        Q: usize,
        Kk: usize,
        Vv: usize,
        MIX: usize,
        CO: usize,
        MEL: usize,
        STATS: usize,
        A0: usize,
        A1: usize,
        A2: usize,
        A3: usize,
        A4: usize,
        FLAT: usize,
        AUDIO: usize,
        total_words: usize,
        rows: u32,
        t0: u32,
        f0: u32,
        t1: u32,
        f1: u32,
        t2: u32,
        f2: u32,
        f3: u32,
        px1: u32,
        px2: u32,
        px3: u32,
    };

    pub fn layout(c: *const Config, frames: usize, pcm_len: usize) ArenaLayout {
        const T = reference.encodedFrames(frames);
        const rows: u32 = @intCast(T);
        const Tp = pad(rows);
        const t0: u32 = @intCast(frames);
        const f0: u32 = c.mels;
        const t1: u32 = @intCast(reference.halved(frames));
        const f1: u32 = @intCast(reference.halved(f0));
        const t2: u32 = @intCast(reference.halved(t1));
        const f2: u32 = @intCast(reference.halved(f1));
        const f3: u32 = @intCast(reference.halved(f2));
        const px1 = t1 * f1;
        const px2 = t2 * f2;
        const px3 = rows * f3;
        const d: u32 = c.enc_hidden;
        const ff: u32 = c.enc_ff;
        const C: u32 = c.sub_channels;

        var at: usize = 0;
        const X = take(&at, Tp * d);
        const Hn = take(&at, Tp * d);
        const MID = take(&at, Tp * ff);
        const Q = take(&at, Tp * d);
        const Kk = take(&at, Tp * d);
        const Vv = take(&at, Tp * d);
        const MIX = take(&at, Tp * d);
        const CO = take(&at, Tp * d);
        const MEL = take(&at, pad4(@as(usize, t0) * f0));
        const STATS = take(&at, pad4(@as(usize, f0) * 2));
        const A0 = take(&at, pad4((@as(usize, px1) * C + 1) / 2));
        const A1 = take(&at, pad4((@as(usize, pad(px2)) * C + 1) / 2));
        const A2 = take(&at, pad4((@as(usize, pad(px2)) * C + 1) / 2));
        const A3 = take(&at, pad4((@as(usize, pad(px3)) * C + 1) / 2));
        const A4 = take(&at, pad4((@as(usize, pad(px3)) * C + 1) / 2));
        const FLAT = take(&at, pad4((@as(usize, Tp) * C * f3 + 1) / 2));
        const AUDIO = take(&at, pcm_len);

        return .{
            .X = X,
            .Hn = Hn,
            .MID = MID,
            .Q = Q,
            .Kk = Kk,
            .Vv = Vv,
            .MIX = MIX,
            .CO = CO,
            .MEL = MEL,
            .STATS = STATS,
            .A0 = A0,
            .A1 = A1,
            .A2 = A2,
            .A3 = A3,
            .A4 = A4,
            .FLAT = FLAT,
            .AUDIO = AUDIO,
            .total_words = at,
            .rows = rows,
            .t0 = t0,
            .f0 = f0,
            .t1 = t1,
            .f1 = f1,
            .t2 = t2,
            .f2 = f2,
            .f3 = f3,
            .px1 = px1,
            .px2 = px2,
            .px3 = px3,
        };
    }

    pub fn requiredWords(c: *const Config, frames: usize) usize {
        return layout(c, frames, 0).total_words;
    }

    pub fn requiredWordsWithAudio(c: *const Config, frames: usize, pcm_len: usize) usize {
        return layout(c, frames, pcm_len).total_words;
    }

    const TailRange = struct { start: usize, words: usize };

    fn paddingTails(c: *const Config, lay: ArenaLayout, frames: usize) [11]TailRange {
        const T = reference.encodedFrames(frames);
        const Tp = pad(lay.rows);
        const d: usize = c.enc_hidden;
        const ff: usize = c.enc_ff;
        const C: usize = c.sub_channels;
        const half_enc = (T > 8 and d % 32 == 0 and ff % 32 == 0);
        const f_start = if (half_enc) (T * ff) / 2 else T * ff;
        const f_words = (if (half_enc) (Tp * ff + 1) / 2 else Tp * ff) - f_start;
        const d_start = if (half_enc) (T * d) / 2 else T * d;
        const d_words = (if (half_enc) (Tp * d + 1) / 2 else Tp * d) - d_start;
        return .{
            .{ .start = lay.A1 + (@as(usize, lay.px2) * C) / 2, .words = (@as(usize, pad(lay.px2) - lay.px2) * C) / 2 },
            .{ .start = lay.A3 + (@as(usize, lay.px3) * C) / 2, .words = (@as(usize, pad(lay.px3) - lay.px3) * C) / 2 },
            .{ .start = lay.FLAT + (T * C * lay.f3) / 2, .words = ((Tp - T) * C * lay.f3) / 2 },
            .{ .start = lay.MID + f_start, .words = f_words },
            .{ .start = lay.X + T * d, .words = (Tp - T) * d },
            .{ .start = lay.Hn + d_start, .words = d_words },
            .{ .start = lay.Q + d_start, .words = d_words },
            .{ .start = lay.Kk + d_start, .words = d_words },
            .{ .start = lay.Vv + d_start, .words = d_words },
            .{ .start = lay.MIX + d_start, .words = d_words },
            .{ .start = lay.CO + d_start, .words = d_words },
        };
    }

    /// Zeroes tile padding regions and optionally copies `pcm` into `lay.AUDIO`.
    /// Must be called before queuing any GPU work on `arena`.
    pub fn prepareArenaAndAudio(c: *const Config, arena: metal.Buffer, frames: usize, pcm: []const f32) ArenaLayout {
        const lay = layout(c, frames, pcm.len);
        const mem = arena.floats();
        if (pcm.len > 0) @memcpy(mem[lay.AUDIO..][0..pcm.len], pcm);
        for (paddingTails(c, lay, frames)) |r| {
            if (r.words > 0) @memset(mem[r.start..][0..r.words], 0);
        }
        return lay;
    }

    /// Zeroes tile padding regions in a private GPU `arena` via one batched `co_zero_tails` dispatch.
    pub fn preparePrivateArena(e: *const Encoder, arena: metal.Buffer, frames: usize) !ArenaLayout {
        const lay = layout(e.c, frames, 0);
        var packed_ranges: [11]u64 = @splat(0);
        var count: usize = 0;
        var max_words: usize = 0;
        for (paddingTails(e.c, lay, frames)) |r| {
            if (r.words == 0) continue;
            packed_ranges[count] = @as(u64, @intCast(r.start)) | (@as(u64, @intCast(r.words)) << 32);
            max_words = @max(max_words, r.words);
            count += 1;
        }
        if (count > 0) {
            const tgs_per: usize = (max_words + 1023) / 1024;
            try gpu.dispatch(e.ctx, "co_zero_tails", &.{arena}, &.{
                .w = packed_ranges[0],
                .s = packed_ranges[1],
                .b = packed_ranges[2],
                .bias = packed_ranges[3],
                .w2 = packed_ranges[4],
                .s2 = packed_ranges[5],
                .b2 = packed_ranges[6],
                .bias2 = packed_ranges[7],
                .w3 = packed_ranges[8],
                .s3 = packed_ranges[9],
                .b3 = packed_ranges[10],
                .rows = @intCast(count),
                .m = @intCast(tgs_per),
            }, count * tgs_per * 256, 256);
        }
        return lay;
    }

    /// Where the encoder copies what the word-timestamp heads read, in a host-visible buffer:
    /// the outputs of two blocks (before the final norm) and the log-mel input. Word offsets.
    pub const Taps = struct {
        buf: metal.Buffer,
        /// Encoder blocks whose outputs ([T][d] float32) are copied to `block_off`.
        layers: [2]u32,
        block_off: [2]usize,
        /// [frames][mels] float32 log-mel as the encoder read it: raw when the encoder
        /// normalizes it inline (`mel_norm`), then with (mean, 1/std) per bin at `stats_off`.
        mel_off: usize,
        stats_off: usize,

        /// Floats `buf` needs for a chunk of `frames` spectrogram frames, laid out from 0.
        pub fn words(c: *const Config, frames: usize) usize {
            const T = reference.encodedFrames(frames);
            return 2 * T * c.enc_hidden + pad4(frames * c.mels) + 2 * c.mels;
        }

        pub fn init(buf: metal.Buffer, c: *const Config, layers: [2]u32, frames: usize) Taps {
            const T = reference.encodedFrames(frames);
            const block = T * c.enc_hidden;
            return .{
                .buf = buf,
                .layers = layers,
                .block_off = .{ 0, block },
                .mel_off = 2 * block,
                .stats_off = 2 * block + pad4(frames * c.mels),
            };
        }
    };

    /// Runs encoder on `arena` leaving `enc_out` [T, d] at word offset 0.
    /// Does NOT call `ctx.finish()` unless `sync` is true.
    pub fn encodeIntoArena(e: *const Encoder, arena: metal.Buffer, mel: []const f32, frames: usize, sync: bool, taps: ?*const Taps) !usize {
        const T = reference.encodedFrames(frames);
        if (frames < 2 or T > max_frames) return error.UtteranceTooLong;
        const lay = prepareArenaAndAudio(e.c, arena, frames, &.{});
        @memcpy(arena.floats()[lay.MEL..][0 .. frames * lay.f0], mel[0 .. frames * lay.f0]);
        return e.encodeFromArena(arena, lay, false, sync, taps);
    }

    fn copyWords(e: *const Encoder, src: metal.Buffer, src_word: usize, dst: metal.Buffer, dst_word: usize, count: usize) !void {
        if (count == 0) return;
        const nbytes = count * 4;
        const aligned = (src_word | dst_word | count) & 3 == 0;
        try gpu.dispatch(e.ctx, "co_copy_bytes", &.{ src, dst }, &.{
            .w = src_word * 4,
            .w2 = dst_word * 4,
            .n = @intCast(nbytes),
        }, if (aligned) nbytes >> 4 else nbytes >> 1, 256);
    }

    /// Runs encoder directly from `lay.MEL` (and `lay.STATS` when `mel_norm` is true).
    /// With `taps`, also copies the outputs of `taps.layers` and the mel input to `taps.buf`
    /// (in the same command stream; read them after the next sync).
    /// Does NOT call `ctx.finish()` unless `sync` is true.
    pub fn encodeFromArena(e: *const Encoder, arena: metal.Buffer, lay: ArenaLayout, mel_norm: bool, sync: bool, taps: ?*const Taps) !usize {
        const T = reference.encodedFrames(lay.t0);
        if (lay.t0 < 2 or T > max_frames) return error.UtteranceTooLong;
        const c = e.c;
        const d: u32 = c.enc_hidden;
        const H: u32 = c.enc_heads;
        const D: u32 = c.enc_head_dim;
        const C: u32 = c.sub_channels;
        const rows = lay.rows;

        const s: Schedule = .{ .e = e, .arena = arena, .rows = rows };
        const u = &e.sub;
        const conv0_ftiles = (lay.f1 + 3) / 4;
        const use_half_sub = (C % 64 == 0 and lay.f3 * C % 32 == 0 and rows > 8);
        if (use_half_sub) {
            try gpu.dispatch(e.ctx, "co_sub_conv0_half", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_conv0_t_off,
                .bias = u.conv0_b,
                .rows = lay.t1,
                .n = lay.f1,
                .m = C,
                .x = @intCast(lay.MEL),
                .z = @intCast(lay.STATS),
                .zs = lay.t0,
                .vs = lay.f0,
                .y = @intCast(lay.A0),
                .flags = if (mel_norm) gpu.flag_mel_norm else 0,
            }, @as(usize, lay.t1) * conv0_ftiles * 256, 256);

            const dw2_ftiles = (lay.f2 + 3) / 4;
            try gpu.dispatch(e.ctx, "co_sub_dw_half", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_dw2_t_off,
                .bias = u.dw2_b,
                .rows = lay.t2,
                .n = lay.f2,
                .m = C,
                .x = @intCast(lay.A0),
                .zs = lay.t1,
                .vs = lay.f1,
                .y = @intCast(lay.A1),
            }, @as(usize, lay.t2) * dw2_ftiles * 256, 256);

            try s.linearF32Half(u.pw3, lay.A1, lay.A2, lay.px2, gpu.flag_silu, 0);

            const dw5_ftiles = (lay.f3 + 3) / 4;
            try gpu.dispatch(e.ctx, "co_sub_dw_half", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_dw5_t_off,
                .bias = u.dw5_b,
                .rows = rows,
                .n = lay.f3,
                .m = C,
                .x = @intCast(lay.A2),
                .zs = lay.t2,
                .vs = lay.f2,
                .y = @intCast(lay.A3),
            }, @as(usize, rows) * dw5_ftiles * 256, 256);

            try s.linearF32Half(u.pw6, lay.A3, lay.A4, lay.px3, gpu.flag_silu, 0);
            const flat_threads = if (lay.f3 == 16 and C == 256)
                @as(usize, rows) * 256
            else
                ((@as(usize, rows) * C * lay.f3 + 255) / 256) * 256;
            try s.launch("co_flatten_half", .{
                .rows = rows,
                .n = lay.f3,
                .m = C,
                .x = @intCast(lay.A4),
                .y = @intCast(lay.FLAT),
                .ys = C * lay.f3,
            }, flat_threads, 256);
            if (isTgMode(e.tile_mode)) {
                try s.linearQ8TgHx(u.out, lay.FLAT, lay.X, rows, 0, 0);
            } else {
                try s.linearQ8Hx(u.out, lay.FLAT, lay.X, rows, 0, 0);
            }
        } else {
            try gpu.dispatch(e.ctx, "co_sub_conv0", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_conv0_t_off,
                .bias = u.conv0_b,
                .rows = lay.t1,
                .n = lay.f1,
                .m = C,
                .x = @intCast(lay.MEL),
                .z = @intCast(lay.STATS),
                .zs = lay.t0,
                .vs = lay.f0,
                .y = @intCast(lay.A0),
                .flags = if (mel_norm) gpu.flag_mel_norm else 0,
            }, @as(usize, lay.t1) * conv0_ftiles * 256, 256);

            const dw2_ftiles = (lay.f2 + 3) / 4;
            try gpu.dispatch(e.ctx, "co_sub_dw", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_dw2_t_off,
                .bias = u.dw2_b,
                .rows = lay.t2,
                .n = lay.f2,
                .m = C,
                .x = @intCast(lay.A0),
                .zs = lay.t1,
                .vs = lay.f1,
                .y = @intCast(lay.A1),
            }, @as(usize, lay.t2) * dw2_ftiles * 256, 256);

            try s.linearF32(u.pw3, lay.A1, lay.A2, lay.px2, gpu.flag_silu, 0);

            const dw5_ftiles = (lay.f3 + 3) / 4;
            try gpu.dispatch(e.ctx, "co_sub_dw", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                .w = e.sub_dw5_t_off,
                .bias = u.dw5_b,
                .rows = rows,
                .n = lay.f3,
                .m = C,
                .x = @intCast(lay.A2),
                .zs = lay.t2,
                .vs = lay.f2,
                .y = @intCast(lay.A3),
            }, @as(usize, rows) * dw5_ftiles * 256, 256);

            try s.linearF32(u.pw6, lay.A3, lay.A4, lay.px3, gpu.flag_silu, 0);
            try s.launch("co_flatten", .{
                .rows = rows,
                .n = lay.f3,
                .m = C,
                .x = @intCast(lay.A4),
                .y = @intCast(lay.FLAT),
                .ys = C * lay.f3,
            }, @as(usize, rows) * C * lay.f3, 64);
            try s.linearQ8(u.out, lay.FLAT, lay.X, rows, 0, 0);
        }

        if (taps) |tp| {
            try e.copyWords(arena, lay.MEL, tp.buf, tp.mel_off, @as(usize, lay.t0) * lay.f0);
            if (mel_norm) try e.copyWords(arena, lay.STATS, tp.buf, tp.stats_off, 2 * @as(usize, lay.f0));
        }

        const X = lay.X;
        const Hn = lay.Hn;
        const MID = lay.MID;
        const Q = lay.Q;
        const Kk = lay.Kk;
        const Vv = lay.Vv;
        const MIX = lay.MIX;
        const CO = lay.CO;

        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const fa_groups: usize = @as(usize, H) * ((T + 31) / 32);
        const mpp_mode = gpu.mppMode(e.ctx);
        const min_mpp_rows: u32 = if (mpp_mode == 2) 200 else 9;
        const use_mpp = e.fp16_buf != null and mpp_mode > 0 and rows >= min_mpp_rows and d % 32 == 0 and c.enc_ff % 32 == 0;
        const use_tg = isTgMode(e.tile_mode) and rows > 8 and d % 64 == 0 and c.enc_ff % 64 == 0;
        const use_hx = e.tile_mode == .t16x32hx and rows > 8 and d % 32 == 0 and c.enc_ff % 32 == 0;
        const h_tiles = (2 * H + 3) / 4;
        const dw_ctiles = (d + 255) / 256;
        const mpp_cfg = pickMppConfig(rows, gpu.isApple10(e.ctx));
        const qknorm_k: [:0]const u8 = if (D == 160) "co_qknorm_rope160_half" else "co_qknorm_rope96_half";
        const fa_half_k: [:0]const u8 = if (D == 160) "co_flash_attn160_half_8k" else "co_flash_attn_half_8k";
        const fa_f32_k: [:0]const u8 = if (D == 160) "co_flash_attn160" else "co_flash_attn";

        for (e.layers, 0..) |*l, layer_index| {
            // copies the output of the previous block, before this one overwrites X
            if (taps) |tp| for (tp.layers, tp.block_off) |tap_layer, off| {
                if (layer_index > 0 and tap_layer == layer_index - 1) try e.copyWords(arena, X, tp.buf, off, @as(usize, T) * d);
            };
            if (use_mpp) {
                const fp16_b = e.fp16_buf.?;
                try s.rmsnormHalf64(l.norm_ff1, X, Hn, d);
                try s.mppSwiglu(fp16_b, l.fp16_ff1_gu, l.ff1_gate, l.ff1_up, Hn, MID, rows, mpp_cfg);
                try s.mppRes(fp16_b, l.fp16_ff1_down, l.ff1_down, MID, X, rows, 0.5, mpp_cfg);

                try s.rmsnormHalf64(l.norm_attn, X, Hn, d);
                try s.mppQkv(fp16_b, l.fp16_qkv, Hn, Q, Kk, Vv, rows, d, mpp_cfg);
                try gpu.dispatch(e.ctx, qknorm_k, &.{ e.wbuf, arena, e.rope_cs }, &.{
                    .bias = l.q_norm,
                    .w = l.k_norm,
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .heads = H,
                    .dim = D,
                    .pos = 0,
                    .eps = c.enc_rms_eps,
                }, @as(usize, rows) * h_tiles * 128, 128);
                try gpu.dispatch(e.ctx, fa_half_k, &.{arena}, &.{
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .v = @intCast(Vv),
                    .vs = d,
                    .y = @intCast(MIX),
                    .ys = d,
                    .heads = H,
                    .dim = D,
                    .scale = attn_scale,
                }, fa_groups * 128, 128);
                try s.mppRes(fp16_b, l.fp16_out, l.out, MIX, X, rows, 1.0, mpp_cfg);

                try s.rmsnormHalf64(l.norm_conv, X, Hn, d);
                try s.mppGlu(fp16_b, l.fp16_pw1, l.pw1, Hn, CO, rows, d, mpp_cfg);
                if (c.conv_kernel == 9) {
                    try gpu.dispatch(e.ctx, "co_dwconv_silu_half_t", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                        .w = l.dw_t_off,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, ((@as(usize, rows) + 3) / 4) * dw_ctiles * 256, 256);
                } else {
                    try s.launch("co_dwconv_silu_half", .{
                        .w = l.dw_w,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, @as(usize, rows) * d, 64);
                }
                try s.mppRes(fp16_b, l.fp16_pw2, l.pw2, Hn, X, rows, 1.0, mpp_cfg);

                try s.rmsnormHalf64(l.norm_ff2, X, Hn, d);
                try s.mppSwiglu(fp16_b, l.fp16_ff2_gu, l.ff2_gate, l.ff2_up, Hn, MID, rows, mpp_cfg);
                try s.mppRes(fp16_b, l.fp16_ff2_down, l.ff2_down, MID, X, rows, 0.5, mpp_cfg);
                continue;
            }
            if (use_tg) {
                try s.rmsnormHalf64(l.norm_ff1, X, Hn, d);
                try s.swigluTgHx(l.ff1_gate, l.ff1_up, Hn, MID, rows);
                try s.linearQ8TgHx(l.ff1_down, MID, X, rows, gpu.flag_add, 0.5);

                try s.rmsnormHalf64(l.norm_attn, X, Hn, d);
                try s.qkvTgHx(l.q, l.k, l.v, Hn, Q, Kk, Vv, rows);
                try gpu.dispatch(e.ctx, qknorm_k, &.{ e.wbuf, arena, e.rope_cs }, &.{
                    .bias = l.q_norm,
                    .w = l.k_norm,
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .heads = H,
                    .dim = D,
                    .pos = 0,
                    .eps = c.enc_rms_eps,
                }, @as(usize, rows) * h_tiles * 128, 128);
                try gpu.dispatch(e.ctx, fa_half_k, &.{arena}, &.{
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .v = @intCast(Vv),
                    .vs = d,
                    .y = @intCast(MIX),
                    .ys = d,
                    .heads = H,
                    .dim = D,
                    .scale = attn_scale,
                }, fa_groups * 128, 128);
                try s.linearQ8TgHx(l.out, MIX, X, rows, gpu.flag_add, 1.0);

                try s.rmsnormHalf64(l.norm_conv, X, Hn, d);
                try s.pw1GluTgHx(l.pw1, Hn, CO, rows, d);
                if (c.conv_kernel == 9) {
                    try gpu.dispatch(e.ctx, "co_dwconv_silu_half_t", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                        .w = l.dw_t_off,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, ((@as(usize, rows) + 3) / 4) * dw_ctiles * 256, 256);
                } else {
                    try s.launch("co_dwconv_silu_half", .{
                        .w = l.dw_w,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, @as(usize, rows) * d, 64);
                }
                try s.linearQ8TgHx(l.pw2, Hn, X, rows, gpu.flag_add, 1.0);

                try s.rmsnormHalf64(l.norm_ff2, X, Hn, d);
                try s.swigluTgHx(l.ff2_gate, l.ff2_up, Hn, MID, rows);
                try s.linearQ8TgHx(l.ff2_down, MID, X, rows, gpu.flag_add, 0.5);
                continue;
            }
            if (use_hx) {
                try s.rmsnormHalf64(l.norm_ff1, X, Hn, d);
                try s.swigluHx(l.ff1_gate, l.ff1_up, Hn, MID, rows);
                try s.linearQ8Hx(l.ff1_down, MID, X, rows, gpu.flag_add, 0.5);

                try s.rmsnormHalf64(l.norm_attn, X, Hn, d);
                try s.qkvHx(l.q, l.k, l.v, Hn, Q, Kk, Vv, rows);
                try gpu.dispatch(e.ctx, qknorm_k, &.{ e.wbuf, arena, e.rope_cs }, &.{
                    .bias = l.q_norm,
                    .w = l.k_norm,
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .heads = H,
                    .dim = D,
                    .pos = 0,
                    .eps = c.enc_rms_eps,
                }, @as(usize, rows) * h_tiles * 128, 128);
                try gpu.dispatch(e.ctx, fa_half_k, &.{arena}, &.{
                    .rows = rows,
                    .x = @intCast(Q),
                    .xs = d,
                    .z = @intCast(Kk),
                    .zs = d,
                    .v = @intCast(Vv),
                    .vs = d,
                    .y = @intCast(MIX),
                    .ys = d,
                    .heads = H,
                    .dim = D,
                    .scale = attn_scale,
                }, fa_groups * 128, 128);
                try s.linearQ8Hx(l.out, MIX, X, rows, gpu.flag_add, 1.0);

                try s.rmsnormHalf64(l.norm_conv, X, Hn, d);
                try s.pw1GluHx(l.pw1, Hn, CO, rows, d);
                if (c.conv_kernel == 9) {
                    try gpu.dispatch(e.ctx, "co_dwconv_silu_half_t", &.{ e.sub_conv_w, e.wbuf, arena }, &.{
                        .w = l.dw_t_off,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, ((@as(usize, rows) + 3) / 4) * dw_ctiles * 256, 256);
                } else {
                    try s.launch("co_dwconv_silu_half", .{
                        .w = l.dw_w,
                        .bias = l.dw_b,
                        .rows = rows,
                        .x = @intCast(CO),
                        .xs = d,
                        .y = @intCast(Hn),
                        .ys = d,
                        .n = d,
                        .m = c.conv_kernel,
                    }, @as(usize, rows) * d, 64);
                }
                try s.linearQ8Hx(l.pw2, Hn, X, rows, gpu.flag_add, 1.0);

                try s.rmsnormHalf64(l.norm_ff2, X, Hn, d);
                try s.swigluHx(l.ff2_gate, l.ff2_up, Hn, MID, rows);
                try s.linearQ8Hx(l.ff2_down, MID, X, rows, gpu.flag_add, 0.5);
                continue;
            }
            // FFN 1
            try s.rmsnorm(l.norm_ff1, X, Hn, d);
            try s.swiglu(l.ff1_gate, l.ff1_up, Hn, MID, rows);
            try s.linearQ8(l.ff1_down, MID, X, rows, gpu.flag_add, 0.5);

            // Bidirectional Self-Attention with QK-norm + half-split RoPE
            try s.rmsnorm(l.norm_attn, X, Hn, d);
            try s.linearQ8(l.q, Hn, Q, rows, 0, 0);
            try s.linearQ8(l.k, Hn, Kk, rows, 0, 0);
            try s.linearQ8(l.v, Hn, Vv, rows, 0, 0);
            try s.launch("co_qknorm_rope", .{
                .bias = l.q_norm,
                .w = l.k_norm,
                .rows = rows,
                .x = @intCast(Q),
                .xs = d,
                .z = @intCast(Kk),
                .zs = d,
                .heads = H,
                .dim = D,
                .pos = 0,
                .eps = c.enc_rms_eps,
                .theta = c.enc_rope_theta,
            }, @as(usize, rows) * H * 2 * 32, 32);
            try gpu.dispatch(e.ctx, fa_f32_k, &.{arena}, &.{
                .rows = rows,
                .x = @intCast(Q),
                .xs = d,
                .z = @intCast(Kk),
                .zs = d,
                .v = @intCast(Vv),
                .vs = d,
                .y = @intCast(MIX),
                .ys = d,
                .heads = H,
                .dim = D,
                .scale = attn_scale,
            }, fa_groups * 128, 128);
            try s.linearQ8(l.out, MIX, X, rows, gpu.flag_add, 1.0);

            // Conformer Conv Module: fused pw1 + GLU -> dwconv9 + silu -> pw2 + residual
            try s.rmsnorm(l.norm_conv, X, Hn, d);
            try s.pw1Glu(l.pw1, Hn, CO, rows, d);
            try s.launch("co_dwconv_silu", .{
                .w = l.dw_w,
                .bias = l.dw_b,
                .rows = rows,
                .x = @intCast(CO),
                .xs = d,
                .y = @intCast(Hn),
                .ys = d,
                .n = d,
                .m = c.conv_kernel,
            }, @as(usize, rows) * d, 64);
            try s.linearQ8(l.pw2, Hn, X, rows, gpu.flag_add, 1.0);

            // FFN 2
            try s.rmsnorm(l.norm_ff2, X, Hn, d);
            try s.swiglu(l.ff2_gate, l.ff2_up, Hn, MID, rows);
            try s.linearQ8(l.ff2_down, MID, X, rows, gpu.flag_add, 0.5);
        }
        if (taps) |tp| for (tp.layers, tp.block_off) |tap_layer, off| {
            if (tap_layer + 1 == e.layers.len) try e.copyWords(arena, X, tp.buf, off, @as(usize, T) * d);
        };
        if (d % 64 == 0) {
            try s.launch("co_rmsnorm_dual_64", .{
                .bias = e.final_norm,
                .rows = rows,
                .x = @intCast(X),
                .xs = d,
                .y = @intCast(X),
                .y2 = @intCast(Hn),
                .ys = d,
                .n = d,
                .eps = c.enc_rms_eps,
            }, @as(usize, rows) * 64, 64);
        } else {
            try s.rmsnorm(e.final_norm, X, X, d);
        }
        if (sync) try e.ctx.finish();
        return T;
    }
};

fn pad(rows: u32) u32 {
    return (rows + gpu.tile_rows - 1) / gpu.tile_rows * gpu.tile_rows;
}

fn pad4(words: usize) usize {
    return (words + 3) & ~@as(usize, 3);
}

fn isTgMode(mode: gpu.TileMode) bool {
    return switch (mode) {
        .t_tg_auto, .t_xs_16x32, .t_hx_8x32 => true,
        else => false,
    };
}

fn take(at: *usize, words: usize) usize {
    const start = at.*;
    at.* += words;
    return start;
}

const Schedule = struct {
    e: *const Encoder,
    arena: metal.Buffer,
    rows: u32,

    fn launchMpp(s: Schedule, fp16_b: metal.Buffer, kernel: [:0]const u8, p: gpu.Params, threads: usize, group: usize) !void {
        try gpu.dispatch(s.e.ctx, kernel, &.{ fp16_b, s.arena, s.e.wbuf }, &p, threads, group);
    }

    fn mppRes(s: Schedule, fp16_b: metal.Buffer, w_off: u64, l: gpu.Lin, x: usize, y: usize, rows: u32, scale: f32, cfg: MppConfig) !void {
        const tiles = gpu.mppTiles(rows, l.m, cfg.tm, cfg.tn);
        try s.launchMpp(fp16_b, cfg.res_k, .{
            .w = w_off,
            .bias = l.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = l.n,
            .y = @intCast(y),
            .ys = l.m,
            .n = l.n,
            .m = l.m,
            .flags = if (l.biased) gpu.flag_bias else 0,
            .scale = scale,
        }, tiles * cfg.tpg, cfg.tpg);
    }

    fn mppSwiglu(s: Schedule, fp16_b: metal.Buffer, w_off: u64, gate: gpu.Lin, up: gpu.Lin, x: usize, y: usize, rows: u32, cfg: MppConfig) !void {
        const tiles = gpu.mppTiles(rows, gate.m, cfg.tm, cfg.tn);
        try s.launchMpp(fp16_b, cfg.swiglu_k, .{
            .w = w_off,
            .bias = gate.bias,
            .bias2 = up.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = gate.n,
            .y = @intCast(y),
            .ys = gate.m,
            .n = gate.n,
            .m = gate.m,
            .flags = if (gate.biased) gpu.flag_bias else 0,
        }, tiles * cfg.tpg, cfg.tpg);
    }

    fn mppGlu(s: Schedule, fp16_b: metal.Buffer, w_off: u64, pw1: gpu.Lin, x: usize, y: usize, rows: u32, d: u32, cfg: MppConfig) !void {
        const tiles = gpu.mppTiles(rows, d, cfg.tm, cfg.tn);
        try s.launchMpp(fp16_b, cfg.glu_k, .{
            .w = w_off,
            .bias = pw1.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = pw1.n,
            .y = @intCast(y),
            .ys = d,
            .n = pw1.n,
            .m = d,
            .flags = if (pw1.biased) gpu.flag_bias else 0,
        }, tiles * cfg.tpg, cfg.tpg);
    }

    fn mppQkv(s: Schedule, fp16_b: metal.Buffer, w_off: u64, x: usize, yq: usize, yk: usize, yv: usize, rows: u32, d: u32, cfg: MppConfig) !void {
        const tiles = 3 * gpu.mppTiles(rows, d, cfg.tm, cfg.tn);
        try s.launchMpp(fp16_b, cfg.qkv_k, .{
            .w = w_off,
            .rows = rows,
            .x = @intCast(x),
            .xs = d,
            .y = @intCast(yq),
            .y2 = @intCast(yk),
            .y3 = @intCast(yv),
            .ys = d,
            .n = d,
            .m = d,
        }, tiles * cfg.tpg, cfg.tpg);
    }

    fn launch(s: Schedule, kernel: [:0]const u8, p: gpu.Params, threads: usize, group: usize) !void {
        try gpu.dispatch(s.e.ctx, kernel, &.{ s.e.wbuf, s.arena }, &p, threads, group);
    }

    fn rmsnorm(s: Schedule, weight: u64, x: usize, y: usize, d: u32) !void {
        try s.launch("co_rmsnorm", .{
            .bias = weight,
            .rows = s.rows,
            .x = @intCast(x),
            .xs = d,
            .y = @intCast(y),
            .ys = d,
            .n = d,
            .eps = s.e.c.enc_rms_eps,
        }, @as(usize, s.rows) * 32, 32);
    }

    fn linearF32(s: Schedule, l: gpu.Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const tiles = @as(usize, pad(rows) / gpu.tile_rows) * (l.m / gpu.tile_outputs);
        try s.launch("co_linear_f32", .{
            .w = l.w,
            .bias = l.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = l.n,
            .y = @intCast(y),
            .ys = l.m,
            .n = l.n,
            .m = l.m,
            .flags = flags | (if (l.biased) gpu.flag_bias else 0),
            .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn linearQ8(s: Schedule, l: gpu.Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const mode: gpu.TileMode = if (rows <= 8) .t8x32 else s.e.tile_mode;
        const can_h32 = l.m % 32 == 0 and l.n % 32 == 0 and (l.group_size == 32 or l.group_size == 64);
        const kernel: [:0]const u8 = switch (mode) {
            .t8x32 => "co_linear_q8_8x32",
            .t16x32 => "co_linear_q8_16x32",
            .t16x32h, .t16x32hx, .t_tg_auto, .t_xs_16x32, .t_hx_8x32 => "co_linear_q8_half_16x32",
            .t32x32 => "co_linear_q8",
            .t32x64 => if (l.m % 64 == 0) "co_linear_q8_32x64" else "co_linear_q8",
            .t32x64h => if (can_h32) "co_linear_q8_half_32x32" else "co_linear_q8_16x32",
        };
        const tiles = switch (mode) {
            .t8x32 => gpu.q8Tiles8x32(rows, l.m),
            .t16x32, .t16x32h, .t16x32hx, .t_tg_auto, .t_xs_16x32, .t_hx_8x32 => gpu.q8Tiles16x32(rows, l.m),
            .t32x32 => gpu.q8Tiles32x32(rows, l.m),
            .t32x64 => if (l.m % 64 == 0) gpu.q8Tiles32x64(rows, l.m) else gpu.q8Tiles32x32(rows, l.m),
            .t32x64h => if (can_h32) gpu.q8Tiles32x32(rows, l.m) else gpu.q8Tiles16x32(rows, l.m),
        };
        try s.launch(kernel, .{
            .w = l.w, .s = l.s, .b = l.b, .bias = l.bias, .rows = rows,
            .x = @intCast(x), .xs = l.n, .y = @intCast(y), .ys = l.m, .n = l.n, .m = l.m,
            .group_size = l.group_size, .flags = flags | (if (l.biased) gpu.flag_bias else 0), .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn rmsnormHalf64(s: Schedule, weight: u64, x: usize, y: usize, d: u32) !void {
        try s.launch("co_rmsnorm_half_64", .{
            .bias = weight,
            .rows = s.rows,
            .x = @intCast(x),
            .xs = d,
            .y = @intCast(y),
            .ys = d,
            .n = d,
            .eps = s.e.c.enc_rms_eps,
        }, @as(usize, s.rows) * 64, 64);
    }

    fn linearF32Half(s: Schedule, l: gpu.Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const tiles = gpu.q8Tiles32x64(rows, l.m);
        try s.launch("co_linear_f32_half", .{
            .w = l.w,
            .bias = l.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = l.n,
            .y = @intCast(y),
            .ys = l.m,
            .n = l.n,
            .m = l.m,
            .flags = flags | (if (l.biased) gpu.flag_bias else 0),
            .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn useBk64(n: u32, group_size: u32) bool {
        return group_size == 64 and (n & 63) == 0;
    }

    fn linearQ8TgHx(s: Schedule, l: gpu.Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const use_xs = s.e.tile_mode == .t_xs_16x32 or (s.e.tile_mode == .t_tg_auto and rows > 128);
        const use_8x32 = !use_xs and (s.e.tile_mode == .t_hx_8x32 or l.n >= 2048);
        const kernel: [:0]const u8 = if (use_xs)
            (if (useBk64(l.n, l.group_size)) "co_linear_q8_xs_16x32_64" else "co_linear_q8_xs_16x32_32")
        else if (use_8x32)
            "co_linear_q8_hx_8x32"
        else
            "co_linear_q8_hx_16x32";
        const tiles = if (use_8x32) gpu.q8Tiles8x32(rows, l.m) else gpu.q8Tiles16x32(rows, l.m);
        try s.launch(kernel, .{
            .w = l.w, .s = l.s, .b = l.b, .bias = l.bias, .rows = rows,
            .x = @intCast(x), .xs = l.n, .y = @intCast(y), .ys = l.m, .n = l.n, .m = l.m,
            .group_size = l.group_size, .flags = flags | (if (l.biased) gpu.flag_bias else 0), .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn qkvTgHx(s: Schedule, q: gpu.Lin, k: gpu.Lin, v: gpu.Lin, x: usize, yq: usize, yk: usize, yv: usize, rows: u32) !void {
        const flags: u32 = (if (q.biased) @as(u32, 1) else 0) |
            (if (k.biased) @as(u32, 2) else 0) |
            (if (v.biased) @as(u32, 4) else 0);
        const use_xs = s.e.tile_mode == .t_xs_16x32 or (s.e.tile_mode == .t_tg_auto and rows > 128);
        const kernel: [:0]const u8 = if (use_xs)
            (if (useBk64(q.n, q.group_size)) "co_linear_q8_xs_qkv_16x32_64" else "co_linear_q8_xs_qkv_16x32_32")
        else
            "co_linear_q8_qkv_hx_16x32";
        try s.launch(kernel, .{
            .w = q.w, .s = q.s, .b = q.b, .bias = q.bias,
            .w2 = k.w, .s2 = k.s, .b2 = k.b, .bias2 = k.bias,
            .w3 = v.w, .s3 = v.s, .b3 = v.b, .bias3 = v.bias,
            .rows = rows, .x = @intCast(x), .xs = q.n,
            .y = @intCast(yq), .y2 = @intCast(yk), .y3 = @intCast(yv),
            .ys = q.m, .n = q.n, .m = q.m,
            .group_size = q.group_size, .flags = flags,
        }, gpu.q8Tiles16x32(rows, q.m) * gpu.tile_threads, gpu.tile_threads);
    }

    fn swigluTgHx(s: Schedule, gate: gpu.Lin, up: gpu.Lin, x: usize, y: usize, rows: u32) !void {
        const use_xs = s.e.tile_mode == .t_xs_16x32;
        const kernel: [:0]const u8 = if (use_xs)
            (if (useBk64(gate.n, gate.group_size)) "co_linear_q8_xs_swiglu_16x32_64" else "co_linear_q8_xs_swiglu_16x32_32")
        else
            "co_linear_q8_swiglu_hx_8x32";
        const tiles = if (use_xs) gpu.q8Tiles16x32(rows, gate.m) else gpu.q8Tiles8x32(rows, gate.m);
        try s.launch(kernel, .{
            .w = gate.w, .s = gate.s, .b = gate.b, .bias = gate.bias,
            .w2 = up.w, .s2 = up.s, .b2 = up.b, .bias2 = up.bias,
            .rows = rows, .x = @intCast(x), .xs = gate.n, .y = @intCast(y), .ys = gate.m,
            .n = gate.n, .m = gate.m, .group_size = gate.group_size,
            .flags = if (gate.biased) gpu.flag_bias else 0,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn pw1GluTgHx(s: Schedule, pw1: gpu.Lin, x: usize, y: usize, rows: u32, d: u32) !void {
        const use_xs = s.e.tile_mode == .t_xs_16x32 or (s.e.tile_mode == .t_tg_auto and rows > 128);
        const kernel: [:0]const u8 = if (use_xs)
            (if (useBk64(pw1.n, pw1.group_size)) "co_linear_q8_xs_glu_16x32_64" else "co_linear_q8_xs_glu_16x32_32")
        else
            "co_linear_q8_glu_hx_8x32";
        const tiles = if (use_xs) gpu.q8Tiles16x32(rows, d) else gpu.q8Tiles8x32(rows, d);
        try s.launch(kernel, .{
            .w = pw1.w, .s = pw1.s, .b = pw1.b, .bias = pw1.bias,
            .rows = rows, .x = @intCast(x), .xs = pw1.n, .y = @intCast(y), .ys = d,
            .n = pw1.n, .m = d, .group_size = pw1.group_size,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn rmsnormHalf(s: Schedule, weight: u64, x: usize, y: usize, d: u32) !void {
        try s.launch("co_rmsnorm_half", .{
            .bias = weight,
            .rows = s.rows,
            .x = @intCast(x),
            .xs = d,
            .y = @intCast(y),
            .ys = d,
            .n = d,
            .eps = s.e.c.enc_rms_eps,
        }, @as(usize, s.rows) * 32, 32);
    }

    fn pickHxTile(s: Schedule, rows: u32, m: u32) Encoder.HxTile {
        _ = s;
        _ = m;
        if (rows <= 80) return .h8;
        return .h16;
    }

    fn hxTilesCount(tile: Encoder.HxTile, rows: u32, m: u32) usize {
        return switch (tile) {
            .h8 => gpu.q8Tiles8x32(rows, m),
            .h16 => gpu.q8Tiles16x32(rows, m),
        };
    }

    fn linearQ8Hx(s: Schedule, l: gpu.Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const tile = s.pickHxTile(rows, l.m);
        const kernel: [:0]const u8 = switch (tile) {
            .h8 => "co_linear_q8_hx_8x32",
            .h16 => "co_linear_q8_hx_16x32",
        };
        const tiles = hxTilesCount(tile, rows, l.m);
        try s.launch(kernel, .{
            .w = l.w, .s = l.s, .b = l.b, .bias = l.bias, .rows = rows,
            .x = @intCast(x), .xs = l.n, .y = @intCast(y), .ys = l.m, .n = l.n, .m = l.m,
            .group_size = l.group_size, .flags = flags | (if (l.biased) gpu.flag_bias else 0), .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn qkvHx(s: Schedule, q: gpu.Lin, k: gpu.Lin, v: gpu.Lin, x: usize, yq: usize, yk: usize, yv: usize, rows: u32) !void {
        const tile = s.pickHxTile(rows, q.m);
        const kernel: [:0]const u8 = switch (tile) {
            .h8 => "co_linear_q8_qkv_hx_8x32",
            .h16 => "co_linear_q8_qkv_hx_16x32",
        };
        const tiles = hxTilesCount(tile, rows, q.m);
        const flags: u32 = (if (q.biased) @as(u32, 1) else 0) |
            (if (k.biased) @as(u32, 2) else 0) |
            (if (v.biased) @as(u32, 4) else 0);
        try s.launch(kernel, .{
            .w = q.w, .s = q.s, .b = q.b, .bias = q.bias,
            .w2 = k.w, .s2 = k.s, .b2 = k.b, .bias2 = k.bias,
            .w3 = v.w, .s3 = v.s, .b3 = v.b, .bias3 = v.bias,
            .rows = rows, .x = @intCast(x), .xs = q.n,
            .y = @intCast(yq), .y2 = @intCast(yk), .y3 = @intCast(yv),
            .ys = q.m, .n = q.n, .m = q.m,
            .group_size = q.group_size, .flags = flags,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn swigluHx(s: Schedule, gate: gpu.Lin, up: gpu.Lin, x: usize, y: usize, rows: u32) !void {
        const tile = s.pickHxTile(rows, gate.m);
        const kernel: [:0]const u8 = switch (tile) {
            .h8 => "co_linear_q8_swiglu_hx_8x32",
            .h16 => "co_linear_q8_swiglu_hx_16x32",
        };
        const tiles = hxTilesCount(tile, rows, gate.m);
        try s.launch(kernel, .{
            .w = gate.w, .s = gate.s, .b = gate.b, .bias = gate.bias,
            .w2 = up.w, .s2 = up.s, .b2 = up.b, .bias2 = up.bias,
            .rows = rows, .x = @intCast(x), .xs = gate.n, .y = @intCast(y), .ys = gate.m,
            .n = gate.n, .m = gate.m, .group_size = gate.group_size,
            .flags = if (gate.biased) gpu.flag_bias else 0,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn pw1GluHx(s: Schedule, pw1: gpu.Lin, x: usize, y: usize, rows: u32, d: u32) !void {
        const tile = s.pickHxTile(rows, d);
        const kernel: [:0]const u8 = switch (tile) {
            .h8 => "co_linear_q8_glu_hx_8x32",
            .h16 => "co_linear_q8_glu_hx_16x32",
        };
        const tiles = hxTilesCount(tile, rows, d);
        try s.launch(kernel, .{
            .w = pw1.w, .s = pw1.s, .b = pw1.b, .bias = pw1.bias,
            .rows = rows, .x = @intCast(x), .xs = pw1.n, .y = @intCast(y), .ys = d,
            .n = pw1.n, .m = d, .group_size = pw1.group_size,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn swiglu(s: Schedule, gate: gpu.Lin, up: gpu.Lin, x: usize, y: usize, rows: u32) !void {
        const use_half = s.e.tile_mode == .t32x64h and rows > 8 and gate.m % 32 == 0 and gate.n % 32 == 0 and (gate.group_size == 32 or gate.group_size == 64);
        const use_wide = s.e.tile_mode == .t32x64 and rows > 8 and gate.m % 64 == 0;
        const use_16h = s.e.tile_mode == .t16x32h and rows > 8;
        const use_16 = (s.e.tile_mode == .t16x32 or (s.e.tile_mode == .t32x64h and !use_half)) and rows > 8;
        const kernel: [:0]const u8 = if (use_half)
            "co_linear_q8_swiglu_half_32x32"
        else if (use_wide)
            "co_linear_q8_swiglu_32x64"
        else if (use_16h)
            "co_linear_q8_swiglu_half_16x32"
        else if (use_16)
            "co_linear_q8_swiglu_16x32"
        else
            "co_linear_q8_swiglu";
        const tiles = if (use_half)
            gpu.q8Tiles32x32(rows, gate.m)
        else if (use_wide)
            gpu.q8Tiles32x64(rows, gate.m)
        else if (use_16 or use_16h)
            gpu.q8Tiles16x32(rows, gate.m)
        else
            gpu.q8Tiles32x32(rows, gate.m);
        try s.launch(kernel, .{
            .w = gate.w, .s = gate.s, .b = gate.b, .bias = gate.bias,
            .w2 = up.w, .s2 = up.s, .b2 = up.b, .bias2 = up.bias,
            .rows = rows, .x = @intCast(x), .xs = gate.n, .y = @intCast(y), .ys = gate.m,
            .n = gate.n, .m = gate.m, .group_size = gate.group_size,
            .flags = if (gate.biased) gpu.flag_bias else 0,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn pw1Glu(s: Schedule, pw1: gpu.Lin, x: usize, y: usize, rows: u32, d: u32) !void {
        const use_half = s.e.tile_mode == .t32x64h and rows > 8 and d % 32 == 0 and pw1.n % 32 == 0 and (pw1.group_size == 32 or pw1.group_size == 64);
        const use_wide = s.e.tile_mode == .t32x64 and rows > 8 and d % 64 == 0;
        const use_16h = s.e.tile_mode == .t16x32h and rows > 8;
        const use_16 = (s.e.tile_mode == .t16x32 or (s.e.tile_mode == .t32x64h and !use_half)) and rows > 8;
        const kernel: [:0]const u8 = if (use_half)
            "co_linear_q8_glu_half_32x32"
        else if (use_wide)
            "co_linear_q8_glu_32x64"
        else if (use_16h)
            "co_linear_q8_glu_half_16x32"
        else if (use_16)
            "co_linear_q8_glu_16x32"
        else
            "co_linear_q8_glu";
        const tiles = if (use_half)
            gpu.q8Tiles32x32(rows, d)
        else if (use_wide)
            gpu.q8Tiles32x64(rows, d)
        else if (use_16 or use_16h)
            gpu.q8Tiles16x32(rows, d)
        else
            gpu.q8Tiles32x32(rows, d);
        try s.launch(kernel, .{
            .w = pw1.w, .s = pw1.s, .b = pw1.b, .bias = pw1.bias,
            .rows = rows, .x = @intCast(x), .xs = pw1.n, .y = @intCast(y), .ys = d,
            .n = pw1.n, .m = d, .group_size = pw1.group_size,
            .flags = if (pw1.biased) gpu.flag_bias else 0,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }
};

fn transposeConv3x3(wbuf: metal.Buffer, src_off: u64, dst: []f32, channels: usize) void {
    transposeConvK(wbuf, src_off, dst, channels, 9);
}

fn transposeConvK(wbuf: metal.Buffer, src_off: u64, dst: []f32, channels: usize, kernel_len: usize) void {
    const base: [*]const u8 = @ptrCast(wbuf.floats().ptr);
    const src: [*]const f32 = @ptrCast(@alignCast(base + src_off));
    for (0..kernel_len) |k| {
        for (0..channels) |ch| dst[k * channels + ch] = src[ch * kernel_len + k];
    }
}

const MppConfig = struct {
    tm: u32,
    tn: u32,
    tpg: usize,
    res_k: [:0]const u8,
    swiglu_k: [:0]const u8,
    glu_k: [:0]const u8,
    qkv_k: [:0]const u8,
};

const mpp_8x32_1: MppConfig = .{
    .tm = 8, .tn = 32, .tpg = 32,
    .res_k = "co_mpp_gemm_res_8x32_1",
    .swiglu_k = "co_mpp_gemm_swiglu_8x32_1",
    .glu_k = "co_mpp_gemm_glu_8x32_1",
    .qkv_k = "co_mpp_gemm_qkv_8x32_1",
};
const mpp_8x32_2: MppConfig = .{
    .tm = 8, .tn = 32, .tpg = 64,
    .res_k = "co_mpp_gemm_res_8x32_2",
    .swiglu_k = "co_mpp_gemm_swiglu_8x32_2",
    .glu_k = "co_mpp_gemm_glu_8x32_2",
    .qkv_k = "co_mpp_gemm_qkv_8x32_2",
};
const mpp_16x32_1: MppConfig = .{
    .tm = 16, .tn = 32, .tpg = 32,
    .res_k = "co_mpp_gemm_res_16x32_1",
    .swiglu_k = "co_mpp_gemm_swiglu_16x32_1",
    .glu_k = "co_mpp_gemm_glu_16x32_1",
    .qkv_k = "co_mpp_gemm_qkv_16x32_1",
};
const mpp_16x32: MppConfig = .{
    .tm = 16, .tn = 32, .tpg = 64,
    .res_k = "co_mpp_gemm_res_16x32_2",
    .swiglu_k = "co_mpp_gemm_swiglu_16x32_2",
    .glu_k = "co_mpp_gemm_glu_16x32_2",
    .qkv_k = "co_mpp_gemm_qkv_16x32_2",
};
const mpp_16x64: MppConfig = .{
    .tm = 16, .tn = 64, .tpg = 64,
    .res_k = "co_mpp_gemm_res_16x64_2",
    .swiglu_k = "co_mpp_gemm_swiglu_16x64_2",
    .glu_k = "co_mpp_gemm_glu_16x64_2",
    .qkv_k = "co_mpp_gemm_qkv_16x64_2",
};
const mpp_32x64: MppConfig = .{
    .tm = 32, .tn = 64, .tpg = 128,
    .res_k = "co_mpp_gemm_res_32x64_4",
    .swiglu_k = "co_mpp_gemm_swiglu_32x64_4",
    .glu_k = "co_mpp_gemm_glu_32x64_4",
    .qkv_k = "co_mpp_gemm_qkv_32x64_4",
};
const mpp_64x64: MppConfig = .{
    .tm = 64, .tn = 64, .tpg = 128,
    .res_k = "co_mpp_gemm_res_64x64_4",
    .swiglu_k = "co_mpp_gemm_swiglu_64x64_4",
    .glu_k = "co_mpp_gemm_glu_64x64_4",
    .qkv_k = "co_mpp_gemm_qkv_64x64_4",
};

fn pickMppConfig(rows: u32, is_apple10: bool) MppConfig {
    if (std.c.getenv("NANO_COHERE_MPP_TILE")) |raw| {
        const val = std.mem.span(raw);
        if (std.mem.eql(u8, val, "8x32_1")) return mpp_8x32_1;
        if (std.mem.eql(u8, val, "8x32_2")) return mpp_8x32_2;
        if (std.mem.eql(u8, val, "16x32_1")) return mpp_16x32_1;
        if (std.mem.eql(u8, val, "16x32")) return mpp_16x32;
        if (std.mem.eql(u8, val, "16x64")) return mpp_16x64;
        if (std.mem.eql(u8, val, "32x64")) return mpp_32x64;
        if (std.mem.eql(u8, val, "64x64")) return mpp_64x64;
    }
    if (is_apple10) {
        if (rows <= 80) return mpp_16x64;
        return mpp_32x64;
    }
    if (rows <= 80) return mpp_8x32_2;
    return mpp_16x32;
}

fn takeByteAligned(at: *u64, bytes: u64) u64 {
    const start = at.*;
    at.* = (start + bytes + 255) & ~@as(u64, 255);
    return start;
}

fn unpackQ8ToFp16(ctx: metal.Context, wbuf: metal.Buffer, fp16_buf: metal.Buffer, orig: gpu.Lin, dst_off: u64) !void {
    const g32: usize = @as(usize, orig.m) * (orig.n >> 5);
    try gpu.dispatchNoBarrier(ctx, "co_unpack_q8_to_fp16", &.{ wbuf, fp16_buf }, &.{
        .w = orig.w,
        .s = orig.s,
        .b = orig.b,
        .w2 = dst_off,
        .n = orig.n,
        .m = orig.m,
        .group_size = orig.group_size,
    }, g32, 256);
}
