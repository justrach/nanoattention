//! Cohere Transcribe 2.0 Nano GPU-resident 4-layer Transformer decoder.
//! Reads `enc_out` directly from `arena[0 .. Tp * 768]`, projects it through
//! `encoder_bridge` and caches cross-K/V once per clip, then runs greedy
//! decoding with persistent GPU KV cache and zero CPU-side matrix work.
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const Config = @import("config.zig").Config;
const gpu = @import("gpu.zig");
const tok = @import("tokenizer.zig");

const Layer = struct {
    self_norm: u64,
    sq: gpu.Lin,
    sk: gpu.Lin,
    sv: gpu.Lin,
    so: gpu.Lin,
    sq_norm: u64,
    sk_norm: u64,
    cross_norm: u64,
    cq: gpu.Lin,
    ck: gpu.Lin,
    cv: gpu.Lin,
    co: gpu.Lin,
    cq_norm: u64,
    ck_norm: u64,
    ffn_norm: u64,
    fg: gpu.Lin,
    fu: gpu.Lin,
    fd: gpu.Lin,
};

const attn_splits = 8;

pub const Decoder = struct {
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    c: *const Config,
    wbuf: metal.Buffer,
    embed: gpu.Lin,
    bridge: gpu.Lin,
    final_norm: u64,
    layers: []Layer,
    decode_batch: usize = 8,
    use_gemv_multi: bool = true,
    use_split_attn: bool = true,
    use_fast_norm_qkv: bool = true,
    tile_mode: gpu.TileMode = .t16x32,

    pub fn init(gpa: std.mem.Allocator, ctx: metal.Context, store: *const weights.Store, c: *const Config) !Decoder {
        const dh: usize = c.dec_hidden;
        const eh: usize = c.enc_hidden;
        const D: usize = c.dec_head_dim;
        const kv_w: usize = c.dec_kv_heads * D;
        const ff: usize = c.dec_ff;
        const b: gpu.Binder = .{ .store = store };

        const d: Decoder = .{
            .gpa = gpa,
            .ctx = ctx,
            .c = c,
            .wbuf = store.shards.items[0].buffer,
            .embed = try b.linearQ8("transf_decoder._decoder.embedding.token_embedding", dh, c.vocab_size, false),
            .bridge = try b.linearQ8("transf_decoder._decoder.encoder_bridge", eh, dh, false),
            .final_norm = try b.f32s("transf_decoder._decoder.final_norm.weight", &.{dh}),
            .layers = try gpa.alloc(Layer, c.dec_layers),
        };
        errdefer gpa.free(d.layers);

        var pbuf: [128]u8 = undefined;
        var nbuf: [192]u8 = undefined;
        for (d.layers, 0..) |*l, i| {
            const p = try std.fmt.bufPrint(&pbuf, "transf_decoder._decoder.layers.{d}", .{i});
            l.* = .{
                .self_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.self_norm.weight", .{p}), &.{dh}),
                .sq = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.q_proj", .{p}), dh, dh, false),
                .sk = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.k_proj", .{p}), dh, kv_w, false),
                .sv = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.v_proj", .{p}), dh, kv_w, false),
                .so = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.o_proj", .{p}), dh, dh, false),
                .sq_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.q_norm.weight", .{p}), &.{D}),
                .sk_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.self_attention.k_norm.weight", .{p}), &.{D}),
                .cross_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.cross_norm.weight", .{p}), &.{dh}),
                .cq = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.q_proj", .{p}), dh, dh, false),
                .ck = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.k_proj", .{p}), dh, dh, false),
                .cv = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.v_proj", .{p}), dh, dh, false),
                .co = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.o_proj", .{p}), dh, dh, false),
                .cq_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.q_norm.weight", .{p}), &.{D}),
                .ck_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.cross_attention.k_norm.weight", .{p}), &.{D}),
                .ffn_norm = try b.f32s(try std.fmt.bufPrint(&nbuf, "{s}.ffn_norm.weight", .{p}), &.{dh}),
                .fg = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.ffn.gate_proj", .{p}), dh, ff, false),
                .fu = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.ffn.up_proj", .{p}), dh, ff, false),
                .fd = try b.linearQ8(try std.fmt.bufPrint(&nbuf, "{s}.ffn.down_proj", .{p}), ff, dh, false),
            };
        }
        return d;
    }

    pub fn deinit(d: *Decoder) void {
        d.gpa.free(d.layers);
    }

    pub fn requiredWords(c: *const Config, enc_frames: usize) usize {
        const Tp = pad32(@intCast(enc_frames));
        const max_steps: usize = c.max_length;
        const dh: usize = c.dec_hidden;
        const kv_w: usize = c.dec_kv_heads * c.dec_head_dim;
        const L: usize = c.dec_layers;
        const enc_out_words = Tp * c.enc_hidden;
        return enc_out_words +
            Tp * dh + // enc_proj (temp before self_kv/cross_kv reuse? Keep separate!)
            L * Tp * dh * 2 + // cross_K, cross_V
            L * max_steps * kv_w * 2 + // self_K, self_V
            dh * 6 + // x, hn, q, k, v, att
            c.dec_ff + // mid
            c.vocab_size + // logits
            c.dec_heads * attn_splits * 130 + // split-K attention partials
            64; // tok_ring (up to 64 batched tokens)
    }

    /// Consumes `enc_out` at `arena[0 .. Tp * enc_hidden]`, precomputes bridged cross-KV,
    /// prefills `prompt` in one batch, and runs greedy decoding up to `c.max_length`.
    pub fn decode(d: *const Decoder, gpa: std.mem.Allocator, arena: metal.Buffer, enc_T: usize, prompt: []const u32) ![]u32 {
        const c = d.c;
        const Tp = pad32(@intCast(enc_T));
        const eh: u32 = c.enc_hidden;
        const dh: u32 = c.dec_hidden;
        const H: u32 = c.dec_heads;
        const Hkv: u32 = c.dec_kv_heads;
        const D: u32 = c.dec_head_dim;
        const kv_w: u32 = Hkv * D;
        const ff: u32 = c.dec_ff;
        const V: u32 = c.vocab_size;
        const L: usize = c.dec_layers;
        const max_steps: usize = c.max_length;
        if (prompt.len == 0 or prompt.len >= max_steps) return error.InvalidPrompt;

        var at: usize = Tp * eh; // enc_out stays intact at word offset 0..at
        const enc_proj = take(&at, Tp * dh);
        var cross_k: [8]usize = undefined;
        var cross_v: [8]usize = undefined;
        var self_k: [8]usize = undefined;
        var self_v: [8]usize = undefined;
        std.debug.assert(L <= 8);
        for (0..L) |l| {
            cross_k[l] = take(&at, Tp * dh);
            cross_v[l] = take(&at, Tp * dh);
            self_k[l] = take(&at, max_steps * kv_w);
            self_v[l] = take(&at, max_steps * kv_w);
        }
        const X = take(&at, dh);
        const Hn = take(&at, dh);
        const Q = take(&at, dh);
        const K = take(&at, kv_w);
        const Vb = take(&at, kv_w);
        const ATT = take(&at, dh);
        const MID = take(&at, ff);
        const LOGITS = take(&at, V);
        const PARTIALS = take(&at, c.dec_heads * attn_splits * 130);
        const TOK_RING = take(&at, 64);

        const rows_T: u32 = @intCast(enc_T);
        const s: DecSchedule = .{ .d = d, .arena = arena };
        // 1. Bridge enc_out -> enc_proj and precompute cross_K/cross_V for all layers
        try s.projTiled(d.bridge, 0, enc_proj, rows_T);
        for (d.layers, 0..) |*l, li| {
            try s.projTiled(l.ck, enc_proj, cross_k[li], rows_T);
            try s.projTiled(l.cv, enc_proj, cross_v[li], rows_T);
            try s.launch("co_qknorm_rope", .{
                .bias = l.ck_norm,
                .rows = rows_T,
                .x = @intCast(cross_k[li]),
                .xs = dh,
                .heads = H,
                .dim = D,
                .flags = gpu.flag_no_rope,
                .eps = c.dec_rms_eps,
            }, @as(usize, rows_T) * H * 32, 32);
        }

        const mem_u32: [*]u32 = @ptrCast(arena.floats().ptr);
        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        // 2. Run prompt tokens 0..prompt.len-1 cleanly (computing logits+argmax only on last prompt token)
        for (prompt, 0..) |tid, p_idx| {
            try d.stepToken(s, tid, 0, TOK_RING, @intCast(p_idx), rows_T, &cross_k, &cross_v, &self_k, &self_v, X, Hn, Q, K, Vb, ATT, MID, LOGITS, PARTIALS, attn_scale, p_idx + 1 == prompt.len);
        }
        try d.ctx.finish();

        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(gpa);

        const first_tok = mem_u32[TOK_RING];
        if (first_tok == tok.tok_eos or first_tok >= c.vocab_size) return out_tokens.toOwnedSlice(gpa);
        try out_tokens.append(gpa, first_tok);

        var pos: usize = prompt.len;
        const max_gen = max_steps - prompt.len;
        const batch = @min(@max(d.decode_batch, 1), 32);

        while (out_tokens.items.len < max_gen) {
            const rem = max_gen - out_tokens.items.len;
            const n_steps = @min(batch, rem);
            // Step 0 uses the last host-synced token (`out_tokens.getLast()`) and writes TOK_RING[0];
            // step k>0 reads TOK_RING[k-1] indirectly and writes TOK_RING[k].
            for (0..n_steps) |s_idx| {
                const explicit_tok: ?u32 = if (s_idx == 0) out_tokens.items[out_tokens.items.len - 1] else null;
                const read_slot = TOK_RING + (s_idx -| 1);
                const write_slot = TOK_RING + s_idx;
                try d.stepToken(s, explicit_tok, read_slot, write_slot, @intCast(pos + s_idx), rows_T, &cross_k, &cross_v, &self_k, &self_v, X, Hn, Q, K, Vb, ATT, MID, LOGITS, PARTIALS, attn_scale, true);
            }
            try d.ctx.finish();
            var saw_eos = false;
            for (0..n_steps) |s_idx| {
                const next_id = mem_u32[TOK_RING + s_idx];
                if (next_id == tok.tok_eos or next_id >= c.vocab_size) {
                    saw_eos = true;
                    break;
                }
                try out_tokens.append(gpa, next_id);
            }
            if (saw_eos) break;
            pos += n_steps;
        }
        return out_tokens.toOwnedSlice(gpa);
    }

    fn stepToken(
        d: *const Decoder,
        s: DecSchedule,
        explicit_tok: ?u32,
        indirect_slot: usize,
        out_tok_slot: usize,
        pos: u32,
        enc_rows: u32,
        cross_k: []const usize,
        cross_v: []const usize,
        self_k: []const usize,
        self_v: []const usize,
        X: usize,
        Hn: usize,
        Q: usize,
        K: usize,
        Vb: usize,
        ATT: usize,
        MID: usize,
        LOGITS: usize,
        PARTIALS: usize,
        attn_scale: f32,
        emit_logits: bool,
    ) !void {
        const c = d.c;
        const dh = c.dec_hidden;
        const H = c.dec_heads;
        const Hkv = c.dec_kv_heads;
        const D = c.dec_head_dim;
        const kv_w = Hkv * D;

        try s.launch("co_embed_lookup_q8", .{
            .w = d.embed.w,
            .s = d.embed.s,
            .b = d.embed.b,
            .n = dh,
            .group_size = d.embed.group_size,
            .pos = explicit_tok orelse 0,
            .z = @intCast(indirect_slot),
            .y = @intCast(X),
            .flags = if (explicit_tok == null) gpu.flag_indirect_tok else 0,
        }, dh, 64);

        for (d.layers, 0..) |*l, li| {
            // 1. Causal GQA self-attention
            try s.rmsnorm1(l.self_norm, X, Hn, dh);
            try s.qkv(l.sq, l.sk, l.sv, Hn, Q, K, Vb);
            try s.launch("co_dec_kv_prep", .{
                .bias = l.sq_norm,
                .w = l.sk_norm,
                .x = @intCast(Q),
                .z = @intCast(K),
                .v = @intCast(Vb),
                .w2 = @intCast(self_k[li]),
                .s2 = @intCast(self_v[li]),
                .heads = H,
                .kv_heads = Hkv,
                .dim = D,
                .pos = pos,
                .eps = c.dec_rms_eps,
                .theta = c.dec_rope_theta,
            }, @as(usize, H + Hkv) * 32, 32);
            try s.attn(null, Q, self_k[li], kv_w, self_v[li], kv_w, Hkv, pos + 1, PARTIALS, ATT, attn_scale);
            try s.gemv(l.so, ATT, X, gpu.flag_add);

            // 2. Cross-attention (with inline q_norm via flag_bias)
            try s.rmsnorm1(l.cross_norm, X, Hn, dh);
            try s.gemv(l.cq, Hn, Q, 0);
            try s.attn(l.cq_norm, Q, cross_k[li], dh, cross_v[li], dh, H, enc_rows, PARTIALS, ATT, attn_scale);
            try s.gemv(l.co, ATT, X, gpu.flag_add);

            // 3. Fused SwiGLU MLP
            try s.rmsnorm1(l.ffn_norm, X, Hn, dh);
            const use_2r = d.use_gemv_multi and (l.fg.m % 2 == 0);
            const sw_sg: usize = if (use_2r) @as(usize, l.fg.m / 2) else @as(usize, l.fg.m);
            const sw_tg: usize = if (use_2r) 128 else 32;
            const sw_threads = if (use_2r) ((sw_sg + 3) / 4) * 128 else sw_sg * 32;
            try s.launch(if (use_2r) "co_gemv_q8_swiglu_2r" else "co_gemv_q8_swiglu", .{
                .w = l.fg.w, .s = l.fg.s, .b = l.fg.b,
                .w2 = l.fu.w, .s2 = l.fu.s, .b2 = l.fu.b,
                .x = @intCast(Hn), .y = @intCast(MID), .n = dh, .m = l.fg.m, .group_size = l.fg.group_size,
            }, sw_threads, sw_tg);
            try s.gemv(l.fd, MID, X, gpu.flag_add);
        }

        if (emit_logits) {
            try s.rmsnorm1(d.final_norm, X, Hn, dh);
            try s.gemv(d.embed, Hn, LOGITS, 0);
            try gpu.dispatch(d.ctx, "co_argmax", &.{s.arena}, &.{
                .x = @intCast(LOGITS),
                .y = @intCast(out_tok_slot),
                .n = c.vocab_size,
            }, 256, 256);
        }
    }
};

const DecSchedule = struct {
    d: *const Decoder,
    arena: metal.Buffer,

    fn launch(s: DecSchedule, kernel: [:0]const u8, p: gpu.Params, threads: usize, group: usize) !void {
        try gpu.dispatch(s.d.ctx, kernel, &.{ s.d.wbuf, s.arena }, &p, threads, group);
    }

    fn projTiled(s: DecSchedule, l: gpu.Lin, x: usize, y: usize, rows: u32) !void {
        const mode: gpu.TileMode = if (rows <= 8) .t8x32 else s.d.tile_mode;
        const kernel: [:0]const u8 = switch (mode) {
            .t8x32 => "co_linear_q8_8x32",
            .t16x32 => "co_linear_q8_16x32",
            .t32x32 => "co_linear_q8",
            .t32x64 => if (l.m % 64 == 0) "co_linear_q8_32x64" else "co_linear_q8",
        };
        const tiles = switch (mode) {
            .t8x32 => gpu.q8Tiles8x32(rows, l.m),
            .t16x32 => gpu.q8Tiles16x32(rows, l.m),
            .t32x32 => gpu.q8Tiles32x32(rows, l.m),
            .t32x64 => if (l.m % 64 == 0) gpu.q8Tiles32x64(rows, l.m) else gpu.q8Tiles32x32(rows, l.m),
        };
        try s.launch(kernel, .{
            .w = l.w,
            .s = l.s,
            .b = l.b,
            .rows = rows,
            .x = @intCast(x),
            .xs = l.n,
            .y = @intCast(y),
            .ys = l.m,
            .n = l.n,
            .m = l.m,
            .group_size = l.group_size,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }

    fn rmsnorm1(s: DecSchedule, weight: u64, x: usize, y: usize, n: u32) !void {
        if (s.d.use_fast_norm_qkv and n <= 1024 and n % 4 == 0) {
            try s.launch("co_rmsnorm_1d", .{
                .bias = weight,
                .rows = 1,
                .x = @intCast(x),
                .xs = n,
                .y = @intCast(y),
                .ys = n,
                .n = n,
                .eps = s.d.c.dec_rms_eps,
            }, 256, 256);
            return;
        }
        try s.launch("co_rmsnorm", .{
            .bias = weight,
            .rows = 1,
            .x = @intCast(x),
            .xs = n,
            .y = @intCast(y),
            .ys = n,
            .n = n,
            .eps = s.d.c.dec_rms_eps,
        }, 32, 32);
    }

    fn qkv(s: DecSchedule, sq: gpu.Lin, sk: gpu.Lin, sv: gpu.Lin, x: usize, yq: usize, yk: usize, yv: usize) !void {
        if (s.d.use_fast_norm_qkv and sq.m % 2 == 0 and sk.m % 2 == 0 and sv.m % 2 == 0) {
            const sg_cnt: usize = (@as(usize, sq.m) + sk.m + sv.m) / 2;
            const threads = ((sg_cnt + 3) / 4) * 128;
            try s.launch("co_dec_qkv_q8", .{
                .w = sq.w, .s = sq.s, .b = sq.b,
                .w2 = sk.w, .s2 = sk.s, .b2 = sk.b,
                .w3 = sv.w, .s3 = sv.s, .b3 = sv.b,
                .x = @intCast(x),
                .y = @intCast(yq), .y2 = @intCast(yk), .y3 = @intCast(yv),
                .n = sq.n,
                .m = sq.m, .m2 = sk.m, .m3 = sv.m,
                .group_size = sq.group_size,
            }, threads, 128);
            return;
        }
        try s.gemv(sq, x, yq, 0);
        try s.gemv(sk, x, yk, 0);
        try s.gemv(sv, x, yv, 0);
    }

    fn attn(
        s: DecSchedule,
        q_norm: ?u64,
        Q: usize,
        k_buf: usize,
        k_stride: u32,
        v_buf: usize,
        v_stride: u32,
        kv_heads: u32,
        nkeys: u32,
        PARTIALS: usize,
        ATT: usize,
        attn_scale: f32,
    ) !void {
        const c = s.d.c;
        const H: u32 = c.dec_heads;
        const D: u32 = c.dec_head_dim;
        const bias_off = q_norm orelse 0;
        const flags: u32 = if (q_norm != null) gpu.flag_bias else 0;
        if (!s.d.use_split_attn) {
            try s.launch("co_dec_attn", .{
                .bias = bias_off, .x = @intCast(Q), .z = @intCast(k_buf), .zs = k_stride,
                .v = @intCast(v_buf), .vs = v_stride, .y = @intCast(ATT),
                .heads = H, .kv_heads = kv_heads, .dim = D, .rows = nkeys,
                .scale = attn_scale, .eps = c.dec_rms_eps, .flags = flags,
            }, @as(usize, H) * 32, 32);
            return;
        }
        if (nkeys >= 48) {
            try s.launch("co_dec_attn_split", .{
                .bias = bias_off, .x = @intCast(Q), .z = @intCast(k_buf), .zs = k_stride,
                .v = @intCast(v_buf), .vs = v_stride, .y = @intCast(PARTIALS),
                .heads = H, .kv_heads = kv_heads, .dim = D, .rows = nkeys,
                .pos = attn_splits, .scale = attn_scale, .eps = c.dec_rms_eps, .flags = flags,
            }, @as(usize, H) * attn_splits * 128, 128);
            try gpu.dispatch(s.d.ctx, "co_dec_attn_reduce", &.{s.arena}, &.{
                .x = @intCast(PARTIALS), .y = @intCast(ATT),
                .heads = H, .dim = D, .pos = attn_splits,
            }, @as(usize, H) * 128, 128);
            return;
        }
        try s.launch("co_dec_attn_4sg", .{
            .bias = bias_off, .x = @intCast(Q), .z = @intCast(k_buf), .zs = k_stride,
            .v = @intCast(v_buf), .vs = v_stride, .y = @intCast(ATT),
            .heads = H, .kv_heads = kv_heads, .dim = D, .rows = nkeys,
            .scale = attn_scale, .eps = c.dec_rms_eps, .flags = flags,
        }, @as(usize, H) * 128, 128);
    }

    fn gemv(s: DecSchedule, l: gpu.Lin, x: usize, y: usize, flags: u32) !void {
        if (s.d.use_gemv_multi) {
            if (l.m > 1024 and l.m % 4 == 0) {
                const sg_cnt: usize = l.m / 4;
                try s.launch("co_gemv_q8_4r", .{
                    .w = l.w, .s = l.s, .b = l.b, .x = @intCast(x), .y = @intCast(y),
                    .n = l.n, .m = l.m, .group_size = l.group_size, .flags = flags,
                }, ((sg_cnt + 3) / 4) * 128, 128);
                return;
            }
            if (l.m % 2 == 0) {
                const sg_cnt: usize = l.m / 2;
                try s.launch("co_gemv_q8_2r", .{
                    .w = l.w, .s = l.s, .b = l.b, .x = @intCast(x), .y = @intCast(y),
                    .n = l.n, .m = l.m, .group_size = l.group_size, .flags = flags,
                }, ((sg_cnt + 3) / 4) * 128, 128);
                return;
            }
        }
        try s.launch("co_gemv_q8", .{
            .w = l.w, .s = l.s, .b = l.b, .x = @intCast(x), .y = @intCast(y),
            .n = l.n, .m = l.m, .group_size = l.group_size, .flags = flags,
        }, @as(usize, l.m) * 32, 32);
    }
};

fn pad32(rows: u32) u32 {
    return (rows + gpu.tile_rows - 1) / gpu.tile_rows * gpu.tile_rows;
}

fn take(at: *usize, words: usize) usize {
    const start = at.*;
    at.* += words;
    return start;
}
