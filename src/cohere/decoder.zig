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

const max_prompt_batch = 8;
const num_indirect_slots = 10;
const ctrl_state_off: usize = 16 * 3;
const ctrl_tokens_off: usize = ctrl_state_off + 8;

pub const SplitFuseMode = enum { off, cross, both };

pub const Decoder = struct {
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    c: *const Config,
    wbuf: metal.Buffer,
    rope_cs: metal.Buffer,
    ctrl_buf: metal.Buffer,
    embed: gpu.Lin,
    bridge: gpu.Lin,
    final_norm: u64,
    layers: []Layer,
    decode_batch: usize = 12,
    use_gemv_multi: bool = true,
    use_split_attn: bool = true,
    use_fast_norm_qkv: bool = true,
    tile_mode: gpu.TileMode = .t16x32hx,
    split_fuse_mode: SplitFuseMode = .cross,

    pub fn init(gpa: std.mem.Allocator, ctx: metal.Context, store: *const weights.Store, c: *const Config) !Decoder {
        const dh: usize = c.dec_hidden;
        const eh: usize = c.enc_hidden;
        const D: usize = c.dec_head_dim;
        if (D > 128 or D % 4 != 0 or dh > 1024) return error.UnsupportedDecoder;
        const kv_w: usize = c.dec_kv_heads * D;
        const ff: usize = c.dec_ff;
        const b: gpu.Binder = .{ .store = store };

        const rope_cs = try ctx.alloc(@as(usize, c.max_length) * D);
        errdefer rope_cs.deinit();
        const cs_floats = rope_cs.floats();
        const half_d: usize = D / 2;
        const ftheta: f64 = @floatCast(c.dec_rope_theta);
        const fdim: f64 = @floatFromInt(D);
        for (0..c.max_length) |p_i| {
            const fpos: f64 = @floatFromInt(p_i);
            for (0..half_d) |i| {
                const inv = 1.0 / std.math.pow(f64, ftheta, @as(f64, @floatFromInt(2 * i)) / fdim);
                const angle = fpos * inv;
                cs_floats[(p_i * half_d + i) * 2] = @floatCast(@cos(angle));
                cs_floats[(p_i * half_d + i) * 2 + 1] = @floatCast(@sin(angle));
            }
        }

        const ctrl_buf = try ctx.alloc(ctrl_tokens_off + c.max_length);
        errdefer ctrl_buf.deinit();

        var d: Decoder = .{
            .gpa = gpa,
            .ctx = ctx,
            .c = c,
            .wbuf = store.shards.items[0].buffer,
            .rope_cs = rope_cs,
            .ctrl_buf = ctrl_buf,
            .embed = try b.linearQ8("transf_decoder._decoder.embedding.token_embedding", dh, c.vocab_size, false),
            .bridge = try b.linearQ8("transf_decoder._decoder.encoder_bridge", eh, dh, false),
            .final_norm = try b.f32s("transf_decoder._decoder.final_norm.weight", &.{dh}),
            .layers = try gpa.alloc(Layer, c.dec_layers),
        };
        if (std.c.getenv("NANO_COHERE_SPLIT_FUSE")) |raw| {
            const val = std.mem.span(raw);
            if (std.mem.eql(u8, val, "0")) {
                d.split_fuse_mode = .off;
            } else if (std.mem.eql(u8, val, "cross")) {
                d.split_fuse_mode = .cross;
            } else {
                d.split_fuse_mode = .both;
            }
        }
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
        d.ctrl_buf.deinit();
        d.rope_cs.deinit();
        d.gpa.free(d.layers);
    }

    pub fn requiredWords(c: *const Config, enc_frames: usize) usize {
        const Tp = pad32(@intCast(enc_frames));
        const max_steps: usize = c.max_length;
        const dh: usize = c.dec_hidden;
        const kv_w: usize = c.dec_kv_heads * c.dec_head_dim;
        const L: usize = c.dec_layers;
        const enc_out_words = Tp * c.enc_hidden;
        const cross_half_words = pad4((Tp * dh + 1) / 2);
        const self_half_words = pad4((max_steps * kv_w + 1) / 2);
        const lm_pairs = ((c.vocab_size + 15) / 16) * 2;
        const half_q = pad4((max_prompt_batch * dh + 1) / 2);
        const half_kv = pad4((max_prompt_batch * kv_w + 1) / 2);
        const half_mid = pad4((max_prompt_batch * c.dec_ff + 1) / 2);
        const split_o_words = pad4((@as(usize, c.dec_heads) * 8 * c.dec_head_dim + 1) / 2);
        const split_ml_words = pad4(@as(usize, c.dec_heads) * 8 * 2);
        return enc_out_words +
            Tp * dh * 3 + // enc_proj, tmp_ck, tmp_cv
            L * cross_half_words * 2 + // half cross_K, cross_V
            L * self_half_words * 2 + // half self_K, self_V
            max_prompt_batch * dh + // X (float)
            half_q * 2 + // Q, ATT (half)
            half_kv * 2 + // K, Vb (half)
            half_mid + // MID (half)
            lm_pairs +
            split_o_words +
            split_ml_words;
    }

    /// Consumes `enc_out` at `arena[0 .. Tp * enc_hidden]`, precomputes half head-first cross-KV,
    /// prefills `prompt` in batched chunks, and runs greedy decoding with indirect EOS termination.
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
        const tmp_ck = take(&at, Tp * dh);
        const tmp_cv = take(&at, Tp * dh);
        const cross_half_words = pad4((Tp * dh + 1) / 2);
        const self_half_words = pad4((max_steps * kv_w + 1) / 2);
        var cross_k: [8]usize = undefined;
        var cross_v: [8]usize = undefined;
        var self_k: [8]usize = undefined;
        var self_v: [8]usize = undefined;
        std.debug.assert(L <= 8);
        for (0..L) |l| {
            cross_k[l] = take(&at, cross_half_words);
            cross_v[l] = take(&at, cross_half_words);
            self_k[l] = take(&at, self_half_words);
            self_v[l] = take(&at, self_half_words);
        }
        const X = take(&at, max_prompt_batch * dh);
        const Q = take(&at, pad4((max_prompt_batch * dh + 1) / 2));
        const K = take(&at, pad4((max_prompt_batch * kv_w + 1) / 2));
        const Vb = take(&at, pad4((max_prompt_batch * kv_w + 1) / 2));
        const ATT = take(&at, pad4((max_prompt_batch * dh + 1) / 2));
        const MID = take(&at, pad4((max_prompt_batch * ff + 1) / 2));
        const num_lm_pairs: u32 = (V + 15) / 16;
        const LOGITS_PARTIALS = take(&at, @as(usize, num_lm_pairs) * 2);
        const SPLIT_O = take(&at, pad4((@as(usize, H) * 8 * D + 1) / 2));
        const SPLIT_ML = take(&at, pad4(@as(usize, H) * 8 * 2));

        const ctrl_u32: [*]u32 = @ptrCast(d.ctrl_buf.floats().ptr);
        for (prompt, 0..) |tid, i| ctrl_u32[ctrl_tokens_off + i] = tid;
        const st_ptr: [*]volatile u32 = @ptrCast(ctrl_u32 + ctrl_state_off);
        st_ptr[0] = @intCast(prompt.len - 1);
        st_ptr[1] = 0;
        st_ptr[2] = @intCast(max_steps);
        st_ptr[3] = tok.tok_eos;
        st_ptr[4] = 0;
        st_ptr[5] = @intCast(prompt.len);

        const rows_T: u32 = @intCast(enc_T);
        const can_split_fuse = (H == 8 and D == 128 and dh == 1024);
        const fuse_self = can_split_fuse and d.split_fuse_mode == .both;
        const cross_thresh: u32 = if (std.c.getenv("NANO_COHERE_CROSS_THRESH")) |raw|
            std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 160
        else
            160;
        const cross_splits: u32 = if (can_split_fuse and d.split_fuse_mode != .off and rows_T >= cross_thresh) 8 else 0;
        d.initIndirectArgs(dh, kv_w, ff, H, num_lm_pairs, fuse_self, cross_splits);

        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const s: DecSchedule = .{ .d = d, .arena = arena };

        // 1. Bridge enc_out -> enc_proj and precompute half head-first cross_K/cross_V for all layers.
        try s.projTiled(d.bridge, 0, enc_proj, rows_T);
        for (d.layers, 0..) |*l, li| {
            try s.projTiled(l.ck, enc_proj, tmp_ck, rows_T);
            try s.projTiled(l.cv, enc_proj, tmp_cv, rows_T);
            try s.launch("co_cross_kv_norm_transpose", .{
                .bias = l.ck_norm,
                .rows = rows_T,
                .x = @intCast(tmp_ck),
                .xs = dh,
                .z = @intCast(tmp_cv),
                .zs = dh,
                .y = @intCast(cross_k[li]),
                .v = @intCast(cross_v[li]),
                .ys = Tp,
                .heads = H,
                .dim = D,
                .eps = c.dec_rms_eps,
            }, @as(usize, rows_T) * H * 32, @as(usize, H) * 32);
        }

        // 2. Run prompt in batched chunk(s) of <= 8 rows, emitting logits+next only on last prompt token.
        var p_off: usize = 0;
        while (p_off < prompt.len) {
            const chunk: u32 = @intCast(@min(max_prompt_batch, prompt.len - p_off));
            const is_last = (p_off + chunk == prompt.len);
            try d.stepBatch(s, ctrl_tokens_off + p_off, chunk, @intCast(p_off), rows_T, Tp, &cross_k, &cross_v, &self_k, &self_v, X, Q, K, Vb, ATT, MID, LOGITS_PARTIALS, num_lm_pairs, attn_scale, is_last);
            p_off += chunk;
        }

        const use_async = gpu.canAsync(d.ctx);
        errdefer if (use_async) {
            gpu.drainAsync(d.ctx, 0) catch {};
        };

        const max_gen = max_steps - prompt.len;
        const batch = @min(@max(d.decode_batch, 1), 32);
        var encoded_steps: usize = 0;

        if (use_async) {
            try gpu.commitAsync(d.ctx);
            var inflight: usize = 1;
            while (encoded_steps < max_gen) {
                if (inflight >= 2) {
                    try gpu.drainAsync(d.ctx, 1);
                    inflight = 1;
                }
                if (@atomicLoad(u32, &st_ptr[1], .acquire) != 0) break;
                const n_steps = @min(batch, max_gen - encoded_steps);
                for (0..n_steps) |_| {
                    try d.stepIndirect(arena, rows_T, Tp, &cross_k, &cross_v, &self_k, &self_v, X, Q, K, Vb, ATT, MID, LOGITS_PARTIALS, SPLIT_O, SPLIT_ML, num_lm_pairs, attn_scale, fuse_self, cross_splits);
                }
                try gpu.commitAsync(d.ctx);
                inflight += 1;
                encoded_steps += n_steps;
            }
            try gpu.drainAsync(d.ctx, 0);
        } else {
            try d.ctx.finish();
            while (encoded_steps < max_gen and @atomicLoad(u32, &st_ptr[1], .acquire) == 0) {
                const n_steps = @min(batch, max_gen - encoded_steps);
                for (0..n_steps) |_| {
                    try d.stepIndirect(arena, rows_T, Tp, &cross_k, &cross_v, &self_k, &self_v, X, Q, K, Vb, ATT, MID, LOGITS_PARTIALS, SPLIT_O, SPLIT_ML, num_lm_pairs, attn_scale, fuse_self, cross_splits);
                }
                try d.ctx.finish();
                encoded_steps += n_steps;
            }
        }

        const written = @min(@as(usize, st_ptr[5]), max_steps);
        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(gpa);
        for (prompt.len..written) |ti| {
            const tid = ctrl_u32[ctrl_tokens_off + ti];
            if (tid == tok.tok_eos or tid >= V) break;
            try out_tokens.append(gpa, tid);
        }
        return out_tokens.toOwnedSlice(gpa);
    }

    fn initIndirectArgs(d: *const Decoder, dh: u32, kv_w: u32, ff: u32, H: u32, num_lm_pairs: u32, fuse_self: bool, cross_splits: u32) void {
        const args: [*]u32 = @ptrCast(d.ctrl_buf.floats().ptr);
        const qkv_sgs = (dh + 1) / 2 + ((kv_w + 1) / 2) * 2;
        const widths = [num_indirect_slots]u32{
            (qkv_sgs + 3) / 4, // 0: co_dec_qkv_norm_h_q8 (4 SG/TG, 2 rows/sg = 8 rows/TG, 128 thr/TG)
            if (fuse_self) H * 4 else H, // 1: co_dec_self_attn_{split4,one}_h
            if (fuse_self) (dh + 15) / 16 else (dh + 1) / 2, // 2: self.o (fused reduce4 or 2 rows/TG)
            (dh + 7) / 8, // 3: co_gemv_q8_norm_h_2r (cross.q, 4 SG/TG, 8 rows/TG, 128 thr/TG)
            if (cross_splits > 0) H * cross_splits else H, // 4: co_dec_cross_attn_{split4,split8,}_h
            if (cross_splits > 0) (dh + 15) / 16 else (dh + 1) / 2, // 5: cross.o (fused reduce4/8 or 2 rows/TG)
            (ff + 7) / 8, // 6: co_gemv_q8_swiglu_norm_h_8sg_1r (gate_up, 8 SG/TG, 8 rows/TG, 256 thr/TG)
            (dh + 1) / 2, // 7: co_gemv_q8_h2f_add_2r (down, 2 rows/TG, 32 thr/TG)
            num_lm_pairs, // 8: co_dec_lm_head_argmax_2r_tg_q8 (8 SG/TG, 16 rows/TG, 256 thr/TG)
            1, // 9: co_dec_next
        };
        for (widths, 0..) |w, i| {
            args[i * 3 + 0] = w;
            args[i * 3 + 1] = 1;
            args[i * 3 + 2] = 1;
        }
    }

    fn stepBatch(
        d: *const Decoder,
        s: DecSchedule,
        tok_slot: usize,
        nrows: u32,
        pos0: u32,
        enc_rows: u32,
        Tp: u32,
        cross_k: []const usize,
        cross_v: []const usize,
        self_k: []const usize,
        self_v: []const usize,
        X: usize,
        Q: usize,
        K: usize,
        Vb: usize,
        ATT: usize,
        MID: usize,
        LOGITS_PARTIALS: usize,
        num_lm_pairs: u32,
        attn_scale: f32,
        emit_next: bool,
    ) !void {
        const c = d.c;
        const dh = c.dec_hidden;
        const H = c.dec_heads;
        const Hkv = c.dec_kv_heads;
        const D = c.dec_head_dim;
        const kv_w = Hkv * D;
        const ff = c.dec_ff;
        const V = c.vocab_size;
        const max_steps: u32 = c.max_length;

        try gpu.dispatch(d.ctx, "co_embed_lookup_q8", &.{ d.wbuf, s.arena, d.ctrl_buf }, &.{
            .w = d.embed.w,
            .s = d.embed.s,
            .b = d.embed.b,
            .rows = nrows,
            .n = dh,
            .group_size = d.embed.group_size,
            .z = @intCast(tok_slot),
            .y = @intCast(X),
            .flags = gpu.flag_indirect_tok,
        }, @as(usize, nrows) * dh, 64);

        for (d.layers, 0..) |*l, li| {
            try s.launch("co_dec_qkv_norm_batch_h_q8", .{
                .w = l.sq.w, .s = l.sq.s, .b = l.sq.b,
                .w2 = l.sk.w, .s2 = l.sk.s, .b2 = l.sk.b,
                .w3 = l.sv.w, .s3 = l.sv.s, .b3 = l.sv.b,
                .bias = l.self_norm,
                .rows = nrows,
                .x = @intCast(X),
                .y = @intCast(Q), .y2 = @intCast(K), .y3 = @intCast(Vb),
                .n = dh, .m = dh, .m2 = kv_w, .m3 = kv_w,
                .group_size = l.sq.group_size,
                .eps = c.dec_rms_eps,
            }, (@as(usize, dh) + 2 * kv_w) * 32, 128);

            try gpu.dispatch(d.ctx, "co_dec_kv_prep_batch_h", &.{ d.wbuf, s.arena, d.rope_cs }, &.{
                .bias = l.sq_norm,
                .w = l.sk_norm,
                .rows = nrows,
                .x = @intCast(Q), .xs = dh,
                .z = @intCast(K), .zs = kv_w,
                .v = @intCast(Vb), .vs = kv_w,
                .w2 = @intCast(self_k[li]),
                .s2 = @intCast(self_v[li]),
                .ys = max_steps,
                .heads = H, .kv_heads = Hkv, .dim = D,
                .pos = pos0,
                .eps = c.dec_rms_eps,
            }, @as(usize, nrows) * (H + Hkv) * 32, 32);

            try gpu.dispatch(d.ctx, "co_dec_self_attn_batch_h", &.{ d.wbuf, s.arena }, &.{
                .rows = nrows,
                .x = @intCast(Q), .xs = dh,
                .z = @intCast(self_k[li]), .zs = max_steps,
                .v = @intCast(self_v[li]), .vs = max_steps,
                .y = @intCast(ATT), .ys = dh,
                .heads = H, .kv_heads = Hkv, .dim = D,
                .pos = pos0,
                .scale = attn_scale,
            }, @as(usize, nrows) * H * 128, 128);

            try s.launch("co_gemv_q8_batch_h", .{
                .w = l.so.w, .s = l.so.s, .b = l.so.b,
                .rows = nrows,
                .x = @intCast(ATT), .y = @intCast(X),
                .n = dh, .m = dh,
                .group_size = l.so.group_size,
                .flags = gpu.flag_add,
            }, @as(usize, dh) * 32, 128);

            try s.launch("co_gemv_q8_batch_h", .{
                .w = l.cq.w, .s = l.cq.s, .b = l.cq.b,
                .bias = l.cross_norm,
                .rows = nrows,
                .x = @intCast(X), .y = @intCast(Q),
                .n = dh, .m = dh,
                .group_size = l.cq.group_size,
                .eps = c.dec_rms_eps,
                .flags = gpu.flag_norm | gpu.flag_half_out,
            }, @as(usize, dh) * 32, 128);

            try s.launch("co_dec_cross_attn_h", .{
                .bias = l.cq_norm,
                .rows = enc_rows,
                .x = @intCast(Q), .xs = dh,
                .z = @intCast(cross_k[li]), .zs = Tp,
                .v = @intCast(cross_v[li]), .vs = Tp,
                .y = @intCast(ATT), .ys = dh,
                .heads = H, .dim = D,
                .scale = attn_scale,
                .eps = c.dec_rms_eps,
                .flags = gpu.flag_bias,
            }, @as(usize, nrows) * H * 512, 512);

            try s.launch("co_gemv_q8_batch_h", .{
                .w = l.co.w, .s = l.co.s, .b = l.co.b,
                .rows = nrows,
                .x = @intCast(ATT), .y = @intCast(X),
                .n = dh, .m = dh,
                .group_size = l.co.group_size,
                .flags = gpu.flag_add,
            }, @as(usize, dh) * 32, 128);

            try s.launch("co_gemv_q8_swiglu_norm_batch_h", .{
                .w = l.fg.w, .s = l.fg.s, .b = l.fg.b,
                .w2 = l.fu.w, .s2 = l.fu.s, .b2 = l.fu.b,
                .bias = l.ffn_norm,
                .rows = nrows,
                .x = @intCast(X), .y = @intCast(MID),
                .n = dh, .m = ff,
                .group_size = l.fg.group_size,
                .eps = c.dec_rms_eps,
            }, @as(usize, ff) * 32, 128);

            try s.launch("co_gemv_q8_batch_h", .{
                .w = l.fd.w, .s = l.fd.s, .b = l.fd.b,
                .rows = nrows,
                .x = @intCast(MID), .y = @intCast(X),
                .n = ff, .m = dh,
                .group_size = l.fd.group_size,
                .flags = gpu.flag_add,
            }, @as(usize, dh) * 32, 128);
        }

        if (emit_next) {
            try s.launch("co_dec_lm_head_argmax_2r_tg_q8", .{
                .w = d.embed.w, .s = d.embed.s, .b = d.embed.b,
                .bias = d.final_norm,
                .x = @intCast(X + @as(usize, nrows - 1) * dh),
                .y = @intCast(LOGITS_PARTIALS),
                .n = dh, .m = V,
                .group_size = d.embed.group_size,
            }, @as(usize, num_lm_pairs) * 256, 256);

            try gpu.dispatch(d.ctx, "co_dec_next", &.{ d.wbuf, s.arena, d.ctrl_buf }, &.{
                .w = d.embed.w, .s = d.embed.s, .b = d.embed.b,
                .x = @intCast(LOGITS_PARTIALS),
                .y = @intCast(ctrl_tokens_off),
                .z = @intCast(ctrl_state_off),
                .v = @intCast(X),
                .n = dh, .m = num_lm_pairs,
                .rows = num_indirect_slots,
                .dim = V,
                .group_size = d.embed.group_size,
            }, 256, 256);
        }
    }

    fn stepIndirect(
        d: *const Decoder,
        arena: metal.Buffer,
        enc_rows: u32,
        Tp: u32,
        cross_k: []const usize,
        cross_v: []const usize,
        self_k: []const usize,
        self_v: []const usize,
        X: usize,
        Q: usize,
        K: usize,
        Vb: usize,
        ATT: usize,
        MID: usize,
        LOGITS_PARTIALS: usize,
        SPLIT_O: usize,
        SPLIT_ML: usize,
        num_lm_pairs: u32,
        attn_scale: f32,
        fuse_self: bool,
        cross_splits: u32,
    ) !void {
        const c = d.c;
        const dh = c.dec_hidden;
        const H = c.dec_heads;
        const Hkv = c.dec_kv_heads;
        const D = c.dec_head_dim;
        const kv_w = Hkv * D;
        const ff = c.dec_ff;
        const V = c.vocab_size;
        const max_steps: u32 = c.max_length;
        const bufs2 = [_]metal.Buffer{ d.wbuf, arena };
        const ib = d.ctrl_buf;

        for (d.layers, 0..) |*l, li| {
            if (li == 0) {
                try gpu.dispatchIndirectWithBarrier(d.ctx, "co_dec_qkv_norm_h_q8", &bufs2, &.{
                    .w = l.sq.w, .s = l.sq.s, .b = l.sq.b,
                    .w2 = l.sk.w, .s2 = l.sk.s, .b2 = l.sk.b,
                    .w3 = l.sv.w, .s3 = l.sv.s, .b3 = l.sv.b,
                    .bias = l.self_norm,
                    .x = @intCast(X),
                    .y = @intCast(Q), .y2 = @intCast(K), .y3 = @intCast(Vb),
                    .n = dh, .m = dh, .m2 = kv_w, .m3 = kv_w,
                    .group_size = l.sq.group_size,
                    .eps = c.dec_rms_eps,
                }, ib, 0 * 12, 128);
            } else {
                try gpu.dispatchIndirect(d.ctx, "co_dec_qkv_norm_h_q8", &bufs2, &.{
                    .w = l.sq.w, .s = l.sq.s, .b = l.sq.b,
                    .w2 = l.sk.w, .s2 = l.sk.s, .b2 = l.sk.b,
                    .w3 = l.sv.w, .s3 = l.sv.s, .b3 = l.sv.b,
                    .bias = l.self_norm,
                    .x = @intCast(X),
                    .y = @intCast(Q), .y2 = @intCast(K), .y3 = @intCast(Vb),
                    .n = dh, .m = dh, .m2 = kv_w, .m3 = kv_w,
                    .group_size = l.sq.group_size,
                    .eps = c.dec_rms_eps,
                }, ib, 0 * 12, 128);
            }

            if (fuse_self) {
                try gpu.dispatchIndirect(d.ctx, "co_dec_self_attn_split4_h", &.{ d.wbuf, arena, d.rope_cs, d.ctrl_buf }, &.{
                    .bias = l.sq_norm,
                    .w = l.sk_norm,
                    .x = @intCast(Q),
                    .z = @intCast(K),
                    .v = @intCast(Vb),
                    .w2 = @intCast(self_k[li]),
                    .s2 = @intCast(self_v[li]),
                    .y = @intCast(SPLIT_O),
                    .y2 = @intCast(SPLIT_ML),
                    .ys = max_steps,
                    .heads = H, .kv_heads = Hkv, .dim = D,
                    .pos = @intCast(ctrl_state_off),
                    .scale = attn_scale,
                    .eps = c.dec_rms_eps,
                    .flags = gpu.flag_indirect_tok,
                }, ib, 1 * 12, 64);

                try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_reduce4_h2f_add", &bufs2, &.{
                    .w = l.so.w, .s = l.so.s, .b = l.so.b,
                    .x = @intCast(SPLIT_O), .z = @intCast(SPLIT_ML), .y = @intCast(X),
                    .n = dh, .m = dh,
                    .group_size = l.so.group_size,
                    .flags = gpu.flag_add,
                }, ib, 2 * 12, 256);
            } else {
                try gpu.dispatchIndirect(d.ctx, "co_dec_self_attn_one_h", &.{ d.wbuf, arena, d.rope_cs, d.ctrl_buf }, &.{
                    .bias = l.sq_norm,
                    .w = l.sk_norm,
                    .x = @intCast(Q),
                    .z = @intCast(K),
                    .v = @intCast(Vb),
                    .w2 = @intCast(self_k[li]),
                    .s2 = @intCast(self_v[li]),
                    .y = @intCast(ATT),
                    .ys = max_steps,
                    .heads = H, .kv_heads = Hkv, .dim = D,
                    .pos = @intCast(ctrl_state_off),
                    .scale = attn_scale,
                    .eps = c.dec_rms_eps,
                    .flags = gpu.flag_indirect_tok,
                }, ib, 1 * 12, 256);

                try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_h2f_add_2r", &bufs2, &.{
                    .w = l.so.w, .s = l.so.s, .b = l.so.b,
                    .x = @intCast(ATT), .y = @intCast(X),
                    .n = dh, .m = dh,
                    .group_size = l.so.group_size,
                    .flags = gpu.flag_add,
                }, ib, 2 * 12, 32);
            }

            try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_norm_h_2r", &bufs2, &.{
                .w = l.cq.w, .s = l.cq.s, .b = l.cq.b,
                .bias = l.cross_norm,
                .x = @intCast(X), .y = @intCast(Q),
                .n = dh, .m = dh,
                .group_size = l.cq.group_size,
                .eps = c.dec_rms_eps,
            }, ib, 3 * 12, 128);

            if (cross_splits > 0) {
                const ca_k: [:0]const u8 = if (cross_splits == 8) "co_dec_cross_attn_split8_h" else "co_dec_cross_attn_split4_h";
                const red_k: [:0]const u8 = if (cross_splits == 8) "co_gemv_q8_reduce8_h2f_add" else "co_gemv_q8_reduce4_h2f_add";
                try gpu.dispatchIndirect(d.ctx, ca_k, &bufs2, &.{
                    .bias = l.cq_norm,
                    .rows = enc_rows,
                    .x = @intCast(Q), .xs = dh,
                    .z = @intCast(cross_k[li]), .zs = Tp,
                    .v = @intCast(cross_v[li]), .vs = Tp,
                    .y = @intCast(SPLIT_O), .y2 = @intCast(SPLIT_ML),
                    .heads = H, .dim = D,
                    .scale = attn_scale,
                    .eps = c.dec_rms_eps,
                    .flags = gpu.flag_bias,
                }, ib, 4 * 12, 128);

                try gpu.dispatchIndirect(d.ctx, red_k, &bufs2, &.{
                    .w = l.co.w, .s = l.co.s, .b = l.co.b,
                    .x = @intCast(SPLIT_O), .z = @intCast(SPLIT_ML), .y = @intCast(X),
                    .n = dh, .m = dh,
                    .group_size = l.co.group_size,
                    .flags = gpu.flag_add,
                }, ib, 5 * 12, 256);
            } else {
                try gpu.dispatchIndirect(d.ctx, "co_dec_cross_attn_h", &bufs2, &.{
                    .bias = l.cq_norm,
                    .rows = enc_rows,
                    .x = @intCast(Q), .xs = dh,
                    .z = @intCast(cross_k[li]), .zs = Tp,
                    .v = @intCast(cross_v[li]), .vs = Tp,
                    .y = @intCast(ATT), .ys = dh,
                    .heads = H, .dim = D,
                    .scale = attn_scale,
                    .eps = c.dec_rms_eps,
                    .flags = gpu.flag_bias,
                }, ib, 4 * 12, 512);

                try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_h2f_add_2r", &bufs2, &.{
                    .w = l.co.w, .s = l.co.s, .b = l.co.b,
                    .x = @intCast(ATT), .y = @intCast(X),
                    .n = dh, .m = dh,
                    .group_size = l.co.group_size,
                    .flags = gpu.flag_add,
                }, ib, 5 * 12, 32);
            }

            try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_swiglu_norm_h_8sg_1r", &bufs2, &.{
                .w = l.fg.w, .s = l.fg.s, .b = l.fg.b,
                .w2 = l.fu.w, .s2 = l.fu.s, .b2 = l.fu.b,
                .bias = l.ffn_norm,
                .x = @intCast(X), .y = @intCast(MID),
                .n = dh, .m = ff,
                .group_size = l.fg.group_size,
                .eps = c.dec_rms_eps,
            }, ib, 6 * 12, 256);

            try gpu.dispatchIndirect(d.ctx, "co_gemv_q8_h2f_add_2r", &bufs2, &.{
                .w = l.fd.w, .s = l.fd.s, .b = l.fd.b,
                .x = @intCast(MID), .y = @intCast(X),
                .n = ff, .m = dh,
                .group_size = l.fd.group_size,
                .flags = gpu.flag_add,
            }, ib, 7 * 12, 32);
        }

        try gpu.dispatchIndirect(d.ctx, "co_dec_lm_head_argmax_2r_tg_q8", &bufs2, &.{
            .w = d.embed.w, .s = d.embed.s, .b = d.embed.b,
            .bias = d.final_norm,
            .x = @intCast(X),
            .y = @intCast(LOGITS_PARTIALS),
            .n = dh, .m = V,
            .group_size = d.embed.group_size,
        }, ib, 8 * 12, 256);

        try gpu.dispatchIndirect(d.ctx, "co_dec_next", &.{ d.wbuf, arena, d.ctrl_buf }, &.{
            .w = d.embed.w, .s = d.embed.s, .b = d.embed.b,
            .x = @intCast(LOGITS_PARTIALS),
            .y = @intCast(ctrl_tokens_off),
            .z = @intCast(ctrl_state_off),
            .v = @intCast(X),
            .n = dh, .m = num_lm_pairs,
            .rows = num_indirect_slots,
            .dim = V,
            .group_size = d.embed.group_size,
        }, ib, 9 * 12, 256);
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
};

fn pad32(rows: u32) u32 {
    return (rows + gpu.tile_rows - 1) / gpu.tile_rows * gpu.tile_rows;
}

fn pad4(words: usize) usize {
    return (words + 3) & ~@as(usize, 3);
}

fn take(at: *usize, words: usize) usize {
    const start = at.*;
    at.* += words;
    return start;
}
