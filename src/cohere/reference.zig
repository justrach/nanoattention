//! Float32 host reference for Cohere Transcribe 2.0 Nano (encoder + bridge +
//! 4-layer KV-cached decoder), written directly from `modeling_cohere_asr_v2.py`.
//! Used by `--reference`, `--compare`, and Metal kernel parity tests.
const std = @import("std");
const Config = @import("config.zig").Config;
const host = @import("host.zig");
const tok = @import("tokenizer.zig");

pub fn halved(n: usize) usize {
    return (n - 1) / 2 + 1;
}

pub fn encodedFrames(frames: usize) usize {
    return halved(halved(halved(frames)));
}

pub const Reference = struct {
    gpa: std.mem.Allocator,
    store: *const host.Store,
    c: *const Config,

    pub const EncoderTaps = struct { layers: [2]u32, out: [2][]f32 };

    pub fn encode(r: Reference, mel: []const f32, frames: usize) ![]f32 {
        return r.encodeTaps(mel, frames, null);
    }

    /// `encode`, also copying the outputs of blocks `taps.layers` (before the final norm)
    /// into `taps.out` ([T][d] each).
    pub fn encodeTaps(r: Reference, mel: []const f32, frames: usize, taps: ?EncoderTaps) ![]f32 {
        const x = try r.subsample(mel, frames);
        errdefer r.gpa.free(x);
        const T = encodedFrames(frames);
        for (0..r.c.enc_layers) |layer| {
            try r.encBlock(layer, x, T);
            if (taps) |tp| for (tp.layers, tp.out) |l, o| {
                if (l == layer) @memcpy(o[0 .. T * r.c.enc_hidden], x[0 .. T * r.c.enc_hidden]);
            };
        }
        const fw = try r.get("encoder.final_norm.weight", &.{r.c.enc_hidden});
        defer r.gpa.free(fw);
        host.rmsNorm(x, r.c.enc_hidden, fw, r.c.enc_rms_eps);
        return x;
    }

    pub fn subsample(r: Reference, mel: []const f32, frames: usize) ![]f32 {
        const gpa = r.gpa;
        const C = r.c.sub_channels;
        const d = r.c.enc_hidden;
        const t1 = halved(frames);
        const t2 = halved(t1);
        const t3 = halved(t2);
        const f0: usize = r.c.mels;
        const f1 = halved(f0);
        const f2 = halved(f1);
        const f3 = halved(f2);

        const w0 = try r.get("encoder.pre_encode.conv.0.weight", &.{ C, 1, 3, 3 });
        defer gpa.free(w0);
        const b0 = try r.get("encoder.pre_encode.conv.0.bias", &.{C});
        defer gpa.free(b0);
        const a0 = try gpa.alloc(f32, t1 * f1 * C);
        defer gpa.free(a0);
        for (0..t1) |t| for (0..f1) |f| {
            const out = a0[(t * f1 + f) * C ..][0..C];
            @memcpy(out, b0);
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > frames or sf < 1 or sf > f0) continue;
                const v = mel[(st - 1) * f0 + (sf - 1)];
                for (out, 0..) |*o, ch| o.* += w0[ch * 9 + kh * 3 + kw] * v;
            };
            for (out) |*o| o.* = host.silu(o.*);
        };

        const a1 = try r.depthwise2d("encoder.pre_encode.conv.2", a0, t1, f1, t2, f2);
        defer gpa.free(a1);
        const a2 = try r.pointwise2d("encoder.pre_encode.conv.3", a1, t2 * f2);
        defer gpa.free(a2);
        const a3 = try r.depthwise2d("encoder.pre_encode.conv.5", a2, t2, f2, t3, f3);
        defer gpa.free(a3);
        const a4 = try r.pointwise2d("encoder.pre_encode.conv.6", a3, t3 * f3);
        defer gpa.free(a4);

        const flat = try gpa.alloc(f32, t3 * C * f3);
        defer gpa.free(flat);
        for (0..t3) |t| for (0..f3) |f| for (0..C) |ch| {
            flat[t * C * f3 + ch * f3 + f] = a4[(t * f3 + f) * C + ch];
        };
        const w = try r.get("encoder.pre_encode.out.weight", &.{ d, C * f3 });
        defer gpa.free(w);
        const b = try r.get("encoder.pre_encode.out.bias", &.{d});
        defer gpa.free(b);
        const x = try gpa.alloc(f32, t3 * d);
        host.linear(w, b, flat, x, t3, C * f3, d);
        return x;
    }

    fn depthwise2d(r: Reference, comptime prefix: []const u8, in: []const f32, t_in: usize, f_in: usize, t_out: usize, f_out: usize) ![]f32 {
        const C = r.c.sub_channels;
        const w = try r.get(prefix ++ ".weight", &.{ C, 1, 3, 3 });
        defer r.gpa.free(w);
        const b = try r.get(prefix ++ ".bias", &.{C});
        defer r.gpa.free(b);
        const out = try r.gpa.alloc(f32, t_out * f_out * C);
        for (0..t_out) |t| for (0..f_out) |f| {
            const o = out[(t * f_out + f) * C ..][0..C];
            @memcpy(o, b);
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > t_in or sf < 1 or sf > f_in) continue;
                const src = in[((st - 1) * f_in + (sf - 1)) * C ..][0..C];
                for (o, src, 0..) |*v, s, ch| v.* += w[ch * 9 + kh * 3 + kw] * s;
            };
        };
        return out;
    }

    fn pointwise2d(r: Reference, comptime prefix: []const u8, in: []const f32, rows: usize) ![]f32 {
        const C = r.c.sub_channels;
        const w = try r.get(prefix ++ ".weight", &.{ C, C });
        defer r.gpa.free(w);
        const b = try r.get(prefix ++ ".bias", &.{C});
        defer r.gpa.free(b);
        const out = try r.gpa.alloc(f32, rows * C);
        host.linear(w, b, in, out, rows, C, C);
        for (out) |*v| v.* = host.silu(v.*);
        return out;
    }

    fn encBlock(r: Reference, layer: usize, x: []f32, T: usize) !void {
        try r.encFeedForward(layer, "norm_feed_forward1", "feed_forward1", x, T);
        try r.encAttention(layer, x, T);
        try r.encConv(layer, x, T);
        try r.encFeedForward(layer, "norm_feed_forward2", "feed_forward2", x, T);
    }

    fn encFeedForward(r: Reference, layer: usize, comptime norm_name: []const u8, comptime ff_name: []const u8, x: []f32, T: usize) !void {
        const gpa = r.gpa;
        const d = r.c.enc_hidden;
        const ff = r.c.enc_ff;
        const h = try r.encNormed(layer, norm_name ++ ".weight", d, x, r.c.enc_rms_eps);
        defer gpa.free(h);
        const gate = try gpa.alloc(f32, T * ff);
        defer gpa.free(gate);
        const up = try gpa.alloc(f32, T * ff);
        defer gpa.free(up);
        try r.encProject(layer, ff_name ++ ".gate_proj", h, gate, T, d, ff, true);
        try r.encProject(layer, ff_name ++ ".up_proj", h, up, T, d, ff, true);
        for (gate, up) |*g, u| g.* = host.silu(g.*) * u;
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.encProject(layer, ff_name ++ ".down_proj", gate, out, T, ff, d, true);
        for (x, out) |*v, o| v.* += 0.5 * o;
    }

    fn encAttention(r: Reference, layer: usize, x: []f32, T: usize) !void {
        const gpa = r.gpa;
        const d = r.c.enc_hidden;
        const H = r.c.enc_heads;
        const D = r.c.enc_head_dim;
        const h = try r.encNormed(layer, "norm_self_att.weight", d, x, r.c.enc_rms_eps);
        defer gpa.free(h);
        const q = try gpa.alloc(f32, T * d);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, T * d);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, T * d);
        defer gpa.free(v);
        try r.encProject(layer, "self_attn.linear_q", h, q, T, d, d, false);
        try r.encProject(layer, "self_attn.linear_k", h, k, T, d, d, false);
        try r.encProject(layer, "self_attn.linear_v", h, v, T, d, d, false);

        const qn = try r.encTensor(layer, "self_attn.q_norm.weight", &.{D});
        defer gpa.free(qn);
        const kn = try r.encTensor(layer, "self_attn.k_norm.weight", &.{D});
        defer gpa.free(kn);
        host.rmsNorm(q, D, qn, r.c.enc_rms_eps);
        host.rmsNorm(k, D, kn, r.c.enc_rms_eps);
        for (0..T) |t| {
            host.ropeHalfSplit(q[t * d ..][0..d], H, D, t, r.c.enc_rope_theta);
            host.ropeHalfSplit(k[t * d ..][0..d], H, D, t, r.c.enc_rope_theta);
        }

        const mixed = try gpa.alloc(f32, T * d);
        defer gpa.free(mixed);
        const scores = try gpa.alloc(f32, T);
        defer gpa.free(scores);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        for (0..H) |head| {
            const at = head * D;
            for (0..T) |i| {
                const qr = q[i * d + at ..][0..D];
                var top: f32 = -std.math.inf(f32);
                for (scores, 0..) |*s, j| {
                    s.* = host.dot(qr, k[j * d + at ..][0..D]) * scale;
                    top = @max(top, s.*);
                }
                var total: f32 = 0;
                for (scores) |*s| {
                    s.* = @exp(s.* - top);
                    total += s.*;
                }
                const out = mixed[i * d + at ..][0..D];
                @memset(out, 0);
                for (scores, 0..) |s, j| {
                    const weight = s / total;
                    for (out, v[j * d + at ..][0..D]) |*o, val| o.* += weight * val;
                }
            }
        }
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.encProject(layer, "self_attn.linear_out", mixed, out, T, d, d, true);
        for (x, out) |*a, o| a.* += o;
    }

    fn encConv(r: Reference, layer: usize, x: []f32, T: usize) !void {
        const gpa = r.gpa;
        const d = r.c.enc_hidden;
        const K = r.c.conv_kernel;
        const h = try r.encNormed(layer, "norm_conv.weight", d, x, r.c.enc_rms_eps);
        defer gpa.free(h);
        const wide = try gpa.alloc(f32, T * 2 * d);
        defer gpa.free(wide);
        try r.encProject(layer, "conv.pointwise_conv1", h, wide, T, d, 2 * d, true);
        const gated = try gpa.alloc(f32, T * d);
        defer gpa.free(gated);
        for (0..T) |t| for (0..d) |ch| {
            gated[t * d + ch] = wide[t * 2 * d + ch] * host.sigmoid(wide[t * 2 * d + d + ch]);
        };
        const dw_w = try r.encTensor(layer, "conv.depthwise_conv.weight", &.{ d, K });
        defer gpa.free(dw_w);
        const dw_b = try r.encTensor(layer, "conv.depthwise_conv.bias", &.{d});
        defer gpa.free(dw_b);
        const co = try gpa.alloc(f32, T * d);
        defer gpa.free(co);
        for (0..T) |t| for (0..d) |ch| {
            var sum: f32 = dw_b[ch];
            for (0..K) |k| {
                const src = t + k;
                if (src < K / 2 or src - K / 2 >= T) continue;
                sum += dw_w[ch * K + k] * gated[(src - K / 2) * d + ch];
            }
            co[t * d + ch] = host.silu(sum);
        };
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.encProject(layer, "conv.pointwise_conv2", co, out, T, d, d, true);
        for (x, out) |*a, o| a.* += o;
    }

    /// Runs the full bridge + cross-KV precomputation + autoregressive greedy decoder on CPU f32.
    pub fn decodeGreedy(
        r: Reference,
        enc_out: []const f32,
        T: usize,
        prompt: []const u32,
        max_gen: usize,
    ) ![]u32 {
        const gpa = r.gpa;
        const dh = r.c.dec_hidden;
        const eh = r.c.enc_hidden;
        const H = r.c.dec_heads;
        const Hkv = r.c.dec_kv_heads;
        const D = r.c.dec_head_dim;
        const ff = r.c.dec_ff;
        const L = r.c.dec_layers;
        const V = r.c.vocab_size;
        const max_steps = prompt.len + max_gen;

        const bridge_w = try r.get("transf_decoder._decoder.encoder_bridge.weight", &.{ dh, eh });
        defer gpa.free(bridge_w);
        const enc_proj = try gpa.alloc(f32, T * dh);
        defer gpa.free(enc_proj);
        host.linear(bridge_w, null, enc_out, enc_proj, T, eh, dh);

        const embed_w = try r.get("transf_decoder._decoder.embedding.token_embedding.weight", &.{ V, dh });
        defer gpa.free(embed_w);
        const final_w = try r.get("transf_decoder._decoder.final_norm.weight", &.{dh});
        defer gpa.free(final_w);

        const DecLayer = struct {
            sn: []f32,
            sq: []f32,
            sk: []f32,
            sv: []f32,
            so: []f32,
            sqn: []f32,
            skn: []f32,
            cn: []f32,
            cq: []f32,
            co: []f32,
            cqn: []f32,
            fn_: []f32,
            fg: []f32,
            fu: []f32,
            fd: []f32,
            cross_k: []f32,
            cross_v: []f32,
            self_k: []f32,
            self_v: []f32,
        };
        const layers = try gpa.alloc(DecLayer, L);
        defer {
            for (layers) |lw| {
                gpa.free(lw.sn);
                gpa.free(lw.sq);
                gpa.free(lw.sk);
                gpa.free(lw.sv);
                gpa.free(lw.so);
                gpa.free(lw.sqn);
                gpa.free(lw.skn);
                gpa.free(lw.cn);
                gpa.free(lw.cq);
                gpa.free(lw.co);
                gpa.free(lw.cqn);
                gpa.free(lw.fn_);
                gpa.free(lw.fg);
                gpa.free(lw.fu);
                gpa.free(lw.fd);
                gpa.free(lw.cross_k);
                gpa.free(lw.cross_v);
                gpa.free(lw.self_k);
                gpa.free(lw.self_v);
            }
            gpa.free(layers);
        }
        const kv_w = Hkv * D;
        for (layers, 0..) |*lw, l| {
            const ck_w = try r.decTensor(l, "cross_attention.k_proj.weight", &.{ dh, dh });
            defer gpa.free(ck_w);
            const ckn = try r.decTensor(l, "cross_attention.k_norm.weight", &.{D});
            defer gpa.free(ckn);
            const cv_w = try r.decTensor(l, "cross_attention.v_proj.weight", &.{ dh, dh });
            defer gpa.free(cv_w);

            const cross_k = try gpa.alloc(f32, T * dh);
            host.linear(ck_w, null, enc_proj, cross_k, T, dh, dh);
            host.rmsNorm(cross_k, D, ckn, r.c.dec_rms_eps);
            const cross_v = try gpa.alloc(f32, T * dh);
            host.linear(cv_w, null, enc_proj, cross_v, T, dh, dh);

            lw.* = .{
                .sn = try r.decTensor(l, "self_norm.weight", &.{dh}),
                .sq = try r.decTensor(l, "self_attention.q_proj.weight", &.{ dh, dh }),
                .sk = try r.decTensor(l, "self_attention.k_proj.weight", &.{ kv_w, dh }),
                .sv = try r.decTensor(l, "self_attention.v_proj.weight", &.{ kv_w, dh }),
                .so = try r.decTensor(l, "self_attention.o_proj.weight", &.{ dh, dh }),
                .sqn = try r.decTensor(l, "self_attention.q_norm.weight", &.{D}),
                .skn = try r.decTensor(l, "self_attention.k_norm.weight", &.{D}),
                .cn = try r.decTensor(l, "cross_norm.weight", &.{dh}),
                .cq = try r.decTensor(l, "cross_attention.q_proj.weight", &.{ dh, dh }),
                .co = try r.decTensor(l, "cross_attention.o_proj.weight", &.{ dh, dh }),
                .cqn = try r.decTensor(l, "cross_attention.q_norm.weight", &.{D}),
                .fn_ = try r.decTensor(l, "ffn_norm.weight", &.{dh}),
                .fg = try r.decTensor(l, "ffn.gate_proj.weight", &.{ ff, dh }),
                .fu = try r.decTensor(l, "ffn.up_proj.weight", &.{ ff, dh }),
                .fd = try r.decTensor(l, "ffn.down_proj.weight", &.{ dh, ff }),
                .cross_k = cross_k,
                .cross_v = cross_v,
                .self_k = try gpa.alloc(f32, max_steps * kv_w),
                .self_v = try gpa.alloc(f32, max_steps * kv_w),
            };
        }

        const x = try gpa.alloc(f32, dh);
        defer gpa.free(x);
        const hn = try gpa.alloc(f32, dh);
        defer gpa.free(hn);
        const q = try gpa.alloc(f32, dh);
        defer gpa.free(q);
        const att = try gpa.alloc(f32, dh);
        defer gpa.free(att);
        const proj = try gpa.alloc(f32, dh);
        defer gpa.free(proj);
        const gate = try gpa.alloc(f32, ff);
        defer gpa.free(gate);
        const up = try gpa.alloc(f32, ff);
        defer gpa.free(up);
        const scores_self = try gpa.alloc(f32, max_steps);
        defer gpa.free(scores_self);
        const scores_cross = try gpa.alloc(f32, T);
        defer gpa.free(scores_cross);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const gqa_groups = H / Hkv;

        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(gpa);

        var cur_tok: u32 = prompt[0];
        for (0..max_steps) |pos| {
            @memcpy(x, embed_w[cur_tok * dh ..][0..dh]);
            for (layers) |*lw| {
                @memcpy(hn, x);
                host.rmsNorm(hn, dh, lw.sn, r.c.dec_rms_eps);
                host.linear(lw.sq, null, hn, q, 1, dh, dh);
                const k_dst = lw.self_k[pos * kv_w ..][0..kv_w];
                const v_dst = lw.self_v[pos * kv_w ..][0..kv_w];
                host.linear(lw.sk, null, hn, k_dst, 1, dh, kv_w);
                host.linear(lw.sv, null, hn, v_dst, 1, dh, kv_w);
                host.rmsNorm(q, D, lw.sqn, r.c.dec_rms_eps);
                host.rmsNorm(k_dst, D, lw.skn, r.c.dec_rms_eps);
                host.ropeHalfSplit(q, H, D, pos, r.c.dec_rope_theta);
                host.ropeHalfSplit(k_dst, Hkv, D, pos, r.c.dec_rope_theta);

                const slen = pos + 1;
                for (0..H) |h| {
                    const kvh = h / gqa_groups;
                    const qh = q[h * D ..][0..D];
                    var top: f32 = -std.math.inf(f32);
                    for (0..slen) |s| {
                        const kh = lw.self_k[s * kv_w + kvh * D ..][0..D];
                        const sc = host.dot(qh, kh) * scale;
                        scores_self[s] = sc;
                        top = @max(top, sc);
                    }
                    var sum_e: f32 = 0;
                    for (scores_self[0..slen]) |*s| {
                        s.* = @exp(s.* - top);
                        sum_e += s.*;
                    }
                    const dst = att[h * D ..][0..D];
                    @memset(dst, 0);
                    for (scores_self[0..slen], 0..) |w_e, s| {
                        const p = w_e / sum_e;
                        const vh = lw.self_v[s * kv_w + kvh * D ..][0..D];
                        for (dst, vh) |*o, val| o.* += p * val;
                    }
                }
                host.linear(lw.so, null, att, proj, 1, dh, dh);
                for (x, proj) |*a, p| a.* += p;

                @memcpy(hn, x);
                host.rmsNorm(hn, dh, lw.cn, r.c.dec_rms_eps);
                host.linear(lw.cq, null, hn, q, 1, dh, dh);
                host.rmsNorm(q, D, lw.cqn, r.c.dec_rms_eps);
                for (0..H) |h| {
                    const at = h * D;
                    const qh = q[at..][0..D];
                    var top: f32 = -std.math.inf(f32);
                    for (scores_cross, 0..) |*sc, s| {
                        sc.* = host.dot(qh, lw.cross_k[s * dh + at ..][0..D]) * scale;
                        top = @max(top, sc.*);
                    }
                    var sum_e: f32 = 0;
                    for (scores_cross) |*sc| {
                        sc.* = @exp(sc.* - top);
                        sum_e += sc.*;
                    }
                    const dst = att[at..][0..D];
                    @memset(dst, 0);
                    for (scores_cross, 0..) |w_e, s| {
                        const p = w_e / sum_e;
                        const vh = lw.cross_v[s * dh + at ..][0..D];
                        for (dst, vh) |*o, val| o.* += p * val;
                    }
                }
                host.linear(lw.co, null, att, proj, 1, dh, dh);
                for (x, proj) |*a, p| a.* += p;

                @memcpy(hn, x);
                host.rmsNorm(hn, dh, lw.fn_, r.c.dec_rms_eps);
                host.linear(lw.fg, null, hn, gate, 1, dh, ff);
                host.linear(lw.fu, null, hn, up, 1, dh, ff);
                for (gate, up) |*g, u| g.* = host.silu(g.*) * u;
                host.linear(lw.fd, null, gate, proj, 1, ff, dh);
                for (x, proj) |*a, p| a.* += p;
            }

            if (pos + 1 < prompt.len) {
                cur_tok = prompt[pos + 1];
                continue;
            }
            host.rmsNorm(x, dh, final_w, r.c.dec_rms_eps);
            var best_id: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (0..V) |vi| {
                const sc = host.dot(x, embed_w[vi * dh ..][0..dh]);
                if (sc > best_val) {
                    best_val = sc;
                    best_id = @intCast(vi);
                }
            }
            if (best_id == tok.tok_eos or out_tokens.items.len >= max_gen) break;
            try out_tokens.append(gpa, best_id);
            cur_tok = best_id;
        }
        return out_tokens.toOwnedSlice(gpa);
    }

    fn get(r: Reference, name: []const u8, shape: []const usize) ![]f32 {
        return host.tensor(r.gpa, r.store, name, shape);
    }

    fn encTensor(r: Reference, layer: usize, suffix: []const u8, shape: []const usize) ![]f32 {
        var name: [128]u8 = undefined;
        return r.get(try std.fmt.bufPrint(&name, "encoder.layers.{d}.{s}", .{ layer, suffix }), shape);
    }

    fn decTensor(r: Reference, layer: usize, suffix: []const u8, shape: []const usize) ![]f32 {
        var name: [128]u8 = undefined;
        return r.get(try std.fmt.bufPrint(&name, "transf_decoder._decoder.layers.{d}.{s}", .{ layer, suffix }), shape);
    }

    fn encNormed(r: Reference, layer: usize, norm_name: []const u8, width: usize, x: []const f32, eps: f32) ![]f32 {
        const w = try r.encTensor(layer, norm_name, &.{width});
        defer r.gpa.free(w);
        const h = try r.gpa.dupe(f32, x);
        host.rmsNorm(h, width, w, eps);
        return h;
    }

    fn encProject(r: Reference, layer: usize, name: []const u8, in: []const f32, out: []f32, rows: usize, n: usize, m: usize, has_bias: bool) !void {
        var buf: [128]u8 = undefined;
        const w = try r.get(try std.fmt.bufPrint(&buf, "encoder.layers.{d}.{s}.weight", .{ layer, name }), &.{ m, n });
        defer r.gpa.free(w);
        const b: ?[]f32 = if (has_bias) try r.get(try std.fmt.bufPrint(&buf, "encoder.layers.{d}.{s}.bias", .{ layer, name }), &.{m}) else null;
        defer if (b) |bp| r.gpa.free(bp);
        host.linear(w, b, in, out, rows, n, m);
    }
};

test "halved and encodedFrames match Cohere subsampling formula" {
    try std.testing.expectEqual(@as(usize, 126), encodedFrames(1002));
    try std.testing.expectEqual(@as(usize, 3), encodedFrames(20));
    try std.testing.expectEqual(@as(usize, 1), encodedFrames(2));
}
