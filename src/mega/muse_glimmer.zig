//! Muse Glimmer (`muse_glimmer` / `muse_glimmer_text`, 30B & 1.5-30B):
//! dense 52-layer SwiGLU transformer with 3:1 sliding-window (W=2048, RoPE 500k)
//! / full (NoPE) GQA (32Q/2KV, d=128), scale-free embed/QK RMSNorm with FP32 Q scale,
//! sigmoid attention output gate, centered (1+w) pre/post RMSNorms, and scaled
//! tanh-softcapped logits.
const std = @import("std");
const ir = @import("ir.zig");
const chat = @import("chat.zig");
const liquid = @import("lfm3.zig");
const Allocator = std.mem.Allocator;

pub const Checkpoint = liquid.Checkpoint;

pub const LayerType = enum {
    sliding_attention,
    full_attention,
};

pub const Config = struct {
    model_type: []const u8,
    hidden: u32,
    intermediate: u32,
    layers: []const LayerType,
    layer_rope_theta: []const f64,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    attention_bias: bool,
    sliding_window: u32,
    rms_norm_eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcapping: f32,
    tie_word_embeddings: bool,
    vocab: u32,
    eos: []const u32,
    max_context: u32,
};

const RopeParametersRaw = struct {
    rope_theta: ?f64 = null,
    rope_type: ?[]const u8 = null,
};

const TextRaw = struct {
    model_type: []const u8 = "muse_glimmer_text",
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    layer_types: ?[]const LayerType = null,
    layer_rope_theta: ?[]const f64 = null,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: ?u32 = null,
    attention_bias: bool = false,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: ?f32 = null,
    qk_scale_factor: f32 = 1.0,
    output_multiplier: f32 = 1.0,
    final_logit_softcapping: f32 = 0.0,
    rope_theta: ?f64 = null,
    rope_parameters: ?RopeParametersRaw = null,
    tie_word_embeddings: ?bool = null,
    vocab_size: u32,
    max_position_embeddings: u32 = 131072,
    eos_token_id: ?std.json.Value = null,
};

fn positive(x: f64) bool {
    return std.math.isFinite(x) and x > 0;
}

fn nonNegativeFinite(x: f64) bool {
    return std.math.isFinite(x) and x >= 0;
}

fn tokenId(value: std.json.Value, vocab: u32) !u32 {
    if (value != .integer or value.integer < 0 or value.integer >= vocab) return error.InvalidEos;
    return @intCast(value.integer);
}

fn appendEos(a: Allocator, out: *std.ArrayList(u32), value: std.json.Value, vocab: u32) !void {
    switch (value) {
        .integer => {
            const id = try tokenId(value, vocab);
            if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
        },
        .array => |arr| for (arr.items) |elem| {
            const id = try tokenId(elem, vocab);
            if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
        },
        else => return error.InvalidEos,
    }
}

pub fn parse(a: Allocator, bytes: []const u8) !Config {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    if (root != .object) return error.InvalidConfig;
    const obj = root.object;
    const outer_mt = switch (obj.get("model_type") orelse return error.MissingConfigField) {
        .string => |s| s,
        else => return error.InvalidConfig,
    };

    var outer_eos: ?std.json.Value = null;
    var outer_tie: ?bool = null;
    const text_val: std.json.Value = if (std.mem.eql(u8, outer_mt, "muse_glimmer")) blk: {
        outer_eos = obj.get("eos_token_id");
        if (outer_eos == null) if (obj.get("generation_config")) |gc| {
            if (gc == .object) outer_eos = gc.object.get("eos_token_id");
        };
        if (obj.get("tie_word_embeddings")) |tv| if (tv == .bool) {
            outer_tie = tv.bool;
        };
        break :blk obj.get("text_config") orelse return error.MissingTextConfig;
    } else if (std.mem.eql(u8, outer_mt, "muse_glimmer_text"))
        root
    else
        return error.NotMuseGlimmer;

    const r = try std.json.parseFromValueLeaky(TextRaw, a, text_val, .{ .ignore_unknown_fields = true });
    if (!std.mem.eql(u8, r.model_type, "muse_glimmer_text") and !std.mem.eql(u8, r.model_type, "muse_glimmer"))
        return error.NotMuseGlimmer;

    const head_dim = r.head_dim orelse if (r.num_attention_heads != 0 and r.hidden_size % r.num_attention_heads == 0)
        r.hidden_size / r.num_attention_heads
    else
        return error.InvalidConfig;

    if (r.hidden_size == 0 or r.intermediate_size == 0 or r.num_hidden_layers == 0 or
        r.num_attention_heads == 0 or r.num_key_value_heads == 0 or
        r.num_attention_heads % r.num_key_value_heads != 0 or
        head_dim == 0 or head_dim % 2 != 0 or head_dim > 256 or
        r.vocab_size == 0 or r.max_position_embeddings == 0 or
        r.sliding_window == 1 or r.attention_bias or
        !positive(r.rms_norm_eps) or
        !positive(r.qk_scale_factor) or
        !positive(r.output_multiplier) or
        !nonNegativeFinite(r.final_logit_softcapping))
        return error.InvalidConfig;

    const post_eps = r.post_norm_eps orelse r.rms_norm_eps;
    if (!positive(post_eps)) return error.InvalidConfig;

    const base_theta = if (r.rope_parameters) |rp|
        rp.rope_theta orelse r.rope_theta orelse 500000.0
    else
        r.rope_theta orelse 500000.0;
    if (!positive(base_theta)) return error.InvalidConfig;

    const layers = if (r.layer_types) |lt| blk: {
        if (lt.len != r.num_hidden_layers) return error.InvalidConfig;
        break :blk lt;
    } else blk: {
        const lt = try a.alloc(LayerType, r.num_hidden_layers);
        for (lt, 0..) |*slot, i| slot.* = if ((i + 1) % 4 == 0) .full_attention else .sliding_attention;
        break :blk lt;
    };

    const thetas = if (r.layer_rope_theta) |lt| blk: {
        if (lt.len != r.num_hidden_layers) return error.InvalidConfig;
        for (lt) |th| if (!nonNegativeFinite(th)) return error.InvalidConfig;
        break :blk lt;
    } else blk: {
        const lt = try a.alloc(f64, r.num_hidden_layers);
        for (lt, layers) |*slot, kind| slot.* = if (kind == .sliding_attention) base_theta else 0.0;
        break :blk lt;
    };

    for (layers) |kind| {
        if (kind == .sliding_attention and r.sliding_window < 2) return error.InvalidConfig;
    }

    var eos: std.ArrayList(u32) = .empty;
    if (r.eos_token_id) |ev| try appendEos(a, &eos, ev, r.vocab_size);
    if (outer_eos) |ev| try appendEos(a, &eos, ev, r.vocab_size);

    return .{
        .model_type = if (std.mem.eql(u8, outer_mt, "muse_glimmer")) "muse_glimmer" else "muse_glimmer_text",
        .hidden = r.hidden_size,
        .intermediate = r.intermediate_size,
        .layers = layers,
        .layer_rope_theta = thetas,
        .heads = r.num_attention_heads,
        .kv_heads = r.num_key_value_heads,
        .head_dim = head_dim,
        .attention_bias = r.attention_bias,
        .sliding_window = r.sliding_window,
        .rms_norm_eps = r.rms_norm_eps,
        .post_norm_eps = post_eps,
        .qk_scale_factor = r.qk_scale_factor,
        .output_multiplier = r.output_multiplier,
        .final_logit_softcapping = r.final_logit_softcapping,
        .tie_word_embeddings = r.tie_word_embeddings orelse outer_tie orelse false,
        .vocab = r.vocab_size,
        .eos = eos.items,
        .max_context = r.max_position_embeddings,
    };
}

fn ropeFrequencies(a: Allocator, dim: u32, theta: f64) ![]f32 {
    const out = try a.alloc(f32, dim / 2);
    for (out, 0..) |*dst, j| {
        dst.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(dim))));
    }
    return out;
}

pub fn detectPrefix(cp: Checkpoint) []const u8 {
    if (cp.has(cp.context, "language_model.model.embed_tokens.weight")) return "language_model.model.";
    if (cp.has(cp.context, "model.language_model.embed_tokens.weight")) return "model.language_model.";
    if (cp.has(cp.context, "model.embed_tokens.weight")) return "model.";
    return "";
}

pub fn lmHeadWeightName(cp: Checkpoint, prefix: []const u8) []const u8 {
    if (std.mem.eql(u8, prefix, "language_model.model.") and cp.has(cp.context, "language_model.lm_head.weight"))
        return "language_model.lm_head.weight";
    if (cp.has(cp.context, "lm_head.weight")) return "lm_head.weight";
    if (cp.has(cp.context, "language_model.lm_head.weight")) return "language_model.lm_head.weight";
    return "lm_head.weight";
}

pub fn build(gpa: Allocator, config_bytes: []const u8, checkpoint: Checkpoint) !ir.Program {
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const a = b.allocator();
    const c = try parse(a, config_bytes);
    const prefix = detectPrefix(checkpoint);

    const h = c.hidden;
    const inter = c.intermediate;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;

    var theta_vals: std.ArrayList(f64) = .empty;
    var theta_tables: std.ArrayList(ir.TableId) = .empty;
    const layer_tables = try a.alloc(?ir.TableId, c.layers.len);
    for (c.layer_rope_theta, layer_tables) |th, *dst| {
        if (th == 0.0) {
            dst.* = null;
            continue;
        }
        var found: ?ir.TableId = null;
        for (theta_vals.items, theta_tables.items) |prev, tid| {
            if (prev == th) {
                found = tid;
                break;
            }
        }
        if (found == null) {
            const tid = try b.table(try ropeFrequencies(a, c.head_dim, th));
            try theta_vals.append(a, th);
            try theta_tables.append(a, tid);
            found = tid;
        }
        dst.* = found;
    }

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const x = try b.state(.{ .name = "hidden", .kind = .scratch, .width = h });
    const x_embed = try b.state(.{ .name = "embed", .kind = .scratch, .width = h });
    const x_norm = try b.state(.{ .name = "norm", .kind = .scratch, .width = h });
    const branch_out = try b.state(.{ .name = "branch_out", .kind = .scratch, .width = h });
    const branch_norm = try b.state(.{ .name = "branch_norm", .kind = .scratch, .width = h });

    const q_raw = try b.state(.{ .name = "q_raw", .kind = .scratch, .width = q_dim });
    const q_gate = try b.state(.{ .name = "q_gate", .kind = .scratch, .width = q_dim });
    const k_buf = try b.state(.{ .name = "k", .kind = .scratch, .width = kv_dim });
    const v_buf = try b.state(.{ .name = "v", .kind = .scratch, .width = kv_dim });
    const att_out = try b.state(.{ .name = "att", .kind = .scratch, .width = q_dim });
    const att_gated = try b.state(.{ .name = "att_gated", .kind = .scratch, .width = q_dim });

    const ffn_gate = try b.state(.{ .name = "ffn_gate", .kind = .scratch, .width = inter });
    const ffn_up = try b.state(.{ .name = "ffn_up", .kind = .scratch, .width = inter });
    const ffn_act = try b.state(.{ .name = "ffn_act", .kind = .scratch, .width = inter });

    const logits_raw = try b.state(.{ .name = "logits_raw", .kind = .scratch, .width = c.vocab });
    const logits_scaled = if (c.output_multiplier != 1.0 and c.final_logit_softcapping > 0.0)
        try b.state(.{ .name = "logits_scaled", .kind = .scratch, .width = c.vocab })
    else
        logits_raw;
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    // Embed + scale-free RMSNormNoScale (embed_norm).
    const embed_w = try b.weight(try b.print("{s}embed_tokens.weight", .{prefix}), &.{ c.vocab, h });
    try b.op(.{ .embed = .{ .table = embed_w, .tokens = b.view(tokens), .out = b.view(x_embed) } });
    try b.op(.{ .rmsnorm = .{ .x = b.view(x_embed), .weight = null, .out = b.view(x), .group = h, .eps = c.rms_norm_eps } });
    // Matches oMLX/Transformers: vision embeddings replace the post-embed_norm hidden tensor.
    try b.setEmbedHook(b.view(x));

    // RoPE is linear, so folding qk_scale_factor into attn_scale is exact and eliminates 52 launch ops.
    const attn_scale: f32 = c.qk_scale_factor / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    for (c.layers, layer_tables, 0..) |layer_type, rope_table, idx| {
        const layer: u32 = @intCast(idx);
        const in_norm_w = try b.weight(try b.print("{s}layers.{d}.input_layernorm.weight", .{ prefix, layer }), &.{h});
        try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = in_norm_w, .out = b.view(x_norm), .group = h, .eps = c.rms_norm_eps, .add_one = true } });

        const w_q = try b.weight(try b.print("{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, layer }), &.{ q_dim, h });
        const w_k = try b.weight(try b.print("{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
        const w_v = try b.weight(try b.print("{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
        const w_g = try b.weight(try b.print("{s}layers.{d}.self_attn.gate_proj.weight", .{ prefix, layer }), &.{ q_dim, h });
        const w_o = try b.weight(try b.print("{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, layer }), &.{ h, q_dim });
        try b.op(.{ .linear = .{ .w = w_q, .x = b.view(x_norm), .out = b.view(q_raw) } });
        try b.op(.{ .linear = .{ .w = w_k, .x = b.view(x_norm), .out = b.view(k_buf) } });
        try b.op(.{ .linear = .{ .w = w_v, .x = b.view(x_norm), .out = b.view(v_buf) } });
        try b.op(.{ .linear = .{ .w = w_g, .x = b.view(x_norm), .out = b.view(q_gate) } });

        // Scale-free in-place QK RMSNorm (qk_scale_factor folded into attn_scale).
        try b.op(.{ .rmsnorm = .{ .x = b.view(q_raw), .weight = null, .out = b.view(q_raw), .group = c.head_dim, .eps = c.rms_norm_eps } });
        try b.op(.{ .rmsnorm = .{ .x = b.view(k_buf), .weight = null, .out = b.view(k_buf), .group = c.head_dim, .eps = c.rms_norm_eps } });

        if (rope_table) |tid| {
            try b.op(.{ .rope = .{ .x = b.view(q_raw), .heads = c.heads, .dim = c.head_dim, .rot = c.head_dim, .freqs = tid } });
            try b.op(.{ .rope = .{ .x = b.view(k_buf), .heads = c.kv_heads, .dim = c.head_dim, .rot = c.head_dim, .freqs = tid } });
        }

        // Sliding layers use a ring with +32 slack so DFlash2 verify rollback cannot clobber visible slots.
        const k_cache = if (layer_type == .sliding_attention)
            try b.state(.{ .name = try b.print("k{d}", .{layer}), .kind = .ring, .width = kv_dim, .horizon = c.sliding_window + 32 })
        else
            try b.state(.{ .name = try b.print("k{d}", .{layer}), .kind = .sequence, .width = kv_dim });
        const v_cache = if (layer_type == .sliding_attention)
            try b.state(.{ .name = try b.print("v{d}", .{layer}), .kind = .ring, .width = kv_dim, .horizon = c.sliding_window + 32 })
        else
            try b.state(.{ .name = try b.print("v{d}", .{layer}), .kind = .sequence, .width = kv_dim });

        try b.op(.{ .store = .{ .src = b.view(k_buf), .dst = k_cache } });
        try b.op(.{ .store = .{ .src = b.view(v_buf), .dst = v_cache } });
        try b.op(.{ .attention = .{
            .q = b.view(q_raw),
            .keys = k_cache,
            .values = v_cache,
            .out = b.view(att_out),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .dim = c.head_dim,
            .window = if (layer_type == .sliding_attention) c.sliding_window else 0,
            .scale = attn_scale,
        } });

        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(att_out), .b = b.view(q_gate), .b_act = .sigmoid, .out = b.view(att_gated) } });
        try b.op(.{ .linear = .{ .w = w_o, .x = b.view(att_gated), .out = b.view(branch_out) } });

        const post_attn_w = try b.weight(try b.print("{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, layer }), &.{h});
        try b.op(.{ .rmsnorm = .{ .x = b.view(branch_out), .weight = post_attn_w, .out = b.view(branch_norm), .group = h, .eps = c.post_norm_eps, .add_one = true } });
        try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(branch_norm), .out = b.view(x) } });

        const pre_ffn_w = try b.weight(try b.print("{s}layers.{d}.pre_feedforward_layernorm.weight", .{ prefix, layer }), &.{h});
        try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = pre_ffn_w, .out = b.view(x_norm), .group = h, .eps = c.rms_norm_eps, .add_one = true } });

        const w_gate = try b.weight(try b.print("{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, layer }), &.{ inter, h });
        const w_up = try b.weight(try b.print("{s}layers.{d}.mlp.up_proj.weight", .{ prefix, layer }), &.{ inter, h });
        const w_down = try b.weight(try b.print("{s}layers.{d}.mlp.down_proj.weight", .{ prefix, layer }), &.{ h, inter });
        try b.op(.{ .linear = .{ .w = w_gate, .x = b.view(x_norm), .out = b.view(ffn_gate) } });
        try b.op(.{ .linear = .{ .w = w_up, .x = b.view(x_norm), .out = b.view(ffn_up) } });
        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(ffn_gate), .b = b.view(ffn_up), .a_act = .silu, .out = b.view(ffn_act) } });
        try b.op(.{ .linear = .{ .w = w_down, .x = b.view(ffn_act), .out = b.view(branch_out) } });

        const post_ffn_w = try b.weight(try b.print("{s}layers.{d}.post_feedforward_layernorm.weight", .{ prefix, layer }), &.{h});
        try b.op(.{ .rmsnorm = .{ .x = b.view(branch_out), .weight = post_ffn_w, .out = b.view(branch_norm), .group = h, .eps = c.post_norm_eps, .add_one = true } });
        try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(branch_norm), .out = b.view(x) } });

        // 0-indexed decoder layer traces matching DFlash2 `target_layer_ids = [1, 13, 25, 37, 49]`.
        try b.trace(b.view(x));
    }

    const head = b.mark();
    const final_norm_w = try b.weight(try b.print("{s}norm.weight", .{prefix}), &.{h});
    try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = final_norm_w, .out = b.view(x_norm), .group = h, .eps = c.rms_norm_eps } });
    try b.setDraftFinalNorm(b.view(x_norm));

    const lm_head_w = if (c.tie_word_embeddings)
        embed_w
    else
        try b.weight(lmHeadWeightName(checkpoint, prefix), &.{ c.vocab, h });

    if (c.output_multiplier != 1.0 and c.final_logit_softcapping > 0.0) {
        try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(x_norm), .out = b.view(logits_raw) } });
        try b.op(.{ .activate = .{ .kind = .identity, .x = b.view(logits_raw), .out = b.view(logits_scaled), .scale = c.output_multiplier } });
        try b.op(.{ .row_transform = .{ .x = b.view(logits_scaled), .out = b.view(logits), .transform = .{ .softcap = c.final_logit_softcapping } } });
    } else if (c.output_multiplier != 1.0) {
        try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(x_norm), .out = b.view(logits_raw) } });
        try b.op(.{ .activate = .{ .kind = .identity, .x = b.view(logits_raw), .out = b.view(logits), .scale = c.output_multiplier } });
    } else if (c.final_logit_softcapping > 0.0) {
        try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(x_norm), .out = b.view(logits_raw) } });
        try b.op(.{ .row_transform = .{ .x = b.view(logits_raw), .out = b.view(logits), .transform = .{ .softcap = c.final_logit_softcapping } } });
    } else {
        try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(x_norm), .out = b.view(logits) } });
    }
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    return b.finish(.{
        .model_type = c.model_type,
        .vocab = c.vocab,
        .eos = c.eos,
        .max_context = c.max_context,
    }, head, b.view(tokens), b.view(logits), b.view(next));
}

// Muse Glimmer chat template (text-only turns; mirrors chat_template.jinja).
pub const chat_template: chat.Template = .{
    .render = renderChat,
    .next_turn = nextTurn,
    .think_open = "<|start|>assistant to=self<|message|>",
    .think_close = "<|eom|><|start|>assistant to=user<|message|>",
    .starts_in_think = false,
};

fn writeEscaped(out: *std.ArrayList(u8), a: Allocator, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "<|")) {
            try out.appendSlice(a, "< |");
            i += 2;
        } else if (std.mem.startsWith(u8, text[i..], "<image>")) {
            try out.appendSlice(a, "< image>");
            i += 7;
        } else if (std.mem.startsWith(u8, text[i..], "<video>")) {
            try out.appendSlice(a, "< video>");
            i += 7;
        } else {
            try out.append(a, text[i]);
            i += 1;
        }
    }
}

const system_preamble = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
const system_recipients =
    "\n\nUse the appropriate recipient for each message:\n\n" ++
    "- \"self\": private reasoning and tool planning.\n" ++
    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
    "# Valid recipients: \"self\", \"commentary\", \"user\".";

fn effortNumber(thinking: bool) []const u8 {
    return if (thinking) "256" else "8";
}

fn writeSystemBlock(out: *std.ArrayList(u8), a: Allocator, user_sys: ?[]const u8, thinking: bool) !void {
    try out.appendSlice(a, "<|begin_of_text|><|start|>system<|message|>");
    try out.appendSlice(a, system_preamble);
    if (user_sys) |sys| {
        const trimmed = chat.trim(sys);
        if (trimmed.len > 0) {
            try writeEscaped(out, a, trimmed);
            try out.appendSlice(a, "\n\n");
        }
    }
    try out.print(a, "Reasoning strength: {s}.", .{effortNumber(thinking)});
    try out.appendSlice(a, system_recipients);
    try out.appendSlice(a, "<|eot|>");
}

fn renderChat(a: Allocator, messages: []const chat.Message, options: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var rest = messages;
    var sys_msg: ?[]const u8 = null;
    if (messages.len > 0 and messages[0].role == .system) {
        sys_msg = messages[0].content;
        rest = messages[1..];
    }
    try writeSystemBlock(&out, a, sys_msg, options.thinking);
    for (rest) |m| switch (m.role) {
        .system => {
            try out.appendSlice(a, "<|start|>system<|message|>");
            try writeEscaped(&out, a, m.content);
            try out.appendSlice(a, "<|eot|>");
        },
        .user => {
            try out.appendSlice(a, "<|start|>user<|message|>");
            try writeEscaped(&out, a, m.content);
            try out.appendSlice(a, "<|eot|>");
        },
        .assistant => {
            try out.appendSlice(a, "<|start|>assistant to=user<|message|>");
            try writeEscaped(&out, a, m.content);
            try out.appendSlice(a, "<|eot|>");
        },
    };
    if (options.generate) try out.appendSlice(a, "<|start|>assistant");
    return out.items;
}

fn nextTurn(a: Allocator, closed: bool, user: []const u8, _: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    if (!closed) try out.appendSlice(a, "<|eot|>");
    try out.appendSlice(a, "<|start|>user<|message|>");
    try writeEscaped(&out, a, user);
    try out.appendSlice(a, "<|eot|><|start|>assistant");
    return out.items;
}

/// Render an initial Muse Glimmer user turn with image `<|patch|>` placeholders.
pub fn renderImageTurn(a: Allocator, system: ?[]const u8, user: []const u8, image_token_counts: []const u32, thinking: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try writeSystemBlock(&out, a, system, thinking);
    try out.appendSlice(a, "<|start|>user<|message|>");
    for (image_token_counts) |count| {
        try out.appendSlice(a, "<|image_start|>");
        for (0..count) |_| try out.appendSlice(a, "<|patch|>");
        try out.appendSlice(a, "<|image_end|>");
    }
    try writeEscaped(&out, a, user);
    try out.appendSlice(a, "<|eot|><|start|>assistant");
    return out.items;
}

fn hasLmModelPrefix(_: *const anyopaque, name: []const u8) bool {
    return std.mem.eql(u8, name, "language_model.model.embed_tokens.weight") or
        std.mem.eql(u8, name, "language_model.lm_head.weight");
}

fn hasModelPrefix(_: *const anyopaque, name: []const u8) bool {
    return std.mem.eql(u8, name, "model.embed_tokens.weight") or
        std.mem.eql(u8, name, "lm_head.weight");
}

test "Muse Glimmer parses text_config wrapper, detects prefixes, and lowers sliding+NoPE layers" {
    const config =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "eos_token_id": [1, 8],
        \\  "text_config": {
        \\    "model_type": "muse_glimmer_text",
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "num_hidden_layers": 4,
        \\    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 32,
        \\    "sliding_window": 16,
        \\    "rms_norm_eps": 1e-5,
        \\    "post_norm_eps": 1e-8,
        \\    "qk_scale_factor": 3.87,
        \\    "output_multiplier": 0.19611613513818404,
        \\    "final_logit_softcapping": 20.0,
        \\    "vocab_size": 1000,
        \\    "max_position_embeddings": 1048576
        \\  }
        \\}
    ;
    var dummy: u8 = 0;
    var p = try build(std.testing.allocator, config, .{ .context = &dummy, .has = hasLmModelPrefix });
    defer p.deinit();

    try std.testing.expectEqualStrings("muse_glimmer", p.meta.model_type);
    try std.testing.expectEqual(@as(u32, 1000), p.meta.vocab);
    try std.testing.expectEqualSlices(u32, &.{ 1, 8 }, p.meta.eos);
    try std.testing.expectEqual(@as(usize, 4), p.traces.len);
    try std.testing.expect(p.embed_hook != null);
    try std.testing.expect(p.draft_final_norm != null);
    try std.testing.expectEqual(@as(usize, 1), p.tables.len);
    try std.testing.expectEqualStrings("language_model.model.embed_tokens.weight", p.weights[0].name);

    var sliding_att: usize = 0;
    var full_att: usize = 0;
    var rope_ops: usize = 0;
    var add_one_norms: usize = 0;
    var noscale_norms: usize = 0;
    var softcaps: usize = 0;
    for (p.ops) |op| switch (op) {
        .attention => |at| {
            if (at.window == 16) sliding_att += 1 else if (at.window == 0) full_att += 1;
        },
        .rope => rope_ops += 1,
        .rmsnorm => |rn| {
            if (rn.add_one) add_one_norms += 1;
            if (rn.weight == null) noscale_norms += 1;
        },
        .row_transform => |rt| if (rt.transform == .softcap) {
            softcaps += 1;
        },
        else => {},
    };
    try std.testing.expectEqual(@as(usize, 3), sliding_att);
    try std.testing.expectEqual(@as(usize, 1), full_att);
    try std.testing.expectEqual(@as(usize, 6), rope_ops);
    try std.testing.expectEqual(@as(usize, 16), add_one_norms);
    try std.testing.expectEqual(@as(usize, 9), noscale_norms);
    try std.testing.expectEqual(@as(usize, 1), softcaps);

    var p2 = try build(std.testing.allocator, config, .{ .context = &dummy, .has = hasModelPrefix });
    defer p2.deinit();
    try std.testing.expectEqualStrings("model.embed_tokens.weight", p2.weights[0].name);
}
