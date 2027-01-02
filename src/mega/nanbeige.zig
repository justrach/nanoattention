//! Nanbeige config and looped transformer IR builder (Nanbeige4.3-3B).
//! Shares physical weights across `num_loops` passes while allocating distinct
//! per-logical-layer KV caches and applying `model.norm` at the end of each pass
//! unless `skip_loop_final_norm` is true.
const std = @import("std");
const ir = @import("ir.zig");
const lfm3 = @import("lfm3.zig");
const chat = @import("chat.zig");
const frontend = @import("frontend.zig");

const Allocator = std.mem.Allocator;

pub const Config = struct {
    model_type: []const u8,
    hidden: u32,
    intermediate: u32,
    layers: u32,
    num_loops: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    eps: f32,
    vocab: u32,
    max_context: u32,
    eos: []u32,
    rope_theta: f64,
    tie_word_embeddings: bool,
    skip_loop_final_norm: bool,
};

fn obj(v: ?std.json.Value) !std.json.ObjectMap {
    const val = v orelse return error.MissingConfigField;
    return switch (val) {
        .object => |o| o,
        else => error.InvalidConfig,
    };
}

fn int(v: ?std.json.Value) !u32 {
    const val = v orelse return error.MissingConfigField;
    return switch (val) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfigInteger,
        else => error.InvalidConfigInteger,
    };
}

fn float(v: ?std.json.Value) !f64 {
    const val = v orelse return error.MissingConfigField;
    return switch (val) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => error.InvalidConfigNumber,
    };
}

fn boolean(v: ?std.json.Value, default: bool) !bool {
    const val = v orelse return default;
    return switch (val) {
        .bool => |b| b,
        .null => default,
        else => error.InvalidConfigBoolean,
    };
}

fn str(v: ?std.json.Value) ![]const u8 {
    const val = v orelse return error.MissingConfigField;
    return switch (val) {
        .string => |s| s,
        else => error.InvalidConfigString,
    };
}

fn eosIds(a: Allocator, v: ?std.json.Value) ![]u32 {
    var eos: std.ArrayList(u32) = .empty;
    if (v) |e| switch (e) {
        .integer => try eos.append(a, try int(e)),
        .array => |arr| for (arr.items) |item| try eos.append(a, try int(item)),
        else => return error.InvalidConfig,
    };
    return eos.items;
}

fn parseRopeTheta(root: std.json.ObjectMap, src: std.json.ObjectMap) !f64 {
    inline for (.{ src, root }) |map| {
        if (map.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_type")) |rt| if (rt == .string and !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedRopeType;
            if (rp.object.get("rope_theta")) |t| return float(t);
        };
        if (map.get("rope_scaling")) |rs| if (rs == .object) {
            if (rs.object.get("type") orelse rs.object.get("rope_type")) |rt| {
                if (rt == .string and !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedRopeType;
            }
            if (rs.object.get("rope_theta")) |t| return float(t);
        };
        if (map.get("rope_theta")) |t| if (t != .null) return float(t);
    }
    return 10000.0;
}

pub fn parse(a: Allocator, bytes: []const u8) !Config {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    const root = try obj(parsed);
    const root_type = try str(root.get("model_type"));
    const src = if (root.get("text_config")) |tc| try obj(tc) else root;
    const mt = if (src.get("model_type") != null) try str(src.get("model_type")) else root_type;
    if (!std.mem.eql(u8, root_type, "nanbeige") and !std.mem.eql(u8, mt, "nanbeige")) return error.NotNanbeige;

    if (try boolean(src.get("attention_bias"), false)) return error.UnsupportedAttentionBias;
    if (src.get("hidden_act")) |ha| if (!std.mem.eql(u8, try str(ha), "silu")) return error.UnsupportedActivation;

    const hidden = try int(src.get("hidden_size"));
    const intermediate = try int(src.get("intermediate_size"));
    const layers = try int(src.get("num_hidden_layers"));
    const heads = try int(src.get("num_attention_heads"));
    const kv_heads = try int(src.get("num_key_value_heads"));
    const head_dim = if (src.get("head_dim")) |hd| switch (hd) {
        .null => if (heads == 0) return error.InvalidConfig else hidden / heads,
        else => try int(hd),
    } else if (heads == 0) return error.InvalidConfig else hidden / heads;

    var num_loops: u32 = if (src.get("num_loops")) |nl| switch (nl) {
        .null => 1,
        else => try int(nl),
    } else 1;
    if (src.get("loop_loss_weights")) |llw| switch (llw) {
        .null => {},
        .array => |arr| if (arr.items.len > 0) {
            num_loops = @intCast(arr.items.len + 1);
        },
        else => return error.InvalidConfig,
    };

    const eps_val = src.get("rms_norm_eps") orelse root.get("rms_norm_eps");
    const eps: f32 = if (eps_val) |ev| @floatCast(try float(ev)) else 1e-6;
    const vocab = try int(src.get("vocab_size"));
    const max_context = if (src.get("max_position_embeddings")) |mpe| try int(mpe) else 4096;
    const eos_val = root.get("eos_token_id") orelse src.get("eos_token_id");
    const eos = try eosIds(a, eos_val);
    const rope_theta = try parseRopeTheta(root, src);
    const tie = try boolean(src.get("tie_word_embeddings") orelse root.get("tie_word_embeddings"), false);
    const skip_loop_final_norm = try boolean(src.get("skip_loop_final_norm"), false);

    if (hidden == 0 or intermediate == 0 or layers == 0 or num_loops == 0 or
        heads == 0 or kv_heads == 0 or heads % kv_heads != 0 or
        head_dim == 0 or head_dim % 2 != 0 or head_dim > 256 or
        vocab == 0 or max_context == 0 or !(eps > 0) or !(rope_theta > 0))
    {
        return error.InvalidConfig;
    }

    return .{
        .model_type = mt,
        .hidden = hidden,
        .intermediate = intermediate,
        .layers = layers,
        .num_loops = num_loops,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .eps = eps,
        .vocab = vocab,
        .max_context = max_context,
        .eos = eos,
        .rope_theta = rope_theta,
        .tie_word_embeddings = tie,
        .skip_loop_final_norm = skip_loop_final_norm,
    };
}

pub fn build(gpa: Allocator, config_bytes: []const u8, checkpoint: frontend.Checkpoint) !ir.Program {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const c = try parse(arena.allocator(), config_bytes);

    var b = ir.Builder.init(gpa);
    errdefer b.deinit();

    const H = c.hidden;
    const qw = c.heads * c.head_dim;
    const kvw = c.kv_heads * c.head_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const x = try b.state(.{ .name = "x", .kind = .scratch, .width = H });
    const n = try b.state(.{ .name = "norm", .kind = .scratch, .width = H });
    const q = try b.state(.{ .name = "q", .kind = .scratch, .width = qw });
    const k = try b.state(.{ .name = "k", .kind = .scratch, .width = kvw });
    const v = try b.state(.{ .name = "v", .kind = .scratch, .width = kvw });
    const att = try b.state(.{ .name = "att", .kind = .scratch, .width = qw });
    const gate = try b.state(.{ .name = "gate", .kind = .scratch, .width = c.intermediate });
    const up = try b.state(.{ .name = "up", .kind = .scratch, .width = c.intermediate });
    const swiglu = try b.state(.{ .name = "swiglu", .kind = .scratch, .width = c.intermediate });
    const mlp = try b.state(.{ .name = "mlp", .kind = .scratch, .width = H });
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    const freqs = try b.table(try lfm3.ropeFrequencies(arena.allocator(), c.head_dim, c.rope_theta, 1.0));

    const prefix = if (checkpoint.has(checkpoint.context, "model.layers.0.input_layernorm.weight")) "model." else "";
    const emb_w = try b.weight(try b.print("{s}embed_tokens.weight", .{prefix}), &.{ c.vocab, H });
    const final_norm_w = try b.weight(try b.print("{s}norm.weight", .{prefix}), &.{H});
    const lm_head_w = if (c.tie_word_embeddings)
        emb_w
    else if (checkpoint.has(checkpoint.context, "lm_head.weight"))
        try b.weight("lm_head.weight", &.{ c.vocab, H })
    else
        try b.weight(try b.print("{s}lm_head.weight", .{prefix}), &.{ c.vocab, H });

    try b.op(.{ .embed = .{ .table = emb_w, .tokens = b.view(tokens), .out = b.view(x) } });
    try b.setEmbedHook(b.view(x));
    try b.trace(b.view(x));

    const LayerWeights = struct {
        in_norm: ir.WeightId,
        q: ir.WeightId,
        k: ir.WeightId,
        v: ir.WeightId,
        o: ir.WeightId,
        post_norm: ir.WeightId,
        gate: ir.WeightId,
        up: ir.WeightId,
        down: ir.WeightId,
    };
    const phys = try arena.allocator().alloc(LayerWeights, c.layers);
    for (0..c.layers) |li| {
        phys[li] = .{
            .in_norm = try b.weight(try b.print("{s}layers.{d}.input_layernorm.weight", .{ prefix, li }), &.{H}),
            .q = try b.weight(try b.print("{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }), &.{ qw, H }),
            .k = try b.weight(try b.print("{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }), &.{ kvw, H }),
            .v = try b.weight(try b.print("{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }), &.{ kvw, H }),
            .o = try b.weight(try b.print("{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }), &.{ H, qw }),
            .post_norm = try b.weight(try b.print("{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }), &.{H}),
            .gate = try b.weight(try b.print("{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }), &.{ c.intermediate, H }),
            .up = try b.weight(try b.print("{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }), &.{ c.intermediate, H }),
            .down = try b.weight(try b.print("{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }), &.{ H, c.intermediate }),
        };
    }

    for (0..c.num_loops) |loop_idx| {
        const has_next_loop = loop_idx + 1 < c.num_loops;
        for (0..c.layers) |li| {
            const logical = loop_idx * c.layers + li;
            const lw = phys[li];
            const kc = try b.state(.{ .name = try b.print("k_cache.{d}", .{logical}), .kind = .sequence, .width = kvw });
            const vc = try b.state(.{ .name = try b.print("v_cache.{d}", .{logical}), .kind = .sequence, .width = kvw });

            try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = lw.in_norm, .out = b.view(n), .group = H, .eps = c.eps } });
            try b.op(.{ .linear = .{ .w = lw.q, .x = b.view(n), .out = b.view(q) } });
            try b.op(.{ .linear = .{ .w = lw.k, .x = b.view(n), .out = b.view(k) } });
            try b.op(.{ .linear = .{ .w = lw.v, .x = b.view(n), .out = b.view(v) } });
            try b.op(.{ .rope = .{ .x = b.view(q), .heads = c.heads, .dim = c.head_dim, .rot = c.head_dim, .freqs = freqs } });
            try b.op(.{ .rope = .{ .x = b.view(k), .heads = c.kv_heads, .dim = c.head_dim, .rot = c.head_dim, .freqs = freqs } });
            try b.op(.{ .store = .{ .src = b.view(k), .dst = kc } });
            try b.op(.{ .store = .{ .src = b.view(v), .dst = vc } });
            try b.op(.{ .attention = .{
                .q = b.view(q),
                .keys = kc,
                .values = vc,
                .out = b.view(att),
                .heads = c.heads,
                .kv_heads = c.kv_heads,
                .dim = c.head_dim,
                .window = 0,
                .scale = scale,
            } });
            try b.op(.{ .linear = .{ .w = lw.o, .x = b.view(att), .out = b.view(mlp) } });
            try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(mlp), .out = b.view(x) } });

            try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = lw.post_norm, .out = b.view(n), .group = H, .eps = c.eps } });
            try b.op(.{ .linear = .{ .w = lw.gate, .x = b.view(n), .out = b.view(gate) } });
            try b.op(.{ .linear = .{ .w = lw.up, .x = b.view(n), .out = b.view(up) } });
            try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(gate), .b = b.view(up), .out = b.view(swiglu), .a_act = .silu } });
            try b.op(.{ .linear = .{ .w = lw.down, .x = b.view(swiglu), .out = b.view(mlp) } });
            try b.op(.{ .binary = .{ .kind = .add, .a = b.view(x), .b = b.view(mlp), .out = b.view(x) } });

            if (li + 1 == c.layers and has_next_loop and !c.skip_loop_final_norm) {
                try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = final_norm_w, .out = b.view(x), .group = H, .eps = c.eps } });
            }
            try b.trace(b.view(x));
        }
    }

    const head = b.mark();
    try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = final_norm_w, .out = b.view(n), .group = H, .eps = c.eps } });
    try b.setDraftFinalNorm(b.view(n));
    try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(n), .out = b.view(logits) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    return b.finish(.{
        .model_type = c.model_type,
        .vocab = c.vocab,
        .eos = c.eos,
        .max_context = c.max_context,
    }, head, b.view(tokens), b.view(logits), b.view(next));
}

// ---- chat template (tokenizer_config.json) ----

const default_system = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";

pub const chat_template: chat.Template = .{
    .render = renderChat,
    .next_turn = nextTurn,
    .think_open = "<think>",
    .think_close = "</think>",
    .starts_in_think = true,
    .default_system = default_system,
};

fn renderChat(a: Allocator, messages: []const chat.Message, options: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    if (messages.len > 0 and messages[0].role == .system) {
        try out.print(a, "<|im_start|>system\n{s}<|im_end|>\n", .{messages[0].content});
    } else {
        try out.print(a, "<|im_start|>system\n{s}<|im_end|>\n", .{default_system});
    }
    for (messages, 0..) |m, i| {
        switch (m.role) {
            .system => if (i != 0) return error.InvalidMessageOrder,
            .user => try out.print(a, "<|im_start|>user\n{s}<|im_end|>\n", .{m.content}),
            .assistant => {
                var reasoning: []const u8 = "";
                var content = m.content;
                if (std.mem.indexOf(u8, content, "</think>")) |first_close| {
                    var before = std.mem.trimEnd(u8, content[0..first_close], "\n");
                    if (std.mem.lastIndexOf(u8, before, "<think>")) |open| {
                        before = before[open + "<think>".len ..];
                    }
                    reasoning = std.mem.trimStart(u8, before, "\n");
                    const last_close = std.mem.lastIndexOf(u8, content, "</think>").?;
                    content = std.mem.trim(u8, content[last_close + "</think>".len ..], "\n");
                }
                reasoning = chat.trim(reasoning);
                content = chat.trim(content);
                try out.print(a, "<|im_start|>assistant\n<think>\n{s}\n</think>\n\n{s}<|im_end|>\n", .{ reasoning, content });
            },
        }
    }
    if (options.generate) {
        if (options.thinking) {
            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n");
        } else {
            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
        }
    }
    return out.items;
}

fn nextTurn(a: Allocator, closed: bool, user: []const u8, options: chat.Options) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n{s}", .{
        if (closed) "" else "<|im_end|>",
        user,
        if (options.thinking) "<think>\n" else "<think>\n\n</think>\n\n",
    });
}

// ---- tests ----

const test_config =
    \\{
    \\  "model_type": "nanbeige",
    \\  "hidden_size": 64,
    \\  "intermediate_size": 128,
    \\  "num_hidden_layers": 2,
    \\  "num_loops": 2,
    \\  "num_attention_heads": 6,
    \\  "num_key_value_heads": 1,
    \\  "head_dim": 16,
    \\  "rms_norm_eps": 1e-5,
    \\  "vocab_size": 32,
    \\  "max_position_embeddings": 128,
    \\  "bos_token_id": 10,
    \\  "eos_token_id": 11,
    \\  "rope_theta": 120000000,
    \\  "tie_word_embeddings": false,
    \\  "skip_loop_final_norm": false,
    \\  "attention_bias": false,
    \\  "hidden_act": "silu"
    \\}
;

fn alwaysModelPrefix(_: *const anyopaque, name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.");
}

test "Nanbeige front end emits looped passes with distinct KV caches and shared weights" {
    var p = try build(std.testing.allocator, test_config, .{ .context = undefined, .has = alwaysModelPrefix });
    defer p.deinit();

    // 2 physical layers x 2 loops = 4 logical layers -> 4 K + 4 V = 8 sequence caches.
    var sequences: u32 = 0;
    for (p.states) |s| if (s.kind == .sequence) {
        sequences += 1;
    };
    try std.testing.expectEqual(@as(u32, 8), sequences);
    // Physical weights only allocated once: emb(1) + norm(1) + lm_head(1) + 2 layers x 9(18) = 21.
    try std.testing.expectEqual(@as(usize, 21), p.weights.len);
    // embed + 4 logical layers = 5 traces.
    try std.testing.expectEqual(@as(usize, 5), p.traces.len);
    try std.testing.expect(p.embed_hook != null);
    try std.testing.expect(p.draft_final_norm != null);
    try std.testing.expectEqualSlices(u32, &.{11}, p.meta.eos);
}

test "Nanbeige chat template renders default system, thinking toggle, and reply extraction" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const r0 = try chat_template.render(a, &.{.{ .role = .user, .content = "hi" }}, .{ .thinking = false, .generate = true });
    try std.testing.expectEqualStrings(
        "<|im_start|>system\n" ++ default_system ++ "<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        r0,
    );

    const r1 = try chat_template.render(a, &.{
        .{ .role = .system, .content = "sys" },
        .{ .role = .user, .content = "q" },
        .{ .role = .assistant, .content = "<think>\nplan\n</think>\n\n  ans  " },
    }, .{ .thinking = true, .generate = true });
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\nplan\n</think>\n\nans<|im_end|>\n<|im_start|>assistant\n<think>\n",
        r1,
    );
}
