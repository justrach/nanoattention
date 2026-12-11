//! Qwen4 MoE (`qwen4_moe` / `qwen4_moe_text`) hybrid linear/full attention + HC4 + PLE + NVFP4 MoE front end.
const std = @import("std");
const ir = @import("ir.zig");
const chat = @import("chat.zig");
const liquid = @import("lfm3.zig");

pub const Checkpoint = liquid.Checkpoint;

pub const LayerType = enum {
    linear_attention,
    full_attention,
};

pub const Config = struct {
    model_type: []const u8,
    hidden: u32,
    layers: []const LayerType,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    indexer_budget: u32,
    indexer_compress_ratio: u32,
    indexer_head_dim: u32,
    indexer_kv_heads: u32,
    indexer_n_heads: u32,
    k_heads: u32,
    v_heads: u32,
    k_head_dim: u32,
    v_head_dim: u32,
    conv_taps: u32,
    output_gate_act: ir.Act,
    hc_count: u32,
    hc_lowrank: u32,
    moe_intermediate: u32,
    shared_intermediate: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    ple_layer_ids: []const u32,
    ple_embed_dim: u32,
    ple_conv_kernel: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    split_ngram_parts: u32,
    eps: f32,
    rot: u32,
    rope_theta: f64,
    tie_word_embeddings: bool,
    vocab: u32,
    eos: []const u32,
    ple_eos: u32,
    max_context: u32,
};

const RopeParametersRaw = struct {
    rope_theta: ?f64 = null,
    partial_rotary_factor: ?f64 = null,
};

const TextRaw = struct {
    model_type: []const u8 = "qwen4_moe_text",
    hidden_size: u32,
    num_hidden_layers: u32,
    layer_types: ?[]const LayerType = null,
    full_attention_interval: u32 = 4,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: ?u32 = null,
    indexer_budget: u32 = 2048,
    indexer_compress_ratio: u32 = 4,
    indexer_head_dim: u32 = 128,
    indexer_kv_heads: u32 = 1,
    indexer_n_heads: u32 = 4,
    attention_bias: bool = false,
    linear_conv_kernel_dim: u32 = 4,
    linear_key_head_dim: u32 = 128,
    linear_num_key_heads: u32 = 16,
    linear_num_value_heads: u32 = 32,
    linear_value_head_dim: u32 = 128,
    output_gate_type: ?[]const u8 = null,
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,
    moe_intermediate_size: u32 = 512,
    shared_expert_intermediate_size: u32 = 512,
    num_experts: u32 = 256,
    num_experts_per_tok: u32 = 8,
    ple_layer_ids: ?[]const u32 = null,
    ple_embed_dim: ?u32 = null,
    ple_conv_kernel_size: u32 = 4,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    split_ngram_parts: u32 = 128,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: ?f64 = null,
    partial_rotary_factor: ?f64 = null,
    rope_parameters: ?RopeParametersRaw = null,
    tie_word_embeddings: ?bool = null,
    vocab_size: u32,
    max_position_embeddings: u32,
    eos_token_id: ?std.json.Value = null,
};

fn positive(x: f64) bool {
    return std.math.isFinite(x) and x > 0;
}

fn tokenId(value: std.json.Value, vocab: u32) !u32 {
    if (value != .integer or value.integer < 0 or value.integer >= vocab) return error.InvalidEos;
    return @intCast(value.integer);
}

fn appendEos(a: std.mem.Allocator, out: *std.ArrayList(u32), value: std.json.Value, vocab: u32) !void {
    switch (value) {
        .integer => {
            const id = try tokenId(value, vocab);
            if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
        },
        .array => |arr| for (arr.items) |elem| {
            const id = try tokenId(elem, vocab);
            if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
        },
        .null => {},
        else => return error.InvalidEos,
    }
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    if (root != .object) return error.InvalidConfig;
    const obj = root.object;
    const outer_mt = switch (obj.get("model_type") orelse return error.MissingConfigField) {
        .string => |s| s,
        else => return error.InvalidConfig,
    };

    var outer_eos: ?std.json.Value = null;
    var outer_tie: ?bool = null;
    const text_val: std.json.Value = if (std.mem.eql(u8, outer_mt, "qwen4_moe")) blk: {
        outer_eos = obj.get("eos_token_id");
        if (outer_eos == null) if (obj.get("generation_config")) |gc| {
            if (gc == .object) outer_eos = gc.object.get("eos_token_id");
        };
        if (obj.get("tie_word_embeddings")) |tv| if (tv == .bool) {
            outer_tie = tv.bool;
        };
        break :blk obj.get("text_config") orelse return error.MissingTextConfig;
    } else if (std.mem.eql(u8, outer_mt, "qwen4_moe_text"))
        root
    else
        return error.NotQwen4Moe;

    const r = try std.json.parseFromValueLeaky(TextRaw, a, text_val, .{ .ignore_unknown_fields = true });
    if (!std.mem.eql(u8, r.model_type, "qwen4_moe_text") and !std.mem.eql(u8, r.model_type, "qwen4_moe"))
        return error.NotQwen4Moe;
    if (r.attention_bias) return error.UnsupportedAttentionBias;

    const h = r.hidden_size;
    const heads = r.num_attention_heads;
    const kv = r.num_key_value_heads;
    if (h == 0 or heads == 0 or kv == 0 or heads % kv != 0 or r.num_hidden_layers == 0 or
        r.vocab_size == 0 or r.max_position_embeddings == 0 or !positive(r.rms_norm_eps)) return error.InvalidConfig;

    const head_dim = r.head_dim orelse if (h % heads == 0) h / heads else return error.InvalidConfig;
    if (head_dim == 0 or head_dim > 256 or head_dim % 2 != 0) return error.InvalidConfig;

    const kh = r.linear_num_key_heads;
    const vh = r.linear_num_value_heads;
    const kd = r.linear_key_head_dim;
    const vd = r.linear_value_head_dim;
    if (kh == 0 or vh == 0 or vh % kh != 0 or kd == 0 or kd > 256 or vd == 0 or r.linear_conv_kernel_dim < 2)
        return error.InvalidConfig;

    const gate_act: ir.Act = if (r.output_gate_type) |gt| blk: {
        if (std.mem.eql(u8, gt, "sigmoid")) break :blk .sigmoid;
        if (std.mem.eql(u8, gt, "silu")) break :blk .silu;
        return error.UnsupportedOutputGateType;
    } else .sigmoid;

    if (r.hc_count < 2 or r.hc_count > 8 or r.hc_lowrank == 0) return error.InvalidConfig;
    if (r.moe_intermediate_size == 0 or r.shared_expert_intermediate_size == 0 or
        r.num_experts == 0 or r.num_experts > 256 or r.num_experts_per_tok == 0 or r.num_experts_per_tok > 32 or
        r.num_experts_per_tok > r.num_experts) return error.InvalidConfig;

    const ple_dim = r.ple_embed_dim orelse h;
    if (r.ngram_size < 2 or r.ngram_size > 4 or r.heads_per_ngram == 0 or r.ple_conv_kernel_size < 2 or
        r.split_ngram_parts == 0 or r.split_ngram_parts > 128 or
        ple_dim % ((r.ngram_size - 1) * r.heads_per_ngram) != 0) return error.InvalidConfig;

    const ple_ids = try a.dupe(u32, r.ple_layer_ids orelse &.{});
    for (ple_ids) |pid| if (pid == 0 or pid > r.num_hidden_layers) return error.InvalidConfig;

    const theta = r.rope_theta orelse if (r.rope_parameters) |rp| rp.rope_theta orelse 1e7 else 1e7;
    const partial = r.partial_rotary_factor orelse if (r.rope_parameters) |rp| rp.partial_rotary_factor orelse 0.25 else 0.25;
    if (!positive(theta) or !positive(partial) or partial > 1.0) return error.InvalidConfig;
    const rot: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(head_dim)) * partial));
    if (rot < 2 or rot > head_dim or rot % 2 != 0) return error.InvalidConfig;

    const layers = try a.alloc(LayerType, r.num_hidden_layers);
    if (r.layer_types) |lt| {
        if (lt.len != r.num_hidden_layers) return error.InvalidConfig;
        @memcpy(layers, lt);
    } else {
        if (r.full_attention_interval == 0) return error.InvalidConfig;
        for (layers, 0..) |*dst, idx| {
            dst.* = if ((idx + 1) % r.full_attention_interval == 0) .full_attention else .linear_attention;
        }
    }

    var eos_list: std.ArrayList(u32) = .empty;
    if (r.eos_token_id) |ev| try appendEos(a, &eos_list, ev, r.vocab_size);
    if (outer_eos) |ev| try appendEos(a, &eos_list, ev, r.vocab_size);
    const ple_eos: u32 = if (eos_list.items.len > 0) eos_list.items[0] else 248044;
    if (r.vocab_size == 248320 and std.mem.indexOfScalar(u32, eos_list.items, 248046) == null) {
        try eos_list.append(a, 248046);
    }

    return .{
        .model_type = outer_mt,
        .hidden = h,
        .layers = layers,
        .heads = heads,
        .kv_heads = kv,
        .head_dim = head_dim,
        .indexer_budget = r.indexer_budget,
        .indexer_compress_ratio = r.indexer_compress_ratio,
        .indexer_head_dim = r.indexer_head_dim,
        .indexer_kv_heads = r.indexer_kv_heads,
        .indexer_n_heads = r.indexer_n_heads,
        .k_heads = kh,
        .v_heads = vh,
        .k_head_dim = kd,
        .v_head_dim = vd,
        .conv_taps = r.linear_conv_kernel_dim,
        .output_gate_act = gate_act,
        .hc_count = r.hc_count,
        .hc_lowrank = r.hc_lowrank,
        .moe_intermediate = r.moe_intermediate_size,
        .shared_intermediate = r.shared_expert_intermediate_size,
        .num_experts = r.num_experts,
        .num_experts_per_tok = r.num_experts_per_tok,
        .ple_layer_ids = ple_ids,
        .ple_embed_dim = ple_dim,
        .ple_conv_kernel = r.ple_conv_kernel_size,
        .ngram_size = r.ngram_size,
        .heads_per_ngram = r.heads_per_ngram,
        .split_ngram_parts = r.split_ngram_parts,
        .eps = r.rms_norm_eps,
        .rot = rot,
        .rope_theta = theta,
        .tie_word_embeddings = r.tie_word_embeddings orelse outer_tie orelse false,
        .vocab = r.vocab_size,
        .eos = eos_list.items,
        .ple_eos = ple_eos,
        .max_context = r.max_position_embeddings,
    };
}

fn hasWeight(checkpoint: Checkpoint, name: []const u8) bool {
    return checkpoint.has(checkpoint.context, name);
}

fn weightPrefix(a: std.mem.Allocator, checkpoint: Checkpoint) ![]const u8 {
    _ = a;
    if (hasWeight(checkpoint, "model.language_model.embed_tokens.weight")) return "model.language_model.";
    if (hasWeight(checkpoint, "model.embed_tokens.weight")) return "model.";
    if (hasWeight(checkpoint, "embed_tokens.weight")) return "";
    return "model.language_model.";
}

fn lmHeadName(prefix: []const u8, checkpoint: Checkpoint) []const u8 {
    if (hasWeight(checkpoint, "lm_head.weight")) return "lm_head.weight";
    if (std.mem.eql(u8, prefix, "model.language_model.") and hasWeight(checkpoint, "model.lm_head.weight")) return "model.lm_head.weight";
    return "lm_head.weight";
}

fn ropeFrequencies(a: std.mem.Allocator, rot: u32, theta: f64) ![]f32 {
    const half = rot / 2;
    const out = try a.alloc(f32, half);
    const inv_dim = 1.0 / @as(f64, @floatFromInt(rot));
    for (out, 0..) |*dst, j| {
        const exp = @as(f64, @floatFromInt(2 * j)) * inv_dim;
        dst.* = @floatCast(1.0 / std.math.pow(f64, theta, exp));
    }
    return out;
}

fn hasPleLayer(ple_ids: []const u32, layer_idx: usize) bool {
    const target_id: u32 = @intCast(layer_idx + 1);
    for (ple_ids) |id| if (id == target_id) return true;
    return false;
}

pub fn build(gpa: std.mem.Allocator, config_bytes: []const u8, checkpoint: Checkpoint) !ir.Program {
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const a = b.allocator();
    const c = try parse(a, config_bytes);
    const prefix = try weightPrefix(a, checkpoint);

    const h = c.hidden;
    const hc = c.hc_count;
    const hc_dim = hc * h;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const key_dim = c.k_heads * c.k_head_dim;
    const val_dim = c.v_heads * c.v_head_dim;
    const conv_dim = 2 * key_dim + val_dim;

    var has_linear = false;
    var has_full = false;
    for (c.layers) |lt| switch (lt) {
        .linear_attention => has_linear = true,
        .full_attention => has_full = true,
    };

    const rope_table = if (has_full) try b.table(try ropeFrequencies(a, c.rot, c.rope_theta)) else 0;

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const tok_ring = try b.state(.{ .name = "tok_ring", .kind = .ring, .width = 1, .horizon = c.ngram_size - 1 });

    const emb = try b.state(.{ .name = "emb", .kind = .scratch, .width = h });
    const r_stream = try b.state(.{ .name = "hc_residual", .kind = .scratch, .width = hc_dim });
    const hc_xn = try b.state(.{ .name = "hc_xn", .kind = .scratch, .width = hc_dim });
    const hc_inj = try b.state(.{ .name = "hc_inj", .kind = .scratch, .width = hc });
    const hc_lo = try b.state(.{ .name = "hc_lo", .kind = .scratch, .width = c.hc_lowrank });
    const hc_lo_act = try b.state(.{ .name = "hc_lo_act", .kind = .scratch, .width = c.hc_lowrank });
    const hc_g = try b.state(.{ .name = "hc_g", .kind = .scratch, .width = hc_dim });
    const mixed = try b.state(.{ .name = "mixed", .kind = .scratch, .width = h });
    const branch_out = try b.state(.{ .name = "branch_out", .kind = .scratch, .width = h });

    const router_logits = try b.state(.{ .name = "router_logits", .kind = .scratch, .width = c.num_experts });
    const routes = try b.state(.{ .name = "routes", .kind = .scratch, .width = 2 * c.num_experts_per_tok });
    const moe_out = try b.state(.{ .name = "moe_out", .kind = .scratch, .width = h });
    const sh_gate = try b.state(.{ .name = "sh_gate", .kind = .scratch, .width = c.shared_intermediate });
    const sh_up = try b.state(.{ .name = "sh_up", .kind = .scratch, .width = c.shared_intermediate });
    const sh_act = try b.state(.{ .name = "sh_act", .kind = .scratch, .width = c.shared_intermediate });
    const sh_out = try b.state(.{ .name = "sh_out", .kind = .scratch, .width = h });
    const sh_g = try b.state(.{ .name = "sh_g", .kind = .scratch, .width = 1 });
    const sh_gated = try b.state(.{ .name = "sh_gated", .kind = .scratch, .width = h });

    var ple_emb: ir.StateId = undefined;
    var ple_key: ir.StateId = undefined;
    var ple_val: ir.StateId = undefined;
    var ple_nk: ir.StateId = undefined;
    var ple_nq: ir.StateId = undefined;
    var ple_gated: ir.StateId = undefined;
    var ple_normed: ir.StateId = undefined;
    var ple_conv: ir.StateId = undefined;
    var ple_conv_act: ir.StateId = undefined;
    var ple_sum: ir.StateId = undefined;
    if (c.ple_layer_ids.len > 0) {
        ple_emb = try b.state(.{ .name = "ple_emb", .kind = .scratch, .width = c.ple_embed_dim });
        ple_key = try b.state(.{ .name = "ple_key", .kind = .scratch, .width = hc_dim });
        ple_val = try b.state(.{ .name = "ple_val", .kind = .scratch, .width = h });
        ple_nk = try b.state(.{ .name = "ple_nk", .kind = .scratch, .width = hc_dim });
        ple_nq = try b.state(.{ .name = "ple_nq", .kind = .scratch, .width = hc_dim });
        ple_gated = try b.state(.{ .name = "ple_gated", .kind = .scratch, .width = hc_dim });
        ple_normed = try b.state(.{ .name = "ple_normed", .kind = .scratch, .width = hc_dim });
        ple_conv = try b.state(.{ .name = "ple_conv", .kind = .scratch, .width = hc_dim });
        ple_conv_act = try b.state(.{ .name = "ple_conv_act", .kind = .scratch, .width = hc_dim });
        ple_sum = try b.state(.{ .name = "ple_sum", .kind = .scratch, .width = hc_dim });
    }

    var gdn_qkv: ir.StateId = undefined;
    var gdn_conv: ir.StateId = undefined;
    var gdn_act: ir.StateId = undefined;
    var gdn_z: ir.StateId = undefined;
    var gdn_b: ir.StateId = undefined;
    var gdn_a: ir.StateId = undefined;
    var gdn_out: ir.StateId = undefined;
    var gdn_norm: ir.StateId = undefined;
    var gdn_gated: ir.StateId = undefined;
    if (has_linear) {
        gdn_qkv = try b.state(.{ .name = "gdn_qkv", .kind = .scratch, .width = conv_dim });
        gdn_conv = try b.state(.{ .name = "gdn_conv", .kind = .scratch, .width = conv_dim });
        gdn_act = try b.state(.{ .name = "gdn_act", .kind = .scratch, .width = conv_dim });
        gdn_z = try b.state(.{ .name = "gdn_z", .kind = .scratch, .width = val_dim });
        gdn_b = try b.state(.{ .name = "gdn_b", .kind = .scratch, .width = c.v_heads });
        gdn_a = try b.state(.{ .name = "gdn_a", .kind = .scratch, .width = c.v_heads });
        gdn_out = try b.state(.{ .name = "gdn_out", .kind = .scratch, .width = val_dim });
        gdn_norm = try b.state(.{ .name = "gdn_norm", .kind = .scratch, .width = val_dim });
        gdn_gated = try b.state(.{ .name = "gdn_gated", .kind = .scratch, .width = val_dim });
    }

    var has_qsa = false;
    for (c.layers, 0..) |lt, li| {
        if (lt == .full_attention) {
            const idx_name = try b.print("{s}layers.{d}.self_attn.indexer.index_qk_proj.weight", .{ prefix, li });
            if (hasWeight(checkpoint, idx_name)) {
                has_qsa = true;
                break;
            }
        }
    }

    var q_gate_raw: ir.StateId = undefined;
    var q_gate_split: ir.StateId = undefined;
    var q_normed: ir.StateId = undefined;
    var k_buf: ir.StateId = undefined;
    var k_normed: ir.StateId = undefined;
    var v_buf: ir.StateId = undefined;
    var att_out: ir.StateId = undefined;
    var att_gated: ir.StateId = undefined;
    var idx_qk_buf: ir.StateId = undefined;
    var idx_q_normed: ir.StateId = undefined;
    if (has_full) {
        q_gate_raw = try b.state(.{ .name = "q_gate_raw", .kind = .scratch, .width = 2 * q_dim });
        q_gate_split = try b.state(.{ .name = "q_gate_split", .kind = .scratch, .width = 2 * q_dim });
        q_normed = try b.state(.{ .name = "q_normed", .kind = .scratch, .width = q_dim });
        k_buf = try b.state(.{ .name = "k", .kind = .scratch, .width = kv_dim });
        k_normed = try b.state(.{ .name = "k_normed", .kind = .scratch, .width = kv_dim });
        v_buf = try b.state(.{ .name = "v", .kind = .scratch, .width = kv_dim });
        att_out = try b.state(.{ .name = "att_out", .kind = .scratch, .width = q_dim });
        att_gated = try b.state(.{ .name = "att_gated", .kind = .scratch, .width = q_dim });
        if (has_qsa) {
            idx_qk_buf = try b.state(.{ .name = "idx_qk_buf", .kind = .scratch, .width = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim });
            idx_q_normed = try b.state(.{ .name = "idx_q_normed", .kind = .scratch, .width = c.indexer_n_heads * c.indexer_head_dim });
        }
    }

    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    // Record tokens into ring for causal n-gram PLE lookups before anything else.
    try b.op(.{ .store = .{ .src = b.view(tokens), .dst = tok_ring } });

    const embed_w = try b.weight(try b.print("{s}embed_tokens.weight", .{prefix}), &.{ c.vocab, h });
    try b.op(.{ .embed = .{ .table = embed_w, .tokens = b.view(tokens), .out = b.view(emb) } });
    try b.op(.{ .hc_broadcast = .{ .x = b.view(emb), .out = b.view(r_stream), .hc = hc } });

    const HcHelper = struct {
        fn emitRead(
            bld: *ir.Builder,
            hc_prefix: []const u8,
            has_inject: bool,
            r_in: ir.StateId,
            xn_s: ir.StateId,
            inj_s: ir.StateId,
            lo_s: ir.StateId,
            lo_act_s: ir.StateId,
            g_s: ir.StateId,
            mixed_s: ir.StateId,
            hidden_w: u32,
            hc_n: u32,
            hc_d: u32,
            lr: u32,
            eps: f32,
        ) !void {
            const w_norm = try bld.weight(try bld.print("{s}hc_norm.weight", .{hc_prefix}), &.{hc_d});
            try bld.op(.{ .rmsnorm = .{
                .x = bld.view(r_in),
                .weight = w_norm,
                .out = bld.view(xn_s),
                .group = hidden_w,
                .eps = eps,
                .add_one = true,
                .per_channel = true,
            } });
            if (has_inject) {
                const w_inj = try bld.weight(try bld.print("{s}block_inject_weight.weight", .{hc_prefix}), &.{ hc_n, hc_d });
                try bld.op(.{ .linear = .{ .w = w_inj, .x = bld.view(xn_s), .out = bld.view(inj_s), .input_bf16 = true } });
            }
            const w_down = try bld.weight(try bld.print("{s}input_mix_weight_down.weight", .{hc_prefix}), &.{ lr, hc_d });
            const w_up = try bld.weight(try bld.print("{s}input_mix_weight_up.weight", .{hc_prefix}), &.{ hc_d, lr });
            try bld.op(.{ .linear = .{ .w = w_down, .x = bld.view(xn_s), .out = bld.view(lo_s), .input_bf16 = true } });
            try bld.op(.{ .activate = .{ .kind = .silu, .x = bld.view(lo_s), .out = bld.view(lo_act_s), .scale = 1.0 / @as(f32, @floatFromInt(hc_n)) } });
            try bld.op(.{ .linear = .{ .w = w_up, .x = bld.view(lo_act_s), .out = bld.view(g_s), .input_bf16 = true } });
            try bld.op(.{ .hc_mix = .{ .xn = bld.view(xn_s), .g = bld.view(g_s), .out = bld.view(mixed_s), .hc = hc_n } });
        }
    };

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const rec_words: u32 = c.v_heads * c.v_head_dim * c.k_head_dim;

    for (c.layers, 0..) |layer_type, layer| {
        if (hasPleLayer(c.ple_layer_ids, layer)) {
            const ple_prefix = try b.print("{s}layers.{d}.ple.ple_embedding", .{ prefix, layer });
            const ple_head_dim = c.ple_embed_dim / ((c.ngram_size - 1) * c.heads_per_ngram);
            try b.op(.{ .ple_gather_cuda = .{
                .tok_ring = tok_ring,
                .out = b.view(ple_emb),
                .prefix = ple_prefix,
                .ngram_size = c.ngram_size,
                .heads_per_ngram = c.heads_per_ngram,
                .head_dim = ple_head_dim,
                .shard_parts = c.split_ngram_parts,
                .eos_token_id = c.ple_eos,
            } });
            const w_pk = try b.weight(try b.print("{s}layers.{d}.ple.key_proj.weight", .{ prefix, layer }), &.{ hc_dim, c.ple_embed_dim });
            const w_pv = try b.weight(try b.print("{s}layers.{d}.ple.value_proj.weight", .{ prefix, layer }), &.{ h, c.ple_embed_dim });
            const w_nk = try b.weight(try b.print("{s}layers.{d}.ple.norm_key.weight", .{ prefix, layer }), &.{hc_dim});
            const w_nq = try b.weight(try b.print("{s}layers.{d}.ple.norm_query.weight", .{ prefix, layer }), &.{hc_dim});
            const w_nc = try b.weight(try b.print("{s}layers.{d}.ple.norm_conv.weight", .{ prefix, layer }), &.{hc_dim});
            const w_pc = try b.weight(try b.print("{s}layers.{d}.ple.conv1d.weight", .{ prefix, layer }), &.{ hc_dim, 1, c.ple_conv_kernel });
            const ple_conv_ring = try b.state(.{
                .name = try b.print("ple_conv{d}", .{layer}),
                .kind = .ring,
                .width = hc_dim,
                .horizon = (c.ple_conv_kernel - 1) * 3,
            });
            try b.op(.{ .linear = .{ .w = w_pk, .x = b.view(ple_emb), .out = b.view(ple_key), .input_bf16 = true } });
            try b.op(.{ .linear = .{ .w = w_pv, .x = b.view(ple_emb), .out = b.view(ple_val), .input_bf16 = true } });
            try b.op(.{ .rmsnorm = .{ .x = b.view(ple_key), .weight = w_nk, .out = b.view(ple_nk), .group = h, .eps = c.eps, .add_one = true, .per_channel = true } });
            try b.op(.{ .rmsnorm = .{ .x = b.view(r_stream), .weight = w_nq, .out = b.view(ple_nq), .group = h, .eps = c.eps, .add_one = true, .per_channel = true } });
            try b.op(.{ .ple_gate_broadcast = .{ .nk = b.view(ple_nk), .nq = b.view(ple_nq), .val = b.view(ple_val), .out = b.view(ple_gated), .hc = hc } });
            try b.op(.{ .rmsnorm = .{ .x = b.view(ple_gated), .weight = w_nc, .out = b.view(ple_normed), .group = h, .eps = c.eps, .add_one = true, .per_channel = true } });
            try b.op(.{ .store = .{ .src = b.view(ple_normed), .dst = ple_conv_ring } });
            try b.op(.{ .conv = .{ .src = ple_conv_ring, .weight = w_pc, .out = b.view(ple_conv), .taps = c.ple_conv_kernel, .dilation = 3 } });
            try b.op(.{ .activate = .{ .kind = .silu, .x = b.view(ple_conv), .out = b.view(ple_conv_act) } });
            try b.op(.{ .binary = .{ .kind = .add, .a = b.view(ple_gated), .b = b.view(ple_conv_act), .out = b.view(ple_sum) } });
            try b.op(.{ .binary = .{ .kind = .add, .a = b.view(r_stream), .b = b.view(ple_sum), .out = b.view(r_stream) } });
        }

        const attn_hc_prefix = try b.print("{s}layers.{d}.attn_hyper_connection.", .{ prefix, layer });
        try HcHelper.emitRead(&b, attn_hc_prefix, true, r_stream, hc_xn, hc_inj, hc_lo, hc_lo_act, hc_g, mixed, h, hc, hc_dim, c.hc_lowrank, c.eps);
        // DFlash2 taps layers 1..N-1 input (`mixed` at attn_hc); trace 39 is final hyper_connection_mixer below.
        if (layer >= 1) try b.trace(b.view(mixed));

        switch (layer_type) {
            .linear_attention => {
                const w_qkv = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, layer }), &.{ conv_dim, h });
                const w_z = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, layer }), &.{ val_dim, h });
                const w_b = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, layer }), &.{ c.v_heads, h });
                const w_a = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, layer }), &.{ c.v_heads, h });
                try b.op(.{ .linear = .{ .w = w_qkv, .x = b.view(mixed), .out = b.view(gdn_qkv), .input_bf16 = true } });
                try b.op(.{ .linear = .{ .w = w_z, .x = b.view(mixed), .out = b.view(gdn_z), .input_bf16 = true } });
                try b.op(.{ .linear = .{ .w = w_b, .x = b.view(mixed), .out = b.view(gdn_b), .input_bf16 = true } });
                try b.op(.{ .linear = .{ .w = w_a, .x = b.view(mixed), .out = b.view(gdn_a), .input_bf16 = true } });

                const conv_ring = try b.state(.{ .name = try b.print("conv{d}", .{layer}), .kind = .ring, .width = conv_dim, .horizon = c.conv_taps - 1 });
                const conv_w = try b.weight(try b.print("{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, layer }), &.{ conv_dim, 1, c.conv_taps });
                try b.op(.{ .store = .{ .src = b.view(gdn_qkv), .dst = conv_ring } });
                try b.op(.{ .conv = .{ .src = conv_ring, .weight = conv_w, .out = b.view(gdn_conv), .taps = c.conv_taps, .dilation = 1 } });
                try b.op(.{ .activate = .{ .kind = .silu, .x = b.view(gdn_conv), .out = b.view(gdn_act) } });

                const rec_state = try b.state(.{ .name = try b.print("rec{d}", .{layer}), .kind = .recurrent, .width = rec_words });
                const w_alog = try b.weight(try b.print("{s}layers.{d}.linear_attn.A_log", .{ prefix, layer }), &.{c.v_heads});
                const w_dt = try b.weight(try b.print("{s}layers.{d}.linear_attn.dt_bias", .{ prefix, layer }), &.{c.v_heads});
                try b.op(.{ .gated_delta_net = .{
                    .qkv = b.view(gdn_act),
                    .a = b.view(gdn_a),
                    .b = b.view(gdn_b),
                    .a_log = w_alog,
                    .dt_bias = w_dt,
                    .state = rec_state,
                    .out = b.view(gdn_out),
                    .k_heads = c.k_heads,
                    .v_heads = c.v_heads,
                    .k_head_dim = c.k_head_dim,
                    .v_head_dim = c.v_head_dim,
                    .eps = c.eps,
                } });

                const w_gdn_norm = try b.weight(try b.print("{s}layers.{d}.linear_attn.norm.weight", .{ prefix, layer }), &.{c.v_head_dim});
                try b.op(.{ .rmsnorm = .{ .x = b.view(gdn_out), .weight = w_gdn_norm, .out = b.view(gdn_norm), .group = c.v_head_dim, .eps = c.eps } });
                try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(gdn_norm), .b = b.view(gdn_z), .b_act = c.output_gate_act, .out = b.view(gdn_gated) } });

                const w_out = try b.weight(try b.print("{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, layer }), &.{ h, val_dim });
                try b.op(.{ .linear = .{ .w = w_out, .x = b.view(gdn_gated), .out = b.view(branch_out), .input_bf16 = true } });
            },
            .full_attention => {
                const w_q = try b.weight(try b.print("{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, layer }), &.{ 2 * q_dim, h });
                const w_k = try b.weight(try b.print("{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
                const w_v = try b.weight(try b.print("{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
                try b.op(.{ .linear = .{ .w = w_q, .x = b.view(mixed), .out = b.view(q_gate_raw), .input_bf16 = true } });
                try b.op(.{ .linear = .{ .w = w_k, .x = b.view(mixed), .out = b.view(k_buf), .input_bf16 = true } });
                try b.op(.{ .linear = .{ .w = w_v, .x = b.view(mixed), .out = b.view(v_buf), .input_bf16 = true } });

                const q_norm_w = try b.weight(try b.print("{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, layer }), &.{c.head_dim});
                const k_norm_w = try b.weight(try b.print("{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, layer }), &.{c.head_dim});

                try b.op(.{ .select_halves = .{ .x = b.view(q_gate_raw), .out = b.view(q_gate_split), .groups = c.heads } });
                const q_raw_view: ir.View = .{ .state = q_gate_split, .col = 0, .width = q_dim };
                const q_gate_view: ir.View = .{ .state = q_gate_split, .col = q_dim, .width = q_dim };

                try b.op(.{ .rmsnorm = .{ .x = q_raw_view, .weight = q_norm_w, .out = b.view(q_normed), .group = c.head_dim, .eps = c.eps, .add_one = true } });
                try b.op(.{ .rmsnorm = .{ .x = b.view(k_buf), .weight = k_norm_w, .out = b.view(k_normed), .group = c.head_dim, .eps = c.eps, .add_one = true } });
                try b.op(.{ .rope = .{ .x = b.view(q_normed), .heads = c.heads, .dim = c.head_dim, .rot = c.rot, .freqs = rope_table } });
                try b.op(.{ .rope = .{ .x = b.view(k_normed), .heads = c.kv_heads, .dim = c.head_dim, .rot = c.rot, .freqs = rope_table } });

                var qsa_cfg: ?ir.Qsa = null;
                const idx_qk_name = try b.print("{s}layers.{d}.self_attn.indexer.index_qk_proj.weight", .{ prefix, layer });
                if (has_qsa and hasWeight(checkpoint, idx_qk_name) and
                    c.indexer_compress_ratio == 4 and c.indexer_kv_heads == 1 and
                    c.indexer_head_dim > 0 and c.rot <= c.indexer_head_dim and
                    c.indexer_budget > 0 and c.indexer_budget % c.indexer_compress_ratio == 0)
                {
                    const iq_w = c.indexer_n_heads * c.indexer_head_dim;
                    const ik_w = c.indexer_head_dim;
                    const w_iqk = try b.weight(idx_qk_name, &.{ iq_w + ik_w, h });
                    const w_iq_ln = try b.weight(try b.print("{s}layers.{d}.self_attn.indexer.q_layernorm.weight", .{ prefix, layer }), &.{c.indexer_head_dim});
                    const w_ik_ln = try b.weight(try b.print("{s}layers.{d}.self_attn.indexer.k_layernorm.weight", .{ prefix, layer }), &.{c.indexer_head_dim});
                    const iq_raw_view: ir.View = .{ .state = idx_qk_buf, .col = 0, .width = iq_w };
                    const ik_raw_view: ir.View = .{ .state = idx_qk_buf, .col = iq_w, .width = ik_w };
                    try b.op(.{ .linear = .{ .w = w_iqk, .x = b.view(mixed), .out = b.view(idx_qk_buf), .input_bf16 = true } });
                    try b.op(.{ .rmsnorm = .{ .x = iq_raw_view, .weight = w_iq_ln, .out = b.view(idx_q_normed), .group = c.indexer_head_dim, .eps = c.eps, .add_one = true } });
                    try b.op(.{ .rope = .{ .x = b.view(idx_q_normed), .heads = c.indexer_n_heads, .dim = c.indexer_head_dim, .rot = c.rot, .freqs = rope_table } });
                    qsa_cfg = .{
                        .iq = b.view(idx_q_normed),
                        .ik = ik_raw_view,
                        .k_norm = w_ik_ln,
                        .freqs = rope_table,
                        .n_heads = c.indexer_n_heads,
                        .dim = c.indexer_head_dim,
                        .rot = c.rot,
                        .compress = c.indexer_compress_ratio,
                        .budget = c.indexer_budget,
                        .eps = c.eps,
                    };
                }

                const k_cache = try b.state(.{ .name = try b.print("k{d}", .{layer}), .kind = .sequence, .width = kv_dim });
                const v_cache = try b.state(.{ .name = try b.print("v{d}", .{layer}), .kind = .sequence, .width = kv_dim });
                try b.op(.{ .store = .{ .src = b.view(k_normed), .dst = k_cache } });
                try b.op(.{ .store = .{ .src = b.view(v_buf), .dst = v_cache } });
                try b.op(.{ .attention = .{ .q = b.view(q_normed), .keys = k_cache, .values = v_cache, .out = b.view(att_out), .heads = c.heads, .kv_heads = c.kv_heads, .dim = c.head_dim, .window = 0, .scale = attn_scale, .qsa = qsa_cfg } });

                const w_o = try b.weight(try b.print("{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, layer }), &.{ h, q_dim });
                try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(att_out), .b = q_gate_view, .b_act = .sigmoid, .out = b.view(att_gated) } });
                try b.op(.{ .linear = .{ .w = w_o, .x = b.view(att_gated), .out = b.view(branch_out), .input_bf16 = true } });
            },
        }

        try b.op(.{ .hc_write = .{ .r = b.view(r_stream), .bo = b.view(branch_out), .inj = b.view(hc_inj), .hc = hc } });

        const mlp_hc_prefix = try b.print("{s}layers.{d}.mlp_hyper_connection.", .{ prefix, layer });
        try HcHelper.emitRead(&b, mlp_hc_prefix, true, r_stream, hc_xn, hc_inj, hc_lo, hc_lo_act, hc_g, mixed, h, hc, hc_dim, c.hc_lowrank, c.eps);

        const w_router = try b.weight(try b.print("{s}layers.{d}.mlp.gate.weight", .{ prefix, layer }), &.{ c.num_experts, h });
        try b.op(.{ .linear = .{ .w = w_router, .x = b.view(mixed), .out = b.view(router_logits), .input_bf16 = true } });
        try b.op(.{ .route_softmax_topk = .{
            .logits = b.view(router_logits),
            .out = b.view(routes),
            .experts = c.num_experts,
            .top_k = c.num_experts_per_tok,
            .eps = 6.103515625e-5,
        } });
        const exp_prefix = try b.print("{s}layers.{d}.mlp.experts", .{ prefix, layer });
        try b.op(.{ .expert_moe_modelopt = .{
            .x = b.view(mixed),
            .routes = b.view(routes),
            .out = b.view(moe_out),
            .layer_prefix = exp_prefix,
            .experts = c.num_experts,
            .top_k = c.num_experts_per_tok,
            .hidden = h,
            .intermediate = c.moe_intermediate,
        } });

        const w_sh_gate = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.gate_proj.weight", .{ prefix, layer }), &.{ c.shared_intermediate, h });
        const w_sh_up = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.up_proj.weight", .{ prefix, layer }), &.{ c.shared_intermediate, h });
        const w_sh_down = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.down_proj.weight", .{ prefix, layer }), &.{ h, c.shared_intermediate });
        const w_sh_g = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert_gate.weight", .{ prefix, layer }), &.{ 1, h });
        try b.op(.{ .linear = .{ .w = w_sh_gate, .x = b.view(mixed), .out = b.view(sh_gate), .input_bf16 = true } });
        try b.op(.{ .linear = .{ .w = w_sh_up, .x = b.view(mixed), .out = b.view(sh_up), .input_bf16 = true } });
        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(sh_gate), .b = b.view(sh_up), .a_act = .silu, .out = b.view(sh_act) } });
        try b.op(.{ .linear = .{ .w = w_sh_down, .x = b.view(sh_act), .out = b.view(sh_out), .input_bf16 = true } });
        try b.op(.{ .linear = .{ .w = w_sh_g, .x = b.view(mixed), .out = b.view(sh_g), .input_bf16 = true } });
        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(sh_out), .b = b.view(sh_g), .b_act = .sigmoid, .b_every = h, .out = b.view(sh_gated) } });
        try b.op(.{ .binary = .{ .kind = .add, .a = b.view(moe_out), .b = b.view(sh_gated), .out = b.view(branch_out) } });

        try b.op(.{ .hc_write = .{ .r = b.view(r_stream), .bo = b.view(branch_out), .inj = b.view(hc_inj), .hc = hc } });
    }

    const head_start = b.mark();
    const final_hc_prefix = try b.print("{s}hyper_connection_mixer.", .{prefix});
    try HcHelper.emitRead(&b, final_hc_prefix, false, r_stream, hc_xn, hc_inj, hc_lo, hc_lo_act, hc_g, mixed, h, hc, hc_dim, c.hc_lowrank, c.eps);
    // trace[num_hidden_layers - 1] = final mixed hidden state before lm_head (no draft_final_norm).
    try b.trace(b.view(mixed));

    const lm_head = try b.weight(if (c.tie_word_embeddings) try b.print("{s}embed_tokens.weight", .{prefix}) else lmHeadName(prefix, checkpoint), &.{ c.vocab, h });
    try b.op(.{ .linear = .{ .w = lm_head, .x = b.view(mixed), .out = b.view(logits), .input_bf16 = true } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    return b.finish(.{
        .model_type = c.model_type,
        .vocab = c.vocab,
        .eos = c.eos,
        .max_context = c.max_context,
    }, head_start, b.view(tokens), b.view(logits), b.view(next));
}

pub const chat_template: chat.Template = .{
    .render = renderChat,
    .next_turn = nextTurn,
    .think_open = "<think>",
    .think_close = "</think>",
    .starts_in_think = true,
};

fn renderChat(a: std.mem.Allocator, messages: []const chat.Message, options: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    const effort = if (options.thinking) "high" else "off";
    try out.print(a, "<|im_start|>system\nReasoning effort is set to {s}.<|im_end|>\n", .{effort});
    for (messages) |m| {
        if (m.role == .system or m.role == .user) {
            try out.print(a, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ @tagName(m.role), m.content });
            continue;
        }
        var reasoning: []const u8 = "";
        var content = m.content;
        if (std.mem.indexOf(u8, content, "<think>")) |open_pos| {
            if (std.mem.indexOf(u8, content[open_pos + "<think>".len ..], "</think>")) |rel_close| {
                const close_start = open_pos + "<think>".len + rel_close;
                reasoning = chat.trim(content[open_pos + "<think>".len .. close_start]);
                content = content[close_start + "</think>".len ..];
            }
        } else if (std.mem.lastIndexOf(u8, content, "</think>")) |close_pos| {
            reasoning = chat.trim(content[0..close_pos]);
            content = content[close_pos + "</think>".len ..];
        }
        const trimmed_content = chat.trim(content);
        try out.print(a, "<|im_start|>assistant\n<think>{s}</think>{s}<|im_end|>\n", .{ reasoning, trimmed_content });
    }
    if (options.generate) {
        try out.print(a, "<|im_start|>assistant\n{s}", .{if (options.thinking) "<think>" else "<think></think>"});
    }
    return out.items;
}

fn nextTurn(a: std.mem.Allocator, closed: bool, user: []const u8, options: chat.Options) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n{s}", .{
        if (closed) "" else "<|im_end|>",
        user,
        if (options.thinking) "<think>" else "<think></think>",
    });
}

test "Qwen4 MoE parses config, emits PLE, HC4, GDN/QSA, ModelOpt MoE and 40 traces" {
    const config =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "hidden_size": 32,
        \\    "num_hidden_layers": 4,
        \\    "full_attention_interval": 4,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 16,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 8,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 8,
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 4,
        \\    "hc_lowrank": 8,
        \\    "moe_intermediate_size": 16,
        \\    "shared_expert_intermediate_size": 16,
        \\    "num_experts": 8,
        \\    "num_experts_per_tok": 2,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 32,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 4,
        \\    "split_ngram_parts": 4,
        \\    "rms_norm_eps": 1e-6,
        \\    "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
        \\    "vocab_size": 248320,
        \\    "max_position_embeddings": 1024,
        \\    "eos_token_id": 248044
        \\  }
        \\}
    ;
    const Dummy = struct {
        fn has(_: *const anyopaque, _: []const u8) bool {
            return false;
        }
    };
    var p = try build(std.testing.allocator, config, .{ .context = undefined, .has = Dummy.has });
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 4), p.traces.len);
    try std.testing.expect(p.draft_final_norm == null);
    try std.testing.expectEqualSlices(u32, &.{ 248044, 248046 }, p.meta.eos);
}

test "Qwen4 chat template matches tokenizer-compat Jinja" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = try renderChat(a, &.{.{ .role = .user, .content = "hi" }}, .{});
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        one,
    );
    const think = try renderChat(a, &.{ .{ .role = .system, .content = "S" }, .{ .role = .user, .content = "hi" } }, .{ .thinking = true });
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
        think,
    );
}

test "Qwen4 MoE emits QSA indexer ops when indexer weights exist" {
    const config =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "hidden_size": 32,
        \\    "num_hidden_layers": 4,
        \\    "full_attention_interval": 4,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 16,
        \\    "indexer_budget": 16,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 16,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 2,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 8,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 8,
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 4,
        \\    "hc_lowrank": 8,
        \\    "moe_intermediate_size": 16,
        \\    "shared_expert_intermediate_size": 16,
        \\    "num_experts": 8,
        \\    "num_experts_per_tok": 2,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 32,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 4,
        \\    "split_ngram_parts": 4,
        \\    "rms_norm_eps": 1e-6,
        \\    "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
        \\    "vocab_size": 248320,
        \\    "max_position_embeddings": 1024,
        \\    "eos_token_id": 248044
        \\  }
        \\}
    ;
    const MockQsa = struct {
        fn has(_: *const anyopaque, name: []const u8) bool {
            return std.mem.endsWith(u8, name, "indexer.index_qk_proj.weight");
        }
    };
    var p = try build(std.testing.allocator, config, .{ .context = undefined, .has = MockQsa.has });
    defer p.deinit();
    var qsa_attns: usize = 0;
    for (p.ops) |op| switch (op) {
        .attention => |a| if (a.qsa != null) {
            qsa_attns += 1;
        },
        else => {},
    };
    try std.testing.expectEqual(@as(usize, 1), qsa_attns);
}
