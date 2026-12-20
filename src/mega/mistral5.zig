//! Mistral 5 / NemoChonk front end (Nano 95B-A7B, Flash 422B-A24B):
//! 3-stream wide residuals, Gated DeltaProduct (GDP) linear attention, NoPE
//! Sparse MQA with 4-head DSA indexer, latent MXFP4 MoE with shortcut pre-mixer
//! routing and clamped squared-ReLU, and Tekken v15 chat template.
const std = @import("std");
const ir = @import("ir.zig");
const lfm3 = @import("lfm3.zig");
const chat = @import("chat.zig");
const Allocator = std.mem.Allocator;

pub const Checkpoint = lfm3.Checkpoint;
pub const MixerKind = enum { gdp, sparse_mqa };
pub const FfnKind = enum { none, dense, moe };
pub const Layout = enum { per_expert, stacked_lm, stacked_model };

pub const Block = struct { block_idx: u32, mixer_sub: u32, ffn_sub: u32, mixer: MixerKind, ffn: FfnKind };

pub const Config = struct {
    model_type: []const u8,
    hidden: u32,
    intermediate: u32,
    blocks: []const Block,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    eps: f32,
    vocab: u32,
    tie_word_embeddings: bool,
    eos: []const u32,
    max_context: u32,
    streams: u32,
    max_forget: f32,
    clamp_scale: f32,
    gdp_k_heads: u32,
    gdp_v_heads: u32,
    gdp_k_head_dim: u32,
    gdp_v_head_dim: u32,
    gdp_conv_taps: u32,
    gdp_householder: u32,
    gdp_decay_lb: f32,
    idx_heads: u32,
    idx_dim: u32,
    idx_topk: u32,
    idx_eps: f32,
    num_experts: u32,
    top_k: u32,
    moe_intermediate: u32,
    moe_latent: u32,
    n_shared_experts: u32,
    routed_scale: f32,
};

const Obj = std.json.ObjectMap;

fn obj(v: std.json.Value) !Obj {
    return if (v == .object) v.object else error.InvalidConfig;
}
fn optObj(m: Obj, k: []const u8) !?Obj {
    const v = m.get(k) orelse return null;
    return switch (v) {
        .null => null,
        .object => |o| o,
        else => error.InvalidConfig,
    };
}
fn reqU32(m: Obj, k: []const u8) !u32 {
    const v = m.get(k) orelse return error.MissingConfigField;
    return if (v == .integer) std.math.cast(u32, v.integer) orelse error.InvalidConfig else error.InvalidConfig;
}
fn optU32(m: Obj, k: []const u8, d: u32) !u32 {
    const v = m.get(k) orelse return d;
    return switch (v) {
        .null => d,
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidConfig,
        else => error.InvalidConfig,
    };
}
fn asF32(v: std.json.Value) !f32 {
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => return error.InvalidConfig,
    };
    const out: f32 = @floatCast(f);
    return if (std.math.isFinite(out)) out else error.InvalidConfig;
}
fn reqF32(m: Obj, k: []const u8) !f32 {
    return asF32(m.get(k) orelse return error.MissingConfigField);
}
fn optF32(m: Obj, k: []const u8, d: f32) !f32 {
    const v = m.get(k) orelse return d;
    return if (v == .null) d else asF32(v);
}
fn optBool(m: Obj, k: []const u8, d: bool) !bool {
    const v = m.get(k) orelse return d;
    return switch (v) {
        .null => d,
        .bool => |b| b,
        else => error.InvalidConfig,
    };
}
fn optStr(m: Obj, k: []const u8) !?[]const u8 {
    const v = m.get(k) orelse return null;
    return switch (v) {
        .null => null,
        .string => |s| s,
        else => error.InvalidConfig,
    };
}
fn reqNull(m: Obj, k: []const u8) !void {
    if (m.get(k)) |v| if (v != .null) return error.UnsupportedConfig;
}
fn reqStr(m: Obj, k: []const u8, want: []const u8) !void {
    if (try optStr(m, k)) |s| if (!std.mem.eql(u8, s, want)) return error.UnsupportedConfig;
}

fn parseEos(a: Allocator, v: ?std.json.Value, vocab: u32) ![]const u32 {
    const fallback: u32 = if (vocab > 2) 2 else 0;
    const val = v orelse {
        const d = try a.alloc(u32, 1);
        d[0] = fallback;
        return d;
    };
    var list: std.ArrayList(u32) = .empty;
    switch (val) {
        .integer => |n| {
            const tok = std.math.cast(u32, n) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            try list.append(a, tok);
        },
        .array => |arr| for (arr.items) |item| {
            if (item != .integer) return error.InvalidConfig;
            const tok = std.math.cast(u32, item.integer) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            try list.append(a, tok);
        },
        .null => try list.append(a, fallback),
        else => return error.InvalidConfig,
    }
    return list.items;
}

fn parsePattern(a: Allocator, pattern: []const u8) ![]const Block {
    if (pattern.len == 0) return error.InvalidConfig;
    var blocks: std.ArrayList(Block) = .empty;
    for (pattern, 0..) |ch, i| {
        const idx: u32 = @intCast(i);
        switch (ch) {
            'M', '*' => try blocks.append(a, .{
                .block_idx = @intCast(blocks.items.len),
                .mixer_sub = idx,
                .ffn_sub = idx,
                .mixer = if (ch == 'M') .gdp else .sparse_mqa,
                .ffn = .none,
            }),
            '-', 'E' => {
                if (blocks.items.len == 0 or blocks.items[blocks.items.len - 1].ffn != .none) return error.InvalidConfig;
                const last = &blocks.items[blocks.items.len - 1];
                last.ffn = if (ch == '-') .dense else .moe;
                last.ffn_sub = if (ch == '-') idx else last.mixer_sub;
            },
            else => return error.UnsupportedConfig,
        }
    }
    return blocks.items;
}

fn checkDsaSharing(pattern: []const u8, sharing_str: []const u8) !void {
    var count: usize = 0;
    var cit = std.mem.splitScalar(u8, sharing_str, ',');
    while (cit.next()) |tok| {
        if (std.mem.trim(u8, tok, " \t\r\n").len == 0) return error.InvalidConfig;
        count += 1;
    }
    if (count == 0 or (count != 1 and pattern.len % count != 0)) return error.InvalidConfig;
    for (pattern, 0..) |ch, i| {
        const target = if (count == 1) 0 else i % count;
        var it = std.mem.splitScalar(u8, sharing_str, ',');
        var j: usize = 0;
        const mode = while (it.next()) |tok| : (j += 1) {
            if (j == target) break std.mem.trim(u8, tok, " \t\r\n");
        } else return error.InvalidConfig;
        if (!std.mem.eql(u8, mode, if (ch == '*') "full" else "off")) return error.UnsupportedConfig;
    }
}

fn validateConfig(c: Config) !void {
    if (c.hidden == 0 or c.heads == 0 or c.kv_heads == 0 or c.heads % c.kv_heads != 0) return error.InvalidConfig;
    if (c.head_dim == 0 or c.head_dim > 256 or c.vocab == 0 or c.max_context == 0 or c.blocks.len == 0) return error.InvalidConfig;
    if (!(c.eps > 0) or !(c.idx_eps > 0) or c.streams == 0 or c.streams > 8) return error.InvalidConfig;
    if (!(c.max_forget > 0 and c.max_forget <= 1.0) or !(c.clamp_scale > 0)) return error.InvalidConfig;
    var has_gdp = false;
    var has_mqa = false;
    var has_moe = false;
    var has_dense = false;
    for (c.blocks) |blk| {
        if (blk.mixer == .gdp) has_gdp = true else has_mqa = true;
        if (blk.ffn == .moe) has_moe = true else if (blk.ffn == .dense) has_dense = true;
    }
    if (has_dense and c.intermediate == 0) return error.InvalidConfig;
    if (has_gdp and (c.gdp_k_heads == 0 or c.gdp_v_heads == 0 or c.gdp_v_heads % c.gdp_k_heads != 0 or
        c.gdp_k_head_dim == 0 or c.gdp_k_head_dim % 32 != 0 or c.gdp_k_head_dim > 256 or
        c.gdp_v_head_dim == 0 or c.gdp_v_head_dim % 32 != 0 or c.gdp_v_head_dim > 64 or
        c.gdp_conv_taps == 0 or c.gdp_conv_taps > 8 or c.gdp_householder == 0 or c.gdp_householder > 8)) return error.InvalidConfig;
    if (has_mqa and (c.idx_heads == 0 or c.idx_heads > 8 or c.idx_dim == 0 or c.idx_dim % 4 != 0 or c.idx_topk == 0)) return error.InvalidConfig;
    if (has_moe and (c.num_experts == 0 or c.num_experts > 2048 or c.top_k == 0 or c.top_k > 32 or
        c.top_k > c.num_experts or c.moe_intermediate == 0 or c.moe_latent == 0 or
        c.n_shared_experts == 0 or c.moe_latent % 32 != 0 or c.moe_intermediate % 32 != 0 or
        !(c.routed_scale > 0))) return error.InvalidConfig;
}

fn checkVHeadDim(m: Obj, head_dim: u32) !void {
    if (m.get("v_head_dim")) |vh| if (vh != .null) {
        if (vh != .integer or std.math.cast(u32, vh.integer) != head_dim) return error.UnsupportedConfig;
    };
}

fn parseMistralParams(a: Allocator, root: Obj) !Config {
    try reqStr(root, "nope", "nope");
    for ([_][]const u8{ "yarn", "ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank", "kv_lora_rank", "kv_sharing" }) |k| try reqNull(root, k);
    try reqStr(root, "ffn_type", "squared_relu");
    try reqStr(root, "layer_naming_convention", "megatron");
    if (try optBool(root, "ssmax_scaling", false) or try optBool(root, "lerope", false)) return error.UnsupportedConfig;

    const head_dim = try reqU32(root, "head_dim");
    try checkVHeadDim(root, head_dim);
    const pattern = (try optStr(root, "hybrid_layer_pattern")) orelse return error.MissingConfigField;
    if (pattern.len != try reqU32(root, "n_layers")) return error.InvalidConfig;
    const blocks = try parsePattern(a, pattern);

    const dsa = (try optObj(root, "dsa")) orelse return error.MissingConfigField;
    if (try optU32(dsa, "rope_head_dim", 0) != 0 or !try optBool(dsa, "match_nope", true) or try optBool(dsa, "ssmax_scaling", false)) return error.UnsupportedConfig;
    if (try optStr(dsa, "sharing")) |sharing| try checkDsaSharing(pattern, sharing);

    const gdp = (try optObj(root, "gdp")) orelse return error.MissingConfigField;
    try reqStr(gdp, "output_gate", "mamba2");
    if (try optBool(gdp, "norm_before_gate", false)) return error.UnsupportedConfig;
    const decay = (try optObj(gdp, "decay")) orelse return error.MissingConfigField;
    try reqStr(decay, "activation", "softplus");

    const moe = (try optObj(root, "moe")) orelse return error.MissingConfigField;
    if (try optU32(moe, "num_expert_groups", 1) != 1 or try optU32(moe, "num_expert_groups_per_tok", 1) != 1) return error.UnsupportedConfig;
    if (!try optBool(moe, "expert_latent_rms_norm", false) or !try optBool(moe, "shortcut_moe_pos1", true) or !try optBool(moe, "use_load_balancing_bias", true)) return error.UnsupportedConfig;
    try reqStr(moe, "renorm_strategy", "NORMALIZED_SIGMOID");
    try reqStr(moe, "router_bias_space", "score");

    const wide = (try optObj((try optObj(root, "residual")) orelse return error.MissingConfigField, "wide_residual")) orelse return error.MissingConfigField;
    if (try optBool(wide, "wide_embedding", false)) return error.UnsupportedConfig;
    const retention = (try optObj(wide, "retention")) orelse return error.MissingConfigField;

    const vocab = try reqU32(root, "vocab_size");
    const c: Config = .{
        .model_type = (try optStr(root, "model_type")) orelse "mistral_large5",
        .hidden = try reqU32(root, "dim"),
        .intermediate = try optU32(root, "hidden_dim", 0),
        .blocks = blocks,
        .heads = try reqU32(root, "n_heads"),
        .kv_heads = try reqU32(root, "n_kv_heads"),
        .head_dim = head_dim,
        .eps = try optF32(root, "norm_eps", 1e-5),
        .vocab = vocab,
        .tie_word_embeddings = try optBool(root, "tied_embeddings", false),
        .eos = try parseEos(a, root.get("eos_token_id"), vocab),
        .max_context = try optU32(root, "max_position_embeddings", 1048576),
        .streams = try reqU32(wide, "num_residuals"),
        .max_forget = try reqF32(retention, "max_forget"),
        .clamp_scale = try optF32(root, "squared_relu_tanh_clamp_scale", 16.0),
        .gdp_k_heads = try reqU32(gdp, "n_qk_heads"),
        .gdp_v_heads = try reqU32(gdp, "n_v_heads"),
        .gdp_k_head_dim = try reqU32(gdp, "qk_head_dim"),
        .gdp_v_head_dim = try reqU32(gdp, "v_head_dim"),
        .gdp_conv_taps = try reqU32(gdp, "conv_kernel_size"),
        .gdp_householder = try reqU32(gdp, "num_householder"),
        .gdp_decay_lb = try optF32(decay, "lower_bound", -1e9),
        .idx_heads = try reqU32(dsa, "n_heads"),
        .idx_dim = try reqU32(dsa, "head_dim"),
        .idx_topk = try reqU32(dsa, "topk"),
        .idx_eps = try optF32(dsa, "norm_eps", 1e-6),
        .num_experts = try reqU32(moe, "num_experts"),
        .top_k = try reqU32(moe, "num_experts_per_tok"),
        .moe_intermediate = try reqU32(moe, "expert_hidden_dim"),
        .moe_latent = try reqU32(moe, "expert_latent_dim"),
        .n_shared_experts = try optU32(moe, "num_shared_experts", 1),
        .routed_scale = try optF32(moe, "routed_scale", 1.0),
    };
    try validateConfig(c);
    return c;
}

fn parseHfConfig(a: Allocator, outer: Obj, t: Obj) !Config {
    try reqStr(t, "nope", "nope");
    try reqNull(t, "yarn");
    if (try optBool(t, "wide_embedding", false) or try optBool(t, "norm_before_gate", false) or try optBool(t, "linear_norm_before_gate", false)) return error.UnsupportedConfig;
    if (try optU32(t, "num_expert_groups", 1) != 1 or !try optBool(t, "expert_latent_rms_norm", true)) return error.UnsupportedConfig;
    if (!try optBool(t, "use_load_balancing_bias", true) or !try optBool(t, "norm_topk_prob", true)) return error.UnsupportedConfig;
    try reqStr(t, "scoring_func", "sigmoid");
    try reqStr(t, "router_bias_space", "score");

    const head_dim = try reqU32(t, "head_dim");
    try checkVHeadDim(t, head_dim);
    const pattern = (try optStr(t, "hybrid_layer_pattern")) orelse return error.MissingConfigField;
    const blocks = try parsePattern(a, pattern);
    if (t.get("num_hidden_layers")) |nl| if (nl != .null and (nl != .integer or std.math.cast(usize, nl.integer) != blocks.len)) return error.InvalidConfig;
    if (t.get("index_topk_pattern")) |itp| if (itp != .null) {
        if (itp != .array or itp.array.items.len != blocks.len) return error.InvalidConfig;
        for (blocks, itp.array.items) |blk, item| {
            if (item != .string) return error.InvalidConfig;
            if (!std.mem.eql(u8, item.string, if (blk.mixer == .sparse_mqa) "F" else "D")) return error.UnsupportedConfig;
        }
    };

    const vocab = try reqU32(t, "vocab_size");
    const c: Config = .{
        .model_type = (try optStr(outer, "model_type")) orelse (try optStr(t, "model_type")) orelse "mistral_large5",
        .hidden = try reqU32(t, "hidden_size"),
        .intermediate = try optU32(t, "intermediate_size", 0),
        .blocks = blocks,
        .heads = try reqU32(t, "num_attention_heads"),
        .kv_heads = try reqU32(t, "num_key_value_heads"),
        .head_dim = head_dim,
        .eps = try optF32(t, "rms_norm_eps", 1e-5),
        .vocab = vocab,
        .tie_word_embeddings = try optBool(t, "tie_word_embeddings", try optBool(outer, "tie_word_embeddings", false)),
        .eos = try parseEos(a, t.get("eos_token_id") orelse outer.get("eos_token_id"), vocab),
        .max_context = try optU32(t, "max_position_embeddings", 1048576),
        .streams = try optU32(t, "num_residual_streams", 3),
        .max_forget = try optF32(t, "wide_residual_max_forget", 0.1),
        .clamp_scale = try optF32(t, "activation_tanh_clamp_scale", 16.0),
        .gdp_k_heads = try reqU32(t, "linear_num_key_heads"),
        .gdp_v_heads = try reqU32(t, "linear_num_value_heads"),
        .gdp_k_head_dim = try reqU32(t, "linear_key_head_dim"),
        .gdp_v_head_dim = try reqU32(t, "linear_value_head_dim"),
        .gdp_conv_taps = try optU32(t, "linear_conv_kernel_dim", 4),
        .gdp_householder = try optU32(t, "linear_num_householder", 3),
        .gdp_decay_lb = try optF32(t, "linear_decay_lower_bound", -1e9),
        .idx_heads = try optU32(t, "index_n_heads", 4),
        .idx_dim = try optU32(t, "index_head_dim", 128),
        .idx_topk = try reqU32(t, "index_topk"),
        .idx_eps = try optF32(t, "indexer_norm_eps", 1e-6),
        .num_experts = try reqU32(t, "n_routed_experts"),
        .top_k = try reqU32(t, "num_experts_per_tok"),
        .moe_intermediate = try reqU32(t, "moe_intermediate_size"),
        .moe_latent = try reqU32(t, "moe_latent_size"),
        .n_shared_experts = try optU32(t, "n_shared_experts", 1),
        .routed_scale = try optF32(t, "routed_scaling_factor", 1.0),
    };
    try validateConfig(c);
    return c;
}

pub const QuantMxfp4 = struct {
    default_mxfp4: bool = false,
    entries: std.StringHashMapUnmanaged(bool) = .empty,

    pub fn isMxfp4(self: QuantMxfp4, key: []const u8) bool {
        return self.entries.get(key) orelse self.default_mxfp4;
    }
};

fn parseQuantMxfp4(a: Allocator, outer: Obj) !QuantMxfp4 {
    const q = (try optObj(outer, "quantization")) orelse (try optObj(outer, "quantization_config")) orelse return .{};
    const default_mxfp4 = if (try optStr(q, "mode")) |m| std.mem.eql(u8, m, "mxfp4") else false;
    var entries: std.StringHashMapUnmanaged(bool) = .empty;
    var it = q.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .object) continue;
        const mode = (try optStr(e.value_ptr.object, "mode")) orelse continue;
        try entries.put(a, e.key_ptr.*, std.mem.eql(u8, mode, "mxfp4"));
    }
    return .{ .default_mxfp4 = default_mxfp4, .entries = entries };
}

pub const ParsedConfig = struct { cfg: Config, qm: QuantMxfp4 };

pub fn parseConfig(a: Allocator, bytes: []const u8) !ParsedConfig {
    const outer = try obj(try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}));
    const qm = try parseQuantMxfp4(a, outer);
    if (try optObj(outer, "text_config")) |tc| return .{ .cfg = try parseHfConfig(a, outer, tc), .qm = qm };
    const cfg = if (outer.get("dim") != null) try parseMistralParams(a, outer) else try parseHfConfig(a, outer, outer);
    return .{ .cfg = cfg, .qm = qm };
}

pub fn parse(a: Allocator, bytes: []const u8) !Config {
    return (try parseConfig(a, bytes)).cfg;
}

pub fn detectLayout(a: Allocator, cp: Checkpoint, c: Config) !Layout {
    for (c.blocks) |blk| {
        if (blk.ffn != .moe) continue;
        if (cp.has(cp.context, try std.fmt.allocPrint(a, "layers.{d}.experts.0.w1.weight", .{blk.mixer_sub}))) return .per_expert;
        if (cp.has(cp.context, try std.fmt.allocPrint(a, "language_model.model.layers.{d}.mlp.switch_mlp.w1.weight", .{blk.block_idx}))) return .stacked_lm;
        if (cp.has(cp.context, try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.w1.weight", .{blk.block_idx}))) return .stacked_model;
        return error.MissingExpertWeights;
    }
    if (cp.has(cp.context, "tok_embeddings.weight")) return .per_expert;
    return if (cp.has(cp.context, "language_model.model.embed_tokens.weight")) .stacked_lm else .stacked_model;
}

fn stemOf(layout: Layout) []const u8 {
    return switch (layout) {
        .per_expert => "",
        .stacked_lm => "language_model.model.",
        .stacked_model => "model.",
    };
}

const WideW = struct { read: ir.WeightId, write: ir.WeightId, ret: ir.WeightId, norm: ir.WeightId };

fn wideWeights(b: *ir.Builder, layout: Layout, p: []const u8, is_attn: bool, c: Config) !WideW {
    const pe = layout == .per_expert;
    const rn = if (pe) (if (is_attn) "attention_connection.reader.read_logit" else "ffn_connection.reader.read_logit") else (if (is_attn) "attention_wide_residual.read_logit" else "ffn_wide_residual.read_logit");
    const wn = if (pe) (if (is_attn) "attention_connection.writer.write_logit" else "ffn_connection.writer.write_logit") else (if (is_attn) "attention_wide_residual.write_logit" else "ffn_wide_residual.write_logit");
    const tn = if (pe) (if (is_attn) "attention_connection.writer.discount.retention_logit" else "ffn_connection.writer.discount.retention_logit") else (if (is_attn) "attention_wide_residual.retention_logit" else "ffn_wide_residual.retention_logit");
    const nn = if (pe) (if (is_attn) "attention_norm.weight" else "ffn_norm.weight") else (if (is_attn) "input_layernorm.weight" else "post_attention_layernorm.weight");
    return .{
        .read = try b.weight(try b.print("{s}.{s}", .{ p, rn }), &.{c.streams}),
        .write = try b.weight(try b.print("{s}.{s}", .{ p, wn }), &.{c.streams}),
        .ret = try b.weight(try b.print("{s}.{s}", .{ p, tn }), &.{c.streams}),
        .norm = try b.weight(try b.print("{s}.{s}", .{ p, nn }), &.{c.hidden}),
    };
}

fn isQuantized(b: *ir.Builder, cp: Checkpoint, name: []const u8) !bool {
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    const prefix = name[0 .. name.len - ".weight".len];
    return cp.has(cp.context, try b.print("{s}.scales", .{prefix}));
}

fn emitLin(b: *ir.Builder, cp: Checkpoint, name: []const u8, rows: u32, cols: u32, x: ir.StateId, out: ir.StateId) !void {
    const w = try b.weight(name, &.{ rows, cols });
    const quant = try isQuantized(b, cp, name);
    try b.op(.{ .linear = .{ .w = w, .x = b.view(x), .out = b.view(out), .input_bf16 = !quant } });
}

fn emitLn(b: *ir.Builder, prefix: []const u8, dim: u32, eps: f32, x: ir.StateId, out: ir.StateId) !void {
    const w = try b.weight(try b.print("{s}.weight", .{prefix}), &.{dim});
    const bias = try b.weight(try b.print("{s}.bias", .{prefix}), &.{dim});
    try b.op(.{ .layernorm = .{ .x = b.view(x), .weight = w, .bias = bias, .out = b.view(out), .group = dim, .eps = eps } });
}

fn emitReadNorm(b: *ir.Builder, streams: ir.StateId, r: ir.WeightId, nw: ir.WeightId, raw: ir.StateId, out: ir.StateId, c: Config) !void {
    try b.op(.{ .wide_read = .{ .streams = b.view(streams), .read_logit = r, .out = b.view(raw), .stream_count = c.streams } });
    try b.op(.{ .rmsnorm = .{ .x = b.view(raw), .weight = nw, .out = b.view(out), .group = c.hidden, .eps = c.eps } });
}

fn emitWrite(b: *ir.Builder, streams: ir.StateId, d: ir.StateId, d2: ?ir.StateId, w: WideW, c: Config) !void {
    try b.op(.{ .wide_write = .{ .streams = b.view(streams), .delta = b.view(d), .delta2 = if (d2) |x| b.view(x) else null, .write_logit = w.write, .retention_logit = w.ret, .stream_count = c.streams, .max_forget = c.max_forget } });
}

const DbViews = struct { decay: ir.View, beta: ir.View };

fn emitGdpDb(b: *ir.Builder, cp: Checkpoint, pe: bool, mp: []const u8, ap: []const u8, c: Config, mix_in: ir.StateId, g_db: ir.StateId, g_beta: ir.StateId, g_decay: ir.StateId) !DbViews {
    const beta_dim = c.gdp_v_heads * c.gdp_householder;
    const db_dim = c.gdp_v_heads + beta_dim;
    const wdb_name = try b.print("{s}.{s}.w_decay_beta.weight", .{ mp, ap });
    if (!pe and cp.has(cp.context, wdb_name)) {
        try emitLin(b, cp, wdb_name, db_dim, c.hidden, mix_in, g_db);
        return .{
            .decay = .{ .state = g_db, .col = 0, .width = c.gdp_v_heads },
            .beta = .{ .state = g_db, .col = c.gdp_v_heads, .width = beta_dim },
        };
    }
    try emitLin(b, cp, try b.print("{s}.{s}.w_beta.weight", .{ mp, ap }), beta_dim, c.hidden, mix_in, g_beta);
    try emitLin(b, cp, try b.print("{s}.{s}.w_decay.weight", .{ mp, ap }), c.gdp_v_heads, c.hidden, mix_in, g_decay);
    return .{ .decay = b.view(g_decay), .beta = b.view(g_beta) };
}

fn emitMqaIdxPre(b: *ir.Builder, cp: Checkpoint, ip: []const u8, c: Config, mix_in: ir.StateId, i_kraw: ir.StateId, i_w: ir.StateId, i_qin: ir.StateId) !void {
    try emitLin(b, cp, try b.print("{s}.wk.weight", .{ip}), c.idx_dim, c.hidden, mix_in, i_kraw);
    try emitLin(b, cp, try b.print("{s}.weights_proj.weight", .{ip}), c.idx_heads, c.hidden, mix_in, i_w);
    try emitLn(b, try b.print("{s}.q_input_norm", .{ip}), c.hidden, c.idx_eps, mix_in, i_qin);
}

fn emitRouteTopk(b: *ir.Builder, ep: []const u8, c: Config, r_logits: ir.StateId, r_routes: ir.StateId) !void {
    try b.op(.{ .route_topk = .{ .logits = b.view(r_logits), .correction = try b.weight(try b.print("{s}.router_biases", .{ep}), &.{c.num_experts}), .out = b.view(r_routes), .experts = c.num_experts, .top_k = c.top_k, .eps = 1e-20, .scale = c.routed_scale } });
}

fn expertSource(b: *ir.Builder, cp: Checkpoint, qm: QuantMxfp4, layout: Layout, blk: Block, proj: ir.NemoExpertProj, c: Config) !ir.NemoExpertSource {
    if (layout == .per_expert) return .{ .per_expert = .{ .prefix = try b.print("layers.{d}.experts", .{blk.mixer_sub}), .proj = proj } };
    const rows: usize = if (proj == .w1) c.moe_intermediate else c.moe_latent;
    const cols: usize = if (proj == .w1) c.moe_latent else c.moe_intermediate;
    const base = try b.print("{s}layers.{d}.mlp.switch_mlp.{s}", .{ stemOf(layout), blk.block_idx, if (proj == .w1) "w1" else "w2" });
    const payload = if (qm.isMxfp4(base)) blk_w: {
        if (cols % 8 != 0) return error.InvalidConfig;
        break :blk_w try b.rawWeight(try b.print("{s}.weight", .{base}), &.{ c.num_experts, rows, cols / 8 }, .u32);
    } else try b.rawWeight(try b.print("{s}.weight", .{base}), &.{ c.num_experts, rows, cols / 2 }, .u8);
    const s_cand = try b.print("{s}.scales", .{base});
    const s_name = if (cp.has(cp.context, s_cand)) s_cand else try b.print("{s}.weight_scale", .{base});
    return .{ .stacked = .{ .payload = payload, .scales = try b.rawWeight(s_name, &.{ c.num_experts, rows, cols / 32 }, .u8) } };
}

pub fn build(gpa: Allocator, config_bytes: []const u8, checkpoint: Checkpoint) !ir.Program {
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const a = b.allocator();
    const parsed = try parseConfig(a, config_bytes);
    const c = parsed.cfg;
    const qm = parsed.qm;
    const layout = try detectLayout(a, checkpoint, c);
    const pe = layout == .per_expert;
    const stem = stemOf(layout);

    const h = c.hidden;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const idx_q_dim = c.idx_heads * c.idx_dim;
    const gdp_q_dim = c.gdp_k_heads * c.gdp_k_head_dim;
    const gdp_k_dim = c.gdp_k_heads * c.gdp_householder * c.gdp_k_head_dim;
    const gdp_v_dim = c.gdp_v_heads * c.gdp_householder * c.gdp_v_head_dim;
    const gdp_out_dim = c.gdp_v_heads * c.gdp_v_head_dim;
    const gdp_beta_dim = c.gdp_v_heads * c.gdp_householder;
    const gdp_qkvg_dim = gdp_q_dim + gdp_k_dim + gdp_v_dim + gdp_out_dim;
    const gdp_db_dim = c.gdp_v_heads + gdp_beta_dim;
    const mqa_qkv_dim = q_dim + kv_dim + kv_dim;
    const shared_inter = c.moe_intermediate * c.n_shared_experts;

    var has_gdp = false;
    var has_mqa = false;
    var has_dense = false;
    var has_moe = false;
    var has_fused_qkvg = false;
    var has_unfused_qkvg = false;
    var has_fused_db = false;
    var has_unfused_db = false;
    var has_fused_mqa_qkv = false;
    var has_unfused_mqa_qkv = false;
    for (c.blocks) |blk| {
        const mp = if (pe) try b.print("layers.{d}", .{blk.mixer_sub}) else try b.print("{s}layers.{d}", .{ stem, blk.block_idx });
        if (blk.mixer == .gdp) {
            has_gdp = true;
            if (!pe and checkpoint.has(checkpoint.context, try b.print("{s}.self_attn.wqkv_gate.weight", .{mp}))) has_fused_qkvg = true else has_unfused_qkvg = true;
            if (!pe and checkpoint.has(checkpoint.context, try b.print("{s}.self_attn.w_decay_beta.weight", .{mp}))) has_fused_db = true else has_unfused_db = true;
        } else {
            has_mqa = true;
            if (!pe and checkpoint.has(checkpoint.context, try b.print("{s}.self_attn.qkv_proj.weight", .{mp}))) has_fused_mqa_qkv = true else has_unfused_mqa_qkv = true;
        }
        if (blk.ffn == .dense) has_dense = true else if (blk.ffn == .moe) has_moe = true;
    }

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const x_init = try b.state(.{ .name = "embed_x", .kind = .scratch, .width = h });
    const streams = try b.state(.{ .name = "streams", .kind = .scratch, .width = c.streams * h });
    const mix_raw = try b.state(.{ .name = "mix_raw", .kind = .scratch, .width = h });
    const mix_in = try b.state(.{ .name = "mix_in", .kind = .scratch, .width = h });
    const mix_out = try b.state(.{ .name = "mix_out", .kind = .scratch, .width = h });

    const g_qkvg = if (has_fused_qkvg) try b.state(.{ .name = "gdp_qkvg", .kind = .scratch, .width = gdp_qkvg_dim }) else 0;
    const g_q = if (has_unfused_qkvg) try b.state(.{ .name = "gdp_q", .kind = .scratch, .width = gdp_q_dim }) else 0;
    const g_k = if (has_unfused_qkvg) try b.state(.{ .name = "gdp_k", .kind = .scratch, .width = gdp_k_dim }) else 0;
    const g_v = if (has_unfused_qkvg) try b.state(.{ .name = "gdp_v", .kind = .scratch, .width = gdp_v_dim }) else 0;
    const g_gate = if (has_unfused_qkvg) try b.state(.{ .name = "gdp_gate", .kind = .scratch, .width = gdp_out_dim }) else 0;
    const g_db = if (has_fused_db) try b.state(.{ .name = "gdp_db", .kind = .scratch, .width = gdp_db_dim }) else 0;
    const g_beta = if (has_unfused_db) try b.state(.{ .name = "gdp_beta", .kind = .scratch, .width = gdp_beta_dim }) else 0;
    const g_decay = if (has_unfused_db) try b.state(.{ .name = "gdp_decay", .kind = .scratch, .width = c.gdp_v_heads }) else 0;
    const g_out = if (has_gdp) try b.state(.{ .name = "gdp_out", .kind = .scratch, .width = gdp_out_dim }) else 0;

    const a_qkv = if (has_fused_mqa_qkv) try b.state(.{ .name = "mqa_qkv", .kind = .scratch, .width = mqa_qkv_dim }) else 0;
    const a_q = if (has_unfused_mqa_qkv) try b.state(.{ .name = "mqa_q", .kind = .scratch, .width = q_dim }) else 0;
    const a_k = if (has_unfused_mqa_qkv) try b.state(.{ .name = "mqa_k", .kind = .scratch, .width = kv_dim }) else 0;
    const a_v = if (has_unfused_mqa_qkv) try b.state(.{ .name = "mqa_v", .kind = .scratch, .width = kv_dim }) else 0;
    const a_out = if (has_mqa) try b.state(.{ .name = "mqa_out", .kind = .scratch, .width = q_dim }) else 0;
    const i_qin = if (has_mqa) try b.state(.{ .name = "idx_qin", .kind = .scratch, .width = h }) else 0;
    const i_q = if (has_mqa) try b.state(.{ .name = "idx_q", .kind = .scratch, .width = idx_q_dim }) else 0;
    const i_kraw = if (has_mqa) try b.state(.{ .name = "idx_kraw", .kind = .scratch, .width = c.idx_dim }) else 0;
    const i_k = if (has_mqa) try b.state(.{ .name = "idx_k", .kind = .scratch, .width = c.idx_dim }) else 0;
    const i_w = if (has_mqa) try b.state(.{ .name = "idx_w", .kind = .scratch, .width = c.idx_heads }) else 0;

    const ffn_raw = if (has_dense or has_moe) try b.state(.{ .name = "ffn_raw", .kind = .scratch, .width = h }) else 0;
    const ffn_in = if (has_dense or has_moe) try b.state(.{ .name = "ffn_in", .kind = .scratch, .width = h }) else 0;
    const d_mid = if (has_dense) try b.state(.{ .name = "dense_mid", .kind = .scratch, .width = c.intermediate }) else 0;
    const d_act = if (has_dense) try b.state(.{ .name = "dense_act", .kind = .scratch, .width = c.intermediate }) else 0;
    const d_out = if (has_dense) try b.state(.{ .name = "dense_out", .kind = .scratch, .width = h }) else 0;

    const sc_raw = if (has_moe) try b.state(.{ .name = "sc_raw", .kind = .scratch, .width = h }) else 0;
    const sc_in = if (has_moe) try b.state(.{ .name = "sc_in", .kind = .scratch, .width = h }) else 0;
    const r_logits = if (has_moe) try b.state(.{ .name = "moe_logits", .kind = .scratch, .width = c.num_experts }) else 0;
    const r_routes = if (has_moe) try b.state(.{ .name = "moe_routes", .kind = .scratch, .width = 2 * c.top_k }) else 0;
    const m_lat_in = if (has_moe) try b.state(.{ .name = "moe_lat_in", .kind = .scratch, .width = c.moe_latent }) else 0;
    const m_mid = if (has_moe) try b.state(.{ .name = "moe_mid", .kind = .scratch, .width = c.top_k * c.moe_intermediate }) else 0;
    const m_lat_out = if (has_moe) try b.state(.{ .name = "moe_lat_out", .kind = .scratch, .width = c.moe_latent }) else 0;
    const m_lat_n = if (has_moe) try b.state(.{ .name = "moe_lat_n", .kind = .scratch, .width = c.moe_latent }) else 0;
    const m_out = if (has_moe) try b.state(.{ .name = "moe_out", .kind = .scratch, .width = h }) else 0;
    const sh_mid = if (has_moe) try b.state(.{ .name = "sh_mid", .kind = .scratch, .width = shared_inter }) else 0;
    const sh_act = if (has_moe) try b.state(.{ .name = "sh_act", .kind = .scratch, .width = shared_inter }) else 0;
    const sh_out = if (has_moe) try b.state(.{ .name = "sh_out", .kind = .scratch, .width = h }) else 0;

    const final_raw = try b.state(.{ .name = "final_raw", .kind = .scratch, .width = h });
    const final_in = try b.state(.{ .name = "final_in", .kind = .scratch, .width = h });
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    const embed_name = if (pe) "tok_embeddings.weight" else try b.print("{s}embed_tokens.weight", .{stem});
    const embed_w = try b.weight(embed_name, &.{ c.vocab, h });
    try b.op(.{ .embed = .{ .table = embed_w, .tokens = b.view(tokens), .out = b.view(x_init) } });
    try b.setEmbedHook(b.view(x_init));
    try b.op(.{ .hyper_init = .{ .x = b.view(x_init), .out = b.view(streams), .streams = c.streams } });

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const rec_words: u32 = c.gdp_v_heads * c.gdp_v_head_dim * c.gdp_k_head_dim;

    for (c.blocks) |blk| {
        const sub = blk.mixer_sub;
        const mp = if (pe) try b.print("layers.{d}", .{sub}) else try b.print("{s}layers.{d}", .{ stem, blk.block_idx });
        const aw = try wideWeights(&b, layout, mp, true, c);
        try emitReadNorm(&b, streams, aw.read, aw.norm, mix_raw, mix_in, c);

        const is_moe = blk.ffn == .moe;
        if (is_moe) {
            const sc_r = try b.weight(try b.print("{s}.{s}", .{ mp, if (pe) "shortcut_moe_reader.read_logit" else "mlp.shortcut_wide_residual.read_logit" }), &.{c.streams});
            const sc_nw = try b.weight(try b.print("{s}.{s}", .{ mp, if (pe) "shortcut_moe_pre_norm.weight" else "mlp.shortcut_norm.weight" }), &.{h});
            try emitReadNorm(&b, streams, sc_r, sc_nw, sc_raw, sc_in, c);
        }
        if (blk.block_idx > 0) try b.trace(b.view(mix_in));

        const ep = if (is_moe) (if (pe) mp else try b.print("{s}.mlp", .{mp})) else "";
        if (is_moe) {
            try emitLin(&b, checkpoint, try b.print("{s}.gate.weight", .{ep}), c.num_experts, h, sc_in, r_logits);
            try emitLin(&b, checkpoint, try b.print("{s}.routed_expert_down_proj.weight", .{ep}), c.moe_latent, h, sc_in, m_lat_in);
        }

        const ap = if (pe) "attention" else "self_attn";
        switch (blk.mixer) {
            .gdp => {
                const db_pre = if (is_moe) try emitGdpDb(&b, checkpoint, pe, mp, ap, c, mix_in, g_db, g_beta, g_decay) else null;
                const wqkvg_name = try b.print("{s}.{s}.wqkv_gate.weight", .{ mp, ap });
                const fused_qkvg = !pe and checkpoint.has(checkpoint.context, wqkvg_name);
                const QkvgViews = struct { q: ir.View, k: ir.View, v: ir.View, gate: ir.View };
                const qkvg: QkvgViews = if (fused_qkvg) blk_v: {
                    try emitLin(&b, checkpoint, wqkvg_name, gdp_qkvg_dim, h, mix_in, g_qkvg);
                    break :blk_v .{
                        .q = .{ .state = g_qkvg, .col = 0, .width = gdp_q_dim },
                        .k = .{ .state = g_qkvg, .col = gdp_q_dim, .width = gdp_k_dim },
                        .v = .{ .state = g_qkvg, .col = gdp_q_dim + gdp_k_dim, .width = gdp_v_dim },
                        .gate = .{ .state = g_qkvg, .col = gdp_q_dim + gdp_k_dim + gdp_v_dim, .width = gdp_out_dim },
                    };
                } else blk_v: {
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wq.weight", .{ mp, ap }), gdp_q_dim, h, mix_in, g_q);
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wk.weight", .{ mp, ap }), gdp_k_dim, h, mix_in, g_k);
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wv.weight", .{ mp, ap }), gdp_v_dim, h, mix_in, g_v);
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wo_gate.weight", .{ mp, ap }), gdp_out_dim, h, mix_in, g_gate);
                    break :blk_v .{ .q = b.view(g_q), .k = b.view(g_k), .v = b.view(g_v), .gate = b.view(g_gate) };
                };
                const db = db_pre orelse try emitGdpDb(&b, checkpoint, pe, mp, ap, c, mix_in, g_db, g_beta, g_decay);
                if (is_moe) {
                    try emitRouteTopk(&b, ep, c, r_logits, r_routes);
                    try b.op(.{ .mxfp4_expert_up = .{ .x = b.view(m_lat_in), .routes = b.view(r_routes), .source = try expertSource(&b, checkpoint, qm, layout, blk, .w1, c), .out = b.view(m_mid), .experts = c.num_experts, .top_k = c.top_k, .hidden = c.moe_latent, .intermediate = c.moe_intermediate, .clamp_scale = c.clamp_scale, .round_before_square = .bf16 } });
                }
                const fused_conv_name = try b.print("{s}.{s}.conv1d.weight", .{ mp, ap });
                const has_fused_conv = !pe and checkpoint.has(checkpoint.context, fused_conv_name);
                const ConvIds = struct { q: ir.WeightId, k: ir.WeightId, v: ir.WeightId, fused: ?ir.WeightId };
                const conv_ids: ConvIds = if (has_fused_conv) blk_c: {
                    const fw = try b.weight(fused_conv_name, &.{ gdp_q_dim + gdp_k_dim + gdp_v_dim, c.gdp_conv_taps, 1 });
                    break :blk_c .{ .q = fw, .k = fw, .v = fw, .fused = fw };
                } else .{
                    .q = try b.weight(try b.print("{s}.{s}.q_conv1d.weight", .{ mp, ap }), &.{ gdp_q_dim, c.gdp_conv_taps }),
                    .k = try b.weight(try b.print("{s}.{s}.k_conv1d.weight", .{ mp, ap }), &.{ gdp_k_dim, c.gdp_conv_taps }),
                    .v = try b.weight(try b.print("{s}.{s}.v_conv1d.weight", .{ mp, ap }), &.{ gdp_v_dim, c.gdp_conv_taps }),
                    .fused = null,
                };
                const dp = if (pe) "attention.decay" else "self_attn";
                const q_ring = try b.state(.{ .name = try b.print("gdp_qc{d}", .{sub}), .kind = .ring, .width = gdp_q_dim, .horizon = c.gdp_conv_taps - 1 });
                const k_ring = try b.state(.{ .name = try b.print("gdp_kc{d}", .{sub}), .kind = .ring, .width = gdp_k_dim, .horizon = c.gdp_conv_taps - 1 });
                const v_ring = try b.state(.{ .name = try b.print("gdp_vc{d}", .{sub}), .kind = .ring, .width = gdp_v_dim, .horizon = c.gdp_conv_taps - 1 });
                const st = try b.state(.{ .name = try b.print("gdp_st{d}", .{sub}), .kind = .recurrent, .width = rec_words });
                try b.op(.{ .gdp_recurrence = .{
                    .q = qkvg.q,
                    .k = qkvg.k,
                    .v = qkvg.v,
                    .beta = db.beta,
                    .decay = db.decay,
                    .gate = qkvg.gate,
                    .a_log = try b.weight(try b.print("{s}.{s}.A_log", .{ mp, dp }), &.{c.gdp_v_heads}),
                    .dt_bias = try b.weight(try b.print("{s}.{s}.dt_bias", .{ mp, dp }), &.{c.gdp_v_heads}),
                    .norm_weight = try b.weight(try b.print("{s}.{s}.o_norm.weight", .{ mp, ap }), &.{gdp_out_dim}),
                    .q_conv_w = conv_ids.q,
                    .k_conv_w = conv_ids.k,
                    .v_conv_w = conv_ids.v,
                    .fused_conv_w = conv_ids.fused,
                    .q_conv_ring = q_ring,
                    .k_conv_ring = k_ring,
                    .v_conv_ring = v_ring,
                    .state = st,
                    .out = b.view(g_out),
                    .k_heads = c.gdp_k_heads,
                    .v_heads = c.gdp_v_heads,
                    .k_head_dim = c.gdp_k_head_dim,
                    .v_head_dim = c.gdp_v_head_dim,
                    .num_householder = c.gdp_householder,
                    .conv_taps = c.gdp_conv_taps,
                    .decay_lb = c.gdp_decay_lb,
                    .eps = 1e-6,
                    .norm_eps = c.eps,
                } });
                try emitLin(&b, checkpoint, try b.print("{s}.{s}.weight", .{ mp, if (pe) "attention.wo" else "self_attn.o_proj" }), h, gdp_out_dim, g_out, mix_out);
            },
            .sparse_mqa => {
                const ip = try b.print("{s}.{s}.indexer", .{ mp, ap });
                if (is_moe) try emitMqaIdxPre(&b, checkpoint, ip, c, mix_in, i_kraw, i_w, i_qin);
                const qkv_name = try b.print("{s}.{s}.qkv_proj.weight", .{ mp, ap });
                const fused_qkv = !pe and checkpoint.has(checkpoint.context, qkv_name);
                const MqaQkvViews = struct { q: ir.View, k: ir.View, v: ir.View };
                const mqa_qkv: MqaQkvViews = if (fused_qkv) blk_a: {
                    try emitLin(&b, checkpoint, qkv_name, mqa_qkv_dim, h, mix_in, a_qkv);
                    break :blk_a .{
                        .q = .{ .state = a_qkv, .col = 0, .width = q_dim },
                        .k = .{ .state = a_qkv, .col = q_dim, .width = kv_dim },
                        .v = .{ .state = a_qkv, .col = q_dim + kv_dim, .width = kv_dim },
                    };
                } else blk_a: {
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wq.weight", .{ mp, ap }), q_dim, h, mix_in, a_q);
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wk.weight", .{ mp, ap }), kv_dim, h, mix_in, a_k);
                    try emitLin(&b, checkpoint, try b.print("{s}.{s}.wv.weight", .{ mp, ap }), kv_dim, h, mix_in, a_v);
                    break :blk_a .{ .q = b.view(a_q), .k = b.view(a_k), .v = b.view(a_v) };
                };
                if (!is_moe) try emitMqaIdxPre(&b, checkpoint, ip, c, mix_in, i_kraw, i_w, i_qin);
                try emitLn(&b, try b.print("{s}.k_norm", .{ip}), c.idx_dim, c.idx_eps, i_kraw, i_k);
                try emitLin(&b, checkpoint, try b.print("{s}.wq_b.weight", .{ip}), idx_q_dim, h, i_qin, i_q);
                if (is_moe) try emitRouteTopk(&b, ep, c, r_logits, r_routes);
                const k_cache = try b.state(.{ .name = try b.print("mqa_k{d}", .{sub}), .kind = .sequence, .width = kv_dim });
                const v_cache = try b.state(.{ .name = try b.print("mqa_v{d}", .{sub}), .kind = .sequence, .width = kv_dim });
                const ik_cache = try b.state(.{ .name = try b.print("idx_k{d}", .{sub}), .kind = .sequence, .width = c.idx_dim });
                try b.op(.{ .dsa_sparse_mqa = .{
                    .q = mqa_qkv.q,
                    .k = mqa_qkv.k,
                    .v = mqa_qkv.v,
                    .idx_q = b.view(i_q),
                    .idx_k = b.view(i_k),
                    .idx_weights = b.view(i_w),
                    .k_cache = k_cache,
                    .v_cache = v_cache,
                    .idx_k_cache = ik_cache,
                    .out = b.view(a_out),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .dim = c.head_dim,
                    .idx_heads = c.idx_heads,
                    .idx_dim = c.idx_dim,
                    .topk = c.idx_topk,
                    .scale = attn_scale,
                } });
                try emitLin(&b, checkpoint, try b.print("{s}.{s}.weight", .{ mp, if (pe) "attention.wo" else "self_attn.o_proj" }), h, q_dim, a_out, mix_out);
            },
        }
        if (is_moe and blk.mixer != .gdp) try b.op(.{ .mxfp4_expert_up = .{ .x = b.view(m_lat_in), .routes = b.view(r_routes), .source = try expertSource(&b, checkpoint, qm, layout, blk, .w1, c), .out = b.view(m_mid), .experts = c.num_experts, .top_k = c.top_k, .hidden = c.moe_latent, .intermediate = c.moe_intermediate, .clamp_scale = c.clamp_scale, .round_before_square = .bf16 } });
        try emitWrite(&b, streams, mix_out, null, aw, c);

        switch (blk.ffn) {
            .none => {},
            .dense => {
                const fp = if (pe) try b.print("layers.{d}", .{blk.ffn_sub}) else mp;
                const fw = try wideWeights(&b, layout, fp, false, c);
                try emitReadNorm(&b, streams, fw.read, fw.norm, ffn_raw, ffn_in, c);
                const dp = if (pe) "ffn.ffn" else "mlp";
                try emitLin(&b, checkpoint, try b.print("{s}.{s}.w1.weight", .{ fp, dp }), c.intermediate, h, ffn_in, d_mid);
                try b.op(.{ .clamped_relu2 = .{ .x = b.view(d_mid), .out = b.view(d_act), .clamp_scale = c.clamp_scale, .round_before_square = .bf16 } });
                try emitLin(&b, checkpoint, try b.print("{s}.{s}.w2.weight", .{ fp, dp }), h, c.intermediate, d_act, d_out);
                try emitWrite(&b, streams, d_out, null, fw, c);
            },
            .moe => {
                const fw = try wideWeights(&b, layout, mp, false, c);
                try emitReadNorm(&b, streams, fw.read, fw.norm, ffn_raw, ffn_in, c);
                try b.op(.{ .mxfp4_expert_down = .{ .x = b.view(m_mid), .routes = b.view(r_routes), .source = try expertSource(&b, checkpoint, qm, layout, blk, .w2, c), .out = b.view(m_lat_out), .experts = c.num_experts, .top_k = c.top_k, .hidden = c.moe_latent, .intermediate = c.moe_intermediate } });
                try emitLin(&b, checkpoint, try b.print("{s}.shared_experts.w1.weight", .{ep}), shared_inter, h, ffn_in, sh_mid);
                try b.op(.{ .rmsnorm = .{ .x = b.view(m_lat_out), .weight = try b.weight(try b.print("{s}.routed_expert_norm.weight", .{ep}), &.{c.moe_latent}), .out = b.view(m_lat_n), .group = c.moe_latent, .eps = c.eps } });
                try b.op(.{ .clamped_relu2 = .{ .x = b.view(sh_mid), .out = b.view(sh_act), .clamp_scale = c.clamp_scale, .round_before_square = .bf16 } });
                try emitLin(&b, checkpoint, try b.print("{s}.routed_expert_up_proj.weight", .{ep}), h, c.moe_latent, m_lat_n, m_out);
                try emitLin(&b, checkpoint, try b.print("{s}.shared_experts.w2.weight", .{ep}), h, shared_inter, sh_act, sh_out);
                try emitWrite(&b, streams, m_out, sh_out, fw, c);
            },
        }
    }

    const head = b.mark();
    try emitReadNorm(&b, streams, try b.weight(try b.print("{s}wide_residual_readout.read_logit", .{stem}), &.{c.streams}), try b.weight(try b.print("{s}norm.weight", .{stem}), &.{h}), final_raw, final_in, c);
    try b.trace(b.view(final_in));
    try b.setDraftFinalNorm(b.view(final_in));

    const lm_head_name = if (c.tie_word_embeddings) embed_name else switch (layout) {
        .per_expert => "output.weight",
        .stacked_lm => if (checkpoint.has(checkpoint.context, "language_model.lm_head.weight") or !checkpoint.has(checkpoint.context, "lm_head.weight")) "language_model.lm_head.weight" else "lm_head.weight",
        .stacked_model => "lm_head.weight",
    };
    const lm_head_w = if (c.tie_word_embeddings) embed_w else try b.weight(lm_head_name, &.{ c.vocab, h });
    try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(final_in), .out = b.view(logits), .input_bf16 = !(try isQuantized(&b, checkpoint, lm_head_name)) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    return b.finish(.{ .model_type = c.model_type, .vocab = c.vocab, .eos = c.eos, .max_context = c.max_context }, head, b.view(tokens), b.view(logits), b.view(next));
}

// Tekken v15 chat template (matches oMLX processing.py; text-only turns).
pub const chat_template: chat.Template = .{
    .render = renderChat,
    .next_turn = nextTurn,
    .think_open = "[THINK]",
    .think_close = "[/THINK]",
    .starts_in_think = false,
};

fn renderChat(a: Allocator, messages: []const chat.Message, options: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    const effort = options.effort orelse (if (options.thinking) "high" else "low");
    try out.appendSlice(a, "<s>");
    var first_user = true;
    for (messages) |m| switch (m.role) {
        .system => try out.print(a, "[SYSTEM_PROMPT]{s}[/SYSTEM_PROMPT]", .{m.content}),
        .user => {
            if (first_user) {
                try out.print(a, "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{s}\"}}[/MODEL_SETTINGS]", .{effort});
                first_user = false;
            }
            try out.print(a, "[INST]{s}[/INST]", .{m.content});
        },
        .assistant => try out.print(a, "{s}</s>", .{m.content}),
    };
    return out.items;
}

fn nextTurn(a: Allocator, closed: bool, user: []const u8, _: chat.Options) ![]u8 {
    return std.fmt.allocPrint(a, "{s}[INST]{s}[/INST]", .{ if (closed) "" else "</s>", user });
}

fn hasPerExpert(_: *const anyopaque, n: []const u8) bool {
    return std.mem.eql(u8, n, "layers.5.experts.0.w1.weight") or std.mem.eql(u8, n, "tok_embeddings.weight");
}
fn hasStackedLm(_: *const anyopaque, n: []const u8) bool {
    return std.mem.eql(u8, n, "language_model.model.layers.3.mlp.switch_mlp.w1.weight") or
        std.mem.endsWith(u8, n, ".self_attn.q_conv1d.weight") or
        std.mem.eql(u8, n, "language_model.model.layers.3.self_attn.wq.weight") or
        std.mem.eql(u8, n, "language_model.lm_head.weight");
}
fn hasNoExperts(_: *const anyopaque, _: []const u8) bool {
    return false;
}

const nano_params_json =
    \\{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":262144,"tied_embeddings":false,"max_position_embeddings":1048576,"nope":"nope","yarn":null,
    \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"norm_eps":1e-6,"sharing":"off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"},
    \\"moe":{"num_experts":512,"num_experts_per_tok":10,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},
    \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-","layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
    \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},
    \\"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}}}
;

const flash_params_json =
    \\{"dim":5632,"n_layers":7,"head_dim":256,"hidden_dim":16384,"n_heads":32,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":262144,"tied_embeddings":false,"max_position_embeddings":1048576,"nope":"nope","yarn":null,
    \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"norm_eps":1e-6,"sharing":"off,off,off,off,off,full,off"},
    \\"moe":{"num_experts":512,"num_experts_per_tok":10,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":7168,"num_shared_experts":1,"expert_latent_dim":1536,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},
    \\"hybrid_layer_pattern":"M-M-M*E","layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
    \\"gdp":{"n_qk_heads":32,"n_v_heads":32,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},
    \\"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}}}
;

test "parse and lower Nano 95B per_expert and Flash 422B stacked layouts" {
    var p = try build(std.testing.allocator, nano_params_json, .{ .context = undefined, .has = hasPerExpert });
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 40), p.traces.len);
    try std.testing.expect(p.draft_final_norm != null);
    try std.testing.expectEqualStrings("wide_read", p.ops[p.head_start].name());
    var found_pe = false;
    for (p.ops) |op| if (op == .mxfp4_expert_up) {
        try std.testing.expect(op.mxfp4_expert_up.source == .per_expert);
        try std.testing.expectEqualStrings("layers.5.experts", op.mxfp4_expert_up.source.per_expert.prefix);
        found_pe = true;
        break;
    };
    try std.testing.expect(found_pe);

    var found_gdp_moe_overlap = false;
    var last_up_idx: ?usize = null;
    var last_route_idx: ?usize = null;
    for (p.ops, 0..) |op, idx| switch (op) {
        .route_topk => last_route_idx = idx,
        .mxfp4_expert_up => last_up_idx = idx,
        .gdp_recurrence => {
            if (last_up_idx) |u| {
                if (last_route_idx) |r| {
                    if (r < u and u < idx) found_gdp_moe_overlap = true;
                }
            }
            last_up_idx = null;
            last_route_idx = null;
        },
        .dsa_sparse_mqa => {
            last_up_idx = null;
            last_route_idx = null;
        },
        else => {},
    };
    try std.testing.expect(found_gdp_moe_overlap);

    var pf = try build(std.testing.allocator, flash_params_json, .{ .context = undefined, .has = hasStackedLm });
    defer pf.deinit();
    try std.testing.expectEqual(@as(usize, 4), pf.traces.len);
    var found_st = false;
    for (pf.ops) |op| if (op == .mxfp4_expert_up) {
        try std.testing.expect(op.mxfp4_expert_up.source == .stacked);
        try std.testing.expectEqual(@as(u32, 1536), op.mxfp4_expert_up.hidden);
        try std.testing.expectEqual(@as(u32, 7168), op.mxfp4_expert_up.intermediate);
        found_st = true;
    };
    try std.testing.expect(found_st);
    try std.testing.expectError(error.MissingExpertWeights, build(std.testing.allocator, flash_params_json, .{ .context = undefined, .has = hasNoExperts }));
}

test "fail closed on unsupported config invariants" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad = [_]struct { old: []const u8, new: []const u8 }{
        .{ .old = "off,off,off,off,off,full,off", .new = "off,off,off,off,off,shared,off" },
        .{ .old = "\"wide_embedding\":false", .new = "\"wide_embedding\":true" },
        .{ .old = "\"num_expert_groups\":1", .new = "\"num_expert_groups\":2" },
        .{ .old = "\"expert_latent_rms_norm\":true", .new = "\"expert_latent_rms_norm\":false" },
        .{ .old = "\"nope\":\"nope\"", .new = "\"nope\":\"rope\"" },
        .{ .old = "\"yarn\":null", .new = "\"yarn\":{}" },
        .{ .old = "\"M-M-M*E\"", .new = "\"M-M-M?E\"" },
        .{ .old = "\"output_gate\":\"mamba2\"", .new = "\"output_gate\":\"silu\"" },
    };
    for (bad) |tc| try std.testing.expectError(error.UnsupportedConfig, parse(a, try std.mem.replaceOwned(u8, a, flash_params_json, tc.old, tc.new)));
}

test "Tekken v15 chat template emits system, model settings, and inst markers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const msgs = [_]chat.Message{ .{ .role = .system, .content = "Be brief." }, .{ .role = .user, .content = "Hi" } };
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        try chat_template.render(a, &msgs, .{ .thinking = true }),
    );
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        try chat_template.render(a, &msgs, .{ .thinking = true, .effort = "low" }),
    );
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        try chat_template.render(a, &msgs, .{ .thinking = false, .effort = "high" }),
    );
    try std.testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
        try chat_template.render(a, &msgs, .{ .thinking = false, .effort = "max" }),
    );
    try std.testing.expectEqualStrings("</s>[INST]More[/INST]", try chat_template.next_turn(a, false, "More", .{}));
}

fn hasOq4eMtp(_: *const anyopaque, n: []const u8) bool {
    const exact = [_][]const u8{
        "language_model.model.embed_tokens.weight",
        "language_model.model.embed_tokens.scales",
        "language_model.lm_head.weight",
        "language_model.lm_head.scales",
        "language_model.model.layers.0.self_attn.wqkv_gate.weight",
        "language_model.model.layers.0.self_attn.wqkv_gate.scales",
        "language_model.model.layers.0.self_attn.w_decay_beta.weight",
        "language_model.model.layers.0.self_attn.conv1d.weight",
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "language_model.model.layers.0.self_attn.o_proj.scales",
        "language_model.model.layers.0.mlp.w1.weight",
        "language_model.model.layers.0.mlp.w1.scales",
        "language_model.model.layers.0.mlp.w2.weight",
        "language_model.model.layers.0.mlp.w2.scales",
        "language_model.model.layers.1.self_attn.wqkv_gate.weight",
        "language_model.model.layers.1.self_attn.wqkv_gate.scales",
        "language_model.model.layers.1.self_attn.w_decay_beta.weight",
        "language_model.model.layers.1.self_attn.conv1d.weight",
        "language_model.model.layers.1.self_attn.o_proj.weight",
        "language_model.model.layers.1.self_attn.o_proj.scales",
        "language_model.model.layers.2.self_attn.qkv_proj.weight",
        "language_model.model.layers.2.self_attn.qkv_proj.scales",
        "language_model.model.layers.2.self_attn.o_proj.weight",
        "language_model.model.layers.2.self_attn.o_proj.scales",
        "language_model.model.layers.2.self_attn.indexer.wk.weight",
        "language_model.model.layers.2.self_attn.indexer.weights_proj.weight",
        "language_model.model.layers.2.self_attn.indexer.wq_b.weight",
        "language_model.model.layers.2.self_attn.indexer.wq_b.scales",
        "language_model.model.layers.2.mlp.gate.weight",
        "language_model.model.layers.2.mlp.routed_expert_down_proj.weight",
        "language_model.model.layers.2.mlp.routed_expert_down_proj.scales",
        "language_model.model.layers.2.mlp.routed_expert_up_proj.weight",
        "language_model.model.layers.2.mlp.routed_expert_up_proj.scales",
        "language_model.model.layers.2.mlp.shared_experts.w1.weight",
        "language_model.model.layers.2.mlp.shared_experts.w1.scales",
        "language_model.model.layers.2.mlp.shared_experts.w2.weight",
        "language_model.model.layers.2.mlp.shared_experts.w2.scales",
        "language_model.model.layers.2.mlp.switch_mlp.w1.weight",
        "language_model.model.layers.2.mlp.switch_mlp.w1.scales",
        "language_model.model.layers.2.mlp.switch_mlp.w2.weight",
        "language_model.model.layers.2.mlp.switch_mlp.w2.scales",
    };
    for (exact) |k| if (std.mem.eql(u8, n, k)) return true;
    return false;
}

const oq4e_mtp_config_json =
    \\{"architectures":["MistralLarge5ForConditionalGeneration"],"model_type":"mistral_large5","eos_token_id":2,
    \\"text_config":{"model_type":"mistral_large5","vocab_size":262144,"hidden_size":3072,"num_hidden_layers":3,
    \\"num_attention_heads":16,"num_key_value_heads":1,"head_dim":256,"v_head_dim":256,"intermediate_size":12288,
    \\"rms_norm_eps":1e-05,"max_position_embeddings":1048576,"tie_word_embeddings":false,
    \\"hybrid_layer_pattern":"M-M*E","index_topk_pattern":["D","D","F"],"activation_tanh_clamp_scale":16.0,
    \\"num_residual_streams":3,"wide_residual_max_forget":0.1,"linear_num_key_heads":24,"linear_num_value_heads":24,
    \\"linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"linear_num_householder":3,
    \\"linear_decay_lower_bound":null,"n_routed_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":4096,
    \\"moe_latent_size":768,"n_shared_experts":1,"routed_scaling_factor":3.16,"use_load_balancing_bias":true,
    \\"router_bias_space":"score","scoring_func":"sigmoid","norm_topk_prob":true,"index_topk":2048,
    \\"index_n_heads":4,"index_head_dim":128,"indexer_norm_eps":1e-06,"eos_token_id":2,"bos_token_id":1},
    \\"vision_config":{"model_type":"pixtral","hidden_size":2048,"num_hidden_layers":30},
    \\"quantization":{"group_size":64,"bits":4,"mode":"affine",
    \\"language_model.model.layers.0.self_attn.o_proj":{"bits":8,"group_size":64,"mode":"affine"},
    \\"language_model.model.layers.2.mlp.switch_mlp.w1":{"bits":4,"group_size":32,"mode":"mxfp4"},
    \\"language_model.model.layers.2.mlp.switch_mlp.w2":{"bits":4,"group_size":32,"mode":"mxfp4"}}}
;

test "parse and lower oQ4e-mtp fused HF checkpoint with u32 MXFP4 and q8 input_bf16" {
    var p = try build(std.testing.allocator, oq4e_mtp_config_json, .{ .context = undefined, .has = hasOq4eMtp });
    defer p.deinit();
    try p.validate();
    try std.testing.expectEqual(@as(usize, 3), p.traces.len);

    var found_gdp = false;
    var found_mqa = false;
    var found_up = false;
    var found_down = false;
    var quant_linears: usize = 0;
    var bf16_linears: usize = 0;

    for (p.ops) |op| switch (op) {
        .gdp_recurrence => |g| {
            found_gdp = true;
            try std.testing.expect(g.fused_conv_w != null);
            const fw = p.weights[g.fused_conv_w.?];
            try std.testing.expectEqualSlices(usize, &.{ 16896, 4, 1 }, fw.shape);
            try std.testing.expectEqual(g.q.state, g.k.state);
            try std.testing.expectEqual(g.q.state, g.v.state);
            try std.testing.expectEqual(g.q.state, g.gate.state);
            try std.testing.expectEqual(@as(u32, 0), g.q.col);
            try std.testing.expectEqual(@as(u32, 3072), g.k.col);
            try std.testing.expectEqual(@as(u32, 12288), g.v.col);
            try std.testing.expectEqual(@as(u32, 16896), g.gate.col);
            try std.testing.expectEqual(g.decay.state, g.beta.state);
            try std.testing.expectEqual(@as(u32, 0), g.decay.col);
            try std.testing.expectEqual(@as(u32, 24), g.beta.col);
        },
        .dsa_sparse_mqa => |a| {
            found_mqa = true;
            try std.testing.expectEqual(a.q.state, a.k.state);
            try std.testing.expectEqual(a.q.state, a.v.state);
            try std.testing.expectEqual(@as(u32, 0), a.q.col);
            try std.testing.expectEqual(@as(u32, 4096), a.k.col);
            try std.testing.expectEqual(@as(u32, 4352), a.v.col);
        },
        .mxfp4_expert_up => |e| {
            found_up = true;
            const st = e.source.stacked;
            const pw = p.weights[st.payload];
            const sw = p.weights[st.scales];
            try std.testing.expectEqual(ir.RawWeightDType.u32, pw.raw_dtype.?);
            try std.testing.expectEqualSlices(usize, &.{ 512, 4096, 96 }, pw.shape);
            try std.testing.expectEqual(ir.RawWeightDType.u8, sw.raw_dtype.?);
            try std.testing.expectEqualSlices(usize, &.{ 512, 4096, 24 }, sw.shape);
        },
        .mxfp4_expert_down => |e| {
            found_down = true;
            const st = e.source.stacked;
            const pw = p.weights[st.payload];
            const sw = p.weights[st.scales];
            try std.testing.expectEqual(ir.RawWeightDType.u32, pw.raw_dtype.?);
            try std.testing.expectEqualSlices(usize, &.{ 512, 768, 512 }, pw.shape);
            try std.testing.expectEqual(ir.RawWeightDType.u8, sw.raw_dtype.?);
            try std.testing.expectEqualSlices(usize, &.{ 512, 768, 128 }, sw.shape);
        },
        .linear => |l| {
            const wn = p.weights[l.w].name;
            const expect_bf16 = std.mem.endsWith(u8, wn, ".w_decay_beta.weight") or
                std.mem.endsWith(u8, wn, ".indexer.wk.weight") or
                std.mem.endsWith(u8, wn, ".indexer.weights_proj.weight") or
                std.mem.endsWith(u8, wn, ".mlp.gate.weight");
            try std.testing.expectEqual(expect_bf16, l.input_bf16);
            if (expect_bf16) bf16_linears += 1 else quant_linears += 1;
        },
        else => {},
    };
    try std.testing.expect(found_gdp and found_mqa and found_up and found_down);
    try std.testing.expectEqual(@as(usize, 5), bf16_linears);
    try std.testing.expectEqual(@as(usize, 14), quant_linears);
}
