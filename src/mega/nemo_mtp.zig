//! Mistral 5 / NemoChonk Lightning MTP 1-layer speculative draft head.
//! Matches `docs/nemo-scouts/m4-mtp-spec.md`:
//! - Concat order is `[norm_e(embed(tok)), norm_h(h_in)]` (NOT `[h, e]`).
//! - Single-stream Layer 0 (no wide residuals): NoPE Sparse MQA + DSA indexer
//!   (LayerNorm with bias) and pre-attention shortcut Latent MoE (`shortcut_in = r0`).
//! - Final `mtp.norm` followed by shared trunk `lm_head` (FP32 input when Q8).
const std = @import("std");
const ir = @import("ir.zig");
const exec = @import("exec.zig");
const gpu = @import("gpu.zig");
const mistral5 = @import("mistral5.zig");
const weights = @import("weights");
const metal = weights.metal;
const Allocator = std.mem.Allocator;

pub const max_verify_rows: u32 = 16;
pub const max_mtp_depth: u32 = 3;
pub const max_deferred_rows: u32 = 32;
pub const default_draft_vocab: u32 = 65536;
pub const hasCheckpointMtp = MtpHead.hasCheckpointMtp;

const MtpParams = struct { depth: u32, idx_heads: u32, idx_dim: u32, idx_topk: u32, idx_eps: f32 };
const MtpNames = struct {
    layout: mistral5.Layout,
    norm_h: []const u8,
    norm_e: []const u8,
    eagle: []const u8,
    norm: []const u8,
    mp: []const u8,
    ep: []const u8,
    ap: []const u8,
    in_norm: []const u8,
    post_norm: []const u8,
    sc_norm: []const u8,
    o_proj: []const u8,
    embed: []const u8,
    lm_head: []const u8,
};

fn storeHas(store: *const weights.Store, name: []const u8) bool {
    return (store.find(name) catch return false) != null;
}

fn checkpointHas(ctx: *const anyopaque, name: []const u8) bool {
    const store: *const weights.Store = @ptrCast(@alignCast(ctx));
    return storeHas(store, name);
}

fn optObj(m: std.json.ObjectMap, k: []const u8) !?std.json.ObjectMap {
    const v = m.get(k) orelse return null;
    return if (v == .null) null else if (v == .object) v.object else error.InvalidConfig;
}
fn optU32(m: std.json.ObjectMap, k: []const u8, d: u32) !u32 {
    const v = m.get(k) orelse return d;
    return if (v == .null) d else if (v == .integer) (std.math.cast(u32, v.integer) orelse error.InvalidConfig) else error.InvalidConfig;
}
fn optF32(m: std.json.ObjectMap, k: []const u8, d: f32) !f32 {
    const v = m.get(k) orelse return d;
    const f: f64 = switch (v) {
        .null => return d,
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => return error.InvalidConfig,
    };
    const out: f32 = @floatCast(f);
    return if (std.math.isFinite(out)) out else error.InvalidConfig;
}
fn optBool(m: std.json.ObjectMap, k: []const u8, d: bool) !bool {
    const v = m.get(k) orelse return d;
    return if (v == .null) d else if (v == .bool) v.bool else error.InvalidConfig;
}

fn parseMtpParams(a: Allocator, bytes: []const u8, c: mistral5.Config) !MtpParams {
    const root_val = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    if (root_val != .object) return error.InvalidConfig;
    const tc = (try optObj(root_val.object, "text_config")) orelse root_val.object;
    if (try optU32(tc, "num_nextn_predict_layers", 1) != 1) return error.UnsupportedMtpConfig;
    var out: MtpParams = .{ .depth = max_mtp_depth, .idx_heads = c.idx_heads, .idx_dim = c.idx_dim, .idx_topk = c.idx_topk, .idx_eps = c.idx_eps };
    if (try optObj(tc, "mtp_config")) |mc| {
        if (try optU32(mc, "n_layers", 1) != 1 or !try optBool(mc, "is_moe", true) or !try optBool(mc, "shortcut_moe", true)) return error.UnsupportedMtpConfig;
        const depth = try optU32(mc, "depth", max_mtp_depth);
        if (depth == 0) return error.UnsupportedMtpConfig;
        out.depth = @min(depth, max_mtp_depth);
        if (mc.get("nope")) |nv| if (nv != .null and (nv != .string or !std.mem.eql(u8, nv.string, "nope"))) return error.UnsupportedMtpConfig;
        if (mc.get("dspark")) |dv| if (dv != .null) return error.UnsupportedMtpConfig;
        if (try optObj(mc, "dsa")) |dsa| {
            if (try optU32(dsa, "rope_head_dim", 0) != 0 or !try optBool(dsa, "match_nope", true) or try optBool(dsa, "ssmax_scaling", false)) return error.UnsupportedMtpConfig;
            out.idx_heads = try optU32(dsa, "n_heads", out.idx_heads);
            out.idx_dim = try optU32(dsa, "head_dim", out.idx_dim);
            out.idx_topk = try optU32(dsa, "topk", out.idx_topk);
            out.idx_eps = try optF32(dsa, "norm_eps", out.idx_eps);
        }
    }
    if (out.idx_heads == 0 or out.idx_heads > 8 or out.idx_dim == 0 or out.idx_dim % 4 != 0 or out.idx_topk == 0 or !(out.idx_eps > 0)) return error.InvalidConfig;
    if (c.num_experts == 0 or c.top_k == 0 or c.top_k > c.num_experts or c.moe_latent == 0 or c.moe_latent % 32 != 0 or
        c.moe_intermediate == 0 or c.moe_intermediate % 32 != 0 or c.n_shared_experts == 0 or !(c.routed_scale > 0)) return error.InvalidConfig;
    return out;
}

fn detectMtpLayout(cp: mistral5.Checkpoint) !mistral5.Layout {
    if (cp.has(cp.context, "language_model.mtp.eagle_linear.weight")) return .stacked_lm;
    if (cp.has(cp.context, "mtp.eagle_linear.weight")) return .stacked_model;
    if (cp.has(cp.context, "mtp_linear.weight")) return .per_expert;
    return error.MissingMtpWeights;
}

fn resolveNames(b: *ir.Builder, cp: mistral5.Checkpoint, layout: mistral5.Layout, tied: bool) !MtpNames {
    if (layout == .per_expert) return .{
        .layout = layout,
        .norm_h = "mtp_norm_h.weight",
        .norm_e = "mtp_norm_e.weight",
        .eagle = "mtp_linear.weight",
        .norm = "mtp_norm.weight",
        .mp = "mtp_layers.0",
        .ep = "mtp_layers.0",
        .ap = "attention",
        .in_norm = "mtp_layers.0.attention_norm.weight",
        .post_norm = "mtp_layers.0.ffn_norm.weight",
        .sc_norm = "mtp_layers.0.shortcut_moe_pre_norm.weight",
        .o_proj = "mtp_layers.0.attention.wo.weight",
        .embed = "tok_embeddings.weight",
        .lm_head = if (tied) "tok_embeddings.weight" else "output.weight",
    };
    const is_lm = layout == .stacked_lm;
    const pfx = if (is_lm) "language_model.mtp." else "mtp.";
    const mp = try b.print("{s}layers.0", .{pfx});
    const ep = try b.print("{s}.mlp", .{mp});
    const embed = if (is_lm) "language_model.model.embed_tokens.weight" else "model.embed_tokens.weight";
    const lm_head = if (tied) embed else if (is_lm and (cp.has(cp.context, "language_model.lm_head.weight") or !cp.has(cp.context, "lm_head.weight"))) "language_model.lm_head.weight" else "lm_head.weight";
    return .{
        .layout = layout,
        .norm_h = try b.print("{s}norm_h.weight", .{pfx}),
        .norm_e = try b.print("{s}norm_e.weight", .{pfx}),
        .eagle = try b.print("{s}eagle_linear.weight", .{pfx}),
        .norm = try b.print("{s}norm.weight", .{pfx}),
        .mp = mp,
        .ep = ep,
        .ap = "self_attn",
        .in_norm = try b.print("{s}.input_layernorm.weight", .{mp}),
        .post_norm = try b.print("{s}.post_attention_layernorm.weight", .{mp}),
        .sc_norm = try b.print("{s}.shortcut_norm.weight", .{ep}),
        .o_proj = try b.print("{s}.self_attn.o_proj.weight", .{mp}),
        .embed = embed,
        .lm_head = lm_head,
    };
}

fn isQuantized(b: *ir.Builder, cp: mistral5.Checkpoint, name: []const u8) !bool {
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    return cp.has(cp.context, try b.print("{s}.scales", .{name[0 .. name.len - ".weight".len]}));
}

fn emitLin(b: *ir.Builder, cp: mistral5.Checkpoint, name: []const u8, rows: u32, cols: u32, x: ir.StateId, out: ir.StateId) !void {
    const w = try b.weight(name, &.{ rows, cols });
    try b.op(.{ .linear = .{ .w = w, .x = b.view(x), .out = b.view(out), .input_bf16 = !(try isQuantized(b, cp, name)) } });
}

fn emitRms(b: *ir.Builder, x: ir.StateId, w_name: []const u8, out: ir.View, dim: u32, eps: f32) !void {
    try b.op(.{ .rmsnorm = .{ .x = b.view(x), .weight = try b.weight(w_name, &.{dim}), .out = out, .group = dim, .eps = eps } });
}

fn emitLn(b: *ir.Builder, prefix: []const u8, dim: u32, eps: f32, x: ir.StateId, out: ir.StateId) !void {
    const w = try b.weight(try b.print("{s}.weight", .{prefix}), &.{dim});
    const bias = try b.weight(try b.print("{s}.bias", .{prefix}), &.{dim});
    try b.op(.{ .layernorm = .{ .x = b.view(x), .weight = w, .bias = bias, .out = b.view(out), .group = dim, .eps = eps } });
}

fn mtpExpertSource(b: *ir.Builder, cp: mistral5.Checkpoint, qm: mistral5.QuantMxfp4, names: MtpNames, proj: ir.NemoExpertProj, c: mistral5.Config) !ir.NemoExpertSource {
    if (names.layout == .per_expert) return .{ .per_expert = .{ .prefix = "mtp_layers.0.experts", .proj = proj } };
    const rows: usize = if (proj == .w1) c.moe_intermediate else c.moe_latent;
    const cols: usize = if (proj == .w1) c.moe_latent else c.moe_intermediate;
    const base = try b.print("{s}.switch_mlp.{s}", .{ names.ep, if (proj == .w1) "w1" else "w2" });
    const payload = if (qm.isMxfp4(base)) blk: {
        if (cols % 8 != 0) return error.InvalidConfig;
        break :blk try b.rawWeight(try b.print("{s}.weight", .{base}), &.{ c.num_experts, rows, cols / 8 }, .u32);
    } else try b.rawWeight(try b.print("{s}.weight", .{base}), &.{ c.num_experts, rows, cols / 2 }, .u8);
    const s_cand = try b.print("{s}.scales", .{base});
    const s_name = if (cp.has(cp.context, s_cand)) s_cand else try b.print("{s}.weight_scale", .{base});
    return .{ .stacked = .{ .payload = payload, .scales = try b.rawWeight(s_name, &.{ c.num_experts, rows, cols / 32 }, .u8) } };
}

pub fn buildProgram(gpa: Allocator, config_bytes: []const u8, checkpoint: mistral5.Checkpoint) !ir.Program {
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const a = b.allocator();
    const parsed = try mistral5.parseConfig(a, config_bytes);
    const c = parsed.cfg;
    const mp_cfg = try parseMtpParams(a, config_bytes, c);
    const layout = try detectMtpLayout(checkpoint);
    const names = try resolveNames(&b, checkpoint, layout, c.tie_word_embeddings);
    const pe = layout == .per_expert;

    const h = c.hidden;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const mqa_qkv_dim = q_dim + kv_dim + kv_dim;
    const idx_q_dim = mp_cfg.idx_heads * mp_cfg.idx_dim;
    const shared_inter = c.moe_intermediate * c.n_shared_experts;
    const qkv_name = try b.print("{s}.{s}.qkv_proj.weight", .{ names.mp, names.ap });
    const fused_qkv = !pe and checkpoint.has(checkpoint.context, qkv_name);

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    // OP 0 reads `mtp_h_in`, pinning `first[mtp_h_in] == 0` in exec.packScratch so no earlier state aliases it.
    const mtp_h_in = try b.state(.{ .name = "mtp_h_in", .kind = .scratch, .width = h });
    const eh = try b.state(.{ .name = "mtp_eh", .kind = .scratch, .width = 2 * h });
    const e_raw = try b.state(.{ .name = "mtp_e_raw", .kind = .scratch, .width = h });
    const r0 = try b.state(.{ .name = "mtp_r0", .kind = .scratch, .width = h });
    const a_in = try b.state(.{ .name = "mtp_a_in", .kind = .scratch, .width = h });
    const a_qkv = if (fused_qkv) try b.state(.{ .name = "mtp_mqa_qkv", .kind = .scratch, .width = mqa_qkv_dim }) else 0;
    const a_q = if (!fused_qkv) try b.state(.{ .name = "mtp_mqa_q", .kind = .scratch, .width = q_dim }) else 0;
    const a_k = if (!fused_qkv) try b.state(.{ .name = "mtp_mqa_k", .kind = .scratch, .width = kv_dim }) else 0;
    const a_v = if (!fused_qkv) try b.state(.{ .name = "mtp_mqa_v", .kind = .scratch, .width = kv_dim }) else 0;
    const i_qin = try b.state(.{ .name = "mtp_idx_qin", .kind = .scratch, .width = h });
    const i_q = try b.state(.{ .name = "mtp_idx_q", .kind = .scratch, .width = idx_q_dim });
    const i_kraw = try b.state(.{ .name = "mtp_idx_kraw", .kind = .scratch, .width = mp_cfg.idx_dim });
    const i_k = try b.state(.{ .name = "mtp_idx_k", .kind = .scratch, .width = mp_cfg.idx_dim });
    const i_w = try b.state(.{ .name = "mtp_idx_w", .kind = .scratch, .width = mp_cfg.idx_heads });
    const a_out = try b.state(.{ .name = "mtp_mqa_out", .kind = .scratch, .width = q_dim });
    const attn_proj = try b.state(.{ .name = "mtp_attn_proj", .kind = .scratch, .width = h });
    const r1 = try b.state(.{ .name = "mtp_r1", .kind = .scratch, .width = h });
    const f_in = try b.state(.{ .name = "mtp_f_in", .kind = .scratch, .width = h });
    const sc_in = try b.state(.{ .name = "mtp_sc_in", .kind = .scratch, .width = h });
    const r_logits = try b.state(.{ .name = "mtp_moe_logits", .kind = .scratch, .width = c.num_experts });
    const r_routes = try b.state(.{ .name = "mtp_moe_routes", .kind = .scratch, .width = 2 * c.top_k });
    const m_lat_in = try b.state(.{ .name = "mtp_lat_in", .kind = .scratch, .width = c.moe_latent });
    const m_mid = try b.state(.{ .name = "mtp_moe_mid", .kind = .scratch, .width = c.top_k * c.moe_intermediate });
    const m_lat_out = try b.state(.{ .name = "mtp_lat_out", .kind = .scratch, .width = c.moe_latent });
    const m_lat_n = try b.state(.{ .name = "mtp_lat_n", .kind = .scratch, .width = c.moe_latent });
    const m_out = try b.state(.{ .name = "mtp_moe_out", .kind = .scratch, .width = h });
    const sh_mid = try b.state(.{ .name = "mtp_sh_mid", .kind = .scratch, .width = shared_inter });
    const sh_act = try b.state(.{ .name = "mtp_sh_act", .kind = .scratch, .width = shared_inter });
    const sh_out = try b.state(.{ .name = "mtp_sh_out", .kind = .scratch, .width = h });
    const ffn_out = try b.state(.{ .name = "mtp_ffn_out", .kind = .scratch, .width = h });
    const r2 = try b.state(.{ .name = "mtp_r2", .kind = .scratch, .width = h });
    const out_h = try b.state(.{ .name = "mtp_out_h", .kind = .scratch, .width = h });
    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    // Zero-copy concat order is [e, h]: norm_h -> eh[h..2h], norm_e -> eh[0..h].
    try emitRms(&b, mtp_h_in, names.norm_h, .{ .state = eh, .col = h, .width = h }, h, c.eps);
    const embed_w = try b.weight(names.embed, &.{ c.vocab, h });
    try b.op(.{ .embed = .{ .table = embed_w, .tokens = b.view(tokens), .out = b.view(e_raw) } });
    try emitRms(&b, e_raw, names.norm_e, .{ .state = eh, .col = 0, .width = h }, h, c.eps);
    try emitLin(&b, checkpoint, names.eagle, h, 2 * h, eh, r0);

    // Single-stream Layer 0: Sparse NoPE MQA + DSA indexer (LayerNorm with bias).
    try emitRms(&b, r0, names.in_norm, b.view(a_in), h, c.eps);
    const mqa: struct { q: ir.View, k: ir.View, v: ir.View } = if (fused_qkv) blk: {
        try emitLin(&b, checkpoint, qkv_name, mqa_qkv_dim, h, a_in, a_qkv);
        break :blk .{ .q = .{ .state = a_qkv, .col = 0, .width = q_dim }, .k = .{ .state = a_qkv, .col = q_dim, .width = kv_dim }, .v = .{ .state = a_qkv, .col = q_dim + kv_dim, .width = kv_dim } };
    } else blk: {
        try emitLin(&b, checkpoint, try b.print("{s}.{s}.wq.weight", .{ names.mp, names.ap }), q_dim, h, a_in, a_q);
        try emitLin(&b, checkpoint, try b.print("{s}.{s}.wk.weight", .{ names.mp, names.ap }), kv_dim, h, a_in, a_k);
        try emitLin(&b, checkpoint, try b.print("{s}.{s}.wv.weight", .{ names.mp, names.ap }), kv_dim, h, a_in, a_v);
        break :blk .{ .q = b.view(a_q), .k = b.view(a_k), .v = b.view(a_v) };
    };
    const ip = try b.print("{s}.{s}.indexer", .{ names.mp, names.ap });
    try emitLn(&b, try b.print("{s}.q_input_norm", .{ip}), h, mp_cfg.idx_eps, a_in, i_qin);
    try emitLin(&b, checkpoint, try b.print("{s}.wq_b.weight", .{ip}), idx_q_dim, h, i_qin, i_q);
    try emitLin(&b, checkpoint, try b.print("{s}.wk.weight", .{ip}), mp_cfg.idx_dim, h, a_in, i_kraw);
    try emitLn(&b, try b.print("{s}.k_norm", .{ip}), mp_cfg.idx_dim, mp_cfg.idx_eps, i_kraw, i_k);
    try emitLin(&b, checkpoint, try b.print("{s}.weights_proj.weight", .{ip}), mp_cfg.idx_heads, h, a_in, i_w);
    const k_cache = try b.state(.{ .name = "mtp_mqa_k0", .kind = .sequence, .width = kv_dim });
    const v_cache = try b.state(.{ .name = "mtp_mqa_v0", .kind = .sequence, .width = kv_dim });
    const ik_cache = try b.state(.{ .name = "mtp_idx_k0", .kind = .sequence, .width = mp_cfg.idx_dim });
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    try b.op(.{ .dsa_sparse_mqa = .{
        .q = mqa.q,
        .k = mqa.k,
        .v = mqa.v,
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
        .idx_heads = mp_cfg.idx_heads,
        .idx_dim = mp_cfg.idx_dim,
        .topk = mp_cfg.idx_topk,
        .scale = attn_scale,
    } });
    try emitLin(&b, checkpoint, names.o_proj, h, q_dim, a_out, attn_proj);
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(r0), .b = b.view(attn_proj), .out = b.view(r1) } });

    // Pre-attention shortcut Latent MoE: `shortcut_in` is r0 (NOT r1!).
    try emitRms(&b, r1, names.post_norm, b.view(f_in), h, c.eps);
    try emitRms(&b, r0, names.sc_norm, b.view(sc_in), h, c.eps);
    try emitLin(&b, checkpoint, try b.print("{s}.gate.weight", .{names.ep}), c.num_experts, h, sc_in, r_logits);
    try b.op(.{ .route_topk = .{
        .logits = b.view(r_logits),
        .correction = try b.weight(try b.print("{s}.router_biases", .{names.ep}), &.{c.num_experts}),
        .out = b.view(r_routes),
        .experts = c.num_experts,
        .top_k = c.top_k,
        .eps = 1e-20,
        .scale = c.routed_scale,
    } });
    try emitLin(&b, checkpoint, try b.print("{s}.routed_expert_down_proj.weight", .{names.ep}), c.moe_latent, h, sc_in, m_lat_in);
    try b.op(.{ .mxfp4_expert_up = .{
        .x = b.view(m_lat_in),
        .routes = b.view(r_routes),
        .source = try mtpExpertSource(&b, checkpoint, parsed.qm, names, .w1, c),
        .out = b.view(m_mid),
        .experts = c.num_experts,
        .top_k = c.top_k,
        .hidden = c.moe_latent,
        .intermediate = c.moe_intermediate,
        .clamp_scale = c.clamp_scale,
        .round_before_square = .bf16,
    } });
    try b.op(.{ .mxfp4_expert_down = .{
        .x = b.view(m_mid),
        .routes = b.view(r_routes),
        .source = try mtpExpertSource(&b, checkpoint, parsed.qm, names, .w2, c),
        .out = b.view(m_lat_out),
        .experts = c.num_experts,
        .top_k = c.top_k,
        .hidden = c.moe_latent,
        .intermediate = c.moe_intermediate,
    } });
    try emitRms(&b, m_lat_out, try b.print("{s}.routed_expert_norm.weight", .{names.ep}), b.view(m_lat_n), c.moe_latent, c.eps);
    try emitLin(&b, checkpoint, try b.print("{s}.routed_expert_up_proj.weight", .{names.ep}), h, c.moe_latent, m_lat_n, m_out);
    try emitLin(&b, checkpoint, try b.print("{s}.shared_experts.w1.weight", .{names.ep}), shared_inter, h, f_in, sh_mid);
    try b.op(.{ .clamped_relu2 = .{ .x = b.view(sh_mid), .out = b.view(sh_act), .clamp_scale = c.clamp_scale, .round_before_square = .bf16 } });
    try emitLin(&b, checkpoint, try b.print("{s}.shared_experts.w2.weight", .{names.ep}), h, shared_inter, sh_act, sh_out);
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(m_out), .b = b.view(sh_out), .out = b.view(ffn_out) } });
    try b.op(.{ .binary = .{ .kind = .add, .a = b.view(r1), .b = b.view(ffn_out), .out = b.view(r2) } });
    try emitRms(&b, r2, names.norm, b.view(out_h), h, c.eps);
    try b.trace(b.view(out_h));
    try b.setDraftFinalNorm(b.view(out_h));

    // Head starts immediately before lm_head so prompt priming (`out_first = L`) skips the 262k projection.
    const head = b.mark();
    const lm_head_w = if (c.tie_word_embeddings) embed_w else try b.weight(names.lm_head, &.{ c.vocab, h });
    try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(out_h), .out = b.view(logits), .input_bf16 = !(try isQuantized(&b, checkpoint, names.lm_head)) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });
    return b.finish(.{ .model_type = c.model_type, .vocab = c.vocab, .eos = c.eos, .max_context = c.max_context }, head, b.view(tokens), b.view(logits), b.view(next));
}

pub const MtpHead = struct {
    gpa: Allocator,
    ctx: metal.Context,
    program: *ir.Program,
    engine: exec.Engine,
    capture_buf: metal.Buffer,
    pending_h: metal.Buffer,
    chain_h_buf: metal.Buffer,
    deferred_h: metal.Buffer,
    gpu_verify_toks: metal.Buffer,
    gpu_mtp_tok: metal.Buffer,
    draft_vocab: u32 = 0,
    deferred_tokens: [max_deferred_rows]u32 = undefined,
    deferred_len: u32 = 0,
    h_in_view: ir.View,
    hidden: u32,
    vocab: u32,
    max_depth: u32,
    capture_rows: u32,
    hist_offset: u32 = 0,
    has_pending_h: bool = false,

    pub fn hasCheckpointMtp(store: *const weights.Store) bool {
        return storeHas(store, "language_model.mtp.eagle_linear.weight") or
            storeHas(store, "mtp.eagle_linear.weight") or
            storeHas(store, "mtp_linear.weight");
    }

    pub fn init(gpa: Allocator, target: *exec.Engine, store: *weights.Store, config_bytes: []const u8, batch: u32, context: u32) !MtpHead {
        if (batch == 0 or context == 0) return error.InvalidConfig;
        var cfg_arena = std.heap.ArenaAllocator.init(gpa);
        defer cfg_arena.deinit();
        const parsed = try mistral5.parseConfig(cfg_arena.allocator(), config_bytes);
        const mp_cfg = try parseMtpParams(cfg_arena.allocator(), config_bytes, parsed.cfg);
        const h = parsed.cfg.hidden;
        const capture_rows = @max(batch, @min(max_verify_rows, context));

        const program = try gpa.create(ir.Program);
        errdefer gpa.destroy(program);
        program.* = try buildProgram(gpa, config_bytes, .{ .context = store, .has = checkpointHas });
        errdefer program.deinit();

        const capture_buf = try target.ctx.alloc(try std.math.mul(usize, capture_rows, h));
        errdefer capture_buf.deinit();
        const pending_h = try target.ctx.alloc(h);
        errdefer pending_h.deinit();
        const chain_h_buf = try target.ctx.alloc(h);
        errdefer chain_h_buf.deinit();
        const deferred_h = try target.ctx.alloc(try std.math.mul(usize, max_deferred_rows, h));
        errdefer deferred_h.deinit();
        const gpu_verify_toks = try target.ctx.alloc(max_verify_rows);
        errdefer gpu_verify_toks.deinit();
        const gpu_mtp_tok = try target.ctx.alloc(1);
        errdefer gpu_mtp_tok.deinit();

        var mtp_knobs = target.knobs;
        mtp_knobs.batch = capture_rows;
        mtp_knobs.d2_gate = false;
        mtp_knobs.fuse_projections = false;
        mtp_knobs.head_trim = false;
        var engine = try exec.Engine.initShared(gpa, program, target.ctx, store, mtp_knobs, context, target);
        errdefer engine.deinit();
        return .{
            .gpa = gpa,
            .ctx = target.ctx,
            .program = program,
            .engine = engine,
            .capture_buf = capture_buf,
            .pending_h = pending_h,
            .chain_h_buf = chain_h_buf,
            .deferred_h = deferred_h,
            .gpu_verify_toks = gpu_verify_toks,
            .gpu_mtp_tok = gpu_mtp_tok,
            .h_in_view = program.ops[0].rmsnorm.x,
            .hidden = h,
            .vocab = parsed.cfg.vocab,
            .max_depth = mp_cfg.depth,
            .capture_rows = capture_rows,
        };
    }

    pub fn deinit(self: *MtpHead) void {
        self.engine.deinit();
        self.program.deinit();
        self.gpa.destroy(self.program);
        self.deferred_h.deinit();
        self.gpu_mtp_tok.deinit();
        self.gpu_verify_toks.deinit();
        self.chain_h_buf.deinit();
        self.pending_h.deinit();
        self.capture_buf.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *MtpHead) void {
        self.engine.reset();
        self.hist_offset = 0;
        self.has_pending_h = false;
        self.deferred_len = 0;
    }
    pub fn hiddenWidth(self: *const MtpHead) u32 {
        return self.hidden;
    }
    pub fn maxDepth(self: *const MtpHead) u32 {
        return self.max_depth;
    }
    pub fn position(self: *const MtpHead) u32 {
        return self.hist_offset;
    }
    pub fn deferredCount(self: *const MtpHead) u32 {
        return self.deferred_len;
    }
    pub fn hasPendingWork(self: *const MtpHead) bool {
        return self.deferred_len > 0;
    }

    pub fn setDraftVocab(self: *MtpHead, vocab_cap: u32) !void {
        if (vocab_cap != 0 and (vocab_cap % 64 != 0 or vocab_cap > self.vocab)) return error.InvalidVocabCap;
        try self.engine.setLogitsVocabCap(vocab_cap);
        self.draft_vocab = vocab_cap;
    }

    pub fn draftVocab(self: *const MtpHead) u32 {
        return self.draft_vocab;
    }

    pub fn makeCapture(self: *const MtpHead, rows: u32) !exec.Capture {
        if (rows == 0 or rows > self.capture_rows) return error.InvalidCaptureRange;
        return .{ .trace_indices = &.{}, .include_final_norm = true, .stream_count = 1, .row0 = 0, .rows = rows, .dest = self.capture_buf, .width = self.hidden, .stride = self.hidden, .dst_row0 = 0 };
    }

    fn hInWordOff(self: *const MtpHead) u32 {
        return self.engine.offsets[self.h_in_view.state] + self.h_in_view.col;
    }

    fn hInByteOff(self: *const MtpHead) usize {
        return @as(usize, self.hInWordOff()) * @sizeOf(f32);
    }

    fn copyDraftLogits(self: *MtpHead, dst: []f32, row: u32) !void {
        const src = try self.engine.logits(row);
        if (self.draft_vocab > 0 and self.draft_vocab < self.vocab) {
            @memcpy(dst[0..self.draft_vocab], src[0..self.draft_vocab]);
            @memset(dst[self.draft_vocab..self.vocab], -std.math.inf(f32));
        } else {
            @memcpy(dst[0..self.vocab], src);
        }
    }

    /// Encodes `d` greedy MTP draft steps into the current Metal command buffer with zero
    /// mid-round host syncs, writing `draft[0..d]` to `gpu_verify_toks[1..1+d]`.
    /// Caller must ensure `target` sequence capacity + `d2Release` before calling, and must
    /// immediately follow with `target.forward` reading `gpu_verify_toks[0..1+d]` (`wait_finish=true`).
    pub fn encodeDraftAsync(self: *MtpHead, from_pending: bool, committed: []const u32, depth: u32) !u64 {
        if (metal.is_cuda) return error.UnsupportedGpuTokens;
        if (self.deferred_len != 0) return error.MtpHasDeferredWork;
        if (from_pending and !self.has_pending_h) return error.MtpNotPrimed;
        if (committed.len == 0 or committed.len > max_verify_rows or committed.len > self.capture_rows or committed.len > self.engine.batch) return error.InvalidBatchLength;
        if (depth == 0 or depth > self.max_depth) return error.InvalidDraftDepth;
        if (self.engine.position != self.hist_offset) try self.engine.rewindNoDrain(self.hist_offset);

        const fold_len: u32 = @intCast(committed.len);
        try self.engine.ensureSequenceCapacity(self.hist_offset + fold_len + (depth - 1));
        errdefer self.ctx.finish() catch {};
        defer self.engine.capture = null;

        try self.ctx.resident(self.capture_buf);
        try self.ctx.resident(self.pending_h);
        try self.ctx.resident(self.chain_h_buf);
        try self.ctx.resident(self.gpu_verify_toks);
        try self.ctx.resident(self.gpu_mtp_tok);

        var total_dispatches: u64 = 0;
        const h_in_off = self.hInWordOff();
        const copy_n: u32 = try std.math.mul(u32, fold_len, self.hidden);
        var seq_ctx = self.ctx;
        seq_ctx.nano_dispatch_flags = null;
        const src_h_buf = if (from_pending) self.pending_h else self.capture_buf;
        if (from_pending) self.has_pending_h = false;
        const cp_h: gpu.NemoParams = .{ .n = copy_n, .x_off = 0, .y_off = h_in_off };
        try gpu.dispatch(seq_ctx, "mk_nemo_copy_f32", &.{ src_h_buf, self.engine.arena }, &cp_h, copy_n, @min(copy_n, 256));

        var cap: exec.Capture = .{ .trace_indices = &.{}, .include_final_norm = true, .stream_count = 1, .row0 = fold_len - 1, .rows = 1, .dest = self.chain_h_buf, .width = self.hidden, .stride = self.hidden, .dst_row0 = 0 };
        self.engine.capture = if (depth > 1) &cap else null;
        try self.engine.forwardEncodeOnly(committed, fold_len - 1);
        self.engine.capture = null;
        self.hist_offset += fold_len;
        total_dispatches += self.engine.last.dispatches;

        const nv = self.engine.nextTokenView();
        const st0: gpu.NemoParams = .{
            .x_off = nv.off + (fold_len - 1) * nv.stride,
            .y_off = 1,
            .z_off = 0,
            .flags = if (depth > 1) 1 else 0,
        };
        try gpu.dispatch(seq_ctx, "mk_nemo_store_tok_u32", &.{ self.engine.arena, self.gpu_verify_toks, self.gpu_mtp_tok }, &st0, 1, 1);

        var j: u32 = 1;
        while (j < depth) : (j += 1) {
            const cp_chain: gpu.NemoParams = .{ .n = self.hidden, .x_off = 0, .y_off = h_in_off };
            try gpu.dispatch(seq_ctx, "mk_nemo_copy_f32", &.{ self.chain_h_buf, self.engine.arena }, &cp_chain, self.hidden, @min(self.hidden, 256));
            cap.row0 = 0;
            self.engine.capture = if (j + 1 < depth) &cap else null;
            self.engine.gpu_tokens = .{ .buf = self.gpu_mtp_tok, .off_words = 0 };
            try self.engine.forwardEncodeOnly(&.{0}, 0);
            self.engine.capture = null;
            total_dispatches += self.engine.last.dispatches;

            const stj: gpu.NemoParams = .{
                .x_off = nv.off,
                .y_off = 1 + j,
                .z_off = 0,
                .flags = if (j + 1 < depth) 1 else 0,
            };
            try gpu.dispatch(seq_ctx, "mk_nemo_store_tok_u32", &.{ self.engine.arena, self.gpu_verify_toks, self.gpu_mtp_tok }, &stj, 1, 1);
        }
        return total_dispatches;
    }

    pub fn deferFromCapture(self: *MtpHead, committed: []const u32) !u64 {
        if (committed.len == 0) return 0;
        if (committed.len > max_deferred_rows or committed.len > self.capture_rows or committed.len > self.engine.batch) return error.InvalidBatchLength;
        var dispatches: u64 = 0;
        const limit: usize = @min(@as(usize, max_deferred_rows), @as(usize, self.engine.batch));
        if (@as(usize, self.deferred_len) + committed.len > limit) {
            dispatches += try self.flushDeferred();
        }
        const row_bytes = @as(usize, self.hidden) * @sizeOf(f32);
        const start: usize = self.deferred_len;
        try self.ctx.blitCopy(self.capture_buf, 0, self.deferred_h, start * row_bytes, committed.len * row_bytes);
        @memcpy(self.deferred_tokens[start .. start + committed.len], committed);
        self.deferred_len = @intCast(start + committed.len);
        return dispatches;
    }

    pub fn deferPendingSeam(self: *MtpHead, first_token: u32) !u64 {
        if (!self.has_pending_h) return error.MtpNotPrimed;
        var dispatches: u64 = 0;
        const limit: usize = @min(@as(usize, max_deferred_rows), @as(usize, self.engine.batch));
        if (@as(usize, self.deferred_len) + 1 > limit) {
            dispatches += try self.flushDeferred();
        }
        const row_bytes = @as(usize, self.hidden) * @sizeOf(f32);
        const start: usize = self.deferred_len;
        try self.ctx.blitCopy(self.pending_h, 0, self.deferred_h, start * row_bytes, row_bytes);
        self.deferred_tokens[start] = first_token;
        self.deferred_len = @intCast(start + 1);
        self.has_pending_h = false;
        return dispatches;
    }

    /// Feeds deferred `(h, token)` pairs from `deferred_h` into `engine` without touching `capture_buf` or `has_pending_h`.
    pub fn flushDeferred(self: *MtpHead) !u64 {
        if (self.deferred_len == 0) return 0;
        if (self.engine.position != self.hist_offset) try self.engine.rewindNoDrain(self.hist_offset);
        const n = self.deferred_len;
        self.deferred_len = 0;
        try self.engine.ensureSequenceCapacity(self.hist_offset + n);
        const row_bytes = @as(usize, self.hidden) * @sizeOf(f32);
        const h_in_off = self.hInByteOff();
        defer self.engine.capture = null;
        self.engine.capture = null;
        var total_dispatches: u64 = 0;
        var off: u32 = 0;
        while (off < n) {
            const chunk_len = @min(self.engine.batch, n - off);
            try self.ctx.blitCopy(self.deferred_h, @as(usize, off) * row_bytes, self.engine.arena, h_in_off, @as(usize, chunk_len) * row_bytes);
            try self.engine.forward(self.deferred_tokens[off .. off + chunk_len], chunk_len);
            self.hist_offset += chunk_len;
            total_dispatches += self.engine.last.dispatches;
            off += chunk_len;
        }
        return total_dispatches;
    }

    pub fn primeChunk(self: *MtpHead, chunk_tokens: []const u32) !u64 {
        if (chunk_tokens.len == 0) return 0;
        if (chunk_tokens.len > self.capture_rows or chunk_tokens.len > self.engine.batch) return error.InvalidBatchLength;
        var dispatches: u64 = 0;
        if (self.deferred_len > 0) dispatches += try self.flushDeferred();
        if (self.engine.position != self.hist_offset) return error.MtpCacheOutOfSync;
        const row_bytes = @as(usize, self.hidden) * @sizeOf(f32);
        defer self.engine.capture = null;
        self.engine.capture = null;
        if (!self.has_pending_h) {
            if (chunk_tokens.len > 1) {
                const fold_len: u32 = @intCast(chunk_tokens.len - 1);
                try self.engine.ensureSequenceCapacity(self.hist_offset + fold_len);
                try self.ctx.blitCopy(self.capture_buf, 0, self.engine.arena, self.hInByteOff(), @as(usize, fold_len) * row_bytes);
                try self.engine.forward(chunk_tokens[1..chunk_tokens.len], fold_len);
                self.hist_offset += fold_len;
                dispatches += self.engine.last.dispatches;
            }
            try self.ctx.blitCopy(self.capture_buf, (chunk_tokens.len - 1) * row_bytes, self.pending_h, 0, row_bytes);
            self.has_pending_h = true;
            return dispatches;
        }
        const fold_len: u32 = @intCast(chunk_tokens.len);
        try self.engine.ensureSequenceCapacity(self.hist_offset + fold_len);
        const h_in_off = self.hInByteOff();
        try self.ctx.blitCopy(self.pending_h, 0, self.engine.arena, h_in_off, row_bytes);
        if (fold_len > 1) try self.ctx.blitCopy(self.capture_buf, 0, self.engine.arena, h_in_off + row_bytes, @as(usize, fold_len - 1) * row_bytes);
        try self.engine.forward(chunk_tokens, fold_len);
        self.hist_offset += fold_len;
        try self.ctx.blitCopy(self.capture_buf, (@as(usize, fold_len) - 1) * row_bytes, self.pending_h, 0, row_bytes);
        self.has_pending_h = true;
        return dispatches + self.engine.last.dispatches;
    }

    pub fn primeSeamAndDraft(self: *MtpHead, first_token: u32, depth: u32, out_draft_ids: []u32, out_draft_logits: ?[]f32) !u64 {
        if (!self.has_pending_h) return error.MtpNotPrimed;
        if (depth > self.max_depth) return error.InvalidDraftDepth;
        if (out_draft_ids.len < depth) return error.OutputBufferTooSmall;
        if (out_draft_logits) |buf| if (buf.len < @as(usize, depth) * self.vocab) return error.OutputBufferTooSmall;
        var total_dispatches: u64 = 0;
        if (self.deferred_len > 0) total_dispatches += try self.flushDeferred();
        try self.ctx.blitCopy(self.pending_h, 0, self.capture_buf, 0, @as(usize, self.hidden) * @sizeOf(f32));
        self.has_pending_h = false;
        return total_dispatches + try self.foldAndDraft(&.{first_token}, depth, out_draft_ids, out_draft_logits);
    }

    pub fn foldAndDraft(self: *MtpHead, committed: []const u32, depth: u32, out_draft_ids: []u32, out_draft_logits: ?[]f32) !u64 {
        if (committed.len == 0 or committed.len > max_verify_rows or committed.len > self.capture_rows or committed.len > self.engine.batch) return error.InvalidBatchLength;
        if (depth > self.max_depth) return error.InvalidDraftDepth;
        if (out_draft_ids.len < depth) return error.OutputBufferTooSmall;
        if (out_draft_logits) |buf| if (buf.len < @as(usize, depth) * self.vocab) return error.OutputBufferTooSmall;
        var total_dispatches: u64 = 0;
        if (self.deferred_len > 0) total_dispatches += try self.flushDeferred();
        if (self.engine.position != self.hist_offset) try self.engine.rewindNoDrain(self.hist_offset);

        const fold_len: u32 = @intCast(committed.len);
        const row_bytes = @as(usize, self.hidden) * @sizeOf(f32);
        try self.engine.ensureSequenceCapacity(self.hist_offset + fold_len + (depth -| 1));
        defer self.engine.capture = null;
        try self.ctx.blitCopy(self.capture_buf, 0, self.engine.arena, self.hInByteOff(), @as(usize, fold_len) * row_bytes);
        if (depth == 0) {
            self.engine.capture = null;
            try self.engine.forward(committed, fold_len);
            self.hist_offset += fold_len;
            return total_dispatches + self.engine.last.dispatches;
        }
        var cap: exec.Capture = .{ .trace_indices = &.{}, .include_final_norm = true, .stream_count = 1, .row0 = fold_len - 1, .rows = 1, .dest = self.chain_h_buf, .width = self.hidden, .stride = self.hidden, .dst_row0 = 0 };
        self.engine.capture = if (depth > 1) &cap else null;
        try self.engine.forward(committed, fold_len - 1);
        self.engine.capture = null;
        self.hist_offset += fold_len;
        total_dispatches += self.engine.last.dispatches;
        out_draft_ids[0] = try self.engine.next(fold_len - 1);
        if (out_draft_logits) |buf| try self.copyDraftLogits(buf[0..self.vocab], fold_len - 1);
        var j: u32 = 1;
        while (j < depth) : (j += 1) {
            try self.ctx.blitCopy(self.chain_h_buf, 0, self.engine.arena, self.hInByteOff(), row_bytes);
            cap.row0 = 0;
            self.engine.capture = if (j + 1 < depth) &cap else null;
            try self.engine.forward(&.{out_draft_ids[j - 1]}, 0);
            self.engine.capture = null;
            total_dispatches += self.engine.last.dispatches;
            out_draft_ids[j] = try self.engine.next(0);
            if (out_draft_logits) |buf| try self.copyDraftLogits(buf[@as(usize, j) * self.vocab ..][0..self.vocab], 0);
        }
        return total_dispatches;
    }
};

fn hasOq4eMtp(_: *const anyopaque, n: []const u8) bool {
    const exact = [_][]const u8{
        "language_model.mtp.eagle_linear.weight",                         "language_model.mtp.layers.0.self_attn.qkv_proj.weight",
        "language_model.mtp.layers.0.self_attn.qkv_proj.scales",          "language_model.mtp.layers.0.self_attn.o_proj.weight",
        "language_model.mtp.layers.0.self_attn.o_proj.scales",            "language_model.mtp.layers.0.self_attn.indexer.wq_b.weight",
        "language_model.mtp.layers.0.self_attn.indexer.wq_b.scales",      "language_model.mtp.layers.0.mlp.routed_expert_down_proj.weight",
        "language_model.mtp.layers.0.mlp.routed_expert_down_proj.scales", "language_model.mtp.layers.0.mlp.routed_expert_up_proj.weight",
        "language_model.mtp.layers.0.mlp.routed_expert_up_proj.scales",   "language_model.mtp.layers.0.mlp.shared_experts.w1.weight",
        "language_model.mtp.layers.0.mlp.shared_experts.w1.scales",       "language_model.mtp.layers.0.mlp.shared_experts.w2.weight",
        "language_model.mtp.layers.0.mlp.shared_experts.w2.scales",       "language_model.mtp.layers.0.mlp.switch_mlp.w1.weight",
        "language_model.mtp.layers.0.mlp.switch_mlp.w1.scales",           "language_model.mtp.layers.0.mlp.switch_mlp.w2.weight",
        "language_model.mtp.layers.0.mlp.switch_mlp.w2.scales",           "language_model.model.embed_tokens.weight",
        "language_model.model.embed_tokens.scales",                       "language_model.lm_head.weight",
        "language_model.lm_head.scales",
    };
    for (exact) |k| if (std.mem.eql(u8, n, k)) return true;
    return false;
}

fn hasBf16Mtp(_: *const anyopaque, n: []const u8) bool {
    return std.mem.eql(u8, n, "mtp_linear.weight") or std.mem.eql(u8, n, "tok_embeddings.weight");
}

const test_hf_mtp_json =
    \\{"model_type":"mistral_large5","eos_token_id":2,"text_config":{"model_type":"mistral_large5","vocab_size":262144,"hidden_size":3072,"num_hidden_layers":1,
    \\"num_attention_heads":16,"num_key_value_heads":1,"head_dim":256,"v_head_dim":256,"intermediate_size":12288,"rms_norm_eps":1e-5,"max_position_embeddings":1048576,
    \\"tie_word_embeddings":false,"hybrid_layer_pattern":"*E","activation_tanh_clamp_scale":16.0,"num_residual_streams":3,"wide_residual_max_forget":0.1,
    \\"linear_num_key_heads":24,"linear_num_value_heads":24,"linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"linear_num_householder":3,
    \\"n_routed_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":4096,"moe_latent_size":768,"n_shared_experts":1,"routed_scaling_factor":3.16,
    \\"use_load_balancing_bias":true,"router_bias_space":"score","scoring_func":"sigmoid","norm_topk_prob":true,"index_topk":2048,"index_n_heads":4,"index_head_dim":128,"indexer_norm_eps":1e-6,
    \\"num_nextn_predict_layers":1,"mtp_config":{"n_layers":1,"depth":3,"dspark":null,"is_moe":true,"nope":"nope","shortcut_moe":true,"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-6}}},
    \\"quantization":{"group_size":64,"bits":4,"mode":"affine",
    \\"language_model.mtp.layers.0.mlp.switch_mlp.w1":{"bits":4,"group_size":32,"mode":"mxfp4"},
    \\"language_model.mtp.layers.0.mlp.switch_mlp.w2":{"bits":4,"group_size":32,"mode":"mxfp4"}}}
;

test "build mistral5 mtp program" {
    var p = try buildProgram(std.testing.allocator, test_hf_mtp_json, .{ .context = undefined, .has = hasOq4eMtp });
    defer p.deinit();
    try std.testing.expectEqualStrings("mistral_large5", p.meta.model_type);
    try std.testing.expect(p.draft_final_norm != null);
    try std.testing.expectEqual(@as(usize, 1), p.traces.len);
    // OP 0 reads mtp_h_in -> eh[3072..6144]; OP 2 writes e -> eh[0..3072]; OP 3 applies eagle_linear.
    try std.testing.expectEqualStrings("mtp_h_in", p.states[p.ops[0].rmsnorm.x.state].name);
    try std.testing.expectEqual(@as(u32, 3072), p.ops[0].rmsnorm.out.col);
    try std.testing.expectEqual(@as(u32, 0), p.ops[2].rmsnorm.out.col);
    try std.testing.expectEqual(p.ops[0].rmsnorm.out.state, p.ops[2].rmsnorm.out.state);
    try std.testing.expectEqual(p.ops[0].rmsnorm.out.state, p.ops[3].linear.x.state);
    try std.testing.expect(p.ops[3].linear.input_bf16);
    // Head boundary sits right before lm_head; draft_final_norm sits right before head_start.
    try std.testing.expectEqualStrings("linear", p.ops[p.head_start].name());
    try std.testing.expectEqualStrings("language_model.lm_head.weight", p.weights[p.ops[p.head_start].linear.w].name);
    try std.testing.expect(!p.ops[p.head_start].linear.input_bf16);
    try std.testing.expectEqual(p.head_start - 1, p.draft_final_norm.?.after_op);
    // Shortcut norm reads r0 (eagle_linear out), NOT r1 (post-attention residual).
    const r0_state = p.ops[3].linear.out.state;
    var found_sc = false;
    var bf16_lin: usize = 0;
    var q8_lin: usize = 0;
    for (p.ops) |op| switch (op) {
        .rmsnorm => |n| if (n.weight) |wid| if (std.mem.endsWith(u8, p.weights[wid].name, "shortcut_norm.weight")) {
            try std.testing.expectEqual(r0_state, n.x.state);
            found_sc = true;
        },
        .linear => |l| if (l.input_bf16) {
            bf16_lin += 1;
        } else {
            q8_lin += 1;
        },
        else => {},
    };
    try std.testing.expect(found_sc);
    try std.testing.expectEqual(@as(usize, 4), bf16_lin);
    try std.testing.expectEqual(@as(usize, 8), q8_lin);

    var pb = try buildProgram(std.testing.allocator, test_hf_mtp_json, .{ .context = undefined, .has = hasBf16Mtp });
    defer pb.deinit();
    try std.testing.expect(pb.draft_final_norm != null);
    try std.testing.expectEqualStrings("mtp_linear.weight", pb.weights[pb.ops[3].linear.w].name);
    try std.testing.expectEqualStrings("output.weight", pb.weights[pb.ops[pb.head_start].linear.w].name);
}
