//! Native Muse Glimmer Vision encoder (`muse_glimmer_vision`):
//! ImageIO RGB decode -> smart_resize (ps=28, max_tokens=4096) -> Lanczos-3
//! resize -> (x/255 - 0.5)/0.5 -> patchify [gh*gw, 2*3*14*14] ->
//! bilinear 32x32 pos_embed (xy swap) -> 50-layer BF16 ViT (window-32 / full,
//! 1-indexed 2D RoPE) -> 2x2 pixel shuffle -> VisionAdapter (exact GELU) ->
//! vision_projection -> scale-free perception_emb_norm.
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("weights");
const metal = weights.metal;
const iv = @import("inkling_vision.zig");
const Allocator = std.mem.Allocator;

pub const default_image_token_id: u32 = 200092;
pub const default_max_image_tokens: u32 = 4096;

pub const LayerType = enum { window_attention, full_attention };

pub const Config = struct {
    image_token_id: u32 = default_image_token_id,
    depth: u32 = 50,
    hidden_size: u32 = 1536,
    intermediate_size: u32 = 8960,
    num_heads: u32 = 16,
    patch_size: u32 = 14,
    patch_temporal: u32 = 2,
    merge_size: u32 = 2,
    pos_emb_height: u32 = 32,
    pos_emb_width: u32 = 32,
    out_hidden_size: u32 = 6144,
    projector_hidden_size: u32 = 4096,
    text_hidden_size: u32 = 6656,
    layer_norm_eps: f32 = 1e-5,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    use_ij_pos_encoding: bool = false,
    layer_types: []const LayerType,

    pub fn headDim(self: Config) u32 {
        return self.hidden_size / self.num_heads;
    }
    pub fn patchDim(self: Config) u32 {
        return self.patch_temporal * 3 * self.patch_size * self.patch_size;
    }
    pub fn factor(self: Config) u32 {
        return self.patch_size * self.merge_size;
    }
};

fn jsonObj(v: ?std.json.Value) !std.json.ObjectMap {
    const val = v orelse return error.MissingVisionConfig;
    return switch (val) {
        .object => |o| o,
        else => error.InvalidVisionConfig,
    };
}
fn jsonU32(v: ?std.json.Value, default: u32) !u32 {
    const val = v orelse return default;
    return switch (val) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidVisionConfig,
        else => error.InvalidVisionConfig,
    };
}
fn jsonF32(v: ?std.json.Value, default: f32) !f32 {
    const val = v orelse return default;
    return switch (val) {
        .integer => |n| @floatFromInt(n),
        .float => |n| @floatCast(n),
        else => error.InvalidVisionConfig,
    };
}

pub fn parseConfig(a: Allocator, config_bytes: []const u8) !Config {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{});
    const root = try jsonObj(parsed);
    const vc = try jsonObj(root.get("vision_config"));
    const mt = vc.get("model_type") orelse return error.MissingVisionConfigField;
    if (mt != .string or !std.mem.eql(u8, mt.string, "muse_glimmer_vision"))
        return error.UnsupportedVisionModelType;
    const tc = try jsonObj(root.get("text_config"));

    const depth = try jsonU32(vc.get("num_hidden_layers"), 50);
    const hidden = try jsonU32(vc.get("hidden_size"), 1536);
    const inter = try jsonU32(vc.get("intermediate_size"), 8960);
    const heads = try jsonU32(vc.get("num_attention_heads"), 16);
    const patch = try jsonU32(vc.get("patch_size"), 14);
    const temp = try jsonU32(vc.get("patch_temporal"), 2);
    const merge = try jsonU32(vc.get("merge_size"), 2);
    const pe_h = try jsonU32(vc.get("pos_emb_height"), 32);
    const pe_w = try jsonU32(vc.get("pos_emb_width"), 32);
    const out_h = try jsonU32(root.get("out_hidden_size"), hidden * merge * merge);
    const proj_h = try jsonU32(root.get("projector_hidden_size"), 4096);
    const text_h = try jsonU32(tc.get("hidden_size"), 6656);
    const ln_eps = try jsonF32(vc.get("layer_norm_eps"), 1e-5);
    const rms_eps = try jsonF32(tc.get("rms_norm_eps"), 1e-5);
    var theta: f32 = 10000.0;
    if (vc.get("rope_parameters")) |rp| {
        const o = try jsonObj(rp);
        theta = try jsonF32(o.get("rope_theta"), 10000.0);
    }

    const lt = try a.alloc(LayerType, depth);
    if (vc.get("layer_types")) |lt_val| {
        if (lt_val != .array or lt_val.array.items.len != depth) return error.InvalidVisionConfig;
        for (lt_val.array.items, lt) |item, *dst| {
            if (item != .string) return error.InvalidVisionConfig;
            if (std.mem.eql(u8, item.string, "full_attention"))
                dst.* = .full_attention
            else if (std.mem.eql(u8, item.string, "window_attention"))
                dst.* = .window_attention
            else
                return error.InvalidVisionConfig;
        }
    } else {
        for (lt, 0..) |*dst, idx| {
            dst.* = if ((idx + 1) % 4 == 0 or idx == depth - 1) .full_attention else .window_attention;
        }
    }

    const use_ij = if (vc.get("use_ij_pos_encoding")) |uv| switch (uv) {
        .bool => |b| b,
        .null => false,
        else => return error.InvalidVisionConfig,
    } else false;

    if (depth == 0 or hidden == 0 or heads == 0 or hidden % heads != 0 or
        (hidden / heads) % 4 != 0 or (hidden / heads) > 128 or
        patch == 0 or merge == 0 or temp == 0 or pe_h != pe_w or pe_h == 0 or
        out_h != hidden * merge * merge)
        return error.UnsupportedVisionConfig;

    return .{
        .image_token_id = try jsonU32(root.get("image_token_id"), default_image_token_id),
        .depth = depth,
        .hidden_size = hidden,
        .intermediate_size = inter,
        .num_heads = heads,
        .patch_size = patch,
        .patch_temporal = temp,
        .merge_size = merge,
        .pos_emb_height = pe_h,
        .pos_emb_width = pe_w,
        .out_hidden_size = out_h,
        .projector_hidden_size = proj_h,
        .text_hidden_size = text_h,
        .layer_norm_eps = ln_eps,
        .rms_norm_eps = rms_eps,
        .rope_theta = theta,
        .use_ij_pos_encoding = use_ij,
        .layer_types = lt,
    };
}

pub const TargetDims = struct {
    resized_w: u32,
    resized_h: u32,
    grid_h: u32,
    grid_w: u32,
    visual_tokens: u32,
};

pub fn smartResize(w: u32, h: u32, cfg: Config, max_tokens: u32) TargetDims {
    const ps_u = cfg.factor();
    const ps: f64 = @floatFromInt(ps_u);
    const max_t: f64 = @floatFromInt(@max(@as(u32, 1), max_tokens));
    const hf: f64 = @floatFromInt(@max(@as(u32, 1), h));
    const wf: f64 = @floatFromInt(@max(@as(u32, 1), w));
    var ideal_h = hf / ps;
    var ideal_w = wf / ps;
    const ratio = ideal_w / ideal_h;
    if (ideal_h * ideal_w > max_t) {
        ideal_h = @sqrt(max_t / ratio);
        ideal_w = ideal_h * ratio;
    }
    const chs = [_]i64{ @intFromFloat(@floor(ideal_h)), @intFromFloat(@ceil(ideal_h)) };
    const cws = [_]i64{ @intFromFloat(@floor(ideal_w)), @intFromFloat(@ceil(ideal_w)) };
    const target_ratio = hf / wf;
    var best_h: i64 = 0;
    var best_w: i64 = 0;
    var best_err: f64 = std.math.inf(f64);
    for (chs) |ch| {
        for (cws) |cw| {
            if (ch >= 1 and cw >= 1 and @as(f64, @floatFromInt(ch * cw)) <= max_t) {
                const err = @abs(@as(f64, @floatFromInt(ch)) / @as(f64, @floatFromInt(cw)) - target_ratio);
                if (err < best_err or (err == best_err and ch * cw > best_h * best_w)) {
                    best_err = err;
                    best_h = ch;
                    best_w = cw;
                }
            }
        }
    }
    if (best_h == 0 or best_w == 0) {
        best_h = @max(1, @as(i64, @intFromFloat(@round(ideal_h))));
        best_w = @max(1, @as(i64, @intFromFloat(@round(ideal_w))));
    }
    const rh: u32 = @intCast(best_h * ps_u);
    const rw: u32 = @intCast(best_w * ps_u);
    const gh: u32 = rh / cfg.patch_size;
    const gw: u32 = rw / cfg.patch_size;
    return .{
        .resized_w = rw,
        .resized_h = rh,
        .grid_h = gh,
        .grid_w = gw,
        .visual_tokens = (gh / cfg.merge_size) * (gw / cfg.merge_size),
    };
}

fn sinc(x: f64) f64 {
    if (x == 0.0) return 1.0;
    const px = std.math.pi * x;
    return @sin(px) / px;
}

fn lanczos3(x: f64) f64 {
    const ax = @abs(x);
    if (ax >= 3.0) return 0.0;
    return sinc(ax) * sinc(ax / 3.0);
}

fn lanczosResizeRgb(a: Allocator, src: []const u8, sw: u32, sh: u32, dw: u32, dh: u32) ![]u8 {
    if (sw == dw and sh == dh) return a.dupe(u8, src);
    const tmp = try a.alloc(f32, @as(usize, sh) * dw * 3);
    defer a.free(tmp);
    const out = try a.alloc(u8, @as(usize, dh) * dw * 3);

    // Horizontal pass
    const sx_scale = @as(f64, @floatFromInt(sw)) / @as(f64, @floatFromInt(dw));
    const sx_filter = @max(1.0, sx_scale);
    const sx_rad = 3.0 * sx_filter;
    for (0..dw) |dx| {
        const center = (@as(f64, @floatFromInt(dx)) + 0.5) * sx_scale;
        const x0: usize = @intFromFloat(@max(0.0, @floor(center - sx_rad + 0.5)));
        const x1: usize = @min(@as(usize, sw), @as(usize, @intFromFloat(@ceil(center + sx_rad + 0.5))));
        var wsum: f64 = 0.0;
        const n_taps = x1 - x0;
        const ws = try a.alloc(f64, n_taps);
        defer a.free(ws);
        for (0..n_taps) |k| {
            const wv = lanczos3((@as(f64, @floatFromInt(x0 + k)) + 0.5 - center) / sx_filter);
            ws[k] = wv;
            wsum += wv;
        }
        const inv = if (wsum != 0.0) 1.0 / wsum else 1.0;
        for (0..sh) |y| {
            var r: f64 = 0;
            var g: f64 = 0;
            var b: f64 = 0;
            const row = y * sw * 3;
            for (0..n_taps) |k| {
                const idx = row + (x0 + k) * 3;
                const wv = ws[k] * inv;
                r += @as(f64, @floatFromInt(src[idx + 0])) * wv;
                g += @as(f64, @floatFromInt(src[idx + 1])) * wv;
                b += @as(f64, @floatFromInt(src[idx + 2])) * wv;
            }
            const dst_i = (y * dw + dx) * 3;
            tmp[dst_i + 0] = @floatCast(r);
            tmp[dst_i + 1] = @floatCast(g);
            tmp[dst_i + 2] = @floatCast(b);
        }
    }

    // Vertical pass
    const sy_scale = @as(f64, @floatFromInt(sh)) / @as(f64, @floatFromInt(dh));
    const sy_filter = @max(1.0, sy_scale);
    const sy_rad = 3.0 * sy_filter;
    for (0..dh) |dy| {
        const center = (@as(f64, @floatFromInt(dy)) + 0.5) * sy_scale;
        const y0: usize = @intFromFloat(@max(0.0, @floor(center - sy_rad + 0.5)));
        const y1: usize = @min(@as(usize, sh), @as(usize, @intFromFloat(@ceil(center + sy_rad + 0.5))));
        var wsum: f64 = 0.0;
        const n_taps = y1 - y0;
        const ws = try a.alloc(f64, n_taps);
        defer a.free(ws);
        for (0..n_taps) |k| {
            const wv = lanczos3((@as(f64, @floatFromInt(y0 + k)) + 0.5 - center) / sy_filter);
            ws[k] = wv;
            wsum += wv;
        }
        const inv = if (wsum != 0.0) 1.0 / wsum else 1.0;
        for (0..dw) |dx| {
            var r: f64 = 0;
            var g: f64 = 0;
            var b: f64 = 0;
            for (0..n_taps) |k| {
                const idx = ((y0 + k) * dw + dx) * 3;
                const wv = ws[k] * inv;
                r += @as(f64, tmp[idx + 0]) * wv;
                g += @as(f64, tmp[idx + 1]) * wv;
                b += @as(f64, tmp[idx + 2]) * wv;
            }
            const dst_i = (dy * dw + dx) * 3;
            out[dst_i + 0] = @intFromFloat(@round(std.math.clamp(r, 0.0, 255.0)));
            out[dst_i + 1] = @intFromFloat(@round(std.math.clamp(g, 0.0, 255.0)));
            out[dst_i + 2] = @intFromFloat(@round(std.math.clamp(b, 0.0, 255.0)));
        }
    }
    return out;
}

const BlockWeights = struct {
    norm1_w: weights.Weight,
    norm1_b: weights.Weight,
    q_w: weights.Weight,
    q_b: weights.Weight,
    k_w: weights.Weight,
    k_b: weights.Weight,
    v_w: weights.Weight,
    v_b: weights.Weight,
    proj_w: weights.Weight,
    proj_b: weights.Weight,
    norm2_w: weights.Weight,
    norm2_b: weights.Weight,
    fc1_w: weights.Weight,
    fc1_b: weights.Weight,
    fc2_w: weights.Weight,
    fc2_b: weights.Weight,
};

pub const EncodedBatch = struct {
    buffer: metal.Buffer,
    counts: []u32,
    total_tokens: u32,
    width: u32,
};

pub const VisionEncoder = struct {
    gpa: Allocator,
    ctx: metal.Context,
    cfg: Config,
    patch_w: weights.Weight,
    pos_emb: weights.Weight,
    ln_pre_w: weights.Weight,
    ln_pre_b: weights.Weight,
    ln_post_w: weights.Weight,
    ln_post_b: weights.Weight,
    blocks: []BlockWeights,
    ad_fc1: weights.Weight,
    ad_fc2: weights.Weight,
    proj_w: weights.Weight,

    pub fn init(gpa: Allocator, ctx: metal.Context, store: *const weights.Store, config_bytes: []const u8) !VisionEncoder {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg_tmp = try parseConfig(a, config_bytes);
        const lt_owned = try gpa.dupe(LayerType, cfg_tmp.layer_types);
        errdefer gpa.free(lt_owned);
        var cfg = cfg_tmp;
        cfg.layer_types = lt_owned;

        const D = cfg.hidden_size;
        const M = cfg.intermediate_size;
        const P = cfg.patchDim();
        const patch_w = try store.get("vision_tower.patch_embedder.patch_embedding.weight", &.{ D, P });
        const pos_emb = try store.get("vision_tower.patch_embedder.position_embedding_table.weight", &.{ cfg.pos_emb_height * cfg.pos_emb_width, D });
        const ln_pre_w = try store.get("vision_tower.ln_pre.weight", &.{D});
        const ln_pre_b = try store.get("vision_tower.ln_pre.bias", &.{D});
        const ln_post_w = try store.get("vision_tower.ln_post.weight", &.{D});
        const ln_post_b = try store.get("vision_tower.ln_post.bias", &.{D});

        const blocks = try gpa.alloc(BlockWeights, cfg.depth);
        errdefer gpa.free(blocks);
        for (blocks, 0..) |*bw, i| {
            bw.* = .{
                .norm1_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.norm1.weight", .{i}), &.{D}),
                .norm1_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.norm1.bias", .{i}), &.{D}),
                .q_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.q_proj.weight", .{i}), &.{ D, D }),
                .q_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.q_proj.bias", .{i}), &.{D}),
                .k_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.k_proj.weight", .{i}), &.{ D, D }),
                .k_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.k_proj.bias", .{i}), &.{D}),
                .v_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.v_proj.weight", .{i}), &.{ D, D }),
                .v_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.v_proj.bias", .{i}), &.{D}),
                .proj_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.proj.weight", .{i}), &.{ D, D }),
                .proj_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.attn.proj.bias", .{i}), &.{D}),
                .norm2_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.norm2.weight", .{i}), &.{D}),
                .norm2_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.norm2.bias", .{i}), &.{D}),
                .fc1_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.mlp.fc1.weight", .{i}), &.{ M, D }),
                .fc1_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.mlp.fc1.bias", .{i}), &.{M}),
                .fc2_w = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.mlp.fc2.weight", .{i}), &.{ D, M }),
                .fc2_b = try store.get(try std.fmt.allocPrint(a, "vision_tower.layers.{d}.mlp.fc2.bias", .{i}), &.{D}),
            };
        }

        const ad_fc1 = try store.get("vision_adapter.fc1.weight", &.{ cfg.projector_hidden_size, cfg.out_hidden_size });
        const ad_fc2 = try store.get("vision_adapter.fc2.weight", &.{ cfg.projector_hidden_size, cfg.projector_hidden_size });
        const proj_w = try store.get("vision_projection.weight", &.{ cfg.text_hidden_size, cfg.projector_hidden_size });

        return .{
            .gpa = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .patch_w = patch_w,
            .pos_emb = pos_emb,
            .ln_pre_w = ln_pre_w,
            .ln_pre_b = ln_pre_b,
            .ln_post_w = ln_post_w,
            .ln_post_b = ln_post_b,
            .blocks = blocks,
            .ad_fc1 = ad_fc1,
            .ad_fc2 = ad_fc2,
            .proj_w = proj_w,
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.gpa.free(self.blocks);
        self.gpa.free(self.cfg.layer_types);
    }

    fn dispatchLinear(ctx: metal.Context, x_buf: metal.Buffer, x_off: u32, w: weights.Weight, b: ?weights.Weight, y_buf: metal.Buffer, y_off: u32, rows: u32, m: u32, n: u32, kind: u32) !void {
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .dtype = @backingInt(w.tensor.dtype),
            .b = if (b) |bw| bw.tensor.offset else 0,
            .bdtype = if (b) |bw| @backingInt(bw.tensor.dtype) else 0,
            .x = x_off,
            .xs = n,
            .y = y_off,
            .ys = m,
            .rows = rows,
            .n = n,
            .m = m,
            .kind = kind,
            .flags = if (b != null) gpu.flag_has_weight else 0,
        };
        const tgs: usize = ((@as(usize, m) + 31) / 32) * ((@as(usize, rows) + 31) / 32);
        try gpu.dispatch(ctx, "mk_glv_linear_f32_32x32", &.{ x_buf, w.buffer, if (b) |bw| bw.buffer else x_buf, y_buf }, &p, tgs * 128, 128);
    }

    fn encodeOne(self: *const VisionEncoder, a: Allocator, input: iv.ImageInput, max_tokens: u32) !struct { buf: metal.Buffer, n_vis: u32 } {
        const decoded = try iv.decodeImageFile(a, input.source);
        defer decoded.deinit();
        const raw = decoded.slice();
        const ch_in: usize = decoded.channels;
        if (ch_in < 3) return error.ImageDecodeFailed;
        const rgb = try a.alloc(u8, @as(usize, decoded.width) * decoded.height * 3);
        defer a.free(rgb);
        for (0..@as(usize, decoded.width) * decoded.height) |px| {
            rgb[px * 3 + 0] = raw[px * ch_in + 0];
            rgb[px * 3 + 1] = raw[px * ch_in + 1];
            rgb[px * 3 + 2] = raw[px * ch_in + 2];
        }
        const dims = smartResize(decoded.width, decoded.height, self.cfg, max_tokens);
        const resized = try lanczosResizeRgb(a, rgb, decoded.width, decoded.height, dims.resized_w, dims.resized_h);
        defer a.free(resized);

        const c = self.cfg;
        const S = dims.grid_h * dims.grid_w;
        const P = c.patchDim();
        const D = c.hidden_size;
        const M = c.intermediate_size;
        const hd = c.headDim();
        const n_vis = dims.visual_tokens;
        const out_h = c.out_hidden_size;
        const proj_h = c.projector_hidden_size;
        const text_h = c.text_hidden_size;

        const patches_buf = try self.ctx.alloc(@as(usize, S) * P);
        defer patches_buf.deinit();
        {
            const dst = patches_buf.floats();
            const ps = c.patch_size;
            const temp = c.patch_temporal;
            for (0..dims.grid_h) |gy| {
                for (0..dims.grid_w) |gx| {
                    const row = (gy * dims.grid_w + gx) * P;
                    for (0..3) |ch| {
                        for (0..ps) |py| {
                            for (0..ps) |px| {
                                const img_idx = ((gy * ps + py) * dims.resized_w + (gx * ps + px)) * 3 + ch;
                                const val: f32 = (@as(f32, @floatFromInt(resized[img_idx])) / 255.0 - 0.5) / 0.5;
                                for (0..temp) |t| {
                                    dst[row + (((t * 3 + ch) * ps + py) * ps + px)] = val;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Build window reorder maps and 1-indexed (col+1, row+1) position ids.
        const win = c.pos_emb_height;
        const pad_h = (win - (dims.grid_h % win)) % win;
        const pad_w = (win - (dims.grid_w % win)) % win;
        const n_h = (dims.grid_h + pad_h) / win;
        const n_w = (dims.grid_w + pad_w) / win;

        const win_idx_buf = try self.ctx.alloc(S);
        defer win_idx_buf.deinit();
        const inv_idx_buf = try self.ctx.alloc(S);
        defer inv_idx_buf.deinit();
        const pos_buf = try self.ctx.alloc(@as(usize, S) * 2);
        defer pos_buf.deinit();
        const win_bounds_buf = try self.ctx.alloc(@as(usize, S) * 2);
        defer win_bounds_buf.deinit();
        const full_bounds_buf = try self.ctx.alloc(@as(usize, S) * 2);
        defer full_bounds_buf.deinit();
        const inv_freq_buf = try self.ctx.alloc(hd / 4);
        defer inv_freq_buf.deinit();

        {
            const widx = win_idx_buf.structs(u32);
            const iidx = inv_idx_buf.structs(u32);
            const pos_u = pos_buf.structs(u32);
            const wb = win_bounds_buf.structs(u32);
            const fb = full_bounds_buf.structs(u32);
            var cursor: u32 = 0;
            for (0..n_h) |wh| {
                for (0..n_w) |ww| {
                    const start = cursor;
                    for (0..win) |wy| {
                        for (0..win) |wx| {
                            const py = wh * win + wy;
                            const px = ww * win + wx;
                            if (py < dims.grid_h and px < dims.grid_w) {
                                const orig: u32 = @intCast(py * dims.grid_w + px);
                                widx[cursor] = orig;
                                iidx[orig] = cursor;
                                pos_u[cursor * 2 + 0] = @intCast(px + 1);
                                pos_u[cursor * 2 + 1] = @intCast(py + 1);
                                cursor += 1;
                            }
                        }
                    }
                    for (start..cursor) |r| {
                        wb[r * 2 + 0] = start;
                        wb[r * 2 + 1] = cursor;
                    }
                }
            }
            for (0..S) |r| {
                fb[r * 2 + 0] = 0;
                fb[r * 2 + 1] = S;
            }
            const ifr = inv_freq_buf.floats();
            const sdim: f64 = @floatFromInt(hd / 2);
            const theta: f64 = @floatCast(c.rope_theta);
            for (0..hd / 4) |k| {
                ifr[k] = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * k)) / sdim));
            }
        }

        const h_a = try self.ctx.alloc(@as(usize, S) * D);
        defer h_a.deinit();
        const h_b = try self.ctx.alloc(@as(usize, S) * D);
        defer h_b.deinit();
        const norm_buf = try self.ctx.alloc(@as(usize, S) * D);
        defer norm_buf.deinit();
        const q_buf = try self.ctx.alloc(@as(usize, S) * D);
        defer q_buf.deinit();
        const k_buf = try self.ctx.alloc(@as(usize, S) * D);
        defer k_buf.deinit();
        const v_buf = try self.ctx.alloc(@as(usize, S) * D);
        defer v_buf.deinit();
        const att_buf = try self.ctx.alloc(@as(usize, S) * D);
        defer att_buf.deinit();
        const mlp_buf = try self.ctx.alloc(@as(usize, S) * M);
        defer mlp_buf.deinit();

        // 1. Patch embedding + xy-swapped bilinear 32x32 pos_embed + ln_pre
        try dispatchLinear(self.ctx, patches_buf, 0, self.patch_w, null, h_a, 0, S, D, P, 0);
        var pos_p: gpu.Params = .{
            .w = self.pos_emb.tensor.offset,
            .dtype = @backingInt(self.pos_emb.tensor.dtype),
            .x = 0,
            .xs = D,
            .rows = S,
            .n = D,
            .heads = dims.grid_h,
            .kv_heads = dims.grid_w,
            .m = c.pos_emb_height,
            .kind = if (c.use_ij_pos_encoding) 1 else 0,
        };
        try gpu.dispatch(self.ctx, "mk_glv_add_pos", &.{ h_a, self.pos_emb.buffer }, &pos_p, @as(usize, S) * D, 256);

        var ln_p: gpu.Params = .{
            .w = self.ln_pre_w.tensor.offset,
            .dtype = @backingInt(self.ln_pre_w.tensor.dtype),
            .b = self.ln_pre_b.tensor.offset,
            .bdtype = @backingInt(self.ln_pre_b.tensor.dtype),
            .x = 0,
            .xs = D,
            .y = 0,
            .ys = D,
            .rows = S,
            .n = D,
            .eps = c.layer_norm_eps,
            .flags = gpu.flag_has_weight,
        };
        try gpu.dispatch(self.ctx, "mk_glv_layernorm", &.{ h_a, self.ln_pre_w.buffer, self.ln_pre_b.buffer, h_b }, &ln_p, @as(usize, S) * 256, 256);

        // 2. Reorder into window order
        var gp: gpu.Params = .{ .x = 0, .xs = D, .y = 0, .ys = D, .rows = S, .n = D };
        try gpu.dispatch(self.ctx, "mk_glv_gather_rows", &.{ h_b, win_idx_buf, h_a }, &gp, @as(usize, S) * D, 256);

        // 3. 50 ViT layers
        const att_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (self.blocks, c.layer_types) |bw, ltype| {
            ln_p.w = bw.norm1_w.tensor.offset;
            ln_p.dtype = @backingInt(bw.norm1_w.tensor.dtype);
            ln_p.b = bw.norm1_b.tensor.offset;
            ln_p.bdtype = @backingInt(bw.norm1_b.tensor.dtype);
            try gpu.dispatch(self.ctx, "mk_glv_layernorm", &.{ h_a, bw.norm1_w.buffer, bw.norm1_b.buffer, norm_buf }, &ln_p, @as(usize, S) * 256, 256);

            try dispatchLinear(self.ctx, norm_buf, 0, bw.q_w, bw.q_b, q_buf, 0, S, D, D, 0);
            try dispatchLinear(self.ctx, norm_buf, 0, bw.k_w, bw.k_b, k_buf, 0, S, D, D, 0);
            try dispatchLinear(self.ctx, norm_buf, 0, bw.v_w, bw.v_b, v_buf, 0, S, D, D, 0);

            var rp: gpu.Params = .{ .x = 0, .xs = D, .y = 0, .rows = S, .heads = c.num_heads, .dim = hd };
            try gpu.dispatch(self.ctx, "mk_glv_rope2d", &.{ q_buf, k_buf, pos_buf, inv_freq_buf }, &rp, @as(usize, S) * c.num_heads * (hd / 2), 256);

            var ap: gpu.Params = .{ .x = 0, .xs = D, .y = 0, .z = 0, .pos = 0, .rows = S, .heads = c.num_heads, .dim = hd, .scale = att_scale };
            const segs = if (ltype == .full_attention) full_bounds_buf else win_bounds_buf;
            try gpu.dispatch(self.ctx, "mk_glv_attention", &.{ q_buf, k_buf, v_buf, segs, att_buf }, &ap, @as(usize, S) * c.num_heads * 128, 128);

            try dispatchLinear(self.ctx, att_buf, 0, bw.proj_w, bw.proj_b, h_a, 0, S, D, D, 2);

            ln_p.w = bw.norm2_w.tensor.offset;
            ln_p.dtype = @backingInt(bw.norm2_w.tensor.dtype);
            ln_p.b = bw.norm2_b.tensor.offset;
            ln_p.bdtype = @backingInt(bw.norm2_b.tensor.dtype);
            try gpu.dispatch(self.ctx, "mk_glv_layernorm", &.{ h_a, bw.norm2_w.buffer, bw.norm2_b.buffer, norm_buf }, &ln_p, @as(usize, S) * 256, 256);

            try dispatchLinear(self.ctx, norm_buf, 0, bw.fc1_w, bw.fc1_b, mlp_buf, 0, S, M, D, 1);
            try dispatchLinear(self.ctx, mlp_buf, 0, bw.fc2_w, bw.fc2_b, h_a, 0, S, D, M, 2);
        }

        // 4. Inverse reorder + ln_post + 2x2 pixel shuffle
        try gpu.dispatch(self.ctx, "mk_glv_gather_rows", &.{ h_a, inv_idx_buf, h_b }, &gp, @as(usize, S) * D, 256);
        ln_p.w = self.ln_post_w.tensor.offset;
        ln_p.dtype = @backingInt(self.ln_post_w.tensor.dtype);
        ln_p.b = self.ln_post_b.tensor.offset;
        ln_p.bdtype = @backingInt(self.ln_post_b.tensor.dtype);
        try gpu.dispatch(self.ctx, "mk_glv_layernorm", &.{ h_b, self.ln_post_w.buffer, self.ln_post_b.buffer, h_a }, &ln_p, @as(usize, S) * 256, 256);

        const shuf_buf = try self.ctx.alloc(@as(usize, n_vis) * out_h);
        defer shuf_buf.deinit();
        var sp: gpu.Params = .{ .x = 0, .xs = D, .y = 0, .ys = out_h, .rows = n_vis, .n = D, .kv_heads = dims.grid_w };
        try gpu.dispatch(self.ctx, "mk_glv_pixel_shuffle", &.{ h_a, shuf_buf }, &sp, @as(usize, n_vis) * out_h, 256);

        // 5. VisionAdapter (fc1 + gelu + fc2 + gelu) + vision_projection + perception_emb_norm
        const ad1_buf = try self.ctx.alloc(@as(usize, n_vis) * proj_h);
        defer ad1_buf.deinit();
        const ad2_buf = try self.ctx.alloc(@as(usize, n_vis) * proj_h);
        defer ad2_buf.deinit();
        const out_buf = try self.ctx.alloc(@as(usize, n_vis) * text_h);
        errdefer out_buf.deinit();

        try dispatchLinear(self.ctx, shuf_buf, 0, self.ad_fc1, null, ad1_buf, 0, n_vis, proj_h, out_h, 1);
        try dispatchLinear(self.ctx, ad1_buf, 0, self.ad_fc2, null, ad2_buf, 0, n_vis, proj_h, proj_h, 1);
        try dispatchLinear(self.ctx, ad2_buf, 0, self.proj_w, null, out_buf, 0, n_vis, text_h, proj_h, 0);

        var rn_p: gpu.Params = .{ .x = 0, .xs = text_h, .y = 0, .ys = text_h, .rows = n_vis, .heads = 1, .n = text_h, .eps = c.rms_norm_eps, .flags = 0 };
        const grp = gpu.normThreads(text_h);
        try gpu.dispatch(self.ctx, "mk_rmsnorm", &.{ out_buf, out_buf }, &rn_p, @as(usize, n_vis) * grp, grp);
        try self.ctx.finish();
        return .{ .buf = out_buf, .n_vis = n_vis };
    }

    pub fn encodeInputs(self: *const VisionEncoder, a: Allocator, inputs: []const iv.ImageInput, max_tokens: u32) !EncodedBatch {
        if (inputs.len == 0) return error.NoImages;
        const counts = try self.gpa.alloc(u32, inputs.len);
        errdefer self.gpa.free(counts);
        var total: u32 = 0;
        const bufs = try a.alloc(metal.Buffer, inputs.len);
        defer a.free(bufs);
        var made: usize = 0;
        defer for (bufs[0..made]) |b| b.deinit();

        for (inputs, 0..) |inp, i| {
            const res = try self.encodeOne(a, inp, max_tokens);
            bufs[i] = res.buf;
            made += 1;
            counts[i] = res.n_vis;
            total += res.n_vis;
        }
        if (inputs.len == 1) {
            const single = bufs[0];
            made = 0;
            return .{ .buffer = single, .counts = counts, .total_tokens = total, .width = self.cfg.text_hidden_size };
        }
        const merged = try self.ctx.alloc(@as(usize, total) * self.cfg.text_hidden_size);
        errdefer merged.deinit();
        var off: usize = 0;
        for (bufs, counts) |b, cnt| {
            const n = @as(usize, cnt) * self.cfg.text_hidden_size;
            @memcpy(merged.floats()[off .. off + n], b.floats()[0..n]);
            off += n;
        }
        return .{ .buffer = merged, .counts = counts, .total_tokens = total, .width = self.cfg.text_hidden_size };
    }
};

test "Muse Glimmer vision smartResize keeps aspect and stays within max_tokens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const cfg = try parseConfig(arena.allocator(),
        \\{
        \\  "image_token_id": 200092,
        \\  "out_hidden_size": 6144,
        \\  "projector_hidden_size": 4096,
        \\  "text_config": { "hidden_size": 6656, "rms_norm_eps": 1e-5 },
        \\  "vision_config": {
        \\    "model_type": "muse_glimmer_vision",
        \\    "hidden_size": 1536,
        \\    "intermediate_size": 8960,
        \\    "num_attention_heads": 16,
        \\    "num_hidden_layers": 4,
        \\    "patch_size": 14,
        \\    "patch_temporal": 2,
        \\    "merge_size": 2,
        \\    "pos_emb_height": 32,
        \\    "pos_emb_width": 32
        \\  }
        \\}
    );
    const d = smartResize(336, 224, cfg, 4096);
    try std.testing.expectEqual(@as(u32, 336), d.resized_w);
    try std.testing.expectEqual(@as(u32, 224), d.resized_h);
    try std.testing.expectEqual(@as(u32, 16), d.grid_h);
    try std.testing.expectEqual(@as(u32, 24), d.grid_w);
    try std.testing.expectEqual(@as(u32, 96), d.visual_tokens);
    try std.testing.expect(!cfg.use_ij_pos_encoding);

    const cfg_ij = try parseConfig(arena.allocator(),
        \\{
        \\  "image_token_id": 200092,
        \\  "out_hidden_size": 6144,
        \\  "projector_hidden_size": 4096,
        \\  "text_config": { "hidden_size": 6656, "rms_norm_eps": 1e-5 },
        \\  "vision_config": {
        \\    "model_type": "muse_glimmer_vision",
        \\    "hidden_size": 1536,
        \\    "intermediate_size": 8960,
        \\    "num_attention_heads": 16,
        \\    "num_hidden_layers": 4,
        \\    "patch_size": 14,
        \\    "patch_temporal": 2,
        \\    "merge_size": 2,
        \\    "pos_emb_height": 32,
        \\    "pos_emb_width": 32,
        \\    "use_ij_pos_encoding": true
        \\  }
        \\}
    );
    try std.testing.expect(cfg_ij.use_ij_pos_encoding);
}
