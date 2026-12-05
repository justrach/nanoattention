//! Native Qwen4 Vision encoder (`qwen4_moe_vision` / `qwen4_exp_vision`):
//! ImageIO RGB decode -> PIL-exact bicubic resize (factor 32) ->
//! CTHW spatial-merge-block patchify -> folded still patch Conv3d ->
//! bilinear 48x48 pos_embed (align_corners=True) -> 27-layer ViT with
//! NeoX 2D axial RoPE, bidirectional Flash72 MHA & gelu_pytorch_tanh ->
//! LayerNorm + GELU 4608->2048 spatial-merge projector.
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("weights");
const metal = weights.metal;
const iv = @import("inkling_vision.zig");
const Allocator = std.mem.Allocator;

pub const default_image_token_id: u32 = 248056;
pub const default_max_image_tokens: u32 = iv.default_max_image_tokens;

pub const Config = struct {
    image_token_id: u32 = default_image_token_id,
    depth: u32 = 27,
    hidden_size: u32 = 1152,
    intermediate_size: u32 = 4304,
    num_heads: u32 = 16,
    in_channels: u32 = 3,
    patch_size: u32 = 16,
    spatial_merge_size: u32 = 2,
    temporal_patch_size: u32 = 2,
    out_hidden_size: u32 = 2048,
    num_position_embeddings: u32 = 2304,
    layer_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    min_pixels: u64 = 65536,
    max_pixels: u64 = 16777216,

    pub fn headDim(self: Config) u32 {
        return self.hidden_size / self.num_heads;
    }
    pub fn patchStillPixels(self: Config) u32 {
        return self.in_channels * self.patch_size * self.patch_size;
    }
    pub fn patchRawPixels(self: Config) u32 {
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
    }
    pub fn factor(self: Config) u32 {
        return self.patch_size * self.spatial_merge_size;
    }
    pub fn posGridSide(self: Config) u32 {
        return @intFromFloat(@sqrt(@as(f64, @floatFromInt(self.num_position_embeddings))));
    }
    pub fn mergeDim(self: Config) u32 {
        return self.spatial_merge_size * self.spatial_merge_size * self.hidden_size;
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
    if (vc.get("model_type")) |mt| {
        if (mt != .string or (!std.mem.eql(u8, mt.string, "qwen4_moe_vision") and !std.mem.eql(u8, mt.string, "qwen4_exp_vision"))) {
            return error.UnsupportedVisionModelType;
        }
    } else return error.MissingVisionConfigField;

    const cfg: Config = .{
        .image_token_id = try jsonU32(root.get("image_token_id"), default_image_token_id),
        .depth = try jsonU32(vc.get("depth"), 27),
        .hidden_size = try jsonU32(vc.get("hidden_size"), 1152),
        .intermediate_size = try jsonU32(vc.get("intermediate_size"), 4304),
        .num_heads = try jsonU32(vc.get("num_heads"), 16),
        .in_channels = try jsonU32(vc.get("in_channels"), 3),
        .patch_size = try jsonU32(vc.get("patch_size"), 16),
        .spatial_merge_size = try jsonU32(vc.get("spatial_merge_size"), 2),
        .temporal_patch_size = try jsonU32(vc.get("temporal_patch_size"), 2),
        .out_hidden_size = try jsonU32(vc.get("out_hidden_size"), 2048),
        .num_position_embeddings = try jsonU32(vc.get("num_position_embeddings"), 2304),
        .layer_norm_eps = try jsonF32(vc.get("rms_norm_eps") orelse vc.get("layer_norm_eps"), 1e-6),
        .rope_theta = try jsonF32(vc.get("rope_theta"), 10000.0),
    };
    const side = cfg.posGridSide();
    if (cfg.hidden_size == 0 or cfg.depth == 0 or cfg.num_heads == 0 or
        cfg.hidden_size % cfg.num_heads != 0 or cfg.headDim() % 4 != 0 or
        cfg.patch_size == 0 or cfg.spatial_merge_size == 0 or cfg.temporal_patch_size != 2 or
        cfg.in_channels != 3 or side * side != cfg.num_position_embeddings or
        cfg.out_hidden_size == 0 or cfg.intermediate_size == 0)
    {
        return error.UnsupportedVisionConfig;
    }
    return cfg;
}

// ---- Exact Qwen2VL smart_resize & PIL-compatible bicubic resize ------------

pub const TargetDims = struct {
    resized_w: u32,
    resized_h: u32,
    grid_h: u32,
    grid_w: u32,
    llm_grid_h: u32,
    llm_grid_w: u32,
    visual_tokens: u32,
};

pub fn smartResize(w: u32, h: u32, cfg: Config, max_image_tokens: u32) TargetDims {
    const rw0: u32 = @max(@as(u32, 1), w);
    const rh0: u32 = @max(@as(u32, 1), h);
    const f_u32 = cfg.factor();
    const factor: f64 = @floatFromInt(f_u32);
    const eff_max_u64 = @min(cfg.max_pixels, @as(u64, max_image_tokens) * f_u32 * f_u32);
    const eff_min: f64 = @floatFromInt(@min(cfg.min_pixels, eff_max_u64));
    const eff_max: f64 = @floatFromInt(@max(eff_max_u64, @as(u64, f_u32) * f_u32));

    var h_bar: u32 = @max(f_u32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(rh0)) / factor))) * f_u32);
    var w_bar: u32 = @max(f_u32, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(rw0)) / factor))) * f_u32);

    const area: f64 = @floatFromInt(@as(u64, h_bar) * w_bar);
    const src_area: f64 = @floatFromInt(@as(u64, rh0) * rw0);
    if (area > eff_max) {
        const beta = @sqrt(src_area / eff_max);
        h_bar = @max(f_u32, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(rh0)) / beta / factor))) * f_u32);
        w_bar = @max(f_u32, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(rw0)) / beta / factor))) * f_u32);
    } else if (area < eff_min) {
        const beta = @sqrt(eff_min / src_area);
        h_bar = @max(f_u32, @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(rh0)) * beta / factor))) * f_u32);
        w_bar = @max(f_u32, @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(rw0)) * beta / factor))) * f_u32);
    }

    const gh = h_bar / cfg.patch_size;
    const gw = w_bar / cfg.patch_size;
    const lh = gh / cfg.spatial_merge_size;
    const lw = gw / cfg.spatial_merge_size;
    return .{
        .resized_w = w_bar,
        .resized_h = h_bar,
        .grid_h = gh,
        .grid_w = gw,
        .llm_grid_h = lh,
        .llm_grid_w = lw,
        .visual_tokens = lh * lw,
    };
}

fn bicubicWeight(x_in: f32) f32 {
    // Keys cubic with a = -0.5 matching Pillow Image.Resampling.BICUBIC.
    const x = @abs(x_in);
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

const Vec4 = @Vector(4, f32);

const BicubicTable = struct {
    first: []u32,
    count: []u32,
    weights: []f32,
    stride: usize,

    fn build(a: Allocator, src_len: u32, dst_len: u32) !BicubicTable {
        const scale = @as(f32, @floatFromInt(src_len)) / @as(f32, @floatFromInt(dst_len));
        const filter_scale: f32 = @max(1.0, scale);
        const support: f32 = 2.0 * filter_scale;
        const stride: usize = @intFromFloat(@ceil(2.0 * support) + 3.0);

        const first = try a.alloc(u32, dst_len);
        errdefer a.free(first);
        const count = try a.alloc(u32, dst_len);
        errdefer a.free(count);
        const weights_buf = try a.alloc(f32, @as(usize, dst_len) * stride);
        errdefer a.free(weights_buf);

        for (0..dst_len) |d| {
            const center = (@as(f32, @floatFromInt(d)) + 0.5) * scale - 0.5;
            const lo: i32 = @max(0, @as(i32, @intFromFloat(@floor(center - support))));
            const hi: i32 = @min(@as(i32, @intCast(src_len)) - 1, @as(i32, @intFromFloat(@ceil(center + support))));
            const base = d * stride;
            var w_sum: f32 = 0;
            var cnt: usize = 0;
            var s = lo;
            while (s <= hi) : (s += 1) {
                const wt = bicubicWeight((@as(f32, @floatFromInt(s)) - center) / filter_scale);
                weights_buf[base + cnt] = wt;
                w_sum += wt;
                cnt += 1;
            }
            const inv_w: f32 = if (w_sum > 0) 1.0 / w_sum else 1.0;
            for (weights_buf[base .. base + cnt]) |*wp| wp.* *= inv_w;
            first[d] = @intCast(lo);
            count[d] = @intCast(cnt);
        }
        return .{ .first = first, .count = count, .weights = weights_buf, .stride = stride };
    }

    fn deinit(self: BicubicTable, a: Allocator) void {
        a.free(self.first);
        a.free(self.count);
        a.free(self.weights);
    }
};

fn resizeBicubicVec4(a: Allocator, src: []const u8, sw: u32, sh: u32, channels: u32, dw: u32, dh: u32) ![]Vec4 {
    const h_tbl = try BicubicTable.build(a, sw, dw);
    defer h_tbl.deinit(a);
    const v_tbl = try BicubicTable.build(a, sh, dh);
    defer v_tbl.deinit(a);

    const tmp = try a.alloc(Vec4, @as(usize, sh) * dw);
    defer a.free(tmp);
    const out = try a.alloc(Vec4, @as(usize, dh) * dw);
    errdefer a.free(out);

    const zero_v: Vec4 = @splat(0.0);
    const max_v: Vec4 = @splat(255.0);
    const ch: usize = channels;

    for (0..sh) |y| {
        const src_row = src[y * sw * ch ..][0 .. @as(usize, sw) * ch];
        const tmp_row = tmp[y * dw ..][0..dw];
        for (0..dw) |dx| {
            const lo: usize = h_tbl.first[dx];
            const cnt: usize = h_tbl.count[dx];
            const wts = h_tbl.weights[dx * h_tbl.stride ..][0..cnt];
            var acc: Vec4 = zero_v;
            for (0..cnt) |t| {
                const off = (lo + t) * ch;
                const px: Vec4 = .{
                    @floatFromInt(src_row[off + 0]),
                    @floatFromInt(src_row[off + 1]),
                    @floatFromInt(src_row[off + 2]),
                    0.0,
                };
                acc += px * @as(Vec4, @splat(wts[t]));
            }
            tmp_row[dx] = @min(@max(acc, zero_v), max_v);
        }
    }

    for (0..dh) |dy| {
        const lo: usize = v_tbl.first[dy];
        const cnt: usize = v_tbl.count[dy];
        const wts = v_tbl.weights[dy * v_tbl.stride ..][0..cnt];
        const out_row = out[dy * dw ..][0..dw];
        @memset(out_row, zero_v);
        for (0..cnt) |t| {
            const wt_v: Vec4 = @splat(wts[t]);
            const tmp_row = tmp[(lo + t) * dw ..][0..dw];
            for (out_row, tmp_row) |*dst_px, src_px| {
                dst_px.* += src_px * wt_v;
            }
        }
        for (out_row) |*dst_px| {
            dst_px.* = @round(@min(@max(dst_px.*, zero_v), max_v));
        }
    }
    return out;
}

/// Preprocess RGB or RGBA pixels directly into spatial-merge-block-ordered still CTHW patches
/// of shape [grid_h * grid_w, 3 * patch_size * patch_size].
pub fn preprocessPixelsInto(
    a: Allocator,
    pixels: []const u8,
    w: u32,
    h: u32,
    channels: u32,
    cfg: Config,
    dims: TargetDims,
    dst_patches: []f16,
) !void {
    if (channels != 3 and channels != 4) return error.InvalidImageSize;
    if (pixels.len != @as(usize, w) * h * channels) return error.InvalidImageSize;
    const p = cfg.patch_size;
    const merge = cfg.spatial_merge_size;
    const patch_dim = cfg.patchStillPixels();
    const n_patches = @as(usize, dims.grid_h) * dims.grid_w;
    if (dst_patches.len < n_patches * patch_dim) return error.InvalidImageSize;

    var resized_opt: ?[]Vec4 = null;
    defer if (resized_opt) |r| a.free(r);
    if (dims.resized_w != w or dims.resized_h != h) {
        resized_opt = try resizeBicubicVec4(a, pixels, w, h, channels, dims.resized_w, dims.resized_h);
    }

    const scale: f32 = 2.0 / 255.0;
    const ch: usize = channels;
    const rw: usize = dims.resized_w;
    const plane = @as(usize, p) * p;
    var row_idx: usize = 0;

    for (0..dims.llm_grid_h) |by| {
        for (0..dims.llm_grid_w) |bx| {
            for (0..merge) |sy| {
                const gy = by * merge + sy;
                const y0 = gy * p;
                for (0..merge) |sx| {
                    const gx = bx * merge + sx;
                    const x0 = gx * p;
                    const patch_base = row_idx * patch_dim;
                    for (0..p) |dy| {
                        const py = y0 + dy;
                        if (resized_opt) |rf| {
                            const row = rf[py * rw + x0 ..][0..p];
                            for (row, 0..) |px, dx| {
                                const spatial = dy * p + dx;
                                dst_patches[patch_base + 0 * plane + spatial] = @floatCast(px[0] * scale - 1.0);
                                dst_patches[patch_base + 1 * plane + spatial] = @floatCast(px[1] * scale - 1.0);
                                dst_patches[patch_base + 2 * plane + spatial] = @floatCast(px[2] * scale - 1.0);
                            }
                        } else {
                            const row_off = (py * rw + x0) * ch;
                            for (0..p) |dx| {
                                const s = row_off + dx * ch;
                                const spatial = dy * p + dx;
                                dst_patches[patch_base + 0 * plane + spatial] = @floatCast(@as(f32, @floatFromInt(pixels[s + 0])) * scale - 1.0);
                                dst_patches[patch_base + 1 * plane + spatial] = @floatCast(@as(f32, @floatFromInt(pixels[s + 1])) * scale - 1.0);
                                dst_patches[patch_base + 2 * plane + spatial] = @floatCast(@as(f32, @floatFromInt(pixels[s + 2])) * scale - 1.0);
                            }
                        }
                    }
                    row_idx += 1;
                }
            }
        }
    }
}

// ---- GPU Qwen4 Vision Encoder -----------------------------------------------

const BlockWeights = struct {
    norm1_w: weights.Weight,
    norm1_b: weights.Weight,
    norm2_w: weights.Weight,
    norm2_b: weights.Weight,
    qkv_w: weights.Weight,
    qkv_b: weights.Weight,
    proj_w: weights.Weight,
    proj_b: weights.Weight,
    fc1_w: weights.Weight,
    fc1_b: weights.Weight,
    fc2_w: weights.Weight,
    fc2_b: weights.Weight,
};

pub const EncodedImage = struct {
    buffer: metal.Buffer,
    tokens: u32,
    llm_grid_h: u32,
    llm_grid_w: u32,
    width: u32,

    pub fn deinit(self: EncodedImage) void {
        self.buffer.deinit();
    }
};

pub const EncodedBatch = struct {
    buffer: metal.Buffer,
    counts: []u32,
    grids: [][2]u32,
    total_tokens: u32,
    width: u32,

    pub fn deinit(self: *EncodedBatch, gpa: Allocator) void {
        self.buffer.deinit();
        gpa.free(self.counts);
        gpa.free(self.grids);
    }
};

const PackedBlockOffs = struct {
    qkv: u32,
    proj: u32,
    fc1: u32,
    fc2: u32,
};

const Scratch = struct {
    buf: ?metal.Buffer = null,
    words: usize = 0,
    rope_buf: ?metal.Buffer = null,
    rope_words: usize = 0,
    img_buf: ?metal.Buffer = null,
    img_words: usize = 0,
    tmp_buf: ?metal.Buffer = null,
    tmp_words: usize = 0,
    pending_gpu: bool = false,
    packed_w_buf: ?metal.Buffer = null,
    packed_blocks: ?[]PackedBlockOffs = null,
    merger_fc1_off: u32 = 0,
    merger_fc2_off: u32 = 0,

    fn deinit(self: *Scratch, gpa: Allocator) void {
        if (self.buf) |b| b.deinit();
        if (self.rope_buf) |b| b.deinit();
        if (self.img_buf) |b| b.deinit();
        if (self.tmp_buf) |b| b.deinit();
        if (self.packed_w_buf) |b| b.deinit();
        if (self.packed_blocks) |pb| gpa.free(pb);
    }

    fn ensureMetalBuf(ctx: metal.Context, slot: *?metal.Buffer, cap: *usize, need: usize) !metal.Buffer {
        if (slot.* != null and cap.* >= need) return slot.*.?;
        const new_buf = try ctx.alloc(need);
        if (slot.*) |old| old.deinit();
        slot.* = new_buf;
        cap.* = need;
        return new_buf;
    }

    fn ensureBuf(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.buf, &self.words, need);
    }

    fn ensureRope(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.rope_buf, &self.rope_words, need);
    }

    fn ensureImg(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.img_buf, &self.img_words, need);
    }

    fn ensureTmp(self: *Scratch, ctx: metal.Context, need: usize) !metal.Buffer {
        return ensureMetalBuf(ctx, &self.tmp_buf, &self.tmp_words, need);
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

pub const VisionEncoder = struct {
    gpa: Allocator,
    ctx: metal.Context,
    cfg: Config,
    scratch: *Scratch,

    patch_w_still: weights.Weight,
    patch_w_still_buf: metal.Buffer,
    patch_w_still_shape: []usize,
    patch_b: weights.Weight,
    pos_embed: weights.Weight,
    blocks: []BlockWeights,
    merger_norm_w: weights.Weight,
    merger_norm_b: weights.Weight,
    merger_fc1_w: weights.Weight,
    merger_fc1_b: weights.Weight,
    merger_fc2_w: weights.Weight,
    merger_fc2_b: weights.Weight,

    pub fn init(gpa: Allocator, ctx: metal.Context, store: *const weights.Store, config_bytes: []const u8) !VisionEncoder {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const sa = arena.allocator();

        const cfg = try parseConfig(sa, config_bytes);
        const D = cfg.hidden_size;
        const M = cfg.intermediate_size;
        const merge_dim = cfg.mergeDim();
        const still_cols = cfg.patchStillPixels();
        const raw_cols = cfg.patchRawPixels();

        const raw_patch_w = try store.get("model.vision_tower.patch_embed.proj.weight", &.{ D, raw_cols });
        const patch_b = try store.get("model.vision_tower.patch_embed.proj.bias", &.{D});
        const pos_embed = try store.get("model.vision_tower.pos_embed.weight", &.{ cfg.num_position_embeddings, D });

        const merger_norm_w = try store.get("model.vision_tower.merger.norm.weight", &.{D});
        const merger_norm_b = try store.get("model.vision_tower.merger.norm.bias", &.{D});
        const merger_fc1_w = try store.get("model.vision_tower.merger.linear_fc1.weight", &.{ merge_dim, merge_dim });
        const merger_fc1_b = try store.get("model.vision_tower.merger.linear_fc1.bias", &.{merge_dim});
        const merger_fc2_w = try store.get("model.vision_tower.merger.linear_fc2.weight", &.{ cfg.out_hidden_size, merge_dim });
        const merger_fc2_b = try store.get("model.vision_tower.merger.linear_fc2.bias", &.{cfg.out_hidden_size});

        const blocks = try gpa.alloc(BlockWeights, cfg.depth);
        errdefer gpa.free(blocks);
        for (blocks, 0..) |*bw, l| {
            const pfx = try std.fmt.allocPrint(sa, "model.vision_tower.blocks.{d}", .{l});
            bw.* = .{
                .norm1_w = try store.get(try std.fmt.allocPrint(sa, "{s}.norm1.weight", .{pfx}), &.{D}),
                .norm1_b = try store.get(try std.fmt.allocPrint(sa, "{s}.norm1.bias", .{pfx}), &.{D}),
                .norm2_w = try store.get(try std.fmt.allocPrint(sa, "{s}.norm2.weight", .{pfx}), &.{D}),
                .norm2_b = try store.get(try std.fmt.allocPrint(sa, "{s}.norm2.bias", .{pfx}), &.{D}),
                .qkv_w = try store.get(try std.fmt.allocPrint(sa, "{s}.attn.qkv.weight", .{pfx}), &.{ 3 * D, D }),
                .qkv_b = try store.get(try std.fmt.allocPrint(sa, "{s}.attn.qkv.bias", .{pfx}), &.{3 * D}),
                .proj_w = try store.get(try std.fmt.allocPrint(sa, "{s}.attn.proj.weight", .{pfx}), &.{ D, D }),
                .proj_b = try store.get(try std.fmt.allocPrint(sa, "{s}.attn.proj.bias", .{pfx}), &.{D}),
                .fc1_w = try store.get(try std.fmt.allocPrint(sa, "{s}.mlp.linear_fc1.weight", .{pfx}), &.{ M, D }),
                .fc1_b = try store.get(try std.fmt.allocPrint(sa, "{s}.mlp.linear_fc1.bias", .{pfx}), &.{M}),
                .fc2_w = try store.get(try std.fmt.allocPrint(sa, "{s}.mlp.linear_fc2.weight", .{pfx}), &.{ D, M }),
                .fc2_b = try store.get(try std.fmt.allocPrint(sa, "{s}.mlp.linear_fc2.bias", .{pfx}), &.{D}),
            };
        }

        // Exact still-image temporal folding: [D, 3, 2, 16, 16] -> [D, 3, 16, 16] F16 (16-byte aligned).
        const still_elems = @as(usize, D) * still_cols;
        const still_words = ((still_elems + 7) / 8) * 4;
        const still_buf = try ctx.alloc(still_words);
        errdefer still_buf.deinit();
        const dst_f16 = still_buf.structs(f16);
        const plane = @as(usize, cfg.patch_size) * cfg.patch_size;
        for (0..D) |o| {
            for (0..cfg.in_channels) |c| {
                for (0..plane) |s| {
                    const idx0 = (o * cfg.in_channels + c) * (2 * plane) + s;
                    const idx1 = idx0 + plane;
                    const sum = raw_patch_w.scalar(idx0) + raw_patch_w.scalar(idx1);
                    dst_f16[(o * cfg.in_channels + c) * plane + s] = @floatCast(sum);
                }
            }
        }
        const still_shape = try gpa.alloc(usize, 2);
        errdefer gpa.free(still_shape);
        still_shape[0] = D;
        still_shape[1] = still_cols;
        const still_weight: weights.Weight = .{
            .buffer = still_buf,
            .tensor = .{
                .dtype = .f16,
                .shape = still_shape,
                .offset = 0,
                .len = still_elems * 2,
            },
            .quant = null,
        };

        const gpu_scratch = try gpa.create(Scratch);
        gpu_scratch.* = .{};

        return .{
            .gpa = gpa,
            .ctx = ctx,
            .cfg = cfg,
            .scratch = gpu_scratch,
            .patch_w_still = still_weight,
            .patch_w_still_buf = still_buf,
            .patch_w_still_shape = still_shape,
            .patch_b = patch_b,
            .pos_embed = pos_embed,
            .blocks = blocks,
            .merger_norm_w = merger_norm_w,
            .merger_norm_b = merger_norm_b,
            .merger_fc1_w = merger_fc1_w,
            .merger_fc1_b = merger_fc1_b,
            .merger_fc2_w = merger_fc2_w,
            .merger_fc2_b = merger_fc2_b,
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.scratch.deinit(self.gpa);
        self.gpa.destroy(self.scratch);
        self.patch_w_still_buf.deinit();
        self.gpa.free(self.patch_w_still_shape);
        self.gpa.free(self.blocks);
    }

    fn align8(n: usize) usize {
        return ((n + 7) / 8) * 8;
    }

    fn packWeightMatrix(self: *const VisionEncoder, w: weights.Weight, dst: metal.Buffer, dst_half_off: u32) !u32 {
        const elems = w.tensor.shape[0] * w.tensor.shape[1];
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .y = dst_half_off,
            .rows = @intCast(elems),
            .dtype = @backingInt(w.tensor.dtype),
        };
        try gpu.dispatch(self.ctx, "mk_q4vis_bf16_to_f16", &.{ w.buffer, dst }, &p, elems, 256);
        return @intCast(align8(elems));
    }

    fn ensurePackedWeights(self: *const VisionEncoder) !metal.Buffer {
        if (self.scratch.packed_w_buf) |b| return b;
        const D = self.cfg.hidden_size;
        const M = self.cfg.intermediate_size;
        const merge_dim = self.cfg.mergeDim();
        const per_blk = align8(@as(usize, 3 * D) * D) + align8(@as(usize, D) * D) +
            align8(@as(usize, M) * D) + align8(@as(usize, D) * M);
        const total_halves = self.blocks.len * per_blk +
            align8(@as(usize, merge_dim) * merge_dim) +
            align8(@as(usize, self.cfg.out_hidden_size) * merge_dim);
        const buf = try self.ctx.alloc((total_halves + 1) / 2);
        errdefer buf.deinit();

        const pb = try self.gpa.alloc(PackedBlockOffs, self.blocks.len);
        errdefer self.gpa.free(pb);

        var cur: u32 = 0;
        for (self.blocks, pb) |bw, *dst_blk| {
            dst_blk.qkv = cur;
            cur += try self.packWeightMatrix(bw.qkv_w, buf, cur);
            dst_blk.proj = cur;
            cur += try self.packWeightMatrix(bw.proj_w, buf, cur);
            dst_blk.fc1 = cur;
            cur += try self.packWeightMatrix(bw.fc1_w, buf, cur);
            dst_blk.fc2 = cur;
            cur += try self.packWeightMatrix(bw.fc2_w, buf, cur);
        }
        self.scratch.merger_fc1_off = cur;
        cur += try self.packWeightMatrix(self.merger_fc1_w, buf, cur);
        self.scratch.merger_fc2_off = cur;
        cur += try self.packWeightMatrix(self.merger_fc2_w, buf, cur);

        self.scratch.packed_blocks = pb;
        self.scratch.packed_w_buf = buf;
        return buf;
    }

    fn dispatchLinearHalf64x128(
        self: *const VisionEncoder,
        x_buf: metal.Buffer,
        x_off: u32,
        w_buf: metal.Buffer,
        w_half_off: u32,
        bias_opt: ?weights.Weight,
        y_buf: metal.Buffer,
        y_off: u32,
        rows: u32,
        m: u32,
        n: u32,
        x_is_f32: bool,
        act_a: u32,
        out_f32: bool,
        round_out: bool,
    ) !void {
        const b_w = bias_opt orelse self.patch_b;
        var p: gpu.Params = .{
            .w = w_half_off,
            .b = if (bias_opt) |bw| bw.tensor.offset else 0,
            .x = x_off,
            .xs = n,
            .y = y_off,
            .ys = m,
            .rows = rows,
            .n = n,
            .m = m,
            .bdtype = if (bias_opt) |bw| @backingInt(bw.tensor.dtype) else 0,
            .kind = if (out_f32) 1 else 0,
            .flags = (if (bias_opt != null) gpu.flag_has_weight else 0) |
                (if (round_out) gpu.flag_round_out else 0) |
                (if (x_is_f32) @as(u32, 64) else 0),
            .act_a = act_a,
        };
        const tgs: usize = ((@as(usize, m) + 127) / 128) * ((@as(usize, rows) + 63) / 64);
        try gpu.dispatch(self.ctx, "mk_q4vis_linear_f16_64x128", &.{ x_buf, w_buf, b_w.buffer, y_buf }, &p, tgs * 256, 256);
    }

    fn dispatchLayerNormHalfOut(
        self: *const VisionEncoder,
        x_buf: metal.Buffer,
        x_off: u32,
        w: weights.Weight,
        b: weights.Weight,
        y_buf: metal.Buffer,
        y_half_off: u32,
        rows: u32,
        dim: u32,
    ) !void {
        var p: gpu.Params = .{
            .w = w.tensor.offset,
            .b = b.tensor.offset,
            .x = x_off,
            .xs = dim,
            .y = y_half_off,
            .ys = dim,
            .rows = rows,
            .n = dim,
            .dtype = @backingInt(w.tensor.dtype),
            .bdtype = @backingInt(b.tensor.dtype),
            .kind = 1,
            .eps = self.cfg.layer_norm_eps,
        };
        if (dim == 1152 and x_off % 4 == 0 and y_half_off % 8 == 0) {
            try gpu.dispatch(self.ctx, "mk_q4vis_layernorm_1152", &.{ x_buf, w.buffer, b.buffer, y_buf }, &p, @as(usize, rows) * 288, 288);
        } else {
            return error.UnsupportedVisionConfig;
        }
    }

    fn fillRopeTable(dst: []f32, gh: u32, gw: u32, hd: u32, theta: f32) void {
        const axis_pairs = hd / 4;
        const spatial_dim: f64 = @floatFromInt(hd / 2);
        const theta_f: f64 = @floatCast(theta);
        for (0..axis_pairs) |k| {
            const inv_freq = 1.0 / std.math.pow(f64, theta_f, @as(f64, @floatFromInt(2 * k)) / spatial_dim);
            for (0..gh) |py| {
                const angle = @as(f64, @floatFromInt(py)) * inv_freq;
                const off = (py * axis_pairs + k) * 2;
                dst[off + 0] = @floatCast(@cos(angle));
                dst[off + 1] = @floatCast(@sin(angle));
            }
            for (0..gw) |px| {
                const angle = @as(f64, @floatFromInt(px)) * inv_freq;
                const off = ((@as(usize, gh) + px) * axis_pairs + k) * 2;
                dst[off + 0] = @floatCast(@cos(angle));
                dst[off + 1] = @floatCast(@sin(angle));
            }
        }
    }

    fn align4Words(n: usize) usize {
        return ((n + 3) / 4) * 4;
    }

    fn scratchLayout(self: *const VisionEncoder, dims: TargetDims) struct {
        h_off: u32,
        norm_off: u32,
        work_off: u32,
        total_words: usize,
        n_patches: u32,
    } {
        const c = self.cfg;
        const D = c.hidden_size;
        const M = c.intermediate_size;
        const P = c.patchStillPixels();
        const n_patches = dims.grid_h * dims.grid_w;
        const n_vis = dims.visual_tokens;
        const merge_dim = c.mergeDim();

        const seq_d_f32 = align4Words(@as(usize, n_patches) * D);
        const seq_d_h = align4Words((@as(usize, n_patches) * D + 1) / 2);
        const h_off: usize = 0;
        const norm_off: usize = seq_d_f32;
        const work_off: usize = seq_d_f32 + seq_d_h;

        const patches_w = align4Words((@as(usize, n_patches) * P + 1) / 2);
        const patch_words = patches_w + seq_d_h;
        // Wave V2: qkv (3*seq_d_h) + q_hm/k_hm/v_hm (3*seq_d_h) in half; att [seq_d_h] overlaps qkv at work_off.
        const attn_words = 6 * seq_d_h;
        const mlp_words = align4Words((@as(usize, n_patches) * M + 1) / 2);
        const merger_words = align4Words((@as(usize, n_vis) * merge_dim + 1) / 2);
        const work_words = @max(@max(patch_words, attn_words), @max(mlp_words, merger_words));
        return .{
            .h_off = @intCast(h_off),
            .norm_off = @intCast(norm_off),
            .work_off = @intCast(work_off),
            .total_words = work_off + work_words,
            .n_patches = n_patches,
        };
    }

    fn encodeFromScratch(self: *const VisionEncoder, dims: TargetDims, scratch_buf: metal.Buffer, sync: bool) !EncodedImage {
        const packed_w_buf = try self.ensurePackedWeights();
        const pb_offs = self.scratch.packed_blocks.?;

        const c = self.cfg;
        const D = c.hidden_size;
        const M = c.intermediate_size;
        const P = c.patchStillPixels();
        const gh = dims.grid_h;
        const gw = dims.grid_w;
        const n_vis = dims.visual_tokens;
        const merge_dim = c.mergeDim();
        const lay = self.scratchLayout(dims);
        const S = lay.n_patches;
        const seq_d_h: u32 = @intCast(align4Words((@as(usize, S) * D + 1) / 2));

        const patches_off = lay.work_off;
        const patch_proj_off = lay.work_off + @as(u32, @intCast(align4Words((@as(usize, S) * P + 1) / 2)));
        const qkv_off = lay.work_off;
        const q_hm_off = (lay.work_off + 3 * seq_d_h) * 2;
        const k_hm_off = q_hm_off + 2 * seq_d_h;
        const v_hm_off = q_hm_off + 4 * seq_d_h;
        const att_off = lay.work_off * 2;
        const mlp_off = lay.work_off;
        const merger_mid_off = lay.work_off;

        const hd = c.headDim();
        const rope_words = (@as(usize, gh) + gw) * (hd / 4) * 2;
        const rope_buf = try self.scratch.ensureRope(self.ctx, rope_words);
        if (self.scratch.pending_gpu) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        }
        fillRopeTable(rope_buf.floats()[0..rope_words], gh, gw, hd, c.rope_theta);

        const out_buf = try self.ctx.alloc(@as(usize, n_vis) * c.out_hidden_size);
        errdefer out_buf.deinit();

        // 1. Folded still patch Conv3d: half patches [S, 768] -> half patch_proj [S, 1152]
        try self.dispatchLinearHalf64x128(scratch_buf, patches_off * 2, self.patch_w_still.buffer, 0, null, scratch_buf, patch_proj_off * 2, S, D, P, false, 0, false, false);

        // 2. Add patch bias + bilinear align_corners=True 48x48 pos_embed -> float h_off
        {
            var p: gpu.Params = .{
                .w = self.pos_embed.tensor.offset,
                .b = self.patch_b.tensor.offset,
                .x = patch_proj_off * 2,
                .xs = D,
                .y = lay.h_off,
                .ys = D,
                .rows = S,
                .n = D,
                .heads = gh,
                .kv_heads = gw,
                .m = c.posGridSide(),
                .dim = c.spatial_merge_size,
                .dtype = @backingInt(self.pos_embed.tensor.dtype),
                .bdtype = @backingInt(self.patch_b.tensor.dtype),
                .kind = 1,
                .flags = gpu.flag_has_weight,
            };
            try gpu.dispatch(
                self.ctx,
                "mk_q4vis_add_bias_pos",
                &.{ scratch_buf, self.pos_embed.buffer, self.patch_b.buffer, scratch_buf },
                &p,
                @as(usize, S) * D,
                256,
            );
        }

        // 3. 27 ViT transformer blocks (FP32 residual stream + half weights/activations)
        const att_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const use_flash72 = (hd == 72 and S % 1 == 0);
        for (self.blocks, pb_offs) |bw, pb| {
            try self.dispatchLayerNormHalfOut(scratch_buf, lay.h_off, bw.norm1_w, bw.norm1_b, scratch_buf, lay.norm_off * 2, S, D);
            try self.dispatchLinearHalf64x128(scratch_buf, lay.norm_off * 2, packed_w_buf, pb.qkv, bw.qkv_b, scratch_buf, qkv_off * 2, S, 3 * D, D, false, 0, false, false);

            {
                var rp: gpu.Params = .{
                    .rows = S,
                    .x = qkv_off * 2,
                    .xs = 3 * D,
                    .y = q_hm_off,
                    .z = k_hm_off,
                    .pos = v_hm_off,
                    .heads = c.num_heads,
                    .dim = hd,
                    .window = gh,
                    .capacity = gw,
                    .taps = c.spatial_merge_size,
                    .kind = 0,
                    .flags = 64 | 128,
                };
                try gpu.dispatch(
                    self.ctx,
                    "mk_q4vis_rope_split_qkv",
                    &.{ scratch_buf, scratch_buf, scratch_buf, scratch_buf, rope_buf },
                    &rp,
                    @as(usize, S) * c.num_heads * (hd / 2),
                    256,
                );
            }

            {
                var ap: gpu.Params = .{
                    .rows = S,
                    .x = q_hm_off,
                    .y = k_hm_off,
                    .z = v_hm_off,
                    .pos = att_off,
                    .window = D,
                    .heads = c.num_heads,
                    .dim = hd,
                    .scale = att_scale,
                };
                if (use_flash72) {
                    const q_blocks: usize = (S + 31) / 32;
                    try gpu.dispatch(self.ctx, "mk_q4vis_attention_flash72_h32", &.{ scratch_buf, scratch_buf, scratch_buf, scratch_buf }, &ap, q_blocks * c.num_heads * 128, 128);
                } else {
                    try gpu.dispatch(self.ctx, "mk_q4vis_attention_ref", &.{ scratch_buf, scratch_buf, scratch_buf, scratch_buf }, &ap, @as(usize, S) * c.num_heads * 32, 128);
                }
            }

            // proj (reads half att_off -> adds directly to float h_off)
            try self.dispatchLinearHalf64x128(scratch_buf, att_off, packed_w_buf, pb.proj, bw.proj_b, scratch_buf, lay.h_off, S, D, D, false, 7, true, false);

            try self.dispatchLayerNormHalfOut(scratch_buf, lay.h_off, bw.norm2_w, bw.norm2_b, scratch_buf, lay.norm_off * 2, S, D);
            try self.dispatchLinearHalf64x128(scratch_buf, lay.norm_off * 2, packed_w_buf, pb.fc1, bw.fc1_b, scratch_buf, mlp_off * 2, S, M, D, false, 6, false, false);
            try self.dispatchLinearHalf64x128(scratch_buf, mlp_off * 2, packed_w_buf, pb.fc2, bw.fc2_b, scratch_buf, lay.h_off, S, D, M, false, 7, true, false);
        }

        // 4. PatchMerger (use_postshuffle_norm=False): norm on [S, 1152] -> half, [n_vis, 4608] -> GELU half -> 2048 float
        try self.dispatchLayerNormHalfOut(scratch_buf, lay.h_off, self.merger_norm_w, self.merger_norm_b, scratch_buf, lay.norm_off * 2, S, D);
        try self.dispatchLinearHalf64x128(scratch_buf, lay.norm_off * 2, packed_w_buf, self.scratch.merger_fc1_off, self.merger_fc1_b, scratch_buf, merger_mid_off * 2, n_vis, merge_dim, merge_dim, false, 4, false, false);
        try self.dispatchLinearHalf64x128(scratch_buf, merger_mid_off * 2, packed_w_buf, self.scratch.merger_fc2_off, self.merger_fc2_b, out_buf, 0, n_vis, c.out_hidden_size, merge_dim, false, 0, true, true);
        if (sync) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        } else {
            self.scratch.pending_gpu = true;
        }

        return .{
            .buffer = out_buf,
            .tokens = n_vis,
            .llm_grid_h = dims.llm_grid_h,
            .llm_grid_w = dims.llm_grid_w,
            .width = c.out_hidden_size,
        };
    }

    fn preprocessPixelsGpu(
        self: *const VisionEncoder,
        pixels: []const u8,
        w: u32,
        h: u32,
        channels: u32,
        dims: TargetDims,
        scratch_buf: metal.Buffer,
        work_off: u32,
    ) !void {
        if (channels != 3 and channels != 4) return error.InvalidImageSize;
        if (pixels.len != @as(usize, w) * h * channels) return error.InvalidImageSize;
        if (self.scratch.pending_gpu) {
            try self.ctx.finish();
            self.scratch.pending_gpu = false;
        }
        const img_words = @max(@as(usize, 1), (pixels.len + 3) / 4);
        const img_buf = try self.scratch.ensureImg(self.ctx, img_words);
        @memcpy(img_buf.structs(u8)[0..pixels.len], pixels);

        if (dims.resized_w == w and dims.resized_h == h) {
            var p: gpu.Params = .{
                .n = w,
                .m = h,
                .dim = channels,
                .x = self.cfg.patch_size,
                .window = self.cfg.spatial_merge_size,
                .heads = dims.llm_grid_w,
                .y = work_off * 2,
            };
            try gpu.dispatch(self.ctx, "mk_q4vis_patchify_u8_h", &.{ img_buf, scratch_buf }, &p, @as(usize, w) * h, 256);
        } else {
            const tmp_words = @as(usize, h) * dims.resized_w * 4;
            const tmp_buf = try self.scratch.ensureTmp(self.ctx, tmp_words);
            var ph: gpu.Params = .{
                .n = w,
                .m = h,
                .dim = channels,
                .xs = dims.resized_w,
            };
            try gpu.dispatch(self.ctx, "mk_q4vis_bicubic_h", &.{ img_buf, tmp_buf }, &ph, @as(usize, dims.resized_w) * h, 256);

            var pv: gpu.Params = .{
                .n = dims.resized_w,
                .m = h,
                .rows = dims.resized_h,
                .x = self.cfg.patch_size,
                .window = self.cfg.spatial_merge_size,
                .heads = dims.llm_grid_w,
                .y = work_off * 2,
            };
            try gpu.dispatch(self.ctx, "mk_q4vis_bicubic_v_patchify_h", &.{ tmp_buf, scratch_buf }, &pv, @as(usize, dims.resized_w) * dims.resized_h, 256);
        }
    }

    fn encodePixelsSync(self: *const VisionEncoder, pixels: []const u8, w: u32, h: u32, channels: u32, max_image_tokens: u32, sync: bool) !EncodedImage {
        const dims = smartResize(w, h, self.cfg, max_image_tokens);
        const lay = self.scratchLayout(dims);
        const scratch_buf = try self.scratch.ensureBuf(self.ctx, lay.total_words);
        try self.preprocessPixelsGpu(pixels, w, h, channels, dims, scratch_buf, lay.work_off);
        return self.encodeFromScratch(dims, scratch_buf, sync);
    }

    pub fn encodePixels(self: *const VisionEncoder, a: Allocator, pixels: []const u8, w: u32, h: u32, channels: u32, max_image_tokens: u32) !EncodedImage {
        _ = a;
        return self.encodePixelsSync(pixels, w, h, channels, max_image_tokens, true);
    }

    fn encodeBytesSync(self: *const VisionEncoder, bytes: []const u8, max_image_tokens: u32, sync: bool) !EncodedImage {
        const img = try iv.decodeImageBytes(bytes);
        defer img.deinit();
        return self.encodePixelsSync(img.slice(), img.width, img.height, img.channels, max_image_tokens, sync);
    }

    pub fn encodeBytes(self: *const VisionEncoder, a: Allocator, bytes: []const u8, max_image_tokens: u32) !EncodedImage {
        _ = a;
        return self.encodeBytesSync(bytes, max_image_tokens, true);
    }

    fn encodeFileSync(self: *const VisionEncoder, a: Allocator, path: []const u8, max_image_tokens: u32, sync: bool) !EncodedImage {
        const img = try iv.decodeImageFile(a, path);
        defer img.deinit();
        return self.encodePixelsSync(img.slice(), img.width, img.height, img.channels, max_image_tokens, sync);
    }

    pub fn encodeFile(self: *const VisionEncoder, a: Allocator, path: []const u8, max_image_tokens: u32) !EncodedImage {
        return self.encodeFileSync(a, path, max_image_tokens, true);
    }

    fn encodeInputSync(self: *const VisionEncoder, a: Allocator, input: iv.ImageInput, max_image_tokens: u32, sync: bool) !EncodedImage {
        return switch (input) {
            .source => |s| self.encodeFileSync(a, s, max_image_tokens, sync),
            .bytes => |b| self.encodeBytesSync(b, max_image_tokens, sync),
        };
    }

    pub fn encodeInput(self: *const VisionEncoder, a: Allocator, input: iv.ImageInput, max_image_tokens: u32) !EncodedImage {
        return self.encodeInputSync(a, input, max_image_tokens, true);
    }

    pub fn encodeInputs(self: *const VisionEncoder, a: Allocator, inputs: []const iv.ImageInput, max_image_tokens: u32) !EncodedBatch {
        if (inputs.len == 0) return error.NoImages;
        const counts = try self.gpa.alloc(u32, inputs.len);
        errdefer self.gpa.free(counts);
        const grids = try self.gpa.alloc([2]u32, inputs.len);
        errdefer self.gpa.free(grids);

        if (inputs.len == 1) {
            const e = try self.encodeInputSync(a, inputs[0], max_image_tokens, false);
            counts[0] = e.tokens;
            grids[0] = .{ e.llm_grid_h, e.llm_grid_w };
            return .{ .buffer = e.buffer, .counts = counts, .grids = grids, .total_tokens = e.tokens, .width = e.width };
        }

        const encoded = try a.alloc(EncodedImage, inputs.len);
        var built: usize = 0;
        errdefer for (encoded[0..built]) |e| e.deinit();
        defer for (encoded[0..built]) |e| e.deinit();

        var total: u32 = 0;
        for (inputs, 0..) |inp, i| {
            encoded[i] = try self.encodeInputSync(a, inp, max_image_tokens, true);
            built += 1;
            counts[i] = encoded[i].tokens;
            grids[i] = .{ encoded[i].llm_grid_h, encoded[i].llm_grid_w };
            total += encoded[i].tokens;
        }
        const W = self.cfg.out_hidden_size;
        const buf = try self.ctx.alloc(@as(usize, total) * W);
        errdefer buf.deinit();
        const dst = buf.floats();
        var row: usize = 0;
        for (encoded) |e| {
            const words = @as(usize, e.tokens) * W;
            @memcpy(dst[row * W ..][0..words], e.buffer.floats()[0..words]);
            row += e.tokens;
        }
        return .{ .buffer = buf, .counts = counts, .grids = grids, .total_tokens = total, .width = W };
    }
};

// ---- Unit tests -------------------------------------------------------------

test "parseConfig and smartResize match Qwen4 vision config geometry" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg_json =
        \\{
        \\  "image_token_id": 248056,
        \\  "vision_config": {
        \\    "model_type": "qwen4_moe_vision",
        \\    "depth": 27,
        \\    "hidden_size": 1152,
        \\    "intermediate_size": 4304,
        \\    "num_heads": 16,
        \\    "patch_size": 16,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "out_hidden_size": 2048,
        \\    "num_position_embeddings": 2304,
        \\    "rms_norm_eps": 1e-6
        \\  }
        \\}
    ;
    const cfg = try parseConfig(a, cfg_json);
    try std.testing.expectEqual(@as(u32, 248056), cfg.image_token_id);
    try std.testing.expectEqual(@as(u32, 72), cfg.headDim());
    try std.testing.expectEqual(@as(u32, 48), cfg.posGridSide());
    try std.testing.expectEqual(@as(u32, 768), cfg.patchStillPixels());

    const d512 = smartResize(512, 512, cfg, 1024);
    try std.testing.expectEqual(@as(u32, 512), d512.resized_w);
    try std.testing.expectEqual(@as(u32, 512), d512.resized_h);
    try std.testing.expectEqual(@as(u32, 32), d512.grid_h);
    try std.testing.expectEqual(@as(u32, 32), d512.grid_w);
    try std.testing.expectEqual(@as(u32, 256), d512.visual_tokens);

    const d1080 = smartResize(1920, 1080, cfg, 1024);
    try std.testing.expectEqual(@as(u32, 1344), d1080.resized_w);
    try std.testing.expectEqual(@as(u32, 768), d1080.resized_h);
    try std.testing.expectEqual(@as(u32, 24), d1080.llm_grid_h);
    try std.testing.expectEqual(@as(u32, 42), d1080.llm_grid_w);
    try std.testing.expectEqual(@as(u32, 1008), d1080.visual_tokens);
}

test "Qwen4 vision kernels match CPU reference (add_bias_pos, ln1152, rope_split, flash72)" {
    const ctx = gpu.openForModel("qwen4_moe") catch |err| switch (err) {
        error.MetalFailure => return error.SkipZigTest,
    };
    defer ctx.deinit();

    // Test 1: mk_q4vis_attention_flash72 vs mk_q4vis_attention_ref on S=65 (non-tile multiple!), H=4, D=72.
    const S: u32 = 65;
    const H: u32 = 4;
    const hd: u32 = 72;
    const D: u32 = H * hd;
    const qkv_words: usize = @as(usize, H) * S * hd;
    const buf = try ctx.alloc(4 * qkv_words);
    defer buf.deinit();
    const ref_buf = try ctx.alloc(@as(usize, S) * D);
    defer ref_buf.deinit();

    const f = buf.floats();
    var state: u64 = 0x123456789abcdef0;
    for (0..3 * qkv_words) |i| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const r = @as(f32, @floatFromInt(@as(u32, @truncate(state >> 40)))) / 16777216.0 - 0.5;
        f[i] = r * 1.5;
    }

    var p_flash: gpu.Params = .{
        .rows = S,
        .x = 0,
        .y = @intCast(qkv_words),
        .z = @intCast(2 * qkv_words),
        .pos = @intCast(3 * qkv_words),
        .window = D,
        .heads = H,
        .dim = hd,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
    };
    try gpu.dispatch(ctx, "mk_q4vis_attention_flash72", &.{ buf, buf, buf, buf }, &p_flash, ((S + 31) / 32) * H * 128, 128);

    var p_ref = p_flash;
    p_ref.pos = 0;
    try gpu.dispatch(ctx, "mk_q4vis_attention_ref", &.{ buf, buf, buf, ref_buf }, &p_ref, @as(usize, S) * H * 32, 128);
    try ctx.finish();

    const got = buf.floats()[3 * qkv_words ..][0 .. @as(usize, S) * D];
    const exp = ref_buf.floats()[0 .. @as(usize, S) * D];
    var max_err: f32 = 0;
    for (got, exp) |gv, ev| max_err = @max(max_err, @abs(gv - ev));
    try std.testing.expect(max_err < 2.5e-3);

    // Test 2: mk_q4vis_layernorm_1152 vs CPU reference on rows=5, dim=1152.
    const ln_rows: u32 = 5;
    const ln_dim: u32 = 1152;
    const x_ln = try ctx.alloc(ln_rows * ln_dim);
    defer x_ln.deinit();
    const w_ln = try ctx.alloc(ln_dim);
    defer w_ln.deinit();
    const b_ln = try ctx.alloc(ln_dim);
    defer b_ln.deinit();
    const y_ln = try ctx.alloc(ln_rows * ln_dim);
    defer y_ln.deinit();

    for (0..ln_rows * ln_dim) |i| x_ln.floats()[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 2.0 + 0.5;
    for (0..ln_dim) |i| {
        w_ln.floats()[i] = 0.8 + 0.3 * @cos(@as(f32, @floatFromInt(i)) * 0.07);
        b_ln.floats()[i] = 0.1 * @sin(@as(f32, @floatFromInt(i)) * 0.05);
    }
    var p_ln: gpu.Params = .{
        .rows = ln_rows,
        .n = ln_dim,
        .xs = ln_dim,
        .ys = ln_dim,
        .dtype = 0,
        .bdtype = 0,
        .eps = 1e-6,
    };
    try gpu.dispatch(ctx, "mk_q4vis_layernorm_1152", &.{ x_ln, w_ln, b_ln, y_ln }, &p_ln, @as(usize, ln_rows) * 288, 288);
    try ctx.finish();

    for (0..ln_rows) |r| {
        const xr = x_ln.floats()[r * ln_dim ..][0..ln_dim];
        const yr = y_ln.floats()[r * ln_dim ..][0..ln_dim];
        var sum: f64 = 0;
        for (xr) |v| sum += v;
        const mean = sum / @as(f64, ln_dim);
        var vs: f64 = 0;
        for (xr) |v| {
            const d = @as(f64, v) - mean;
            vs += d * d;
        }
        const inv = 1.0 / @sqrt(vs / @as(f64, ln_dim) + 1e-6);
        for (0..ln_dim) |c| {
            const expected: f32 = @floatCast((@as(f64, xr[c]) - mean) * inv * @as(f64, w_ln.floats()[c]) + @as(f64, b_ln.floats()[c]));
            try std.testing.expect(@abs(yr[c] - expected) < 1e-4);
        }
    }

    // Test 3: mk_q4vis_linear_f16_64x64 with hardware transpose=true on tail shapes (R=65, M=72, N=48).
    const R: u32 = 65;
    const M: u32 = 72;
    const N: u32 = 48;
    const xg = try ctx.alloc((@as(usize, R) * N + 1) / 2);
    defer xg.deinit();
    const wg = try ctx.alloc((@as(usize, M) * N + 1) / 2);
    defer wg.deinit();
    const bg = try ctx.alloc(M);
    defer bg.deinit();
    const yh = try ctx.alloc((@as(usize, R) * M + 1) / 2);
    defer yh.deinit();
    const yf = try ctx.alloc(@as(usize, R) * M);
    defer yf.deinit();

    const x_arr = xg.structs(f16);
    const w_arr = wg.structs(f16);
    for (0..@as(usize, R) * N) |i| x_arr[i] = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.5);
    for (0..@as(usize, M) * N) |i| w_arr[i] = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.5);
    for (0..M) |i| bg.floats()[i] = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.25;
    for (0..@as(usize, R) * M) |i| yf.floats()[i] = @cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.5;

    const tgs = ((@as(usize, M) + 63) / 64) * ((@as(usize, R) + 63) / 64);
    var p_gemm_h: gpu.Params = .{
        .rows = R,
        .m = M,
        .n = N,
        .xs = N,
        .ys = M,
        .bdtype = 0,
        .kind = 0,
        .flags = gpu.flag_has_weight,
    };
    try gpu.dispatch(ctx, "mk_q4vis_linear_f16_64x64", &.{ xg, wg, bg, yh }, &p_gemm_h, tgs * 256, 256);

    var p_gemm_f = p_gemm_h;
    p_gemm_f.kind = 1;
    p_gemm_f.act_a = 7;
    try gpu.dispatch(ctx, "mk_q4vis_linear_f16_64x64", &.{ xg, wg, bg, yf }, &p_gemm_f, tgs * 256, 256);
    try ctx.finish();

    const got_h = yh.structs(f16);
    const got_f = yf.floats();
    for (0..R) |r| {
        for (0..M) |m| {
            var acc: f64 = bg.floats()[m];
            for (0..N) |k| {
                acc += @as(f64, @floatCast(x_arr[r * N + k])) * @as(f64, @floatCast(w_arr[m * N + k]));
            }
            const eh: f32 = @floatCast(acc);
            try std.testing.expect(@abs(@as(f32, @floatCast(got_h[r * M + m])) - eh) < 1e-2);
            const init_res = @cos(@as(f32, @floatFromInt(r * M + m)) * 0.07) * 0.5;
            try std.testing.expect(@abs(got_f[r * M + m] - (init_res + eh)) < 1e-2);
        }
    }

    // Test 4: mk_q4vis_attention_flash72_h (register softmax BQ=64 BK=32) vs ref on S=65 and S=130.
    for ([_]u32{ 65, 130 }) |ts| {
        const th: u32 = 4;
        const thd: u32 = 72;
        const tD: u32 = th * thd;
        const qw: usize = @as(usize, th) * ts * thd;
        const f_buf = try ctx.alloc(3 * qw);
        defer f_buf.deinit();
        const f_ref = try ctx.alloc(@as(usize, ts) * tD);
        defer f_ref.deinit();
        const h_buf = try ctx.alloc((3 * qw + 1) / 2);
        defer h_buf.deinit();
        const h_out = try ctx.alloc((@as(usize, ts) * tD + 1) / 2);
        defer h_out.deinit();

        const ff = f_buf.floats();
        const hf = h_buf.structs(f16);
        var rng: u64 = @as(u64, 0xfeedfacecafebeef) +% ts;
        for (0..3 * qw) |i| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            const val = (@as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) / 16777216.0 - 0.5) * 1.4;
            hf[i] = @floatCast(val);
            ff[i] = @floatCast(hf[i]);
        }

        var pr: gpu.Params = .{
            .rows = ts,
            .x = 0,
            .y = @intCast(qw),
            .z = @intCast(2 * qw),
            .pos = 0,
            .window = tD,
            .heads = th,
            .dim = thd,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(thd))),
        };
        try gpu.dispatch(ctx, "mk_q4vis_attention_ref", &.{ f_buf, f_buf, f_buf, f_ref }, &pr, @as(usize, ts) * th * 32, 128);
        const qb: usize = (ts + 63) / 64;
        try gpu.dispatch(ctx, "mk_q4vis_attention_flash72_h", &.{ h_buf, h_buf, h_buf, h_out }, &pr, qb * th * 256, 256);
        try ctx.finish();

        const h_got = h_out.structs(f16);
        const r_exp = f_ref.floats();
        var ferr: f32 = 0;
        for (0..@as(usize, ts) * tD) |i| ferr = @max(ferr, @abs(@as(f32, @floatCast(h_got[i])) - r_exp[i]));
        try std.testing.expect(ferr < 3e-3);

        const qb32: usize = (ts + 31) / 32;
        try gpu.dispatch(ctx, "mk_q4vis_attention_flash72_h32", &.{ h_buf, h_buf, h_buf, h_out }, &pr, qb32 * th * 128, 128);
        try ctx.finish();
        var ferr32: f32 = 0;
        for (0..@as(usize, ts) * tD) |i| ferr32 = @max(ferr32, @abs(@as(f32, @floatCast(h_got[i])) - r_exp[i]));
        if (ferr32 >= 5e-3) std.debug.print("flash72_h32 ts={d} ferr32={d:.6}\n", .{ ts, ferr32 });
        try std.testing.expect(ferr32 < 5e-3);
    }

    // Test 5: mk_q4vis_linear_f16_64x128 on tail shapes (R=65, M=136, N=48).
    {
        const R2: u32 = 65;
        const M2: u32 = 136;
        const N2: u32 = 48;
        const xg2 = try ctx.alloc((@as(usize, R2) * N2 + 1) / 2);
        defer xg2.deinit();
        const wg2 = try ctx.alloc((@as(usize, M2) * N2 + 1) / 2);
        defer wg2.deinit();
        const bg2 = try ctx.alloc(M2);
        defer bg2.deinit();
        const yh2 = try ctx.alloc((@as(usize, R2) * M2 + 1) / 2);
        defer yh2.deinit();

        const x_a2 = xg2.structs(f16);
        const w_a2 = wg2.structs(f16);
        for (0..@as(usize, R2) * N2) |i| x_a2[i] = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.029) * 0.4);
        for (0..@as(usize, M2) * N2) |i| w_a2[i] = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.4);
        for (0..M2) |i| bg2.floats()[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.2;

        const tgs2 = ((@as(usize, M2) + 127) / 128) * ((@as(usize, R2) + 63) / 64);
        var p128: gpu.Params = .{
            .rows = R2,
            .m = M2,
            .n = N2,
            .xs = N2,
            .ys = M2,
            .bdtype = 0,
            .kind = 0,
            .flags = gpu.flag_has_weight,
        };
        try gpu.dispatch(ctx, "mk_q4vis_linear_f16_64x128", &.{ xg2, wg2, bg2, yh2 }, &p128, tgs2 * 256, 256);
        try ctx.finish();

        const g2 = yh2.structs(f16);
        for (0..R2) |r| {
            for (0..M2) |m| {
                var acc: f64 = bg2.floats()[m];
                for (0..N2) |k| acc += @as(f64, @floatCast(x_a2[r * N2 + k])) * @as(f64, @floatCast(w_a2[m * N2 + k]));
                const exp_v: f32 = @floatCast(acc);
                const e1 = @abs(@as(f32, @floatCast(g2[r * M2 + m])) - exp_v);
                if (e1 >= 2e-2) {
                    std.debug.print("gemm64x128 r={d} m={d} exp={d:.4} g2={d:.4}\n", .{ r, m, exp_v, @as(f32, @floatCast(g2[r * M2 + m])) });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // Test 6: GPU bicubic resize & spatial-merge patchify match CPU preprocessPixelsInto.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg: Config = .{};
        const cases = [_]struct { w: u32, h: u32, ch: u32, budget: u32 }{
            .{ .w = 64, .h = 64, .ch = 4, .budget = 1024 },
            .{ .w = 97, .h = 73, .ch = 3, .budget = 4 },
        };
        for (cases) |cs| {
            const dims = smartResize(cs.w, cs.h, cfg, cs.budget);
            const npix = @as(usize, cs.w) * cs.h * cs.ch;
            const pixels = try a.alloc(u8, npix);
            for (0..npix) |i| pixels[i] = @truncate((i * 73 + 19) % 256);

            const n_patches = @as(usize, dims.grid_h) * dims.grid_w;
            const patch_elems = n_patches * cfg.patchStillPixels();
            const cpu_out = try a.alloc(f16, patch_elems);
            try preprocessPixelsInto(a, pixels, cs.w, cs.h, cs.ch, cfg, dims, cpu_out);

            const img_buf = try ctx.alloc(@max(@as(usize, 1), (npix + 3) / 4));
            defer img_buf.deinit();
            @memcpy(img_buf.structs(u8)[0..npix], pixels);
            const dst_buf = try ctx.alloc((patch_elems + 1) / 2);
            defer dst_buf.deinit();

            if (dims.resized_w == cs.w and dims.resized_h == cs.h) {
                var p: gpu.Params = .{
                    .n = cs.w,
                    .m = cs.h,
                    .dim = cs.ch,
                    .x = cfg.patch_size,
                    .window = cfg.spatial_merge_size,
                    .heads = dims.llm_grid_w,
                    .y = 0,
                };
                try gpu.dispatch(ctx, "mk_q4vis_patchify_u8_h", &.{ img_buf, dst_buf }, &p, @as(usize, cs.w) * cs.h, 256);
            } else {
                const tmp_buf = try ctx.alloc(@as(usize, cs.h) * dims.resized_w * 4);
                defer tmp_buf.deinit();
                var ph: gpu.Params = .{
                    .n = cs.w,
                    .m = cs.h,
                    .dim = cs.ch,
                    .xs = dims.resized_w,
                };
                try gpu.dispatch(ctx, "mk_q4vis_bicubic_h", &.{ img_buf, tmp_buf }, &ph, @as(usize, dims.resized_w) * cs.h, 256);
                var pv: gpu.Params = .{
                    .n = dims.resized_w,
                    .m = cs.h,
                    .rows = dims.resized_h,
                    .x = cfg.patch_size,
                    .window = cfg.spatial_merge_size,
                    .heads = dims.llm_grid_w,
                    .y = 0,
                };
                try gpu.dispatch(ctx, "mk_q4vis_bicubic_v_patchify_h", &.{ tmp_buf, dst_buf }, &pv, @as(usize, dims.resized_w) * dims.resized_h, 256);
            }
            try ctx.finish();

            const gpu_out = dst_buf.structs(f16);
            var max_e: f32 = 0;
            for (0..patch_elems) |i| {
                const e = @abs(@as(f32, @floatCast(gpu_out[i])) - @as(f32, @floatCast(cpu_out[i])));
                max_e = @max(max_e, e);
            }
            if (max_e >= 1e-2) {
                std.debug.print("gpu_preprocess {d}x{d}->{d}x{d} max_e={d:.6}\n", .{ cs.w, cs.h, dims.resized_w, dims.resized_h, max_e });
                return error.TestUnexpectedResult;
            }
        }
    }
}
