//! Pre-allocated scratch buffers and typed dispatchers for GPU-resident grouped/sorted
//! MXFP4 MoE prefill (`src/mega/nemo_moe_prefill.metal` and `src/mega/nemo_mpp_moe.metal`).
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const nemo_packed = @import("nemo_packed.zig");
const metal = @import("weights").metal;

pub const max_experts_cap: u32 = 2048;
pub const max_topk_cap: u32 = 32;
pub const min_grouped_routes: u64 = 64;
pub const bm: u32 = 16;
pub const bn: u32 = 64;

pub const ViewWords = struct { off: u32, stride: u32 };

const PendingUp = struct {
    out_view: ir.View,
    routes: ir.View,
    row0: u32,
    rows: u32,
    experts: u32,
    top_k: u32,
    intermediate: u32,
    hidden: u32,
    use_nax_active: bool,
    use_fp4_active: bool,
    bm: u32,
};

fn naxUpF16Kernel(tile_bm: u32) [:0]const u8 {
    return switch (tile_bm) {
        16 => "mk_nemo_mxfp4_up_grouped_nax_f16_bm16",
        32 => "mk_nemo_mxfp4_up_grouped_nax_f16_bm32",
        else => unreachable,
    };
}

fn fp4DownKernel(tile_bm: u32) [:0]const u8 {
    return switch (tile_bm) {
        16 => "mk_nemo_mxfp4_down_grouped_fp4_bm16",
        32 => "mk_nemo_mxfp4_down_grouped_fp4_bm32",
        else => unreachable,
    };
}

fn naxUpKernel(tile_bm: u32) [:0]const u8 {
    return switch (tile_bm) {
        16 => "mk_nemo_mxfp4_up_grouped_nax_bm16",
        32 => "mk_nemo_mxfp4_up_grouped_nax_bm32",
        64 => "mk_nemo_mxfp4_up_grouped_nax",
        else => unreachable,
    };
}

fn naxDownKernel(tile_bm: u32) [:0]const u8 {
    return switch (tile_bm) {
        16 => "mk_nemo_mxfp4_down_grouped_nax_bm16",
        32 => "mk_nemo_mxfp4_down_grouped_nax_bm32",
        64 => "mk_nemo_mxfp4_down_grouped_nax",
        else => unreachable,
    };
}

fn naxGroup(tile_bm: u32) usize {
    return switch (tile_bm) {
        16 => 64, // WM=1, WN=2 (1acc 16x32/SG)
        32 => 64, // WM=1, WN=2 (2acc 32x32/SG)
        64 => 128, // WM=2, WN=2 (2acc 32x32/SG)
        else => unreachable,
    };
}

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.NemoSizeOverflow;
}

fn addUsize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch return error.NemoSizeOverflow;
}

pub const Scratch = struct {
    meta: metal.Buffer,
    indirect: metal.Buffer,
    row_map: metal.Buffer,
    inv_pos: metal.Buffer,
    x_bf16: metal.Buffer,
    mid_bf16: metal.Buffer,
    y_sorted: metal.Buffer,
    max_rows: u32,
    max_experts: u32,
    max_topk: u32,
    max_inter: u32,
    max_hidden: u32,
    max_tiles: u32,
    last_up: ?PendingUp = null,

    pub fn init(
        ctx: metal.Context,
        batch: u32,
        max_experts: u32,
        max_topk: u32,
        max_inter: u32,
        max_hidden: u32,
    ) !?Scratch {
        if (max_experts == 0 or batch <= 1 or max_experts > max_experts_cap) return null;
        if (max_topk == 0 or max_topk > max_topk_cap or max_inter == 0 or max_hidden == 0) return null;

        const max_m_r_usize = try mulUsize(batch, max_topk);
        _ = std.math.cast(u32, max_m_r_usize) orelse return error.NemoSizeOverflow;
        const tiles_bound = try addUsize((max_m_r_usize + bm - 1) / bm, max_experts);
        const max_tiles_usize = @min(max_m_r_usize, tiles_bound);
        const max_tiles = std.math.cast(u32, max_tiles_usize) orelse return error.NemoSizeOverflow;

        const tile_base = (try addUsize(try addUsize(4, try mulUsize(2, max_experts)), 3)) & ~@as(usize, 3);
        const meta_words = try addUsize(tile_base, try mulUsize(max_tiles_usize, 4));
        const x_bf16_bytes = try mulUsize(try mulUsize(batch, max_hidden), @sizeOf(u16));
        const mid_bytes = try mulUsize(try mulUsize(max_m_r_usize, max_inter), @sizeOf(u16));
        const y_words = try mulUsize(max_m_r_usize, max_hidden);

        const meta = try ctx.alloc(meta_words);
        errdefer meta.deinit();
        const indirect = try ctx.alloc(8);
        errdefer indirect.deinit();
        const row_map = try ctx.alloc(max_m_r_usize);
        errdefer row_map.deinit();
        const inv_pos = try ctx.alloc(max_m_r_usize);
        errdefer inv_pos.deinit();
        const x_bf16 = try ctx.allocBytes(x_bf16_bytes);
        errdefer x_bf16.deinit();
        const mid_bf16 = try ctx.allocBytes(mid_bytes);
        errdefer mid_bf16.deinit();
        const y_sorted = try ctx.alloc(y_words);
        errdefer y_sorted.deinit();

        return .{
            .meta = meta,
            .indirect = indirect,
            .row_map = row_map,
            .inv_pos = inv_pos,
            .x_bf16 = x_bf16,
            .mid_bf16 = mid_bf16,
            .y_sorted = y_sorted,
            .max_rows = batch,
            .max_experts = max_experts,
            .max_topk = max_topk,
            .max_inter = max_inter,
            .max_hidden = max_hidden,
            .max_tiles = max_tiles,
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.y_sorted.deinit();
        self.mid_bf16.deinit();
        self.x_bf16.deinit();
        self.inv_pos.deinit();
        self.row_map.deinit();
        self.indirect.deinit();
        self.meta.deinit();
        self.* = undefined;
    }

    pub fn resident(self: *const Scratch, ctx: metal.Context) !void {
        try ctx.resident(self.meta);
        try ctx.resident(self.indirect);
        try ctx.resident(self.row_map);
        try ctx.resident(self.inv_pos);
        try ctx.resident(self.x_bf16);
        try ctx.resident(self.mid_bf16);
        try ctx.resident(self.y_sorted);
    }

    pub fn canGroupUp(self: *const Scratch, op: @FieldType(ir.Op, "mxfp4_expert_up"), rows: u32) bool {
        const mr: u64 = @as(u64, rows) * @as(u64, op.top_k);
        if (mr < min_grouped_routes) return false;
        if (rows > self.max_rows) return false;
        if (op.round_before_square != .bf16) return false;
        if (op.experts == 0 or op.experts > self.max_experts) return false;
        if (op.top_k == 0 or op.top_k > self.max_topk) return false;
        if (op.hidden == 0 or op.intermediate == 0) return false;
        if (op.hidden % 32 != 0 or op.intermediate % 32 != 0) return false;
        if (op.intermediate > self.max_inter or op.hidden > self.max_hidden) return false;
        return true;
    }

    pub fn pendingMatch(self: *const Scratch, op: @FieldType(ir.Op, "mxfp4_expert_down"), row0: u32, rows: u32) bool {
        const last = self.last_up orelse return false;
        return std.meta.eql(last.out_view, op.x) and
            std.meta.eql(last.routes, op.routes) and
            last.row0 == row0 and
            last.rows == rows and
            last.experts == op.experts and
            last.top_k == op.top_k and
            last.intermediate == op.intermediate and
            last.hidden == op.hidden;
    }

    pub fn clearPending(self: *Scratch) void {
        self.last_up = null;
    }

    pub fn dispatchGroupedUp(
        self: *Scratch,
        ctx: metal.Context,
        arena: metal.Buffer,
        t: *const nemo_packed.ExpertTable,
        op: @FieldType(ir.Op, "mxfp4_expert_up"),
        x: ViewWords,
        routes: ViewWords,
        row0: u32,
        rows: u32,
        use_nax: bool,
        allow_fp4: bool,
    ) !void {
        self.clearPending();
        if (!self.canGroupUp(op, rows)) return error.UnsupportedGroupedMoe;
        if (t.experts != op.experts or t.rows != op.intermediate or t.cols != op.hidden)
            return error.InvalidExpertGeometry;

        const m_r = try mulUsize(rows, op.top_k);
        const nax_ok = use_nax and op.hidden % 32 == 0 and op.intermediate % 32 == 0;
        const avg_routes = (@as(u64, rows) * @as(u64, op.top_k)) / @max(@as(u64, op.experts), 1);
        const tile_bm: u32 = if (!nax_ok or avg_routes <= 12) 16 else if (avg_routes <= 24) 32 else 64;
        const fp4_ok = nax_ok and tile_bm <= 32 and allow_fp4 and op.clamp_scale > 0 and op.clamp_scale <= 255.0 and gpu.hasFp4Mpp(ctx);
        const p: gpu.NemoParams = .{
            .rows = rows,
            .row0 = row0,
            .n = op.hidden,
            .m = op.intermediate,
            .k = op.experts,
            .topk = op.top_k,
            .capacity = self.max_tiles,
            .x_off = x.off,
            .x_stride = x.stride,
            .z_off = routes.off,
            .z_stride = routes.stride,
            .u_off = tile_bm,
            .flags = (if (op.round_before_square == .bf16) @as(u32, 1) else 0) | (if (fp4_ok) @as(u32, 2) else 0),
            .aux0 = op.clamp_scale,
        };

        var seq_ctx = ctx;
        seq_ctx.nano_dispatch_flags = null;
        if (nax_ok) {
            // Dispatch f32_to_bf16 before sort_setup so any incoming barrier (e.g. force_barrier)
            // lands on f32_to_bf16; they write disjoint buffers (x_bf16 vs meta/indirect), so
            // they overlap when ctx.nano_dispatch_flags is set and stay serialized when it is null.
            const vec4 = (op.hidden & 3) == 0 and ((x.off | x.stride) & 3) == 0;
            const cast_grid = try mulUsize(rows, if (vec4) op.hidden / 4 else op.hidden);
            try gpu.dispatch(ctx, "mk_nemo_f32_to_bf16", &.{ arena, self.x_bf16 }, &p, cast_grid, @min(cast_grid, 256));
            try gpu.dispatch(ctx, "mk_nemo_moe_sort_setup", &.{ arena, self.meta, self.indirect }, &p, 512, 512);
            try gpu.dispatch(seq_ctx, "mk_nemo_moe_sort_scatter", &.{ arena, self.meta, self.row_map, self.inv_pos }, &p, m_r, @min(m_r, 256));
            try gpu.dispatchIndirect(
                seq_ctx,
                if (fp4_ok) naxUpF16Kernel(tile_bm) else naxUpKernel(tile_bm),
                &.{ self.x_bf16, t.weight_addrs, t.scale_addrs, t.weight_addrs, self.meta, self.row_map, self.mid_bf16 },
                &p,
                self.indirect,
                0,
                naxGroup(tile_bm),
            );
        } else {
            try gpu.dispatch(ctx, "mk_nemo_moe_sort_setup", &.{ arena, self.meta, self.indirect }, &p, 512, 512);
            try gpu.dispatch(seq_ctx, "mk_nemo_moe_sort_scatter", &.{ arena, self.meta, self.row_map, self.inv_pos }, &p, m_r, @min(m_r, 256));
            try gpu.dispatchIndirect(
                seq_ctx,
                "mk_nemo_mxfp4_up_grouped_fb",
                &.{ arena, t.weight_addrs, t.scale_addrs, t.weight_addrs, self.meta, self.row_map, self.mid_bf16 },
                &p,
                self.indirect,
                0,
                64,
            );
        }

        self.last_up = .{
            .out_view = op.out,
            .routes = op.routes,
            .row0 = row0,
            .rows = rows,
            .experts = op.experts,
            .top_k = op.top_k,
            .intermediate = op.intermediate,
            .hidden = op.hidden,
            .use_nax_active = nax_ok,
            .use_fp4_active = fp4_ok,
            .bm = tile_bm,
        };
    }

    pub fn dispatchGroupedDown(
        self: *Scratch,
        ctx: metal.Context,
        arena: metal.Buffer,
        t: *const nemo_packed.ExpertTable,
        op: @FieldType(ir.Op, "mxfp4_expert_down"),
        routes: ViewWords,
        out: ViewWords,
        row0: u32,
        rows: u32,
        use_nax: bool,
    ) !void {
        _ = use_nax;
        if (!self.pendingMatch(op, row0, rows)) return error.GroupedMoeStateMismatch;
        const last = self.last_up.?;
        const nax_active = last.use_nax_active;
        const fp4_active = last.use_fp4_active;
        const tile_bm = last.bm;
        self.clearPending();
        if (t.experts != op.experts or t.rows != op.hidden or t.cols != op.intermediate)
            return error.InvalidExpertGeometry;

        const p: gpu.NemoParams = .{
            .rows = rows,
            .row0 = row0,
            .n = op.intermediate,
            .m = op.hidden,
            .k = op.experts,
            .topk = op.top_k,
            .capacity = self.max_tiles,
            .y_off = out.off,
            .y_stride = out.stride,
            .z_off = routes.off,
            .z_stride = routes.stride,
        };

        var seq_ctx = ctx;
        seq_ctx.nano_dispatch_flags = null;
        if (fp4_active) {
            if (!t.all_aligned_16) return error.InvalidExpertGeometry;
            try gpu.dispatchIndirect(
                seq_ctx,
                fp4DownKernel(tile_bm),
                &.{ self.mid_bf16, t.weight_addrs, t.scale_addrs, self.meta, self.y_sorted },
                &p,
                self.indirect,
                16,
                128,
            );
        } else {
            const kernel: [:0]const u8 = if (nax_active) naxDownKernel(tile_bm) else "mk_nemo_mxfp4_down_grouped_fb";
            const group: usize = if (nax_active) naxGroup(tile_bm) else 64;
            try gpu.dispatchIndirect(
                seq_ctx,
                kernel,
                &.{ self.mid_bf16, t.weight_addrs, t.scale_addrs, t.weight_addrs, self.meta, self.y_sorted },
                &p,
                self.indirect,
                16,
                group,
            );
        }
        const sum_grid = try mulUsize(rows, op.hidden);
        try gpu.dispatch(seq_ctx, "mk_nemo_moe_weighted_sum", &.{ self.y_sorted, self.inv_pos, arena }, &p, sum_grid, @min(sum_grid, 256));
    }
};
