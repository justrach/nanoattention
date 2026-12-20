//! Host runtime and typed Metal dispatchers for Mistral 5 (NemoChonk Nano 95B / Flash 422B) ops.
//! Manages per-op bindless MXFP4 expert pointer tables and micro-chunked DSA scratch buffers,
//! packing `gpu.NemoParams` to match `MKNemo` in `src/mega/nemo_decode.metal`.
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const plan = @import("plan.zig");
const nemo_packed = @import("nemo_packed.zig");
const nemo_moe_prefill = @import("nemo_moe_prefill.zig");
const nemo_gdp_prefill = @import("nemo_gdp_prefill.zig");
const nemo_dsa_prefill = @import("nemo_dsa_prefill.zig");
const weights = @import("weights");
const metal = weights.metal;

pub const max_streams: u32 = 8;
pub const max_route_experts: u32 = 2048;
pub const max_route_topk: u32 = 32;
pub const max_gdp_conv_taps: u32 = 8;
pub const max_gdp_k_dim: u32 = 256;
pub const max_gdp_v_dim: u32 = 64;
pub const max_dsa_idx_heads: u32 = 8;
pub const max_dsa_dim: u32 = 256;
pub const max_dsa_splits: u32 = 32;
pub const dsa_split_chunk: u32 = 64;
pub const dsa_max_score_chunk: u32 = 16;
pub const dsa_max_splitk_rows: u32 = 8;
pub const dsa_q_tg_cap: u32 = 16;

pub const ViewWords = struct { off: u32, stride: u32 };
pub const GdpPtr = extern struct { p: u64, off: u64 };

pub const HostCtx = struct {
    ctx: metal.Context,
    arena: metal.Buffer,
    offsets: []const u32,
    program: *const ir.Program,
    bound: []const weights.Weight,
    caches: []const ?metal.Buffer,
    cache_caps: []const u32,

    pub fn words(self: HostCtx, v: ir.View) ViewWords {
        const s = self.program.states[v.state];
        return .{ .off = self.offsets[v.state] + v.col, .stride = s.width };
    }
};

pub fn dtypeCode(dt: weights.st.DType) !u32 {
    return switch (dt) {
        .f32 => 0,
        .f16 => 1,
        .bf16 => 2,
        else => error.UnsupportedNemoWeightDType,
    };
}

const BoundScalar = struct { w: weights.Weight, dt: u32 };
const ConvWeights = struct { qw: BoundScalar, kw: BoundScalar, vw: BoundScalar, q_off: usize, k_off: usize, v_off: usize };

fn unquantizedWeightFromBound(bound: []const weights.Weight, id: ir.WeightId) !BoundScalar {
    if (id >= bound.len) return error.WeightIdOutOfBounds;
    const w = bound[id];
    if (w.quant != null) return error.UnsupportedQuantizedNemoWeight;
    return .{ .w = w, .dt = try dtypeCode(w.tensor.dtype) };
}

fn unquantizedWeight(host: HostCtx, id: ir.WeightId) !BoundScalar {
    return unquantizedWeightFromBound(host.bound, id);
}

fn resolveGdpConvWeights(bound: []const weights.Weight, op: @FieldType(ir.Op, "gdp_recurrence")) !ConvWeights {
    if (op.fused_conv_w) |fw_id| {
        const fw = try unquantizedWeightFromBound(bound, fw_id);
        const elem_bytes: usize = switch (fw.w.tensor.dtype) {
            .f32 => 4,
            .f16, .bf16 => 2,
            else => return error.UnsupportedNemoWeightDType,
        };
        const q_bytes = try mulUsize(try mulUsize(op.q.width, op.conv_taps), elem_bytes);
        const k_bytes = try mulUsize(try mulUsize(op.k.width, op.conv_taps), elem_bytes);
        const v_bytes = try mulUsize(try mulUsize(op.v.width, op.conv_taps), elem_bytes);
        const total_bytes = std.math.add(usize, std.math.add(usize, q_bytes, k_bytes) catch return error.NemoSizeOverflow, v_bytes) catch return error.NemoSizeOverflow;
        if (fw.w.tensor.len < total_bytes) return error.InvalidGdpConfig;
        const base_off = fw.w.tensor.offset;
        const ko = std.math.add(usize, base_off, q_bytes) catch return error.NemoSizeOverflow;
        const vo = std.math.add(usize, ko, k_bytes) catch return error.NemoSizeOverflow;
        if (vo > fw.w.buffer.len or v_bytes > fw.w.buffer.len - vo) return error.InvalidGdpConfig;
        return .{ .qw = fw, .kw = fw, .vw = fw, .q_off = base_off, .k_off = ko, .v_off = vo };
    }
    const q_w = try unquantizedWeightFromBound(bound, op.q_conv_w);
    const k_w = try unquantizedWeightFromBound(bound, op.k_conv_w);
    const v_w = try unquantizedWeightFromBound(bound, op.v_conv_w);
    return .{ .qw = q_w, .kw = k_w, .vw = v_w, .q_off = q_w.w.tensor.offset, .k_off = k_w.w.tensor.offset, .v_off = v_w.w.tensor.offset };
}

fn cacheBuf(host: HostCtx, id: ir.StateId) !metal.Buffer {
    if (id >= host.caches.len) return error.MissingBackingCache;
    return host.caches[id] orelse return error.MissingBackingCache;
}

fn cacheCap(host: HostCtx, id: ir.StateId) !u32 {
    if (id >= host.cache_caps.len) return error.MissingBackingCache;
    return host.cache_caps[id];
}

fn packView(v: ViewWords) u64 {
    return (@as(u64, v.stride) << 32) | @as(u64, v.off);
}

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.NemoSizeOverflow;
}

fn addU32(a: u32, b: u32) !u32 {
    return std.math.add(u32, a, b) catch return error.ContextExceeded;
}

fn validateFusedNorm(wr: @FieldType(ir.Op, "wide_read"), norm: @FieldType(ir.Op, "rmsnorm")) !ir.WeightId {
    const nw_id = norm.weight orelse return error.InvalidNemoNorm;
    if (norm.group == 0 or norm.group != norm.out.width) return error.InvalidNemoNorm;
    if (norm.per_group_weight or norm.add_one or norm.per_channel) return error.InvalidNemoNorm;
    if (wr.out.width == 0 or wr.out.width != norm.x.width or norm.x.width != norm.out.width) return error.InvalidNemoNorm;
    if (wr.stream_count == 0 or wr.stream_count > max_streams) return error.InvalidStreamCount;
    return nw_id;
}

fn validateDsaOp(a: @FieldType(ir.Op, "dsa_sparse_mqa")) !void {
    if (a.heads == 0 or a.kv_heads == 0 or a.heads % a.kv_heads != 0) return error.InvalidDsaConfig;
    if (a.dim == 0 or a.dim % 4 != 0 or a.dim > max_dsa_dim) return error.InvalidDsaConfig;
    if (a.idx_heads == 0 or a.idx_heads > max_dsa_idx_heads) return error.InvalidDsaConfig;
    if (a.idx_dim == 0 or a.idx_dim % 4 != 0 or a.topk == 0) return error.InvalidDsaConfig;
}

const DedupPending = struct {
    out_view: ir.View,
    routes: ir.View,
    row0: u32,
    rows: u32,
    experts: u32,
    top_k: u32,
    intermediate: u32,
    hidden: u32,

    fn matches(self: DedupPending, op: @FieldType(ir.Op, "mxfp4_expert_down"), row0: u32, rows: u32) bool {
        return self.row0 == row0 and self.rows == rows and
            self.experts == op.experts and self.top_k == op.top_k and
            self.intermediate == op.intermediate and self.hidden == op.hidden and
            std.meta.eql(self.routes, op.routes) and std.meta.eql(self.out_view, op.x);
    }
};

pub const Runtime = struct {
    gpa: std.mem.Allocator,
    tables: []?nemo_packed.ExpertTable,
    gdp_w_ptrs: ?metal.Buffer = null,
    gdp_slots: []?u32 = &.{},
    moe_fp4_pair_ok: []bool = &.{},
    score_chunk: u32 = 0,
    dsa_scores_cap: u32 = 0,
    dsa_max_topk: u32 = 0,
    dsa_max_heads: u32 = 0,
    dsa_max_dim: u32 = 0,
    dsa_scores: ?metal.Buffer = null,
    dsa_selected: ?metal.Buffer = null,
    dsa_partials: ?metal.Buffer = null,
    dsa_bf16: ?nemo_dsa_prefill.Scratch = null,
    moe_prefill: ?nemo_moe_prefill.Scratch = null,
    gdp_prefill: ?nemo_gdp_prefill.Scratch = null,
    dedup_meta: ?metal.Buffer = null,
    dedup_indirect: ?metal.Buffer = null,
    dedup_y_part: ?metal.Buffer = null,
    dedup_pending: ?DedupPending = null,

    pub fn init(gpa: std.mem.Allocator, ctx: metal.Context, store: *const weights.Store, program: *const ir.Program, bound: []const weights.Weight, batch: u32, context: u32, use_bf16_dsa: bool) !?Runtime {
        var has_nemo = false;
        var has_dsa = false;
        var max_topk: u32 = 0;
        var max_heads: u32 = 0;
        var max_dim: u32 = 0;
        var max_moe_experts: u32 = 0;
        var max_moe_topk: u32 = 0;
        var max_moe_inter: u32 = 0;
        var max_moe_hidden: u32 = 0;
        var max_conv_width: u32 = 0;

        for (program.ops) |op| switch (op) {
            .layernorm, .wide_read, .wide_write, .clamped_relu2 => has_nemo = true,
            .gdp_recurrence => |g| {
                has_nemo = true;
                const conv_w = std.math.add(u32, std.math.add(u32, g.q.width, g.k.width) catch return error.NemoSizeOverflow, g.v.width) catch return error.NemoSizeOverflow;
                max_conv_width = @max(max_conv_width, conv_w);
            },
            .route_topk => |r| if (r.experts > 128 or (r.correction < bound.len and bound[r.correction].tensor.dtype != .f32)) {
                has_nemo = true;
            },
            .mxfp4_expert_up => |e| {
                has_nemo = true;
                if (e.experts == 0 or e.top_k == 0 or e.top_k > e.experts or e.hidden == 0 or e.intermediate == 0 or e.hidden % 32 != 0)
                    return error.InvalidExpertGeometry;
                max_moe_experts = @max(max_moe_experts, e.experts);
                max_moe_topk = @max(max_moe_topk, e.top_k);
                max_moe_inter = @max(max_moe_inter, e.intermediate);
                max_moe_hidden = @max(max_moe_hidden, e.hidden);
            },
            .mxfp4_expert_down => |e| {
                has_nemo = true;
                if (e.experts == 0 or e.top_k == 0 or e.top_k > e.experts or e.hidden == 0 or e.intermediate == 0 or e.intermediate % 32 != 0)
                    return error.InvalidExpertGeometry;
                max_moe_experts = @max(max_moe_experts, e.experts);
                max_moe_topk = @max(max_moe_topk, e.top_k);
                max_moe_inter = @max(max_moe_inter, e.intermediate);
                max_moe_hidden = @max(max_moe_hidden, e.hidden);
            },
            .dsa_sparse_mqa => |a| {
                has_nemo = true;
                has_dsa = true;
                try validateDsaOp(a);
                max_topk = @max(max_topk, a.topk);
                max_heads = @max(max_heads, a.heads);
                max_dim = @max(max_dim, a.dim);
            },
            else => {},
        };
        if (!has_nemo) return null;

        const tables = try gpa.alloc(?nemo_packed.ExpertTable, program.ops.len);
        @memset(tables, null);
        errdefer {
            for (tables) |*slot| if (slot.*) |*t| t.deinit();
            gpa.free(tables);
        }
        const gdp_slots = try gpa.alloc(?u32, program.ops.len);
        @memset(gdp_slots, null);
        errdefer gpa.free(gdp_slots);
        const moe_fp4_pair_ok = try gpa.alloc(bool, program.ops.len);
        @memset(moe_fp4_pair_ok, false);
        errdefer gpa.free(moe_fp4_pair_ok);

        var gdp_ptrs: std.ArrayListUnmanaged(GdpPtr) = .empty;
        defer gdp_ptrs.deinit(gpa);

        for (program.ops, 0..) |op, i| switch (op) {
            .mxfp4_expert_up => |e| tables[i] = try nemo_packed.ExpertTable.initFromSource(gpa, ctx, store, e.source, bound, e.experts, e.intermediate, e.hidden),
            .mxfp4_expert_down => |e| tables[i] = try nemo_packed.ExpertTable.initFromSource(gpa, ctx, store, e.source, bound, e.experts, e.hidden, e.intermediate),
            .gdp_recurrence => |g| {
                const conv_w = try resolveGdpConvWeights(bound, g);
                const a_log = try unquantizedWeightFromBound(bound, g.a_log);
                const dt_bias = try unquantizedWeightFromBound(bound, g.dt_bias);
                const norm_w = try unquantizedWeightFromBound(bound, g.norm_weight);
                const slot: u32 = std.math.cast(u32, gdp_ptrs.items.len / 6) orelse return error.NemoSizeOverflow;
                try gdp_ptrs.appendSlice(gpa, &.{
                    .{ .p = conv_w.qw.w.buffer.address(), .off = conv_w.q_off },
                    .{ .p = conv_w.kw.w.buffer.address(), .off = conv_w.k_off },
                    .{ .p = conv_w.vw.w.buffer.address(), .off = conv_w.v_off },
                    .{ .p = a_log.w.buffer.address(), .off = a_log.w.tensor.offset },
                    .{ .p = dt_bias.w.buffer.address(), .off = dt_bias.w.tensor.offset },
                    .{ .p = norm_w.w.buffer.address(), .off = norm_w.w.tensor.offset },
                });
                gdp_slots[i] = slot;
            },
            else => {},
        };

        for (program.ops, 0..) |op, i| switch (op) {
            .mxfp4_expert_up => |up| {
                for (program.ops[i + 1 ..], i + 1..) |cand, j| {
                    if (cand == .mxfp4_expert_up) break;
                    if (cand == .mxfp4_expert_down) {
                        const dn = cand.mxfp4_expert_down;
                        if (std.meta.eql(dn.x, up.out) and std.meta.eql(dn.routes, up.routes) and
                            dn.experts == up.experts and dn.top_k == up.top_k and
                            dn.intermediate == up.intermediate and dn.hidden == up.hidden)
                        {
                            if (tables[j]) |t_dn| moe_fp4_pair_ok[i] = t_dn.all_aligned_16;
                        }
                        break;
                    }
                    var reads: [6]?ir.View = undefined;
                    var writes: ?ir.View = null;
                    plan.accessAll(cand, &reads, &writes);
                    if (writes) |w| if (w.state == up.out.state or w.state == up.routes.state) break;
                }
            },
            else => {},
        };

        var gdp_w_ptrs: ?metal.Buffer = null;
        errdefer if (gdp_w_ptrs) |b| b.deinit();
        if (gdp_ptrs.items.len > 0) {
            const bytes = std.mem.sliceAsBytes(gdp_ptrs.items);
            const buf = try ctx.allocBytes(bytes.len);
            errdefer buf.deinit();
            try buf.upload(ctx, 0, bytes);
            gdp_w_ptrs = buf;
        }

        var score_chunk: u32 = 0;
        var seq_cap: u32 = 0;
        var dsa_scores: ?metal.Buffer = null;
        var dsa_selected: ?metal.Buffer = null;
        var dsa_partials: ?metal.Buffer = null;
        var dsa_bf16: ?nemo_dsa_prefill.Scratch = null;
        errdefer if (dsa_scores) |b| b.deinit();
        errdefer if (dsa_selected) |b| b.deinit();
        errdefer if (dsa_partials) |b| b.deinit();
        errdefer if (dsa_bf16) |*d| d.deinit();

        if (has_dsa) {
            if (batch == 0) return error.InvalidBatchSize;
            if (use_bf16_dsa) {
                dsa_bf16 = try nemo_dsa_prefill.Scratch.init(ctx, batch, context, max_heads, max_dim, max_topk);
            } else {
                score_chunk = @min(batch, dsa_max_score_chunk);
                seq_cap = @max(context, 1);
                const scores_words = try mulUsize(score_chunk, seq_cap);
                const selected_words = try mulUsize(score_chunk, max_topk);
                const partials_dim = try std.math.add(usize, max_dim, 2);
                const partials_words = try mulUsize(dsa_max_splitk_rows, try mulUsize(max_heads, try mulUsize(max_dsa_splits, partials_dim)));
                dsa_scores = try ctx.alloc(scores_words);
                dsa_selected = try ctx.alloc(selected_words);
                dsa_partials = try ctx.alloc(partials_words);
            }
        }

        var moe_prefill: ?nemo_moe_prefill.Scratch = null;
        errdefer if (moe_prefill) |*mp| mp.deinit();
        var dedup_meta: ?metal.Buffer = null;
        errdefer if (dedup_meta) |b| b.deinit();
        var dedup_indirect: ?metal.Buffer = null;
        errdefer if (dedup_indirect) |b| b.deinit();
        var dedup_y_part: ?metal.Buffer = null;
        errdefer if (dedup_y_part) |b| b.deinit();
        if (max_moe_experts > 0) {
            moe_prefill = try nemo_moe_prefill.Scratch.init(ctx, batch, max_moe_experts, max_moe_topk, max_moe_inter, max_moe_hidden);
            dedup_meta = try ctx.alloc(244);
            dedup_indirect = try ctx.alloc(8);
            dedup_y_part = try ctx.alloc(try mulUsize(80, max_moe_hidden));
        }

        var gdp_prefill: ?nemo_gdp_prefill.Scratch = null;
        errdefer if (gdp_prefill) |*gp| gp.deinit();
        if (max_conv_width > 0) {
            gdp_prefill = try nemo_gdp_prefill.Scratch.init(ctx, batch, max_conv_width);
        }

        return .{
            .gpa = gpa,
            .tables = tables,
            .gdp_w_ptrs = gdp_w_ptrs,
            .gdp_slots = gdp_slots,
            .moe_fp4_pair_ok = moe_fp4_pair_ok,
            .score_chunk = score_chunk,
            .dsa_scores_cap = seq_cap,
            .dsa_max_topk = max_topk,
            .dsa_max_heads = max_heads,
            .dsa_max_dim = max_dim,
            .dsa_scores = dsa_scores,
            .dsa_selected = dsa_selected,
            .dsa_partials = dsa_partials,
            .dsa_bf16 = dsa_bf16,
            .moe_prefill = moe_prefill,
            .gdp_prefill = gdp_prefill,
            .dedup_meta = dedup_meta,
            .dedup_indirect = dedup_indirect,
            .dedup_y_part = dedup_y_part,
            .dedup_pending = null,
        };
    }

    pub fn deinit(self: *Runtime) void {
        if (self.dedup_y_part) |b| b.deinit();
        if (self.dedup_indirect) |b| b.deinit();
        if (self.dedup_meta) |b| b.deinit();
        if (self.gdp_prefill) |*gp| gp.deinit();
        if (self.moe_prefill) |*mp| mp.deinit();
        if (self.dsa_bf16) |*d| d.deinit();
        if (self.dsa_partials) |b| b.deinit();
        if (self.dsa_selected) |b| b.deinit();
        if (self.dsa_scores) |b| b.deinit();
        if (self.gdp_w_ptrs) |b| b.deinit();
        self.gpa.free(self.moe_fp4_pair_ok);
        self.gpa.free(self.gdp_slots);
        for (self.tables) |*slot| if (slot.*) |*t| t.deinit();
        self.gpa.free(self.tables);
        self.* = undefined;
    }

    /// Grow the DSA score scratch buffer when sequence length exceeds initial capacity.
    /// Must be called before encoding kernels that retain the previous buffer reference.
    pub fn ensureDsaScoresCap(self: *Runtime, ctx: metal.Context, seq_cap: u32) !void {
        if (self.dsa_bf16) |*d| {
            try d.ensureCap(ctx, seq_cap);
            return;
        }
        if (self.dsa_scores == null) return error.MissingDsaScratch;
        if (seq_cap <= self.dsa_scores_cap) return;
        const new_buf = try ctx.alloc(try mulUsize(self.score_chunk, seq_cap));
        if (self.dsa_scores) |old| old.deinit();
        self.dsa_scores = new_buf;
        self.dsa_scores_cap = seq_cap;
    }

    /// Shrink the DSA score scratch buffer when `reset()` returns sequence capacity to `initial_seq_cap`.
    /// Must be called outside command encoding; on OOM keeps the existing buffer cleanly.
    pub fn shrinkDsaScoresCap(self: *Runtime, ctx: metal.Context, seq_cap: u32) void {
        if (self.dsa_bf16) |*d| {
            d.shrinkCap(ctx, seq_cap);
            return;
        }
        const old = self.dsa_scores orelse return;
        const new_cap: u32 = @max(seq_cap, 1);
        if (new_cap >= self.dsa_scores_cap) return;
        const words = mulUsize(self.score_chunk, new_cap) catch return;
        const new_buf = ctx.alloc(words) catch return;
        old.deinit();
        self.dsa_scores = new_buf;
        self.dsa_scores_cap = new_cap;
    }

    /// Declare all bindless expert pointer-table buffers resident inside an active command encoder.
    pub fn resident(self: *const Runtime, ctx: metal.Context) !void {
        for (self.tables) |*slot| if (slot.*) |*t| try t.resident(ctx);
        if (self.gdp_w_ptrs) |b| try ctx.resident(b);
        if (self.dsa_bf16) |*d| try d.resident(ctx);
        if (self.moe_prefill) |*mp| try mp.resident(ctx);
        if (self.gdp_prefill) |*gp| try gp.resident(ctx);
        if (self.dedup_meta) |b| try ctx.resident(b);
        if (self.dedup_indirect) |b| try ctx.resident(b);
        if (self.dedup_y_part) |b| try ctx.resident(b);
    }

    pub fn resetStepState(self: *Runtime) void {
        if (self.moe_prefill) |*mp| mp.clearPending();
        self.dedup_pending = null;
    }

    fn expertTable(self: *const Runtime, op_idx: usize, experts: u32, rows: u32, cols: u32) !*const nemo_packed.ExpertTable {
        if (op_idx >= self.tables.len) return error.MissingExpertTable;
        const t = &(self.tables[op_idx] orelse return error.MissingExpertTable);
        if (t.experts != experts or t.rows != rows or t.cols != cols) return error.InvalidExpertGeometry;
        return t;
    }

    pub fn dispatchLayerNorm(self: *const Runtime, host: HostCtx, op: @FieldType(ir.Op, "layernorm"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        if (op.group == 0 or op.x.width == 0 or op.x.width != op.out.width or op.x.width % op.group != 0) return error.InvalidLayerNormShape;
        const w = try unquantizedWeight(host, op.weight);
        const b = try unquantizedWeight(host, op.bias);
        const x = host.words(op.x);
        const y = host.words(op.out);
        const p: gpu.NemoParams = .{ .addr0 = w.w.tensor.offset, .addr1 = b.w.tensor.offset, .rows = rows, .row0 = row0, .n = op.x.width, .m = op.group, .x_off = x.off, .x_stride = x.stride, .y_off = y.off, .y_stride = y.stride, .flags = (w.dt & 3) | ((b.dt & 3) << 2), .eps = op.eps };
        const tg: usize = gpu.normThreads(op.group);
        const grid = try mulUsize(try mulUsize(rows, op.x.width / op.group), tg);
        try gpu.dispatch(host.ctx, "mk_nemo_layernorm", &.{ host.arena, w.w.buffer, b.w.buffer }, &p, grid, tg);
    }

    pub fn dispatchWideRead(self: *const Runtime, host: HostCtx, op: @FieldType(ir.Op, "wide_read"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        if (op.stream_count == 0 or op.stream_count > max_streams) return error.InvalidStreamCount;
        if (op.out.width == 0) return error.InvalidWideReadShape;
        const rl = try unquantizedWeight(host, op.read_logit);
        const st = host.words(op.streams);
        const y = host.words(op.out);
        const p: gpu.NemoParams = .{ .addr0 = rl.w.tensor.offset, .rows = rows, .row0 = row0, .n = op.out.width, .k = op.stream_count, .x_off = st.off, .x_stride = st.stride, .y_off = y.off, .y_stride = y.stride, .flags = rl.dt & 3 };
        const grid = try mulUsize(rows, op.out.width);
        try gpu.dispatch(host.ctx, "mk_nemo_wide_read", &.{ host.arena, rl.w.buffer }, &p, grid, @min(grid, 256));
    }

    pub fn dispatchWideReadNorm(self: *const Runtime, host: HostCtx, wr: @FieldType(ir.Op, "wide_read"), norm: @FieldType(ir.Op, "rmsnorm"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        const nw_id = try validateFusedNorm(wr, norm);
        const rl = try unquantizedWeight(host, wr.read_logit);
        const nw = try unquantizedWeight(host, nw_id);
        const st = host.words(wr.streams);
        const y = host.words(norm.out);
        const p: gpu.NemoParams = .{ .addr0 = rl.w.tensor.offset, .addr1 = nw.w.tensor.offset, .rows = rows, .row0 = row0, .n = wr.out.width, .k = wr.stream_count, .x_off = st.off, .x_stride = st.stride, .y_off = y.off, .y_stride = y.stride, .flags = (rl.dt & 3) | ((nw.dt & 3) << 2), .eps = norm.eps };
        const tg: usize = gpu.normThreads(wr.out.width);
        const grid = try mulUsize(rows, tg);
        try gpu.dispatch(host.ctx, "mk_nemo_wide_read_norm", &.{ host.arena, rl.w.buffer, nw.w.buffer }, &p, grid, tg);
    }

    pub fn dispatchWideRead2Norm(self: *const Runtime, host: HostCtx, wr1: @FieldType(ir.Op, "wide_read"), n1: @FieldType(ir.Op, "rmsnorm"), wr2: @FieldType(ir.Op, "wide_read"), n2: @FieldType(ir.Op, "rmsnorm"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        const nw1_id = try validateFusedNorm(wr1, n1);
        const nw2_id = try validateFusedNorm(wr2, n2);
        if (wr1.stream_count != wr2.stream_count or wr1.out.width != wr2.out.width or wr1.streams.state != wr2.streams.state or wr1.streams.col != wr2.streams.col) return error.InvalidWideReadShape;
        const rl1 = try unquantizedWeight(host, wr1.read_logit);
        const nw1 = try unquantizedWeight(host, nw1_id);
        const rl2 = try unquantizedWeight(host, wr2.read_logit);
        const nw2 = try unquantizedWeight(host, nw2_id);
        const st = host.words(wr1.streams);
        const y1 = host.words(n1.out);
        const y2 = host.words(n2.out);
        const p: gpu.NemoParams = .{ .addr0 = rl1.w.tensor.offset, .addr1 = nw1.w.tensor.offset, .addr2 = rl2.w.tensor.offset, .addr3 = nw2.w.tensor.offset, .rows = rows, .row0 = row0, .n = wr1.out.width, .k = wr1.stream_count, .x_off = st.off, .x_stride = st.stride, .y_off = y1.off, .y_stride = y1.stride, .z_off = y2.off, .z_stride = y2.stride, .flags = (rl1.dt & 3) | ((nw1.dt & 3) << 2) | ((rl2.dt & 3) << 4) | ((nw2.dt & 3) << 6), .eps = n1.eps, .aux0 = n2.eps };
        const tg: usize = gpu.normThreads(wr1.out.width);
        const grid = try mulUsize(rows, tg);
        try gpu.dispatch(host.ctx, "mk_nemo_wide_read2_norm", &.{ host.arena, rl1.w.buffer, nw1.w.buffer, rl2.w.buffer, nw2.w.buffer }, &p, grid, tg);
    }

    pub fn dispatchWideWriteReadNorm(self: *const Runtime, host: HostCtx, ww: @FieldType(ir.Op, "wide_write"), wr: @FieldType(ir.Op, "wide_read"), norm: @FieldType(ir.Op, "rmsnorm"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        const nw_id = try validateFusedNorm(wr, norm);
        if (ww.stream_count != wr.stream_count or ww.streams.state != wr.streams.state or ww.streams.col != wr.streams.col or ww.delta.width != wr.out.width)
            return error.InvalidWideWriteShape;
        const wl = try unquantizedWeight(host, ww.write_logit);
        const ret = try unquantizedWeight(host, ww.retention_logit);
        const rl = try unquantizedWeight(host, wr.read_logit);
        const nw = try unquantizedWeight(host, nw_id);
        const st = host.words(ww.streams);
        const d1 = host.words(ww.delta);
        const d2 = if (ww.delta2) |v| host.words(v) else ViewWords{ .off = 0, .stride = 0 };
        const y1 = host.words(norm.out);
        const has_d2: u32 = if (ww.delta2 != null) 0x10000 else 0;
        const p: gpu.NemoParams = .{
            .addr0 = wl.w.tensor.offset,
            .addr1 = ret.w.tensor.offset,
            .addr2 = rl.w.tensor.offset,
            .addr3 = nw.w.tensor.offset,
            .rows = rows,
            .row0 = row0,
            .n = ww.delta.width,
            .k = ww.stream_count,
            .x_off = st.off,
            .x_stride = st.stride,
            .y_off = d1.off,
            .y_stride = d1.stride,
            .z_off = d2.off,
            .z_stride = d2.stride,
            .w_off = y1.off,
            .w_stride = y1.stride,
            .flags = (wl.dt & 3) | ((ret.dt & 3) << 2) | ((rl.dt & 3) << 4) | ((nw.dt & 3) << 6) | has_d2,
            .eps = norm.eps,
            .aux0 = ww.max_forget,
        };
        const tg: usize = gpu.normThreads(ww.delta.width);
        const grid = try mulUsize(rows, tg);
        try gpu.dispatch(host.ctx, "mk_nemo_wide_write_read_norm", &.{ host.arena, wl.w.buffer, ret.w.buffer, rl.w.buffer, nw.w.buffer }, &p, grid, tg);
    }

    pub fn dispatchWideWriteRead2Norm(self: *const Runtime, host: HostCtx, ww: @FieldType(ir.Op, "wide_write"), wr1: @FieldType(ir.Op, "wide_read"), n1: @FieldType(ir.Op, "rmsnorm"), wr2: @FieldType(ir.Op, "wide_read"), n2: @FieldType(ir.Op, "rmsnorm"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        const nw1_id = try validateFusedNorm(wr1, n1);
        const nw2_id = try validateFusedNorm(wr2, n2);
        if (ww.stream_count != wr1.stream_count or ww.streams.state != wr1.streams.state or ww.streams.col != wr1.streams.col or ww.delta.width != wr1.out.width)
            return error.InvalidWideWriteShape;
        if (wr1.stream_count != wr2.stream_count or wr1.out.width != wr2.out.width or wr1.streams.state != wr2.streams.state or wr1.streams.col != wr2.streams.col)
            return error.InvalidWideReadShape;
        const wl = try unquantizedWeight(host, ww.write_logit);
        const ret = try unquantizedWeight(host, ww.retention_logit);
        const rl1 = try unquantizedWeight(host, wr1.read_logit);
        const nw1 = try unquantizedWeight(host, nw1_id);
        const rl2 = try unquantizedWeight(host, wr2.read_logit);
        const nw2 = try unquantizedWeight(host, nw2_id);
        const st = host.words(ww.streams);
        const d1 = host.words(ww.delta);
        const d2 = if (ww.delta2) |v| host.words(v) else ViewWords{ .off = 0, .stride = 0 };
        const y1 = host.words(n1.out);
        const y2 = host.words(n2.out);
        const has_d2: u32 = if (ww.delta2 != null) 0x10000 else 0;
        const p: gpu.NemoParams = .{
            .addr0 = wl.w.tensor.offset,
            .addr1 = ret.w.tensor.offset,
            .addr2 = rl1.w.tensor.offset,
            .addr3 = nw1.w.tensor.offset,
            .addr4 = rl2.w.tensor.offset,
            .addr5 = nw2.w.tensor.offset,
            .rows = rows,
            .row0 = row0,
            .n = ww.delta.width,
            .k = ww.stream_count,
            .x_off = st.off,
            .x_stride = st.stride,
            .y_off = d1.off,
            .y_stride = d1.stride,
            .z_off = d2.off,
            .z_stride = d2.stride,
            .w_off = y1.off,
            .w_stride = y1.stride,
            .u_off = y2.off,
            .v_off = y2.stride,
            .flags = (wl.dt & 3) | ((ret.dt & 3) << 2) | ((rl1.dt & 3) << 4) | ((nw1.dt & 3) << 6) | ((rl2.dt & 3) << 8) | ((nw2.dt & 3) << 10) | has_d2,
            .eps = n1.eps,
            .aux0 = ww.max_forget,
            .aux1 = n2.eps,
        };
        const tg: usize = gpu.normThreads(ww.delta.width);
        const grid = try mulUsize(rows, tg);
        try gpu.dispatch(host.ctx, "mk_nemo_wide_write_read2_norm", &.{ host.arena, wl.w.buffer, ret.w.buffer, rl1.w.buffer, nw1.w.buffer, rl2.w.buffer, nw2.w.buffer }, &p, grid, tg);
    }

    pub fn dispatchWideWrite(self: *const Runtime, host: HostCtx, op: @FieldType(ir.Op, "wide_write"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        if (op.stream_count == 0 or op.stream_count > max_streams) return error.InvalidStreamCount;
        if (op.delta.width == 0) return error.InvalidWideWriteShape;
        const wl = try unquantizedWeight(host, op.write_logit);
        const ret = try unquantizedWeight(host, op.retention_logit);
        const st = host.words(op.streams);
        const d1 = host.words(op.delta);
        const d2 = if (op.delta2) |v| host.words(v) else ViewWords{ .off = 0, .stride = 0 };
        const has_d2: u32 = if (op.delta2 != null) 16 else 0;
        const p: gpu.NemoParams = .{ .addr0 = wl.w.tensor.offset, .addr1 = ret.w.tensor.offset, .rows = rows, .row0 = row0, .n = op.delta.width, .k = op.stream_count, .x_off = st.off, .x_stride = st.stride, .y_off = d1.off, .y_stride = d1.stride, .z_off = d2.off, .z_stride = d2.stride, .flags = (wl.dt & 3) | ((ret.dt & 3) << 2) | has_d2, .aux0 = op.max_forget };
        const vec4_ok = op.delta.width % 4 == 0 and st.off % 4 == 0 and st.stride % 4 == 0 and d1.off % 4 == 0 and d1.stride % 4 == 0 and
            (op.delta2 == null or (d2.off % 4 == 0 and d2.stride % 4 == 0));
        if (vec4_ok) {
            const grid = try mulUsize(rows, op.delta.width / 4);
            try gpu.dispatch(host.ctx, "mk_nemo_wide_write_vec4", &.{ host.arena, wl.w.buffer, ret.w.buffer }, &p, grid, @min(grid, 256));
        } else {
            const grid = try mulUsize(rows, op.delta.width);
            try gpu.dispatch(host.ctx, "mk_nemo_wide_write", &.{ host.arena, wl.w.buffer, ret.w.buffer }, &p, grid, @min(grid, 256));
        }
    }

    pub fn dispatchClampedRelu2(self: *const Runtime, host: HostCtx, op: @FieldType(ir.Op, "clamped_relu2"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        if (op.x.width == 0 or op.x.width != op.out.width) return error.InvalidActivationShape;
        const x = host.words(op.x);
        const y = host.words(op.out);
        const p: gpu.NemoParams = .{ .rows = rows, .row0 = row0, .n = op.x.width, .x_off = x.off, .x_stride = x.stride, .y_off = y.off, .y_stride = y.stride, .flags = if (op.round_before_square == .bf16) 1 else 0, .aux0 = op.clamp_scale };
        const grid = try mulUsize(rows, op.x.width);
        try gpu.dispatch(host.ctx, "mk_nemo_clamped_relu2", &.{host.arena}, &p, grid, @min(grid, 256));
    }

    pub fn dispatchRouteTopk(self: *const Runtime, host: HostCtx, op: @FieldType(ir.Op, "route_topk"), row0: u32, rows: u32) !void {
        _ = self;
        if (rows == 0) return;
        if (op.experts == 0 or op.experts > max_route_experts or op.top_k == 0 or op.top_k > max_route_topk or op.top_k > op.experts) return error.InvalidRouterConfig;
        const corr = try unquantizedWeight(host, op.correction);
        const x = host.words(op.logits);
        const y = host.words(op.out);
        const p: gpu.NemoParams = .{ .addr0 = corr.w.tensor.offset, .rows = rows, .row0 = row0, .n = op.experts, .topk = op.top_k, .x_off = x.off, .x_stride = x.stride, .y_off = y.off, .y_stride = y.stride, .flags = corr.dt & 3, .eps = op.eps, .scale = op.scale };
        if (op.experts <= 512 and op.top_k <= 16) {
            try gpu.dispatch(host.ctx, "mk_nemo_route_topk_fast", &.{ host.arena, corr.w.buffer }, &p, try mulUsize(rows, 256), 256);
        } else {
            try gpu.dispatch(host.ctx, "mk_nemo_route_topk", &.{ host.arena, corr.w.buffer }, &p, try mulUsize(rows, 256), 256);
        }
    }

    pub fn dispatchMxfp4Up(self: *Runtime, host: HostCtx, op_idx: usize, op: @FieldType(ir.Op, "mxfp4_expert_up"), row0: u32, rows: u32, use_mxfp4_fused: bool, use_nax: bool) !bool {
        if (rows == 0) {
            self.resetStepState();
            return false;
        }
        if (op.top_k == 0 or op.hidden % 32 != 0) {
            self.resetStepState();
            return error.InvalidExpertGeometry;
        }
        const t = try self.expertTable(op_idx, op.experts, op.intermediate, op.hidden);
        const x = host.words(op.x);
        const r = host.words(op.routes);
        self.dedup_pending = null;
        if (use_mxfp4_fused) {
            if (self.moe_prefill) |*mp| {
                if (mp.canGroupUp(op, rows)) {
                    try mp.dispatchGroupedUp(
                        host.ctx,
                        host.arena,
                        t,
                        op,
                        .{ .off = x.off, .stride = x.stride },
                        .{ .off = r.off, .stride = r.stride },
                        row0,
                        rows,
                        use_nax,
                        self.moe_fp4_pair_ok[op_idx],
                    );
                    return true;
                }
                mp.clearPending();
            }
            if (rows >= 4 and rows <= 8 and @as(u64, rows) * op.top_k <= 80 and op.top_k <= 16 and op.hidden % 32 == 0 and op.intermediate % 32 == 0) {
                if (self.dedup_meta) |dm| if (self.dedup_indirect) |di| if (self.dedup_y_part != null) {
                    const y = host.words(op.out);
                    const dp: gpu.NemoParams = .{
                        .rows = rows,
                        .row0 = row0,
                        .n = op.hidden,
                        .m = op.intermediate,
                        .k = op.experts,
                        .topk = op.top_k,
                        .x_off = x.off,
                        .x_stride = x.stride,
                        .z_off = r.off,
                        .z_stride = r.stride,
                        .y_off = y.off,
                        .y_stride = y.stride,
                        .flags = if (op.round_before_square == .bf16) 1 else 0,
                        .aux0 = op.clamp_scale,
                    };
                    try gpu.dispatch(host.ctx, "mk_nemo_moe_dedup_small", &.{ host.arena, dm, di }, &dp, 128, 128);
                    var seq_ctx = host.ctx;
                    seq_ctx.nano_dispatch_flags = null;
                    try gpu.dispatchIndirect(seq_ctx, "mk_nemo_mxfp4_up_dedup_t8", &.{ host.arena, t.weight_addrs, t.scale_addrs, t.weight_addrs, dm }, &dp, di, 0, 32);
                    self.dedup_pending = .{
                        .out_view = op.out,
                        .routes = op.routes,
                        .row0 = row0,
                        .rows = rows,
                        .experts = op.experts,
                        .top_k = op.top_k,
                        .intermediate = op.intermediate,
                        .hidden = op.hidden,
                    };
                    return true;
                };
            }
        } else {
            self.resetStepState();
        }
        const y = host.words(op.out);
        const p: gpu.NemoParams = .{ .rows = rows, .row0 = row0, .n = op.hidden, .m = op.intermediate, .k = op.experts, .topk = op.top_k, .x_off = x.off, .x_stride = x.stride, .z_off = r.off, .z_stride = r.stride, .y_off = y.off, .y_stride = y.stride, .flags = if (op.round_before_square == .bf16) 1 else 0, .aux0 = op.clamp_scale };
        const grid = try mulUsize(try mulUsize(try mulUsize(rows, op.top_k), (op.intermediate + 3) / 4), 32);
        const up_kernel: [:0]const u8 = if (op.hidden >= 1024) "mk_nemo_mxfp4_up_k1024_al16" else "mk_nemo_mxfp4_up";
        try gpu.dispatch(host.ctx, up_kernel, &.{ host.arena, t.weight_addrs, t.scale_addrs, t.weight_addrs }, &p, grid, @min(grid, 64));
        return false;
    }

    pub fn dispatchMxfp4Down(self: *Runtime, host: HostCtx, op_idx: usize, op: @FieldType(ir.Op, "mxfp4_expert_down"), row0: u32, rows: u32, use_nax: bool) !bool {
        if (rows == 0) {
            self.resetStepState();
            return false;
        }
        if (op.top_k == 0 or op.top_k > max_route_topk or op.intermediate % 32 != 0) {
            self.resetStepState();
            return error.InvalidExpertGeometry;
        }
        const t = try self.expertTable(op_idx, op.experts, op.hidden, op.intermediate);
        const r = host.words(op.routes);
        const y = host.words(op.out);
        if (self.moe_prefill) |*mp| {
            if (mp.pendingMatch(op, row0, rows)) {
                self.dedup_pending = null;
                try mp.dispatchGroupedDown(
                    host.ctx,
                    host.arena,
                    t,
                    op,
                    .{ .off = r.off, .stride = r.stride },
                    .{ .off = y.off, .stride = y.stride },
                    row0,
                    rows,
                    use_nax,
                );
                return true;
            }
            mp.clearPending();
        }
        if (self.dedup_pending) |pending| {
            self.dedup_pending = null;
            if (pending.matches(op, row0, rows)) {
                const dm = self.dedup_meta orelse return error.MissingDedupScratch;
                const di = self.dedup_indirect orelse return error.MissingDedupScratch;
                const yp = self.dedup_y_part orelse return error.MissingDedupScratch;
                const x = host.words(op.x);
                const dp: gpu.NemoParams = .{
                    .rows = rows,
                    .row0 = row0,
                    .n = op.intermediate,
                    .m = op.hidden,
                    .k = op.experts,
                    .topk = op.top_k,
                    .x_off = x.off,
                    .x_stride = x.stride,
                    .z_off = r.off,
                    .z_stride = r.stride,
                    .y_off = y.off,
                    .y_stride = y.stride,
                };
                try gpu.dispatchIndirect(host.ctx, "mk_nemo_mxfp4_down_dedup_t8", &.{ host.arena, t.weight_addrs, t.scale_addrs, t.weight_addrs, dm, yp }, &dp, di, 16, 32);
                var seq_ctx = host.ctx;
                seq_ctx.nano_dispatch_flags = null;
                const sum_grid = try mulUsize(rows, op.hidden);
                try gpu.dispatch(seq_ctx, "mk_nemo_moe_sum_small", &.{ host.arena, yp }, &dp, sum_grid, @min(sum_grid, 256));
                return true;
            }
        }
        const x = host.words(op.x);
        const p: gpu.NemoParams = .{ .rows = rows, .row0 = row0, .n = op.intermediate, .m = op.hidden, .k = op.experts, .topk = op.top_k, .x_off = x.off, .x_stride = x.stride, .z_off = r.off, .z_stride = r.stride, .y_off = y.off, .y_stride = y.stride };
        const tg: usize = try mulUsize(op.top_k, 32);
        const grid = try mulUsize(try mulUsize(rows, op.hidden), tg);
        try gpu.dispatch(host.ctx, "mk_nemo_mxfp4_down_reduce", &.{ host.arena, t.weight_addrs, t.scale_addrs, t.weight_addrs }, &p, grid, tg);
        return false;
    }

    pub fn dispatchGdp(self: *const Runtime, host: HostCtx, op_idx: usize, op: @FieldType(ir.Op, "gdp_recurrence"), pos: u32, row0: u32, rows: u32, use_gdp_wy: bool, state_hist: ?metal.Buffer) !void {
        if (rows == 0) return;
        if (op.conv_taps == 0 or op.conv_taps > max_gdp_conv_taps or op.num_householder == 0) return error.InvalidGdpConfig;
        if (op.k_heads == 0 or op.v_heads == 0 or op.v_heads % op.k_heads != 0) return error.InvalidGdpConfig;
        if (op.k_head_dim == 0 or op.k_head_dim % 32 != 0 or op.k_head_dim > max_gdp_k_dim) return error.InvalidGdpConfig;
        if (op.v_head_dim == 0 or op.v_head_dim % 32 != 0 or op.v_head_dim > max_gdp_v_dim) return error.InvalidGdpConfig;
        _ = try addU32(pos, try addU32(row0, rows));

        const state = try cacheBuf(host, op.state);
        const q_ring = try cacheBuf(host, op.q_conv_ring);
        const k_ring = try cacheBuf(host, op.k_conv_ring);
        const v_ring = try cacheBuf(host, op.v_conv_ring);
        const q_cap = try cacheCap(host, op.q_conv_ring);
        const k_cap = try cacheCap(host, op.k_conv_ring);
        const v_cap = try cacheCap(host, op.v_conv_ring);
        if (q_cap == 0 or q_cap < op.conv_taps - 1 or k_cap == 0 or k_cap < op.conv_taps - 1 or v_cap == 0 or v_cap < op.conv_taps - 1)
            return error.InvalidRingCapacity;
        const conv_w = try resolveGdpConvWeights(host.bound, op);
        const qw = conv_w.qw;
        const kw = conv_w.kw;
        const vw = conv_w.vw;
        const a_log = try unquantizedWeight(host, op.a_log);
        const dt_bias = try unquantizedWeight(host, op.dt_bias);
        const norm_w = try unquantizedWeight(host, op.norm_weight);
        const q = host.words(op.q);
        const k = host.words(op.k);
        const v = host.words(op.v);
        const out = host.words(op.out);
        const tg: usize = try mulUsize(op.v_head_dim, 8);
        const verify_ok = rows >= 2 and rows <= 16 and op.k_heads == op.v_heads and op.k_head_dim == 128 and op.v_head_dim <= 64 and op.num_householder <= 4 and op.conv_taps <= 8 and op.num_householder * op.v_head_dim <= 256 and q_cap >= op.conv_taps and k_cap >= op.conv_taps and v_cap >= op.conv_taps;
        if (verify_ok) {
            if (self.gdp_w_ptrs) |w_ptrs| {
                if (op_idx < self.gdp_slots.len) {
                    if (self.gdp_slots[op_idx]) |slot| {
                        const base = try std.math.mul(u32, slot, 6);
                        const snap_bit: u32 = if (state_hist != null) 4096 else 0;
                        const fp: gpu.NemoParams = .{
                            .addr0 = q_cap,
                            .addr1 = k_cap,
                            .addr2 = v_cap,
                            .addr3 = packView(host.words(op.beta)),
                            .addr4 = packView(host.words(op.decay)),
                            .addr5 = packView(host.words(op.gate)),
                            .rows = rows,
                            .row0 = row0,
                            .pos = pos,
                            .heads = op.k_heads,
                            .kv_heads = op.v_heads,
                            .dim = op.k_head_dim,
                            .v_dim = op.v_head_dim,
                            .k = op.num_householder,
                            .x_off = q.off,
                            .x_stride = q.stride,
                            .y_off = k.off,
                            .y_stride = k.stride,
                            .z_off = v.off,
                            .z_stride = v.stride,
                            .w_off = out.off,
                            .w_stride = out.stride,
                            .u_off = op.conv_taps,
                            .v_off = base,
                            .flags = (a_log.dt & 3) | ((dt_bias.dt & 3) << 2) | ((norm_w.dt & 3) << 4) | ((qw.dt & 3) << 6) | ((kw.dt & 3) << 8) | ((vw.dt & 3) << 10) | snap_bit,
                            .eps = op.eps,
                            .scale = op.norm_eps,
                            .aux0 = op.decay_lb,
                        };
                        try gpu.dispatch(host.ctx, "mk_nemo_gdp_conv_wy_verify", &.{ host.arena, state, q_ring, k_ring, v_ring, w_ptrs, state_hist orelse state }, &fp, try mulUsize(op.v_heads, tg), tg);
                        return;
                    }
                }
            }
        }
        if (rows >= 2 and use_gdp_wy) {
            if (self.gdp_prefill) |*gp| {
                if (gp.canRun(op, rows)) {
                    const beta = host.words(op.beta);
                    const decay = host.words(op.decay);
                    const gate = host.words(op.gate);
                    try gp.dispatchPrefill(.{
                        .ctx = host.ctx,
                        .arena = host.arena,
                        .state = state,
                        .q_ring = .{ .buf = q_ring, .cap = q_cap },
                        .k_ring = .{ .buf = k_ring, .cap = k_cap },
                        .v_ring = .{ .buf = v_ring, .cap = v_cap },
                        .q_w = .{ .buf = qw.w.buffer, .off = conv_w.q_off, .dt = qw.dt },
                        .k_w = .{ .buf = kw.w.buffer, .off = conv_w.k_off, .dt = kw.dt },
                        .v_w = .{ .buf = vw.w.buffer, .off = conv_w.v_off, .dt = vw.dt },
                        .a_log = .{ .buf = a_log.w.buffer, .off = a_log.w.tensor.offset, .dt = a_log.dt },
                        .dt_bias = .{ .buf = dt_bias.w.buffer, .off = dt_bias.w.tensor.offset, .dt = dt_bias.dt },
                        .norm_w = .{ .buf = norm_w.w.buffer, .off = norm_w.w.tensor.offset, .dt = norm_w.dt },
                        .q = .{ .off = q.off, .stride = q.stride },
                        .k = .{ .off = k.off, .stride = k.stride },
                        .v = .{ .off = v.off, .stride = v.stride },
                        .beta = .{ .off = beta.off, .stride = beta.stride },
                        .decay = .{ .off = decay.off, .stride = decay.stride },
                        .gate = .{ .off = gate.off, .stride = gate.stride },
                        .out = .{ .off = out.off, .stride = out.stride },
                        .op = op,
                        .pos = pos,
                        .row0 = row0,
                        .rows = rows,
                        .state_hist = state_hist,
                    });
                    return;
                }
            }
        }
        if (state_hist != null) return error.UnsupportedGdpSnapshot;

        const fused_ok = rows == 1 and op.k_head_dim == 128 and op.v_head_dim <= 64 and op.num_householder <= 4 and op.conv_taps <= 8 and op.num_householder * op.v_head_dim <= 256 and q_cap >= op.conv_taps and k_cap >= op.conv_taps and v_cap >= op.conv_taps;
        if (fused_ok) {
            if (self.gdp_w_ptrs) |w_ptrs| {
                if (op_idx < self.gdp_slots.len) {
                    if (self.gdp_slots[op_idx]) |slot| {
                        const base = try std.math.mul(u32, slot, 6);
                        const fp: gpu.NemoParams = .{
                            .addr0 = q_cap,
                            .addr1 = k_cap,
                            .addr2 = v_cap,
                            .addr3 = packView(host.words(op.beta)),
                            .addr4 = packView(host.words(op.decay)),
                            .addr5 = packView(host.words(op.gate)),
                            .rows = 1,
                            .row0 = row0,
                            .pos = pos,
                            .heads = op.k_heads,
                            .kv_heads = op.v_heads,
                            .dim = op.k_head_dim,
                            .v_dim = op.v_head_dim,
                            .k = op.num_householder,
                            .x_off = q.off,
                            .x_stride = q.stride,
                            .y_off = k.off,
                            .y_stride = k.stride,
                            .z_off = v.off,
                            .z_stride = v.stride,
                            .w_off = out.off,
                            .w_stride = out.stride,
                            .u_off = op.conv_taps,
                            .v_off = base,
                            .flags = (a_log.dt & 3) | ((dt_bias.dt & 3) << 2) | ((norm_w.dt & 3) << 4) | ((qw.dt & 3) << 6) | ((kw.dt & 3) << 8) | ((vw.dt & 3) << 10),
                            .eps = op.eps,
                            .scale = op.norm_eps,
                            .aux0 = op.decay_lb,
                        };
                        try gpu.dispatch(host.ctx, "mk_nemo_gdp_conv_step", &.{ host.arena, state, q_ring, k_ring, v_ring, w_ptrs }, &fp, try mulUsize(op.v_heads, tg), tg);
                        return;
                    }
                }
            }
        }

        const conv_p: gpu.NemoParams = .{
            .addr0 = conv_w.q_off,
            .addr1 = conv_w.k_off,
            .addr2 = conv_w.v_off,
            .addr3 = (@as(u64, q_cap) << 32) | @as(u64, k_cap),
            .addr4 = v_cap,
            .rows = rows,
            .row0 = row0,
            .pos = pos,
            .n = op.q.width,
            .m = op.k.width,
            .dim = op.v.width,
            .k = op.conv_taps,
            .x_off = q.off,
            .x_stride = q.stride,
            .y_off = k.off,
            .y_stride = k.stride,
            .z_off = v.off,
            .z_stride = v.stride,
            .flags = (qw.dt & 3) | ((kw.dt & 3) << 2) | ((vw.dt & 3) << 4),
        };
        const conv_grid: usize = @as(usize, op.q.width) + op.k.width + op.v.width;
        try gpu.dispatch(host.ctx, "mk_nemo_gdp_conv3_silu", &.{ host.arena, q_ring, k_ring, v_ring, qw.w.buffer, kw.w.buffer, vw.w.buffer }, &conv_p, conv_grid, @min(conv_grid, 256));

        var seq_ctx = host.ctx;
        seq_ctx.nano_dispatch_flags = null;
        const p: gpu.NemoParams = .{
            .addr0 = a_log.w.tensor.offset,
            .addr1 = dt_bias.w.tensor.offset,
            .addr2 = norm_w.w.tensor.offset,
            .addr3 = packView(host.words(op.beta)),
            .addr4 = packView(host.words(op.decay)),
            .addr5 = packView(host.words(op.gate)),
            .rows = rows,
            .row0 = row0,
            .heads = op.k_heads,
            .kv_heads = op.v_heads,
            .dim = op.k_head_dim,
            .v_dim = op.v_head_dim,
            .k = op.num_householder,
            .x_off = q.off,
            .x_stride = q.stride,
            .y_off = k.off,
            .y_stride = k.stride,
            .z_off = v.off,
            .z_stride = v.stride,
            .w_off = out.off,
            .w_stride = out.stride,
            .flags = (a_log.dt & 3) | ((dt_bias.dt & 3) << 2) | ((norm_w.dt & 3) << 4),
            .eps = op.eps,
            .scale = op.norm_eps,
            .aux0 = op.decay_lb,
        };
        try gpu.dispatch(seq_ctx, "mk_nemo_gdp_step", &.{ host.arena, state, a_log.w.buffer, dt_bias.w.buffer, norm_w.w.buffer }, &p, try mulUsize(op.v_heads, tg), tg);
    }

    pub fn dispatchDsaSparseMqa(self: *Runtime, host: HostCtx, op: @FieldType(ir.Op, "dsa_sparse_mqa"), pos: u32, row0: u32, rows: u32, use_nax: bool) !void {
        if (rows == 0) return;
        try validateDsaOp(op);
        if (self.dsa_bf16) |*bf16| {
            const q = host.words(op.q);
            const k = host.words(op.k);
            const v = host.words(op.v);
            const iq = host.words(op.idx_q);
            const ik = host.words(op.idx_k);
            const iw = host.words(op.idx_weights);
            const out = host.words(op.out);
            try bf16.dispatchBf16(.{
                .ctx = host.ctx,
                .arena = host.arena,
                .k_cache = try cacheBuf(host, op.k_cache),
                .v_cache = try cacheBuf(host, op.v_cache),
                .idx_k_cache = try cacheBuf(host, op.idx_k_cache),
                .k_cap = try cacheCap(host, op.k_cache),
                .v_cap = try cacheCap(host, op.v_cache),
                .idx_k_cap = try cacheCap(host, op.idx_k_cache),
                .q = .{ .off = q.off, .stride = q.stride },
                .k = .{ .off = k.off, .stride = k.stride },
                .v = .{ .off = v.off, .stride = v.stride },
                .idx_q = .{ .off = iq.off, .stride = iq.stride },
                .idx_k = .{ .off = ik.off, .stride = ik.stride },
                .idx_weights = .{ .off = iw.off, .stride = iw.stride },
                .out = .{ .off = out.off, .stride = out.stride },
                .op = op,
                .pos = pos,
                .row0 = row0,
                .rows = rows,
                .use_nax = use_nax,
            });
            return;
        }
        const selected_buf = self.dsa_selected orelse return error.MissingDsaScratch;
        const partials_buf = self.dsa_partials orelse return error.MissingDsaScratch;
        const scores_buf = self.dsa_scores orelse return error.MissingDsaScratch;
        if (op.topk > self.dsa_max_topk or op.heads > self.dsa_max_heads or op.dim > self.dsa_max_dim) return error.DsaScratchTooSmall;

        const k_cache = try cacheBuf(host, op.k_cache);
        const v_cache = try cacheBuf(host, op.v_cache);
        const idx_k_cache = try cacheBuf(host, op.idx_k_cache);
        const kv_len = try addU32(pos, try addU32(row0, rows));
        if (kv_len > try cacheCap(host, op.k_cache) or kv_len > try cacheCap(host, op.v_cache) or kv_len > try cacheCap(host, op.idx_k_cache))
            return error.ContextExceeded;
        if (kv_len > self.dsa_scores_cap) return error.DsaScratchTooSmall;

        const k = host.words(op.k);
        const v = host.words(op.v);
        const idx_k = host.words(op.idx_k);
        const app_p: gpu.NemoParams = .{ .rows = rows, .row0 = row0, .pos = pos, .n = op.k.width, .m = op.idx_k.width, .x_off = k.off, .x_stride = k.stride, .y_off = v.off, .y_stride = v.stride, .z_off = idx_k.off, .z_stride = idx_k.stride };
        const app_grid = try mulUsize(rows, @max(op.k.width, op.idx_k.width));
        try gpu.dispatch(host.ctx, "mk_nemo_dsa_append", &.{ host.arena, k_cache, v_cache, idx_k_cache }, &app_p, app_grid, @min(app_grid, 256));

        var seq_ctx = host.ctx;
        seq_ctx.nano_dispatch_flags = null;
        const score_scale: f32 = (1.0 / @sqrt(@as(f32, @floatFromInt(op.idx_dim)))) * (1.0 / @sqrt(@as(f32, @floatFromInt(op.idx_heads))));
        const q = host.words(op.q);
        const iq = host.words(op.idx_q);
        const iw = host.words(op.idx_weights);
        const out = host.words(op.out);
        const q_per_kv = op.heads / op.kv_heads;

        var off: u32 = 0;
        while (off < rows) {
            const sub_row0 = row0 + off;
            const sub_rows = @min(self.score_chunk, rows - off);
            const sub_kv_len = pos + sub_row0 + sub_rows;
            const use_sparse = sub_kv_len > op.topk;
            if (use_sparse) {
                const sc_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .pos = pos, .n = sub_kv_len, .idx_heads = op.idx_heads, .dim = op.idx_dim, .capacity = self.dsa_scores_cap, .x_off = iq.off, .x_stride = iq.stride, .y_off = iw.off, .y_stride = iw.stride, .scale = score_scale };
                const sc_grid = try mulUsize(sub_kv_len, 32);
                try gpu.dispatch(seq_ctx, "mk_nemo_dsa_score", &.{ host.arena, idx_k_cache, scores_buf }, &sc_p, sc_grid, @min(sc_grid, 128));
                const tk_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .pos = pos, .n = sub_kv_len, .topk = op.topk, .capacity = self.dsa_scores_cap };
                try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk", &.{ scores_buf, selected_buf }, &tk_p, try mulUsize(sub_rows, 256), 256);
            }

            // Kernel selects sparse per-row iff valid_len > topk; use exact chunk upper bound for split sizing.
            const q_tg: u32 = if (op.dim == 256 and sub_rows <= 4) 1 else @min(q_per_kv, dsa_q_tg_cap);
            const q_groups = (q_per_kv + q_tg - 1) / q_tg;
            const mqa_tg: usize = try mulUsize(q_tg, 32);
            const max_eff_len: u32 = @min(sub_kv_len, op.topk);
            const split_chunk: u32 = if (sub_rows <= 4) 32 else dsa_split_chunk;
            const splits: u32 = if (sub_rows <= dsa_max_splitk_rows and max_eff_len >= split_chunk) @min(max_dsa_splits, (max_eff_len + split_chunk - 1) / split_chunk) else 1;
            const mqa_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .pos = pos, .heads = op.heads, .kv_heads = op.kv_heads, .dim = op.dim, .topk = op.topk, .k = splits, .x_off = q.off, .x_stride = q.stride, .y_off = out.off, .y_stride = out.stride, .u_off = q_tg, .flags = if (use_sparse) 1 else 0, .scale = op.scale };
            const mqa_grid = try mulUsize(try mulUsize(try mulUsize(sub_rows, op.kv_heads), try mulUsize(q_groups, splits)), mqa_tg);
            const mqa_kernel: [:0]const u8 = if (op.dim == 256) "mk_nemo_sparse_mqa_d256" else "mk_nemo_sparse_mqa";
            try gpu.dispatch(seq_ctx, mqa_kernel, &.{ host.arena, k_cache, v_cache, selected_buf, partials_buf }, &mqa_p, mqa_grid, mqa_tg);
            if (splits > 1) {
                const mg_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .heads = op.heads, .dim = op.dim, .k = splits, .y_off = out.off, .y_stride = out.stride };
                const mg_grid = try mulUsize(try mulUsize(sub_rows, op.heads), 32);
                try gpu.dispatch(seq_ctx, "mk_nemo_mqa_merge", &.{ partials_buf, host.arena }, &mg_p, mg_grid, @min(mg_grid, 128));
            }
            off += sub_rows;
        }
    }
};
