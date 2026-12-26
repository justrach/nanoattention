//! Pre-allocated BF16 DSA scratch buffers and typed Metal dispatcher for Mistral 5.
//! Pairs with `src/mega/nemo_dsa.metal` (pure MSL 3) and `src/mega/nemo_mpp_dsa.metal`
//! (MSL 4.0 MPP NAX) with zero dependency on `nemo_exec.zig`.
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const metal = @import("weights").metal;

pub const max_score_elems: usize = 1 << 27; // 134,217,728 BF16 elems = 256 MiB
pub const max_score_bytes: usize = max_score_elems * @sizeOf(u16);
pub const max_selected_rows_cap: u32 = 512;
pub const max_dsa_idx_heads: u32 = 8;
pub const max_dsa_dim: u32 = 256;
pub const max_dsa_splits: u32 = 32;
pub const dsa_split_chunk: u32 = 64;
pub const dsa_max_splitk_rows: u32 = 8;
pub const dsa_q_tg_cap: u32 = 16;
pub const rp_max_nb: u32 = 64;
pub const rp_threads: u32 = 256;
pub const rp_min_kv_len: u32 = 65536;
/// Matches `nemo_dsa.metal`: hist_hi[256]+hist_lo[256]+state[16]+blk[64*2]+thr[64*256*2].
pub const rp_scratch_words: usize = 256 + 256 + 16 + rp_max_nb * 2 + rp_max_nb * rp_threads * 2;

pub const ViewWords = struct { off: u32, stride: u32 };

pub const Args = struct {
    ctx: metal.Context,
    arena: metal.Buffer,
    k_cache: metal.Buffer,
    v_cache: metal.Buffer,
    idx_k_cache: metal.Buffer,
    k_cap: u32,
    v_cap: u32,
    idx_k_cap: u32,
    q: ViewWords,
    k: ViewWords,
    v: ViewWords,
    idx_q: ViewWords,
    idx_k: ViewWords,
    idx_weights: ViewWords,
    out: ViewWords,
    op: @FieldType(ir.Op, "dsa_sparse_mqa"),
    pos: u32,
    row0: u32,
    rows: u32,
    use_nax: bool,
};

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.NemoSizeOverflow;
}

fn addU32(a: u32, b: u32) !u32 {
    return std.math.add(u32, a, b) catch return error.ContextExceeded;
}

fn validateOp(op: @FieldType(ir.Op, "dsa_sparse_mqa")) !void {
    if (op.heads == 0 or op.kv_heads == 0 or op.heads % op.kv_heads != 0) return error.InvalidDsaConfig;
    if (op.dim != max_dsa_dim) return error.UnsupportedDsaDim;
    if (op.idx_heads == 0 or op.idx_heads > max_dsa_idx_heads) return error.InvalidDsaConfig;
    if (op.idx_dim == 0 or op.idx_dim % 4 != 0 or op.topk == 0) return error.InvalidDsaConfig;
}

pub const Scratch = struct {
    scores_bf16: ?metal.Buffer = null,
    scores_cap_elems: usize = 0,
    scores_stride: u32 = 0,
    selected: ?metal.Buffer = null,
    partials: ?metal.Buffer = null,
    rp_scratch: ?metal.Buffer = null,
    max_chunk: u32 = 0,
    max_heads: u32 = 0,
    max_dim: u32 = 0,
    max_topk: u32 = 0,

    /// Pre-allocate BF16 DSA scratch sized for initial `context` (scores capped at 256 MiB).
    pub fn init(ctx: metal.Context, batch: u32, context: u32, max_heads: u32, max_dim: u32, max_topk: u32) !?Scratch {
        if (batch == 0 or max_heads == 0 or max_dim == 0 or max_topk == 0) return null;
        const init_ctx: u32 = @max(context, 1);
        if (@as(usize, init_ctx) > max_score_elems) return error.DsaScoreBufferTooLarge;
        const max_chunk: u32 = @min(batch, max_selected_rows_cap);
        const init_rows: usize = @max(@as(usize, 1), @min(@as(usize, max_chunk), max_score_elems / @as(usize, init_ctx)));
        const scores_elems = try mulUsize(init_rows, init_ctx);
        const selected_words = try mulUsize(max_chunk, max_topk);
        const partials_dim = std.math.add(usize, max_dim, 2) catch return error.NemoSizeOverflow;
        const partials_words = try mulUsize(dsa_max_splitk_rows, try mulUsize(max_heads, try mulUsize(max_dsa_splits, partials_dim)));

        const scores_bf16 = try ctx.allocBytes(try mulUsize(scores_elems, @sizeOf(u16)));
        errdefer scores_bf16.deinit();
        const selected = try ctx.alloc(selected_words);
        errdefer selected.deinit();
        const partials = try ctx.alloc(partials_words);
        errdefer partials.deinit();
        const rp_scratch = try ctx.alloc(rp_scratch_words);
        errdefer rp_scratch.deinit();

        return .{
            .scores_bf16 = scores_bf16,
            .scores_cap_elems = scores_elems,
            .scores_stride = init_ctx,
            .selected = selected,
            .partials = partials,
            .rp_scratch = rp_scratch,
            .max_chunk = max_chunk,
            .max_heads = max_heads,
            .max_dim = max_dim,
            .max_topk = max_topk,
        };
    }

    pub fn deinit(self: *Scratch) void {
        if (self.rp_scratch) |b| b.deinit();
        if (self.partials) |b| b.deinit();
        if (self.selected) |b| b.deinit();
        if (self.scores_bf16) |b| b.deinit();
        self.* = .{};
    }

    /// Declare all BF16 DSA scratch buffers resident inside an active command encoder.
    pub fn resident(self: *const Scratch, ctx: metal.Context) !void {
        if (self.scores_bf16) |b| try ctx.resident(b);
        if (self.selected) |b| try ctx.resident(b);
        if (self.partials) |b| try ctx.resident(b);
        if (self.rp_scratch) |b| try ctx.resident(b);
    }

    /// Grow `scores_bf16` (alloc-before-free) when `seq_cap > scores_stride`, capped at 256 MiB.
    /// Must be called from `ensureSequenceCapacity` before encoding kernels, never mid-CB.
    pub fn ensureCap(self: *Scratch, ctx: metal.Context, seq_cap: u32) !void {
        if (self.scores_bf16 == null) return error.MissingDsaScratch;
        if (seq_cap <= self.scores_stride) return;
        if (@as(usize, seq_cap) > max_score_elems) return error.DsaScoreBufferTooLarge;
        const target_rows: usize = @max(@as(usize, 1), @min(@as(usize, self.max_chunk), max_score_elems / @as(usize, seq_cap)));
        const new_elems = try mulUsize(target_rows, seq_cap);
        const new_buf = try ctx.allocBytes(try mulUsize(new_elems, @sizeOf(u16)));
        if (self.scores_bf16) |old| old.deinit();
        self.scores_bf16 = new_buf;
        self.scores_cap_elems = new_elems;
        self.scores_stride = seq_cap;
    }

    /// Shrink `scores_bf16` (alloc-before-free) when `seq_cap < scores_stride` and the
    /// target allocation is smaller; on OOM keeps the existing buffer cleanly.
    /// Must be called outside command encoding, never mid-CB.
    pub fn shrinkCap(self: *Scratch, ctx: metal.Context, seq_cap: u32) void {
        const old = self.scores_bf16 orelse return;
        const new_stride: u32 = @max(seq_cap, 1);
        if (new_stride >= self.scores_stride) return;
        if (@as(usize, new_stride) > max_score_elems) return;
        const target_rows: usize = @max(@as(usize, 1), @min(@as(usize, self.max_chunk), max_score_elems / @as(usize, new_stride)));
        const target_elems = std.math.mul(usize, target_rows, new_stride) catch return;
        if (target_elems >= self.scores_cap_elems) return;
        const target_bytes = std.math.mul(usize, target_elems, @sizeOf(u16)) catch return;
        const new_buf = ctx.allocBytes(target_bytes) catch return;
        old.deinit();
        self.scores_bf16 = new_buf;
        self.scores_cap_elems = target_elems;
        self.scores_stride = new_stride;
    }

    /// Encode BF16 KV/idx_k append -> optional score+radix topk -> NAX or BF16 split-KV MQA.
    /// Internal stages force sequential barriers (`nano_dispatch_flags = null`).
    pub fn dispatchBf16(self: *const Scratch, a: Args) !void {
        if (a.rows == 0) return;
        const op = a.op;
        try validateOp(op);
        const scores_buf = self.scores_bf16 orelse return error.MissingDsaScratch;
        const selected_buf = self.selected orelse return error.MissingDsaScratch;
        const partials_buf = self.partials orelse return error.MissingDsaScratch;
        const rp_buf = self.rp_scratch orelse return error.MissingDsaScratch;
        if (op.topk > self.max_topk or op.heads > self.max_heads or op.dim > self.max_dim) return error.DsaScratchTooSmall;
        const kv_len = try addU32(a.pos, try addU32(a.row0, a.rows));
        if (kv_len > a.k_cap or kv_len > a.v_cap or kv_len > a.idx_k_cap) return error.ContextExceeded;
        if (kv_len > self.scores_stride) return error.DsaScratchTooSmall;

        const app_p: gpu.NemoParams = .{
            .rows = a.rows,
            .row0 = a.row0,
            .pos = a.pos,
            .n = op.k.width,
            .m = op.idx_k.width,
            .x_off = a.k.off,
            .x_stride = a.k.stride,
            .y_off = a.v.off,
            .y_stride = a.v.stride,
            .z_off = a.idx_k.off,
            .z_stride = a.idx_k.stride,
        };
        const app_grid = try mulUsize(a.rows, @max(op.k.width, op.idx_k.width));
        try gpu.dispatch(a.ctx, "mk_nemo_dsa_append_bf16", &.{ a.arena, a.k_cache, a.v_cache, a.idx_k_cache }, &app_p, app_grid, @min(app_grid, 256));

        var seq_ctx = a.ctx;
        seq_ctx.nano_dispatch_flags = null;
        const score_scale: f32 = (1.0 / @sqrt(@as(f32, @floatFromInt(op.idx_dim)))) * (1.0 / @sqrt(@as(f32, @floatFromInt(op.idx_heads))));
        const q_per_kv = op.heads / op.kv_heads;

        var off: u32 = 0;
        while (off < a.rows) {
            const sub_row0 = a.row0 + off;
            const rem = a.rows - off;
            const base_kv = a.pos + sub_row0;
            const chunk_hi = @min(rem, self.max_chunk);
            var sub_rows: u32 = @intCast(@min(@as(usize, chunk_hi), self.scores_cap_elems / @as(usize, @max(base_kv + chunk_hi, 1))));
            if (sub_rows == 0) sub_rows = 1;
            if (sub_rows < rem and sub_rows > 64) sub_rows = (sub_rows / 64) * 64;
            const sub_kv_len = base_kv + sub_rows;
            const use_sparse = sub_kv_len > op.topk;
            if (use_sparse) {
                const sc_p: gpu.NemoParams = .{
                    .rows = sub_rows,
                    .row0 = sub_row0,
                    .pos = a.pos,
                    .n = sub_kv_len,
                    .idx_heads = op.idx_heads,
                    .dim = op.idx_dim,
                    .capacity = sub_kv_len,
                    .x_off = a.idx_q.off,
                    .x_stride = a.idx_q.stride,
                    .y_off = a.idx_weights.off,
                    .y_stride = a.idx_weights.stride,
                    .scale = score_scale,
                };
                if (a.use_nax and sub_rows >= 8 and op.idx_heads == 4 and op.idx_dim == 128) {
                    const m_tiles: usize = (@as(usize, sub_rows) + 63) / 64;
                    const n_tiles: usize = (@as(usize, sub_kv_len) + 63) / 64;
                    const sc_grid = try mulUsize(try mulUsize(m_tiles, n_tiles), 128);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_score_nax", &.{ a.arena, a.idx_k_cache, scores_buf }, &sc_p, sc_grid, 128);
                } else {
                    const sc_grid = try mulUsize((@as(usize, sub_kv_len) + 15) / 16, 32);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_score_h4_d128_bf16", &.{ a.arena, a.idx_k_cache, scores_buf }, &sc_p, sc_grid, @min(sc_grid, 128));
                }
                if (sub_rows == 1 and sub_kv_len >= rp_min_kv_len) {
                    const nb: u32 = @min(rp_max_nb, (sub_kv_len + 16383) / 16384);
                    const rp_p: gpu.NemoParams = .{ .rows = 1, .row0 = sub_row0, .pos = a.pos, .n = sub_kv_len, .m = nb, .topk = op.topk, .capacity = sub_kv_len };
                    const rp_grid = try mulUsize(nb, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_clear", &.{rp_buf}, &rp_p, rp_threads, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_hist_hi", &.{ scores_buf, rp_buf }, &rp_p, rp_grid, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_reduce_hi", &.{rp_buf}, &rp_p, rp_threads, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_hist_lo", &.{ scores_buf, rp_buf }, &rp_p, rp_grid, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_reduce_lo", &.{rp_buf}, &rp_p, rp_threads, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_count", &.{ scores_buf, rp_buf }, &rp_p, rp_grid, rp_threads);
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_rp_emit", &.{ scores_buf, selected_buf, rp_buf }, &rp_p, rp_grid, rp_threads);
                } else {
                    const tk_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .pos = a.pos, .n = sub_kv_len, .topk = op.topk, .capacity = sub_kv_len };
                    try gpu.dispatch(seq_ctx, "mk_nemo_dsa_topk_16bit", &.{ scores_buf, selected_buf }, &tk_p, try mulUsize(sub_rows, 512), 512);
                }
            }
            const use_mqa_nax = a.use_nax and sub_rows >= 4 and op.dim == 256 and op.kv_heads == 1 and op.heads % 16 == 0;
            if (use_mqa_nax) {
                const mqa_p: gpu.NemoParams = .{
                    .rows = sub_rows,
                    .row0 = sub_row0,
                    .pos = a.pos,
                    .heads = op.heads,
                    .kv_heads = op.kv_heads,
                    .dim = op.dim,
                    .topk = op.topk,
                    .x_off = a.q.off,
                    .x_stride = a.q.stride,
                    .y_off = a.out.off,
                    .y_stride = a.out.stride,
                    .flags = if (use_sparse) 1 else 0,
                    .scale = op.scale,
                };
                try gpu.dispatch(seq_ctx, "mk_nemo_sparse_mqa_nax", &.{ a.arena, a.k_cache, a.v_cache, selected_buf }, &mqa_p, try mulUsize(try mulUsize(sub_rows, op.heads / 16), 64), 64);
            } else {
                const q_tg: u32 = if (sub_rows <= 4) 1 else @min(q_per_kv, dsa_q_tg_cap);
                const q_groups = (q_per_kv + q_tg - 1) / q_tg;
                const mqa_tg: usize = try mulUsize(q_tg, 32);
                const max_eff_len: u32 = @min(sub_kv_len, op.topk);
                const split_chunk: u32 = if (sub_rows <= 4) 32 else dsa_split_chunk;
                const splits: u32 = if (sub_rows <= dsa_max_splitk_rows and max_eff_len >= split_chunk) @min(max_dsa_splits, (max_eff_len + split_chunk - 1) / split_chunk) else 1;
                const mqa_p: gpu.NemoParams = .{
                    .rows = sub_rows,
                    .row0 = sub_row0,
                    .pos = a.pos,
                    .heads = op.heads,
                    .kv_heads = op.kv_heads,
                    .dim = op.dim,
                    .topk = op.topk,
                    .k = splits,
                    .x_off = a.q.off,
                    .x_stride = a.q.stride,
                    .y_off = a.out.off,
                    .y_stride = a.out.stride,
                    .u_off = q_tg,
                    .flags = if (use_sparse) 1 else 0,
                    .scale = op.scale,
                };
                const mqa_grid = try mulUsize(try mulUsize(try mulUsize(sub_rows, op.kv_heads), try mulUsize(q_groups, splits)), mqa_tg);
                try gpu.dispatch(seq_ctx, "mk_nemo_sparse_mqa_bf16_d256", &.{ a.arena, a.k_cache, a.v_cache, selected_buf, partials_buf }, &mqa_p, mqa_grid, mqa_tg);
                if (splits > 1) {
                    const mg_p: gpu.NemoParams = .{ .rows = sub_rows, .row0 = sub_row0, .heads = op.heads, .dim = op.dim, .k = splits, .y_off = a.out.off, .y_stride = a.out.stride };
                    const mg_grid = try mulUsize(try mulUsize(sub_rows, op.heads), 32);
                    try gpu.dispatch(seq_ctx, "mk_nemo_mqa_merge", &.{ partials_buf, a.arena }, &mg_p, mg_grid, @min(mg_grid, 128));
                }
            }
            off += sub_rows;
        }
    }
};
