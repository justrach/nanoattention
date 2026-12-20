//! Host scratch buffer and typed Metal dispatcher for chunkwise WY GDP prefill.
//! Pairs with `src/mega/nemo_gdp_wy.metal` (pure MSL 3) with zero dependency on `nemo_exec.zig`.
const std = @import("std");
const ir = @import("ir.zig");
const gpu = @import("gpu.zig");
const weights = @import("weights");
const metal = weights.metal;

pub const wy_k_head_dim: u32 = 128;
pub const wy_v_tile: u32 = 32;
pub const wy_max_v_dim: u32 = 64;
pub const wy_householder: u32 = 3;
pub const wy_max_conv_taps: u32 = 8;
pub const wy_conv_rows_per_thread: u32 = 16;
pub const wy_threads_per_tg: usize = 256;
pub const wy_snapshot_flag: u32 = 64;

pub const ViewWords = struct { off: u32, stride: u32 };
pub const WeightArg = struct { buf: metal.Buffer, off: u64, dt: u32 };
pub const RingArg = struct { buf: metal.Buffer, cap: u32 };

pub const Args = struct {
    ctx: metal.Context,
    arena: metal.Buffer,
    state: metal.Buffer,
    /// When non-null, writes per-token state snapshots (`[rows, v_heads, v_dim, 128]` f32).
    state_hist: ?metal.Buffer = null,
    q_ring: RingArg,
    k_ring: RingArg,
    v_ring: RingArg,
    q_w: WeightArg,
    k_w: WeightArg,
    v_w: WeightArg,
    a_log: WeightArg,
    dt_bias: WeightArg,
    norm_w: WeightArg,
    q: ViewWords,
    k: ViewWords,
    v: ViewWords,
    beta: ViewWords,
    decay: ViewWords,
    gate: ViewWords,
    out: ViewWords,
    op: @FieldType(ir.Op, "gdp_recurrence"),
    pos: u32,
    row0: u32,
    rows: u32,
};

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.NemoSizeOverflow;
}

fn addU32(a: u32, b: u32) !u32 {
    return std.math.add(u32, a, b) catch return error.ContextExceeded;
}

fn packView(v: ViewWords) u64 {
    return (@as(u64, v.stride) << 32) | @as(u64, v.off);
}

fn checkRingCap(cap: u32, taps: u32) !void {
    if (cap == 0 or cap < taps - 1) return error.InvalidRingCapacity;
}

fn checkWeightDt(dt: u32) !void {
    if (dt > 2) return error.UnsupportedNemoWeightDType;
}

pub const Scratch = struct {
    conv_tmp: ?metal.Buffer = null,
    cap_words: usize = 0,

    /// Pre-allocate `[batch, max_conv_width]` BF16 (`u16`) scratch (`conv_tmp`).
    /// Returns `null` when `batch <= 1` or `max_conv_width == 0`. Never allocates mid-CB.
    pub fn init(ctx: metal.Context, batch: u32, max_conv_width: u32) !?Scratch {
        if (batch <= 1 or max_conv_width == 0) return null;
        const cap_words = try mulUsize(batch, max_conv_width);
        const buf = try ctx.allocBytes(try mulUsize(cap_words, @sizeOf(u16)));
        errdefer buf.deinit();
        return .{ .conv_tmp = buf, .cap_words = cap_words };
    }

    pub fn deinit(self: *Scratch) void {
        if (self.conv_tmp) |b| b.deinit();
        self.* = .{};
    }

    /// Declare `conv_tmp` resident inside an active command encoder.
    pub fn resident(self: *const Scratch, ctx: metal.Context) !void {
        if (self.conv_tmp) |b| try ctx.resident(b);
    }

    pub fn canRun(self: *const Scratch, op: @FieldType(ir.Op, "gdp_recurrence"), rows: u32) bool {
        if (self.conv_tmp == null or rows < 2) return false;
        if (op.k_head_dim != wy_k_head_dim or op.num_householder != wy_householder) return false;
        if (op.v_head_dim == 0 or op.v_head_dim % wy_v_tile != 0 or op.v_head_dim > wy_max_v_dim) return false;
        if (op.conv_taps == 0 or op.conv_taps > wy_max_conv_taps) return false;
        if (op.k_heads == 0 or op.v_heads == 0 or op.v_heads % op.k_heads != 0) return false;

        const q_exp = std.math.mul(u64, op.k_heads, op.k_head_dim) catch return false;
        const k_exp = std.math.mul(u64, q_exp, op.num_householder) catch return false;
        const o_exp = std.math.mul(u64, op.v_heads, op.v_head_dim) catch return false;
        const v_exp = std.math.mul(u64, o_exp, op.num_householder) catch return false;
        if (op.q.width != q_exp or op.k.width != k_exp or op.v.width != v_exp) return false;

        const qk = std.math.add(u32, op.q.width, op.k.width) catch return false;
        const total_c = std.math.add(u32, qk, op.v.width) catch return false;
        if (total_c == 0) return false;
        return (std.math.mul(usize, rows, total_c) catch return false) <= self.cap_words;
    }

    /// Encode parallel conv3+SiLU -> ring tail -> WY8 recurrence -> gated RMSNorm.
    /// Internal stages always force sequential barriers (`nano_dispatch_flags = null`).
    pub fn dispatchPrefill(self: *const Scratch, a: Args) !void {
        const op = a.op;
        if (!self.canRun(op, a.rows)) return error.InvalidGdpPrefillConfig;
        const conv_tmp = self.conv_tmp orelse return error.MissingGdpScratch;
        _ = try addU32(a.pos, try addU32(a.row0, a.rows));
        try checkRingCap(a.q_ring.cap, op.conv_taps);
        try checkRingCap(a.k_ring.cap, op.conv_taps);
        try checkRingCap(a.v_ring.cap, op.conv_taps);
        inline for (.{ a.q_w.dt, a.k_w.dt, a.v_w.dt, a.a_log.dt, a.dt_bias.dt, a.norm_w.dt }) |dt| {
            try checkWeightDt(dt);
        }

        const total_c = try addU32(try addU32(op.q.width, op.k.width), op.v.width);
        const conv_p: gpu.NemoParams = .{
            .addr0 = a.q_w.off,
            .addr1 = a.k_w.off,
            .addr2 = a.v_w.off,
            .addr3 = (@as(u64, a.q_ring.cap) << 32) | @as(u64, a.k_ring.cap),
            .addr4 = a.v_ring.cap,
            .rows = a.rows,
            .row0 = a.row0,
            .pos = a.pos,
            .n = op.q.width,
            .m = op.k.width,
            .dim = op.v.width,
            .k = op.conv_taps,
            .x_off = a.q.off,
            .x_stride = a.q.stride,
            .y_off = a.k.off,
            .y_stride = a.k.stride,
            .z_off = a.v.off,
            .z_stride = a.v.stride,
            .flags = (a.q_w.dt & 3) | ((a.k_w.dt & 3) << 2) | ((a.v_w.dt & 3) << 4),
        };
        const r_tiles = (@as(usize, a.rows) + wy_conv_rows_per_thread - 1) / wy_conv_rows_per_thread;
        const conv_grid = try mulUsize(r_tiles, total_c);
        try gpu.dispatch(a.ctx, "mk_nemo_gdp_conv3_silu_parallel", &.{ a.arena, a.q_ring.buf, a.k_ring.buf, a.v_ring.buf, a.q_w.buf, a.k_w.buf, a.v_w.buf, conv_tmp }, &conv_p, conv_grid, @min(conv_grid, 256));

        var seq_ctx = a.ctx;
        seq_ctx.nano_dispatch_flags = null;

        const max_cap = @max(a.q_ring.cap, @max(a.k_ring.cap, a.v_ring.cap));
        const tail_lim: u32 = if (a.state_hist != null) max_cap else if (op.conv_taps > 1) op.conv_taps - 1 else 0;
        if (tail_lim > 0) {
            var tail_p = conv_p;
            tail_p.capacity = tail_lim;
            const tail_rows = @min(a.rows, @min(max_cap, tail_lim));
            const tail_grid = try mulUsize(tail_rows, total_c);
            try gpu.dispatch(seq_ctx, "mk_nemo_gdp_conv3_ring_tail", &.{ a.arena, a.q_ring.buf, a.k_ring.buf, a.v_ring.buf }, &tail_p, tail_grid, @min(tail_grid, 256));
        }

        const snapshot_bit: u32 = if (a.state_hist != null) wy_snapshot_flag else 0;
        const hist_buf = a.state_hist orelse a.state;
        const wy_p: gpu.NemoParams = .{
            .addr0 = a.a_log.off,
            .addr1 = a.dt_bias.off,
            .addr3 = packView(a.beta),
            .addr4 = packView(a.decay),
            .rows = a.rows,
            .row0 = a.row0,
            .n = op.q.width,
            .m = op.k.width,
            .k = op.num_householder,
            .heads = op.k_heads,
            .kv_heads = op.v_heads,
            .dim = op.k_head_dim,
            .v_dim = op.v_head_dim,
            .capacity = op.v.width,
            .w_off = a.out.off,
            .w_stride = a.out.stride,
            .flags = (a.a_log.dt & 3) | ((a.dt_bias.dt & 3) << 2) | snapshot_bit,
            .eps = op.eps,
            .aux0 = op.decay_lb,
        };
        const wy_grid = try mulUsize(try mulUsize(op.v_heads, op.v_head_dim / wy_v_tile), wy_threads_per_tg);
        try gpu.dispatch(seq_ctx, "mk_nemo_gdp_wy8", &.{ conv_tmp, a.arena, a.state, a.a_log.buf, a.dt_bias.buf, hist_buf }, &wy_p, wy_grid, wy_threads_per_tg);

        const norm_p: gpu.NemoParams = .{
            .addr0 = a.norm_w.off,
            .rows = a.rows,
            .row0 = a.row0,
            .kv_heads = op.v_heads,
            .v_dim = op.v_head_dim,
            .z_off = a.gate.off,
            .z_stride = a.gate.stride,
            .w_off = a.out.off,
            .w_stride = a.out.stride,
            .flags = a.norm_w.dt & 3,
            .scale = op.norm_eps,
        };
        const norm_grid = try mulUsize(try mulUsize(a.rows, op.v_heads), 32);
        try gpu.dispatch(seq_ctx, "mk_nemo_rms_norm_gated", &.{ a.arena, a.norm_w.buf }, &norm_p, norm_grid, @min(norm_grid, 128));
    }
};
