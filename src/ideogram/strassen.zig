//! Karstadt-Schwartz Alternative-Basis Strassen (`<2,2,2;7>` 1-level & `<4,4,4;49>` 2-level)
//! + `Diff4Diff` INT8 NAX linear engine for Ideogram 4.6 DiT on Metal 4 / Apple10 NAX.
//!
//! Algebraic basis (symmetric Strassen 1969 in Karstadt-Schwartz 2020 alternative basis,
//! 12 inner additions = 3A + 3B + 6C, minimal 4.0x variance amplification, exact 2-level Kronecker recursion)
//! for `C[M, N] = X[M, K] @ W[N, K]^T`:
//!   phi_A(X)     = [X00, X11, X10 + X11, X00 + X01]
//!   phi_W(W)     = [W00, W11, W10 - W11, W01 - W00]   (offline, with per-row w_scale baked in!)
//!   A_operands   = [X00+X11, X10+X11, X00, X11, X00+X01, X10-X00, X01-X11]
//!   W_operands   = [W00+W11, W00, W10-W11, W01-W00, W11, W00+W10, W01+W11]
//!   M_s          = A_s @ W_s^T  (s = 0..6, all 7 run concurrently on zero-TG NAX matmul2d!)
//!   ct1 = M2 + M4 (= C01), ct2 = M1 + M3 (= C10), s2 = (M0 + M2) + M3
//!   ct0 = s2 + M6 (= C00 + C01), ct3 = s2 + M5 (= C11 + C10)
//!   psi_C^{-1}   = [ct0 - ct1, ct1, ct2, ct3 - ct2] = [C00, C01, C10, C11]
const std = @import("std");

pub const Mode = enum {
    off,
    ks1,
    ks1_cached,
    ks2_cached,
    diff4diff,
    diff4diff_ks1,

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .off => "0",
            .ks1 => "ks1",
            .ks1_cached => "ks1_cached",
            .ks2_cached => "ks2_cached",
            .diff4diff => "diff4diff",
            .diff4diff_ks1 => "diff4diff_ks1",
        };
    }

    /// Whether this mode replaces the layer's dense BF16 weight entirely (so loadWithOptions
    /// should NOT also spend 17.3 GB unpacking FP8 -> BF16 for the 5 transformed layer GEMMs).
    pub fn replacesUnpackedBf16(self: Mode) bool {
        return switch (self) {
            .ks1, .ks1_cached, .ks2_cached, .diff4diff_ks1 => true,
            .off, .diff4diff => false,
        };
    }
};

pub fn parseMode(raw: []const u8) !Mode {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0 or
        std.ascii.eqlIgnoreCase(s, "0") or
        std.ascii.eqlIgnoreCase(s, "off") or
        std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "no") or
        std.ascii.eqlIgnoreCase(s, "none"))
    {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(s, "ks1") or std.ascii.eqlIgnoreCase(s, "1")) return .ks1;
    if (std.ascii.eqlIgnoreCase(s, "ks1_cached") or std.ascii.eqlIgnoreCase(s, "ks1c")) return .ks1_cached;
    if (std.ascii.eqlIgnoreCase(s, "ks2_cached") or std.ascii.eqlIgnoreCase(s, "ks2") or std.ascii.eqlIgnoreCase(s, "ks2c")) return .ks2_cached;
    if (std.ascii.eqlIgnoreCase(s, "diff4diff") or std.ascii.eqlIgnoreCase(s, "d4d")) return .diff4diff;
    if (std.ascii.eqlIgnoreCase(s, "diff4diff_ks1") or std.ascii.eqlIgnoreCase(s, "d4d_ks1")) return .diff4diff_ks1;
    return error.InvalidStrassenMode;
}

/// Reads `NANO_IDEOGRAM_STRASSEN`. Defaults to `.off` when unset; fails loud on unknown values.
pub fn detectMode() !Mode {
    const raw = std.c.getenv("NANO_IDEOGRAM_STRASSEN") orelse return .off;
    return parseMode(std.mem.span(raw));
}

/// Optional env override `NANO_IDEOGRAM_STRASSEN_F32_M=1` to store intermediate M_s products in FP32
/// instead of BF16 (trades memory bandwidth for lower rounding error).
pub fn detectF32M() bool {
    const raw = std.c.getenv("NANO_IDEOGRAM_STRASSEN_F32_M") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.ascii.eqlIgnoreCase(s, "1") or
        std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "yes") or
        std.ascii.eqlIgnoreCase(s, "on");
}

pub fn alignM(mode: Mode) u32 {
    return switch (mode) {
        .off => 1,
        .ks1, .ks1_cached, .diff4diff => 2,
        .ks2_cached, .diff4diff_ks1 => 4,
    };
}

pub fn minM(mode: Mode) u32 {
    return switch (mode) {
        .off => 0,
        .ks1, .ks1_cached, .diff4diff => 256,
        .ks2_cached, .diff4diff_ks1 => 512,
    };
}

pub const RowPeel = struct {
    rem: u32,
    aligned: u32,
};

/// DropKS row peeling: peels the leading `rem = m % alignM(mode)` rows onto dense `dispatchLinear`
/// so the remaining `aligned` rows are an exact multiple of 2 (or 4) with zero padding.
pub fn peelRows(mode: Mode, m: u32) RowPeel {
    if (mode == .off) return .{ .rem = m, .aligned = 0 };
    const a = alignM(mode);
    const rem = m % a;
    const aligned = m - rem;
    if (aligned < minM(mode)) return .{ .rem = m, .aligned = 0 };
    return .{ .rem = rem, .aligned = aligned };
}

pub fn canUseShape(mode: Mode, n: u32, k: u32) bool {
    return switch (mode) {
        .off => false,
        .ks1, .ks1_cached, .diff4diff_ks1 => (n >= 64) and (n % 2 == 0) and (k >= 64) and (k % 64 == 0),
        .ks2_cached => (n >= 128) and (n % 4 == 0) and (k >= 128) and (k % 128 == 0),
        .diff4diff => (n >= 32) and (k >= 32) and (k % 32 == 0),
    };
}

// ============================================================================
// GPU Runtime Types & Dispatches (lazily analyzed only when referenced by dit.zig)
// ============================================================================

const gpu = @import("gpu.zig");
const dit = @import("dit.zig");
const weights = @import("weights.zig");
const metal = weights.metal;

const ks_flag_m_f32: u32 = 256;

fn allocRes(ctx: metal.Context, bytes: usize) !metal.Buffer {
    const alloc_len = @max(bytes, 16);
    const buf = try ctx.allocBytes(alloc_len);
    errdefer buf.deinit();
    if (!gpu.isMetal4(ctx)) try ctx.resident(buf);
    return buf;
}

pub const PreparedWeight = struct {
    mode: Mode,
    n: u32,
    k: u32,
    /// For ks1 (4 blocks), ks1_cached/diff4diff_ks1 (7 blocks), ks2_cached (49 blocks).
    ks_buf: ?metal.Buffer = null,
    ks_blk_bytes: usize = 0,
    /// Optional unpacked BF16 weight (with per-row scale preserved) when diff4diff gets FP8 weights.
    bf16_w: ?weights.LinearWeight = null,
    bf16_owned_buf: ?metal.Buffer = null,
    /// Symmetric per-row INT8 weights + f32 scales for diff4diff / diff4diff_ks1.
    i8_buf: ?metal.Buffer = null,
    i8_scale_buf: ?metal.Buffer = null,

    pub fn deinit(self: *PreparedWeight) void {
        if (self.i8_scale_buf) |b| b.deinit();
        if (self.i8_buf) |b| b.deinit();
        if (self.bf16_owned_buf) |b| b.deinit();
        if (self.ks_buf) |b| b.deinit();
        self.* = undefined;
    }
};

pub const LayerPreparedWeights = struct {
    qkv: ?PreparedWeight = null,
    o: ?PreparedWeight = null,
    w1: ?PreparedWeight = null,
    w2: ?PreparedWeight = null,
    w3: ?PreparedWeight = null,

    pub fn deinit(self: *LayerPreparedWeights) void {
        if (self.w3) |*p| p.deinit();
        if (self.w2) |*p| p.deinit();
        if (self.w1) |*p| p.deinit();
        if (self.o) |*p| p.deinit();
        if (self.qkv) |*p| p.deinit();
        self.* = undefined;
    }
};

pub const Workspace = struct {
    ctx: metal.Context,
    mode: Mode,
    m_f32: bool,
    max_seq_len: u32,
    ks_a: ?metal.Buffer = null,
    ks_b: ?metal.Buffer = null,
    ks_m: ?metal.Buffer = null,
    d4d_x_plus: ?metal.Buffer = null,
    d4d_x_q8: ?metal.Buffer = null,
    d4d_x_scale: ?metal.Buffer = null,
    d4d_y_plus: ?metal.Buffer = null,
    d4d_y_minus: ?metal.Buffer = null,

    pub fn init(
        ctx: metal.Context,
        mode: Mode,
        max_seq_len: u32,
        emb_dim: u32,
        intermediate_size: u32,
        m_f32: bool,
    ) !Workspace {
        var ws: Workspace = .{
            .ctx = ctx,
            .mode = mode,
            .m_f32 = m_f32,
            .max_seq_len = max_seq_len,
        };
        errdefer ws.deinit();

        if (mode == .off) return ws;

        const h: usize = emb_dim;
        const inter: usize = intermediate_size;
        const max_n: usize = @max(3 * h, inter);
        const max_k: usize = @max(h, inter);
        const seq: usize = max_seq_len;
        const m_eb: usize = if (m_f32) 4 else 2;

        switch (mode) {
            .off => {},
            .ks1, .ks1_cached => {
                const m2: usize = @max(seq / 2, 1);
                const k2: usize = @max(max_k / 2, 1);
                const n2: usize = @max(max_n / 2, 1);
                ws.ks_a = try allocRes(ctx, try dit.checkedMulBytes(&.{ 7, m2, k2, 2 }));
                ws.ks_m = try allocRes(ctx, try dit.checkedMulBytes(&.{ 7, m2, n2, m_eb }));
                if (mode == .ks1) {
                    const max_nk4: usize = @max(
                        try dit.checkedMulBytes(&.{ 3 * h / 2, h / 2 }),
                        try dit.checkedMulBytes(&.{ inter / 2, h / 2 }),
                    );
                    ws.ks_b = try allocRes(ctx, try dit.checkedMulBytes(&.{ 3, @max(max_nk4, 1), 2 }));
                }
            },
            .ks2_cached => {
                const m4: usize = @max(seq / 4, 1);
                const k4: usize = @max(max_k / 4, 1);
                const n4: usize = @max(max_n / 4, 1);
                ws.ks_a = try allocRes(ctx, try dit.checkedMulBytes(&.{ 49, m4, k4, 2 }));
                ws.ks_m = try allocRes(ctx, try dit.checkedMulBytes(&.{ 49, m4, n4, m_eb }));
            },
            .diff4diff => {
                const m2: usize = @max(seq / 2, 1);
                ws.d4d_x_plus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_k, 2 }));
                ws.d4d_x_q8 = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_k }));
                ws.d4d_x_scale = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, 4 }));
                ws.d4d_y_plus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_n, 2 }));
                ws.d4d_y_minus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_n, 2 }));
            },
            .diff4diff_ks1 => {
                const m2: usize = @max(seq / 2, 1);
                const m4: usize = @max(seq / 4, 1);
                const k2: usize = @max(max_k / 2, 1);
                const n2: usize = @max(max_n / 2, 1);
                ws.d4d_x_plus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_k, 2 }));
                ws.d4d_x_q8 = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_k }));
                ws.d4d_x_scale = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, 4 }));
                ws.d4d_y_plus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_n, 2 }));
                ws.d4d_y_minus = try allocRes(ctx, try dit.checkedMulBytes(&.{ m2, max_n, 2 }));
                ws.ks_a = try allocRes(ctx, try dit.checkedMulBytes(&.{ 7, m4, k2, 2 }));
                ws.ks_m = try allocRes(ctx, try dit.checkedMulBytes(&.{ 7, m4, n2, m_eb }));
            },
        }
        return ws;
    }

    pub fn deinit(self: *Workspace) void {
        gpu.finish(self.ctx) catch {};
        if (self.d4d_y_minus) |b| b.deinit();
        if (self.d4d_y_plus) |b| b.deinit();
        if (self.d4d_x_scale) |b| b.deinit();
        if (self.d4d_x_q8) |b| b.deinit();
        if (self.d4d_x_plus) |b| b.deinit();
        if (self.ks_m) |b| b.deinit();
        if (self.ks_b) |b| b.deinit();
        if (self.ks_a) |b| b.deinit();
        self.* = undefined;
    }
};

/// Prepares one layer weight offline for the requested Strassen / Diff4Diff mode.
/// ALWAYS bakes per-row `w_scale[n]` into BF16 / INT8 BEFORE forming any quadrant sums!
/// Caller should call `gpu.finish(ctx)` once after preparing all layers.
pub fn prepareWeight(
    ctx: metal.Context,
    mode: Mode,
    lw: weights.LinearWeight,
    out_f: u32,
    in_f: u32,
    dummy_buf: metal.Buffer,
) !?PreparedWeight {
    if (mode == .off or !gpu.useM4(ctx)) return null;
    if (lw.bias != null) return null;
    if (!canUseShape(mode, out_f, in_f)) return null;

    const is_fp8 = lw.isFp8();
    if (!is_fp8 and lw.w.dtype != .bf16) return null;

    var pw: PreparedWeight = .{
        .mode = mode,
        .n = out_f,
        .k = in_f,
    };
    errdefer {
        gpu.finish(ctx) catch {};
        pw.deinit();
    }

    const scale_buf = if (lw.scale) |sc| blk: {
        if (sc.dtype != .f32) return error.WeightDTypeMismatch;
        break :blk sc.buffer;
    } else blk: {
        if (is_fp8) return error.MissingWeightScale;
        break :blk dummy_buf;
    };
    const scale_off: u64 = if (lw.scale) |sc| @intCast(sc.offset) else 0;
    const has_scale: bool = lw.scale != null;

    // 1. KS-1 / KS-1-cached / KS-2-cached BF16 quadrant packing with w_scale baked in.
    switch (mode) {
        .ks1, .ks1_cached, .diff4diff_ks1 => {
            const mat7 = (mode != .ks1);
            const num_blks: usize = if (mat7) 7 else 4;
            const n2: usize = out_f / 2;
            const k2: usize = in_f / 2;
            const blk_bytes = try dit.checkedMulBytes(&.{ n2, k2, 2 });
            const total_bytes = try dit.checkedMulBytes(&.{ num_blks, blk_bytes });
            const ks_buf = try allocRes(ctx, total_bytes);
            pw.ks_buf = ks_buf;
            pw.ks_blk_bytes = blk_bytes;

            const cols8: usize = (k2 + 7) / 8;
            const total_thr = try dit.checkedMulBytes(&.{ n2, cols8 });
            const flags: u32 = (if (mat7) @as(u32, 1) else 0) | (if (has_scale) @as(u32, 2) else 0);
            const p: gpu.IdParams = .{
                .a_off = @intCast(lw.w.offset),
                .b_off = scale_off,
                .c_off = 0,
                .m = out_f,
                .n = in_f,
                .flags = flags,
            };
            const kname: [:0]const u8 = if (is_fp8) "id_m4_ks_pack_w_fp8_to_bf16" else "id_m4_ks_pack_w_bf16";
            try gpu.dispatch(ctx, kname, &.{ lw.w.buffer, scale_buf, ks_buf }, &p, try dit.grid1d(total_thr, 256), 256);
        },
        .ks2_cached => {
            const n4: usize = out_f / 4;
            const k4: usize = in_f / 4;
            const blk_bytes = try dit.checkedMulBytes(&.{ n4, k4, 2 });
            const total_bytes = try dit.checkedMulBytes(&.{ 49, blk_bytes });
            const ks_buf = try allocRes(ctx, total_bytes);
            pw.ks_buf = ks_buf;
            pw.ks_blk_bytes = blk_bytes;

            const cols4: usize = (k4 + 3) / 4;
            const total_thr = try dit.checkedMulBytes(&.{ n4, cols4 });
            const flags: u32 = if (has_scale) 2 else 0;
            const p: gpu.IdParams = .{
                .a_off = @intCast(lw.w.offset),
                .b_off = scale_off,
                .c_off = 0,
                .m = out_f,
                .n = in_f,
                .flags = flags,
            };
            const kname: [:0]const u8 = if (is_fp8) "id_m4_ks2_pack_w_fp8_to_bf16" else "id_m4_ks2_pack_w_bf16";
            try gpu.dispatch(ctx, kname, &.{ lw.w.buffer, scale_buf, ks_buf }, &p, try dit.grid1d(total_thr, 256), 256);
        },
        .diff4diff => {
            // Ensure Y_+ runs on zero-TG BF16 NAX even when initSynthetic uses --fp8.
            if (is_fp8) {
                const total = try dit.checkedMulBytes(&.{ out_f, in_f });
                const dst_bytes = try dit.checkedMulBytes(&.{ total, 2 });
                const bbuf = try allocRes(ctx, dst_bytes);
                pw.bf16_owned_buf = bbuf;
                const up_p: gpu.IdParams = .{
                    .a_off = @intCast(lw.w.offset),
                    .b_off = 0,
                    .m = out_f,
                    .n = in_f,
                };
                const quads = (total + 3) / 4;
                try gpu.dispatch(ctx, "id_unpack_fp8_to_bf16", &.{ lw.w.buffer, bbuf }, &up_p, try dit.grid1d(quads, 256), 256);
                pw.bf16_w = .{
                    .w = .{
                        .buffer = bbuf,
                        .host_bytes = bbuf.structs(u8),
                        .offset = 0,
                        .len = dst_bytes,
                        .dtype = .bf16,
                        .shape = &.{},
                    },
                    .scale = lw.scale,
                    .bias = null,
                };
            }
        },
        .off => {},
    }

    // 2. Symmetric per-row INT8 quantization for diff4diff / diff4diff_ks1.
    if (mode == .diff4diff or mode == .diff4diff_ks1) {
        const w_q8_bytes = try dit.checkedMulBytes(&.{ out_f, in_f });
        const sc_bytes = try dit.checkedMulBytes(&.{ out_f, 4 });
        const i8_buf = try allocRes(ctx, w_q8_bytes);
        pw.i8_buf = i8_buf;
        const i8_scale_buf = try allocRes(ctx, sc_bytes);
        pw.i8_scale_buf = i8_scale_buf;

        const q_flags: u32 = (if (is_fp8) @as(u32, 1) else 0) | (if (has_scale) @as(u32, 2) else 0);
        const qp: gpu.IdParams = .{
            .a_off = @intCast(lw.w.offset),
            .b_off = scale_off,
            .c_off = 0,
            .d_off = 0,
            .m = out_f,
            .n = in_f,
            .flags = q_flags,
        };
        try gpu.dispatchGroups(ctx, "id_m4_quant_w_to_i8", &.{ lw.w.buffer, scale_buf, i8_buf, i8_scale_buf }, &qp, out_f, 256);
    }

    return pw;
}

fn makeBf16WeightRef(buf: metal.Buffer, off: usize, bytes: usize) weights.LinearWeight {
    return .{
        .w = .{
            .buffer = buf,
            .host_bytes = buf.structs(u8),
            .offset = off,
            .len = bytes,
            .dtype = .bf16,
            .shape = &.{},
        },
        .scale = null,
        .bias = null,
    };
}

fn dispatchGemmI8Nax(
    ctx: metal.Context,
    x_q8_buf: metal.Buffer,
    x_q8_off: usize,
    w_q8_buf: metal.Buffer,
    w_q8_off: usize,
    x_scale_buf: metal.Buffer,
    x_scale_off: usize,
    w_scale_buf: metal.Buffer,
    w_scale_off: usize,
    dst_buf: metal.Buffer,
    dst_off: usize,
    dst_bf16: bool,
    m: u32,
    n: u32,
    k: u32,
    no_barrier: bool,
) !void {
    if (m == 0 or n == 0 or k == 0) return;
    const w_sc_pair = dit.splitU64(@intCast(w_scale_off));
    const p: gpu.IdParams = .{
        .a_off = @intCast(x_q8_off),
        .b_off = @intCast(w_q8_off),
        .c_off = @intCast(x_scale_off),
        .d_off = @intCast(dst_off),
        .m = m,
        .n = n,
        .k = k,
        .flags = if (dst_bf16) gpu.gemm_out_bf16 else 0,
        .extra0 = 0,
        .extra1 = 0,
        .extra2 = 0,
        .extra3 = w_sc_pair.lo,
        .extra4 = w_sc_pair.hi,
    };
    const bufs = [_]metal.Buffer{ x_q8_buf, w_q8_buf, x_scale_buf, w_scale_buf, dst_buf };

    var bm: usize = 32;
    var bn: usize = 64;
    var tg: usize = 128;
    var kname: [:0]const u8 = "id_m4_gemm_i8_nax_32x64";
    if (m >= 256 and n >= 256) {
        bm = 128;
        bn = 128;
        tg = 256;
        kname = "id_m4_gemm_i8_nax_128x128";
    } else if (m >= 128 and n >= 128) {
        bm = 64;
        bn = 128;
        tg = 128;
        kname = "id_m4_gemm_i8_nax_64x128";
    }
    const n_tiles: usize = (@as(usize, n) + bn - 1) / bn;
    const m_tiles: usize = (@as(usize, m) + bm - 1) / bm;
    const groups = std.math.mul(usize, n_tiles, m_tiles) catch return error.InvalidDispatch;
    if (no_barrier) {
        return gpu.dispatchGroupsNoBarrier(ctx, kname, &bufs, &p, groups, tg);
    }
    return gpu.dispatchGroups(ctx, kname, &bufs, &p, groups, tg);
}

/// Dispatches a Karstadt-Schwartz or Diff4Diff accelerated linear layer, with automatic DropKS
/// row peeling for odd/non-divisible `M`, zero-copy A2/A3 direct slicing, `no_barrier` concurrent
/// NAX sub-GEMMs, and fused SwiGLU/add_dst epilogue.
/// Returns `true` if the accelerated path executed (so a subsequent `w3` with identical `X` may pass `reuse_a = true`).
pub fn dispatchLinear(
    ctx: metal.Context,
    args: dit.LinearArgs,
    prep_opt: ?PreparedWeight,
    sws_opt: ?*Workspace,
    reuse_a: bool,
) !bool {
    const prep = prep_opt orelse {
        try dit.dispatchLinear(ctx, args);
        return false;
    };
    const sws = sws_opt orelse {
        try dit.dispatchLinear(ctx, args);
        return false;
    };
    if (prep.mode == .off or !args.x_bf16 or !gpu.useM4(ctx) or args.w.bias != null or args.n != prep.n or args.k != prep.k) {
        try dit.dispatchLinear(ctx, args);
        return false;
    }
    if (sws.mode != prep.mode) return error.WorkspaceMismatch;

    const peel = peelRows(prep.mode, args.m);
    if (peel.aligned == 0) {
        try dit.dispatchLinear(ctx, args);
        return false;
    }
    if (peel.aligned > sws.max_seq_len) return error.BufferTooSmall;

    const x_stride: u32 = if (args.x_stride != 0) args.x_stride else args.k;
    const dst_stride: u32 = if (args.dst_stride != 0) args.dst_stride else args.n;
    const dst_eb: usize = dit.elemBytes(args.dst_bf16);

    // Peel leading `rem` rows onto standard dense dispatchLinear (zero padding, exact for any prompt length).
    if (peel.rem > 0) {
        var head = args;
        head.m = peel.rem;
        try dit.dispatchLinear(ctx, head);
    }

    const m_al: u32 = peel.aligned;
    const x_al_off: usize = args.x_off + try dit.checkedMulBytes(&.{ peel.rem, x_stride, 2 });
    const dst_al_off: usize = args.dst_off + try dit.checkedMulBytes(&.{ peel.rem, dst_stride, dst_eb });

    switch (prep.mode) {
        .off => unreachable,
        .ks1, .ks1_cached => {
            try dispatchKs1Core(
                ctx,
                args.x_buf,
                x_al_off,
                x_stride,
                prep,
                sws,
                m_al,
                args.n,
                args.k,
                args.dst_buf,
                dst_al_off,
                args.dst_bf16,
                dst_stride,
                args.add_dst,
                args.swiglu_dst,
                reuse_a,
                args.dummy_buf,
            );
        },
        .ks2_cached => {
            try dispatchKs2Core(
                ctx,
                args.x_buf,
                x_al_off,
                x_stride,
                prep,
                sws,
                m_al,
                args.n,
                args.k,
                args.dst_buf,
                dst_al_off,
                args.dst_bf16,
                dst_stride,
                args.add_dst,
                args.swiglu_dst,
                reuse_a,
                args.dummy_buf,
            );
        },
        .diff4diff => {
            try dispatchDiff4DiffCore(
                ctx,
                args.x_buf,
                x_al_off,
                x_stride,
                args.w,
                prep,
                sws,
                m_al,
                args.n,
                args.k,
                args.dst_buf,
                dst_al_off,
                args.dst_bf16,
                dst_stride,
                args.add_dst,
                args.swiglu_dst,
                reuse_a,
                false,
                args.dummy_buf,
            );
        },
        .diff4diff_ks1 => {
            try dispatchDiff4DiffCore(
                ctx,
                args.x_buf,
                x_al_off,
                x_stride,
                args.w,
                prep,
                sws,
                m_al,
                args.n,
                args.k,
                args.dst_buf,
                dst_al_off,
                args.dst_bf16,
                dst_stride,
                args.add_dst,
                args.swiglu_dst,
                reuse_a,
                true,
                args.dummy_buf,
            );
        },
    }
    return true;
}

fn dispatchKs1Core(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    x_off: usize,
    x_stride: u32,
    prep: PreparedWeight,
    sws: *Workspace,
    m: u32,
    n: u32,
    k: u32,
    dst_buf: metal.Buffer,
    dst_off: usize,
    dst_bf16: bool,
    dst_stride: u32,
    add_dst: bool,
    swiglu_dst: bool,
    reuse_a: bool,
    dummy_buf: metal.Buffer,
) !void {
    const m2: u32 = m / 2;
    const n2: u32 = n / 2;
    const k2: u32 = k / 2;
    const ks_a = sws.ks_a orelse return error.MissingStrassenWorkspace;
    const ks_m = sws.ks_m orelse return error.MissingStrassenWorkspace;
    const ks_w = prep.ks_buf orelse return error.MissingStrassenWeight;

    const a_blk_bytes = try dit.checkedMulBytes(&.{ m2, k2, 2 });
    const m_bf16 = !sws.m_f32;
    const m_eb: usize = if (m_bf16) 2 else 4;
    const m_blk_bytes = try dit.checkedMulBytes(&.{ m2, n2, m_eb });

    // Zero-copy direct strided slices for A2=X00 and A3=X11 when X satisfies direct NAX alignment.
    const direct_a23 = ((x_stride & 15) == 0) and ((k2 & 31) == 0) and ((x_off & 3) == 0);

    // 1. Pre-A transform (skipped when reuse_a == true, e.g. w3 reusing w1's A-operands!).
    if (!reuse_a) {
        const cols8: usize = (@as(usize, k2) + 7) / 8;
        const pre_a_thr = try dit.checkedMulBytes(&.{ m2, cols8 });
        const pre_a_p: gpu.IdParams = .{
            .a_off = @intCast(x_off),
            .b_off = 0,
            .m = m,
            .n = k,
            .extra0 = x_stride,
            .flags = if (direct_a23) 0 else 1,
        };
        try gpu.dispatch(ctx, "id_m4_ks_pre_a", &.{ x_buf, ks_a }, &pre_a_p, try dit.grid1d(pre_a_thr, 256), 256);
    }

    // 2. For 1.00x-RAM ks1 mode: materialize the 3 runtime B-sums concurrently with pre_a.
    const is_1x = (prep.mode == .ks1);
    const ks_b_opt = sws.ks_b;
    if (is_1x) {
        const ks_b = ks_b_opt orelse return error.MissingStrassenWorkspace;
        const blk_elems = try dit.checkedMulBytes(&.{ n2, k2 });
        const vecs = (blk_elems + 7) / 8;
        const pre_b_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .m = n2,
            .n = k2,
        };
        if (!reuse_a) {
            try gpu.dispatchNoBarrier(ctx, "id_m4_ks_pre_b_3sums", &.{ ks_w, ks_b }, &pre_b_p, try dit.grid1d(vecs, 256), 256);
        } else {
            try gpu.dispatch(ctx, "id_m4_ks_pre_b_3sums", &.{ ks_w, ks_b }, &pre_b_p, try dit.grid1d(vecs, 256), 256);
        }
    }

    // 3. Launch all 7 zero-TG NAX sub-GEMMs M_0..M_6 in ONE concurrent wave (no_barrier on s=1..6!).
    const x11_off: usize = x_off + try dit.checkedMulBytes(&.{ @as(usize, m2) * @as(usize, x_stride) + @as(usize, k2), 2 });
    const w_blk_bytes = prep.ks_blk_bytes;

    for (0..7) |s| {
        var a_buf = ks_a;
        var a_off: usize = 0;
        var a_stride: u32 = 0;
        if (direct_a23) {
            switch (s) {
                0 => a_off = 0 * a_blk_bytes,
                1 => a_off = 1 * a_blk_bytes,
                2 => {
                    a_buf = x_buf;
                    a_off = x_off;
                    a_stride = x_stride;
                },
                3 => {
                    a_buf = x_buf;
                    a_off = x11_off;
                    a_stride = x_stride;
                },
                4 => a_off = 2 * a_blk_bytes,
                5 => a_off = 3 * a_blk_bytes,
                6 => a_off = 4 * a_blk_bytes,
                else => unreachable,
            }
        } else {
            a_off = s * a_blk_bytes;
        }

        var w_buf = ks_w;
        var w_off: usize = s * w_blk_bytes;
        if (is_1x) {
            const ks_b = ks_b_opt.?;
            switch (s) {
                0 => {
                    w_buf = ks_b;
                    w_off = 0 * w_blk_bytes;
                }, // u2 = W00 + W11
                1 => w_off = 0 * w_blk_bytes, // W00
                2 => w_off = 2 * w_blk_bytes, // W10 - W11
                3 => w_off = 3 * w_blk_bytes, // W01 - W00
                4 => w_off = 1 * w_blk_bytes, // W11
                5 => {
                    w_buf = ks_b;
                    w_off = 1 * w_blk_bytes;
                }, // u5 = W00 + W10
                6 => {
                    w_buf = ks_b;
                    w_off = 2 * w_blk_bytes;
                }, // u6 = W01 + W11
                else => unreachable,
            }
        }

        try dit.dispatchLinear(ctx, .{
            .x_buf = a_buf,
            .x_off = a_off,
            .x_bf16 = true,
            .x_stride = a_stride,
            .w = makeBf16WeightRef(w_buf, w_off, w_blk_bytes),
            .m = m2,
            .n = n2,
            .k = k2,
            .dst_buf = ks_m,
            .dst_off = s * m_blk_bytes,
            .dst_bf16 = m_bf16,
            .no_barrier = (s > 0),
            .dummy_buf = dummy_buf,
        });
    }

    // 4. Single fused post-C kernel: 6 KS inner adds + 2 psi_C^{-1} adds + optional SwiGLU / add_dst.
    const post_cols8: usize = (@as(usize, n2) + 7) / 8;
    const post_thr = try dit.checkedMulBytes(&.{ m2, post_cols8 });
    var post_flags: u32 = 0;
    if (add_dst) post_flags |= gpu.gemm_add_dst;
    if (dst_bf16) post_flags |= gpu.gemm_out_bf16;
    if (swiglu_dst) post_flags |= gpu.gemm_swiglu_dst;
    if (!m_bf16) post_flags |= ks_flag_m_f32;
    const post_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = @intCast(dst_off),
        .m = m,
        .n = n,
        .extra0 = dst_stride,
        .flags = post_flags,
    };
    try gpu.dispatch(ctx, "id_m4_ks_post_c", &.{ ks_m, dst_buf }, &post_p, try dit.grid1d(post_thr, 256), 256);
}

fn dispatchKs2Core(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    x_off: usize,
    x_stride: u32,
    prep: PreparedWeight,
    sws: *Workspace,
    m: u32,
    n: u32,
    k: u32,
    dst_buf: metal.Buffer,
    dst_off: usize,
    dst_bf16: bool,
    dst_stride: u32,
    add_dst: bool,
    swiglu_dst: bool,
    reuse_a: bool,
    dummy_buf: metal.Buffer,
) !void {
    const m4: u32 = m / 4;
    const n4: u32 = n / 4;
    const k4: u32 = k / 4;
    const ks_a = sws.ks_a orelse return error.MissingStrassenWorkspace;
    const ks_m = sws.ks_m orelse return error.MissingStrassenWorkspace;
    const ks_w = prep.ks_buf orelse return error.MissingStrassenWeight;

    const a_blk_bytes = try dit.checkedMulBytes(&.{ m4, k4, 2 });
    const m_bf16 = !sws.m_f32;
    const m_eb: usize = if (m_bf16) 2 else 4;
    const m_blk_bytes = try dit.checkedMulBytes(&.{ m4, n4, m_eb });
    const w_blk_bytes = prep.ks_blk_bytes;

    // 1. Pre-A transform (49 blocks [M/4, K/4], shared across w1 and w3!).
    if (!reuse_a) {
        const cols4: usize = (@as(usize, k4) + 3) / 4;
        const pre_thr = try dit.checkedMulBytes(&.{ m4, cols4 });
        const pre_p: gpu.IdParams = .{
            .a_off = @intCast(x_off),
            .b_off = 0,
            .m = m,
            .n = k,
            .extra0 = x_stride,
        };
        try gpu.dispatch(ctx, "id_m4_ks2_pre_a", &.{ x_buf, ks_a }, &pre_p, try dit.grid1d(pre_thr, 256), 256);
    }

    // 2. All 49 zero-TG NAX sub-GEMMs M_0..M_48 concurrently (no_barrier on s=1..48!).
    for (0..49) |s| {
        try dit.dispatchLinear(ctx, .{
            .x_buf = ks_a,
            .x_off = s * a_blk_bytes,
            .x_bf16 = true,
            .w = makeBf16WeightRef(ks_w, s * w_blk_bytes, w_blk_bytes),
            .m = m4,
            .n = n4,
            .k = k4,
            .dst_buf = ks_m,
            .dst_off = s * m_blk_bytes,
            .dst_bf16 = m_bf16,
            .no_barrier = (s > 0),
            .dummy_buf = dummy_buf,
        });
    }

    // 3. Single fused streaming post-C kernel with optional SwiGLU / add_dst.
    const post_cols4: usize = (@as(usize, n4) + 3) / 4;
    const post_thr = try dit.checkedMulBytes(&.{ m4, post_cols4 });
    var post_flags: u32 = 0;
    if (add_dst) post_flags |= gpu.gemm_add_dst;
    if (dst_bf16) post_flags |= gpu.gemm_out_bf16;
    if (swiglu_dst) post_flags |= gpu.gemm_swiglu_dst;
    if (!m_bf16) post_flags |= ks_flag_m_f32;
    const post_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = @intCast(dst_off),
        .m = m,
        .n = n,
        .extra0 = dst_stride,
        .flags = post_flags,
    };
    try gpu.dispatch(ctx, "id_m4_ks2_post_c", &.{ ks_m, dst_buf }, &post_p, try dit.grid1d(post_thr, 256), 256);
}

fn dispatchDiff4DiffCore(
    ctx: metal.Context,
    x_buf: metal.Buffer,
    x_off: usize,
    x_stride: u32,
    orig_w: weights.LinearWeight,
    prep: PreparedWeight,
    sws: *Workspace,
    m: u32,
    n: u32,
    k: u32,
    dst_buf: metal.Buffer,
    dst_off: usize,
    dst_bf16: bool,
    dst_stride: u32,
    add_dst: bool,
    swiglu_dst: bool,
    reuse_a: bool,
    use_ks1_plus: bool,
    dummy_buf: metal.Buffer,
) !void {
    const m2: u32 = m / 2;
    const x_plus = sws.d4d_x_plus orelse return error.MissingStrassenWorkspace;
    const x_q8 = sws.d4d_x_q8 orelse return error.MissingStrassenWorkspace;
    const x_scale = sws.d4d_x_scale orelse return error.MissingStrassenWorkspace;
    const y_plus = sws.d4d_y_plus orelse return error.MissingStrassenWorkspace;
    const y_minus = sws.d4d_y_minus orelse return error.MissingStrassenWorkspace;
    const w_q8 = prep.i8_buf orelse return error.MissingStrassenWeight;
    const w_scale = prep.i8_scale_buf orelse return error.MissingStrassenWeight;

    // 1. Fused split + dynamic symmetric per-row INT8 quant of X_- (shared across w1 and w3!).
    if (!reuse_a) {
        const split_p: gpu.IdParams = .{
            .a_off = @intCast(x_off),
            .b_off = 0,
            .c_off = 0,
            .d_off = 0,
            .m = m,
            .n = k,
            .extra0 = x_stride,
        };
        try gpu.dispatchGroups(ctx, "id_m4_diff4diff_split_q8", &.{ x_buf, x_plus, x_q8, x_scale }, &split_p, m2, 256);
    }

    if (!use_ks1_plus) {
        // 2a. Y_+ = X_+ @ W_bf16^T (BF16 NAX) & Y_- = Q8(X_-) @ Q8(W)^T (INT8 NAX) concurrently!
        const w_plus = prep.bf16_w orelse orig_w;
        try dit.dispatchLinear(ctx, .{
            .x_buf = x_plus,
            .x_bf16 = true,
            .w = w_plus,
            .m = m2,
            .n = n,
            .k = k,
            .dst_buf = y_plus,
            .dst_bf16 = true,
            .no_barrier = false,
            .dummy_buf = dummy_buf,
        });
        try dispatchGemmI8Nax(
            ctx,
            x_q8,
            0,
            w_q8,
            0,
            x_scale,
            0,
            w_scale,
            0,
            y_minus,
            0,
            true,
            m2,
            n,
            k,
            true, // concurrent with Y_+!
        );
    } else {
        // 2b. diff4diff_ks1: Y_+ via KS-1 cached on m2 rows + Y_- via INT8 NAX on m2 rows!
        const ks_a = sws.ks_a orelse return error.MissingStrassenWorkspace;
        const ks_m = sws.ks_m orelse return error.MissingStrassenWorkspace;
        const ks_w = prep.ks_buf orelse return error.MissingStrassenWeight;
        const m4: u32 = m2 / 2;
        const n2: u32 = n / 2;
        const k2: u32 = k / 2;
        const a_blk_bytes = try dit.checkedMulBytes(&.{ m4, k2, 2 });
        const m_bf16 = !sws.m_f32;
        const m_eb: usize = if (m_bf16) 2 else 4;
        const m_blk_bytes = try dit.checkedMulBytes(&.{ m4, n2, m_eb });
        const w_blk_bytes = prep.ks_blk_bytes;

        if (!reuse_a) {
            const cols8: usize = (@as(usize, k2) + 7) / 8;
            const pre_thr = try dit.checkedMulBytes(&.{ m4, cols8 });
            const pre_p: gpu.IdParams = .{
                .a_off = 0,
                .b_off = 0,
                .m = m2,
                .n = k,
                .extra0 = k,
                .flags = 0, // direct A2/A3 from x_plus
            };
            try gpu.dispatch(ctx, "id_m4_ks_pre_a", &.{ x_plus, ks_a }, &pre_p, try dit.grid1d(pre_thr, 256), 256);
        }

        const x11_off: usize = try dit.checkedMulBytes(&.{ @as(usize, m4) * @as(usize, k) + @as(usize, k2), 2 });
        for (0..7) |s| {
            var a_buf = ks_a;
            var a_off: usize = 0;
            var a_stride: u32 = 0;
            switch (s) {
                0 => a_off = 0 * a_blk_bytes,
                1 => a_off = 1 * a_blk_bytes,
                2 => {
                    a_buf = x_plus;
                    a_off = 0;
                    a_stride = k;
                },
                3 => {
                    a_buf = x_plus;
                    a_off = x11_off;
                    a_stride = k;
                },
                4 => a_off = 2 * a_blk_bytes,
                5 => a_off = 3 * a_blk_bytes,
                6 => a_off = 4 * a_blk_bytes,
                else => unreachable,
            }
            try dit.dispatchLinear(ctx, .{
                .x_buf = a_buf,
                .x_off = a_off,
                .x_bf16 = true,
                .x_stride = a_stride,
                .w = makeBf16WeightRef(ks_w, s * w_blk_bytes, w_blk_bytes),
                .m = m4,
                .n = n2,
                .k = k2,
                .dst_buf = ks_m,
                .dst_off = s * m_blk_bytes,
                .dst_bf16 = m_bf16,
                .no_barrier = (s > 0),
                .dummy_buf = dummy_buf,
            });
        }

        // Launch INT8 NAX Y_- concurrently in the exact same wave as the 7 KS sub-GEMMs!
        try dispatchGemmI8Nax(
            ctx,
            x_q8,
            0,
            w_q8,
            0,
            x_scale,
            0,
            w_scale,
            0,
            y_minus,
            0,
            true,
            m2,
            n,
            k,
            true,
        );

        // Post-C for Y_+ (no SwiGLU yet; merge applies SwiGLU on Y_top / Y_bot).
        const post_cols8: usize = (@as(usize, n2) + 7) / 8;
        const post_thr = try dit.checkedMulBytes(&.{ m4, post_cols8 });
        var post_flags: u32 = gpu.gemm_out_bf16;
        if (!m_bf16) post_flags |= ks_flag_m_f32;
        const post_p: gpu.IdParams = .{
            .a_off = 0,
            .b_off = 0,
            .m = m2,
            .n = n,
            .extra0 = n,
            .flags = post_flags,
        };
        try gpu.dispatch(ctx, "id_m4_ks_post_c", &.{ ks_m, y_plus }, &post_p, try dit.grid1d(post_thr, 256), 256);
    }

    // 3. Fused merge Y_top = Y_+ + Y_-, Y_bot = Y_+ - Y_- with optional SwiGLU / add_dst.
    const merge_cols8: usize = (@as(usize, n) + 7) / 8;
    const merge_thr = try dit.checkedMulBytes(&.{ m2, merge_cols8 });
    var merge_flags: u32 = 0;
    if (add_dst) merge_flags |= gpu.gemm_add_dst;
    if (dst_bf16) merge_flags |= gpu.gemm_out_bf16;
    if (swiglu_dst) merge_flags |= gpu.gemm_swiglu_dst;
    const merge_p: gpu.IdParams = .{
        .a_off = 0,
        .b_off = 0,
        .c_off = @intCast(dst_off),
        .m = m,
        .n = n,
        .extra0 = dst_stride,
        .flags = merge_flags,
    };
    try gpu.dispatch(ctx, "id_m4_diff4diff_merge", &.{ y_plus, y_minus, dst_buf }, &merge_p, try dit.grid1d(merge_thr, 256), 256);
}

// ============================================================================
// Pure CPU Reference Implementations & Algebraic/Numerical Verification Tests
// (Zero dependency on Metal / `weights` module so `zig test strassen.zig` runs standalone!)
// ============================================================================

inline fn cpuF32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000 and (bits & 0x007F_FFFF) != 0) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((bits +% rounding_bias) >> 16);
}

inline fn cpuBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn cpuRoundBf16(x: f32) f32 {
    return cpuBf16ToF32(cpuF32ToBf16(x));
}

inline fn cpuE4m3ToF32(b: u8) f32 {
    const sign: u32 = @as(u32, b >> 7) << 31;
    const exp: u32 = (b >> 3) & 0x0F;
    const mant: u32 = b & 0x07;
    if (exp == 0x0F and mant == 0x07) {
        return @bitCast(sign | 0x7FC0_0000);
    }
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const mag = @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        return if (sign != 0) -mag else mag;
    }
    return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
}

inline fn cpuSilu(x: f32) f32 {
    if (x < -80.0) return 0.0;
    if (x > 80.0) return x;
    return x / (1.0 + @exp(-x));
}

/// Dense reference: `out[m, n] = sum_k x[m, k] * w[n, k]` (w stored row-major `[N, K]`).
pub fn cpuDenseMatmulTransB(
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    for (0..m) |r| {
        const x_row = x[r * k ..][0..k];
        const o_row = out[r * n ..][0..n];
        for (0..n) |c| {
            const w_row = w[c * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..k) |t| acc += @as(f64, x_row[t]) * @as(f64, w_row[t]);
            o_row[c] = @floatCast(acc);
        }
    }
}

/// Exact CPU mirror of our 1-level Karstadt-Schwartz `<2,2,2;7>` pipeline for `C[M,N] = X[M,K] @ W[N,K]^T`.
pub fn cpuKs1MatmulTransB(
    gpa: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
    bf16_ops: bool,
    use_1x_w_tilde: bool,
    m_in_bf16: bool,
) !void {
    return cpuKs1MatmulTransBEx(gpa, x, w, out, m, n, k, bf16_ops, use_1x_w_tilde, m_in_bf16, null);
}

pub fn cpuKs1MatmulTransBEx(
    gpa: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
    bf16_ops: bool,
    use_1x_w_tilde: bool,
    m_in_bf16: bool,
    swiglu_gate: ?[]const f32,
) !void {
    std.debug.assert(m % 2 == 0 and n % 2 == 0 and k % 2 == 0);
    const m2 = m / 2;
    const n2 = n / 2;
    const k2 = k / 2;

    const A = try gpa.alloc(f32, 7 * m2 * k2);
    defer gpa.free(A);
    const Wop = try gpa.alloc(f32, 7 * n2 * k2);
    defer gpa.free(Wop);
    const M = try gpa.alloc(f32, 7 * m2 * n2);
    defer gpa.free(M);

    const rnd = struct {
        inline fn f(v: f32, q: bool) f32 {
            return if (q) cpuRoundBf16(v) else v;
        }
    }.f;

    // Fused pre-A: [X00+X11, X10+X11, X00, X11, X00+X01, X10-X00, X01-X11]
    const a_blk = m2 * k2;
    for (0..m2) |r| {
        for (0..k2) |c| {
            const x00 = x[r * k + c];
            const x01 = x[r * k + k2 + c];
            const x10 = x[(r + m2) * k + c];
            const x11 = x[(r + m2) * k + k2 + c];
            const idx = r * k2 + c;
            A[0 * a_blk + idx] = rnd(x00 + x11, bf16_ops);
            A[1 * a_blk + idx] = rnd(x10 + x11, bf16_ops);
            A[2 * a_blk + idx] = rnd(x00, bf16_ops);
            A[3 * a_blk + idx] = rnd(x11, bf16_ops);
            A[4 * a_blk + idx] = rnd(x00 + x01, bf16_ops);
            A[5 * a_blk + idx] = rnd(x10 - x00, bf16_ops);
            A[6 * a_blk + idx] = rnd(x01 - x11, bf16_ops);
        }
    }

    // Weight packing: either ks1 (4-block phi_W -> 3 runtime sums) or ks1_cached (7-block direct).
    const w_blk = n2 * k2;
    for (0..n2) |r| {
        for (0..k2) |c| {
            const w00 = w[r * k + c];
            const w01 = w[r * k + k2 + c];
            const w10 = w[(r + n2) * k + c];
            const w11 = w[(r + n2) * k + k2 + c];
            const idx = r * k2 + c;
            if (use_1x_w_tilde) {
                const wt0 = rnd(w00, bf16_ops);
                const wt1 = rnd(w11, bf16_ops);
                const wt2 = rnd(w10 - w11, bf16_ops);
                const wt3 = rnd(w01 - w00, bf16_ops);
                const u2_val = wt0 + wt1;
                Wop[0 * w_blk + idx] = rnd(u2_val, bf16_ops);
                Wop[1 * w_blk + idx] = wt0;
                Wop[2 * w_blk + idx] = wt2;
                Wop[3 * w_blk + idx] = wt3;
                Wop[4 * w_blk + idx] = wt1;
                Wop[5 * w_blk + idx] = rnd(u2_val + wt2, bf16_ops);
                Wop[6 * w_blk + idx] = rnd(u2_val + wt3, bf16_ops);
            } else {
                Wop[0 * w_blk + idx] = rnd(w00 + w11, bf16_ops);
                Wop[1 * w_blk + idx] = rnd(w00, bf16_ops);
                Wop[2 * w_blk + idx] = rnd(w10 - w11, bf16_ops);
                Wop[3 * w_blk + idx] = rnd(w01 - w00, bf16_ops);
                Wop[4 * w_blk + idx] = rnd(w11, bf16_ops);
                Wop[5 * w_blk + idx] = rnd(w00 + w10, bf16_ops);
                Wop[6 * w_blk + idx] = rnd(w01 + w11, bf16_ops);
            }
        }
    }

    // 7 sub-GEMMs
    const m_blk = m2 * n2;
    for (0..7) |s| {
        cpuDenseMatmulTransB(
            A[s * a_blk ..][0..a_blk],
            Wop[s * w_blk ..][0..w_blk],
            M[s * m_blk ..][0..m_blk],
            m2,
            n2,
            k2,
        );
        if (m_in_bf16) {
            for (M[s * m_blk ..][0..m_blk]) |*v| v.* = cpuRoundBf16(v.*);
        }
    }

    // Post-C: 6 inner KS adds + 2 psi_C^{-1} adds + optional fused FP32 SwiGLU
    for (0..m2) |r| {
        for (0..n2) |c| {
            const idx = r * n2 + c;
            const v0 = M[0 * m_blk + idx];
            const v1 = M[1 * m_blk + idx];
            const v2 = M[2 * m_blk + idx];
            const v3 = M[3 * m_blk + idx];
            const v4 = M[4 * m_blk + idx];
            const v5 = M[5 * m_blk + idx];
            const v6 = M[6 * m_blk + idx];
            const ct1 = v2 + v4;
            const ct2 = v1 + v3;
            const s2 = (v0 + v2) + v3;
            const o00 = r * n + c;
            const o01 = r * n + n2 + c;
            const o10 = (r + m2) * n + c;
            const o11 = (r + m2) * n + n2 + c;
            var r00 = (s2 + v6) - ct1;
            var r01 = ct1;
            var r10 = ct2;
            var r11 = (s2 + v5) - ct2;
            if (swiglu_gate) |gate| {
                r00 = cpuSilu(gate[o00]) * r00;
                r01 = cpuSilu(gate[o01]) * r01;
                r10 = cpuSilu(gate[o10]) * r10;
                r11 = cpuSilu(gate[o11]) * r11;
            }
            out[o00] = rnd(r00, bf16_ops);
            out[o01] = rnd(r01, bf16_ops);
            out[o10] = rnd(r10, bf16_ops);
            out[o11] = rnd(r11, bf16_ops);
        }
    }
}

/// Exact CPU mirror of our 2-level Karstadt-Schwartz `<4,4,4;49>` kernels (`ks2_pack_w`, `ks2_pre_a`, `ks2_post_c`).
pub fn cpuKs2MatmulTransB(
    gpa: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
    bf16_ops: bool,
    m_in_bf16: bool,
) !void {
    std.debug.assert(m % 4 == 0 and n % 4 == 0 and k % 4 == 0);
    const m4 = m / 4;
    const n4 = n / 4;
    const k4 = k / 4;
    const a_blk = m4 * k4;
    const w_blk = n4 * k4;
    const m_blk = m4 * n4;

    const A49 = try gpa.alloc(f32, 49 * a_blk);
    defer gpa.free(A49);
    const W49 = try gpa.alloc(f32, 49 * w_blk);
    defer gpa.free(W49);
    const M49 = try gpa.alloc(f32, 49 * m_blk);
    defer gpa.free(M49);

    const rnd = struct {
        inline fn f(v: f32, q: bool) f32 {
            return if (q) cpuRoundBf16(v) else v;
        }
    }.f;

    // Pre-A49 (exact mirror of id_m4_ks2_pre_a)
    for (0..m4) |r| {
        for (0..k4) |c| {
            var q: [4][4]f32 = undefined;
            for (0..4) |rr| {
                for (0..4) |cc| {
                    q[rr][cc] = x[(rr * m4 + r) * k + (cc * k4 + c)];
                }
            }
            var P: [4][4]f32 = undefined;
            for (0..2) |or_| {
                for (0..2) |oc| {
                    const oq = (or_ << 1) | oc;
                    const a00 = q[or_ * 2 + 0][oc * 2 + 0];
                    const a01 = q[or_ * 2 + 0][oc * 2 + 1];
                    const a10 = q[or_ * 2 + 1][oc * 2 + 0];
                    const a11 = q[or_ * 2 + 1][oc * 2 + 1];
                    P[oq][0] = a00;
                    P[oq][1] = a11;
                    P[oq][2] = a10 + a11;
                    P[oq][3] = a00 + a01;
                }
            }
            var xh: [4][4]f32 = undefined;
            for (0..4) |i| {
                xh[0][i] = P[0][i];
                xh[1][i] = P[3][i];
                xh[2][i] = P[2][i] + P[3][i];
                xh[3][i] = P[0][i] + P[1][i];
            }
            const idx = r * k4 + c;
            for (0..7) |o| {
                var at: [4]f32 = undefined;
                for (0..4) |i| {
                    const v2_o = xh[0][i] + xh[1][i];
                    at[i] = switch (o) {
                        0 => v2_o,
                        1 => xh[2][i],
                        2 => xh[0][i],
                        3 => xh[1][i],
                        4 => xh[3][i],
                        5 => xh[2][i] - v2_o,
                        6 => xh[3][i] - v2_o,
                        else => unreachable,
                    };
                }
                const iv2 = at[0] + at[1];
                const base = o * 7;
                A49[(base + 0) * a_blk + idx] = rnd(iv2, bf16_ops);
                A49[(base + 1) * a_blk + idx] = rnd(at[2], bf16_ops);
                A49[(base + 2) * a_blk + idx] = rnd(at[0], bf16_ops);
                A49[(base + 3) * a_blk + idx] = rnd(at[1], bf16_ops);
                A49[(base + 4) * a_blk + idx] = rnd(at[3], bf16_ops);
                A49[(base + 5) * a_blk + idx] = rnd(at[2] - iv2, bf16_ops);
                A49[(base + 6) * a_blk + idx] = rnd(at[3] - iv2, bf16_ops);
            }
        }
    }

    // Pack W49 (exact mirror of id_m4_ks2_pack_w_*)
    for (0..n4) |r| {
        for (0..k4) |c| {
            var q: [4][4]f32 = undefined;
            for (0..4) |rr| {
                for (0..4) |cc| {
                    q[rr][cc] = w[(rr * n4 + r) * k + (cc * k4 + c)];
                }
            }
            var P: [4][4]f32 = undefined;
            for (0..2) |or_| {
                for (0..2) |oc| {
                    const oq = (or_ << 1) | oc;
                    const a00 = q[or_ * 2 + 0][oc * 2 + 0];
                    const a01 = q[or_ * 2 + 0][oc * 2 + 1];
                    const a10 = q[or_ * 2 + 1][oc * 2 + 0];
                    const a11 = q[or_ * 2 + 1][oc * 2 + 1];
                    P[oq][0] = a00;
                    P[oq][1] = a11;
                    P[oq][2] = a10 - a11;
                    P[oq][3] = a01 - a00;
                }
            }
            var wh: [4][4]f32 = undefined;
            for (0..4) |i| {
                wh[0][i] = P[0][i];
                wh[1][i] = P[3][i];
                wh[2][i] = P[2][i] - P[3][i];
                wh[3][i] = P[1][i] - P[0][i];
            }
            const idx = r * k4 + c;
            for (0..7) |o| {
                var wt: [4]f32 = undefined;
                for (0..4) |i| {
                    const u2_o = wh[0][i] + wh[1][i];
                    wt[i] = switch (o) {
                        0 => u2_o,
                        1 => wh[0][i],
                        2 => wh[2][i],
                        3 => wh[3][i],
                        4 => wh[1][i],
                        5 => u2_o + wh[2][i],
                        6 => u2_o + wh[3][i],
                        else => unreachable,
                    };
                }
                const iu2 = wt[0] + wt[1];
                const base = o * 7;
                W49[(base + 0) * w_blk + idx] = rnd(iu2, bf16_ops);
                W49[(base + 1) * w_blk + idx] = rnd(wt[0], bf16_ops);
                W49[(base + 2) * w_blk + idx] = rnd(wt[2], bf16_ops);
                W49[(base + 3) * w_blk + idx] = rnd(wt[3], bf16_ops);
                W49[(base + 4) * w_blk + idx] = rnd(wt[1], bf16_ops);
                W49[(base + 5) * w_blk + idx] = rnd(iu2 + wt[2], bf16_ops);
                W49[(base + 6) * w_blk + idx] = rnd(iu2 + wt[3], bf16_ops);
            }
        }
    }

    // 49 sub-GEMMs
    for (0..49) |s| {
        cpuDenseMatmulTransB(
            A49[s * a_blk ..][0..a_blk],
            W49[s * w_blk ..][0..w_blk],
            M49[s * m_blk ..][0..m_blk],
            m4,
            n4,
            k4,
        );
        if (m_in_bf16) {
            for (M49[s * m_blk ..][0..m_blk]) |*v| v.* = cpuRoundBf16(v.*);
        }
    }

    // Streaming post-C (exact mirror of id_m4_ks2_post_c)
    for (0..m4) |r| {
        for (0..n4) |c| {
            const idx = r * n4 + c;
            var Q: [4][4]f32 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
            for (0..7) |o| {
                const base = o * 7;
                const v0 = M49[(base + 0) * m_blk + idx];
                const v1 = M49[(base + 1) * m_blk + idx];
                const v2 = M49[(base + 2) * m_blk + idx];
                const v3 = M49[(base + 3) * m_blk + idx];
                const v4 = M49[(base + 4) * m_blk + idx];
                const v5 = M49[(base + 5) * m_blk + idx];
                const v6 = M49[(base + 6) * m_blk + idx];
                const ct1 = v2 + v4;
                const ct2 = v1 + v3;
                const s2 = (v0 + v2) + v3;
                const inner = [4]f32{ (s2 + v6) - ct1, ct1, ct2, (s2 + v5) - ct2 };
                for (0..4) |iq| {
                    switch (o) {
                        0 => {
                            Q[0][iq] += inner[iq];
                            Q[3][iq] += inner[iq];
                        },
                        1 => {
                            Q[2][iq] += inner[iq];
                            Q[3][iq] -= inner[iq];
                        },
                        2 => {
                            Q[1][iq] += inner[iq];
                            Q[3][iq] += inner[iq];
                        },
                        3 => {
                            Q[0][iq] += inner[iq];
                            Q[2][iq] += inner[iq];
                        },
                        4 => {
                            Q[0][iq] -= inner[iq];
                            Q[1][iq] += inner[iq];
                        },
                        5 => Q[3][iq] += inner[iq],
                        6 => Q[0][iq] += inner[iq],
                        else => unreachable,
                    }
                }
            }
            for (0..4) |oq| {
                const or_ = oq >> 1;
                const oc = oq & 1;
                for (0..4) |iq| {
                    const ir = iq >> 1;
                    const ic = iq & 1;
                    const gr = (or_ * 2 + ir) * m4 + r;
                    const gc = (oc * 2 + ic) * n4 + c;
                    out[gr * n + gc] = rnd(Q[oq][iq], bf16_ops);
                }
            }
        }
    }
}

/// Exact CPU mirror of our Diff4Diff BF16 + INT8 NAX pipeline.
pub fn cpuDiff4DiffMatmulTransB(
    gpa: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) !void {
    std.debug.assert(m % 2 == 0);
    const m2 = m / 2;

    // Offline symmetric per-row INT8 weights
    const w_q8 = try gpa.alloc(i8, n * k);
    defer gpa.free(w_q8);
    const w_sc = try gpa.alloc(f32, n);
    defer gpa.free(w_sc);
    for (0..n) |r| {
        var amax: f32 = 0.0;
        for (0..k) |c| amax = @max(amax, @abs(w[r * k + c]));
        w_sc[r] = amax / 127.0;
        const inv = if (amax > 0.0) 127.0 / amax else 0.0;
        for (0..k) |c| {
            const q = @round(w[r * k + c] * inv);
            w_q8[r * k + c] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
        }
    }

    // Split + dynamic symmetric per-row INT8 quant of X_-
    const x_plus = try gpa.alloc(f32, m2 * k);
    defer gpa.free(x_plus);
    const x_q8 = try gpa.alloc(i8, m2 * k);
    defer gpa.free(x_q8);
    const x_sc = try gpa.alloc(f32, m2);
    defer gpa.free(x_sc);
    for (0..m2) |r| {
        var amax: f32 = 0.0;
        for (0..k) |c| {
            const tv = x[r * k + c];
            const bv = x[(r + m2) * k + c];
            x_plus[r * k + c] = cpuRoundBf16(0.5 * (tv + bv));
            amax = @max(amax, @abs(0.5 * (tv - bv)));
        }
        x_sc[r] = amax / 127.0;
        const inv = if (amax > 0.0) 127.0 / amax else 0.0;
        for (0..k) |c| {
            const dm = 0.5 * (x[r * k + c] - x[(r + m2) * k + c]);
            const q = @round(dm * inv);
            x_q8[r * k + c] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
        }
    }

    // Y_+ via BF16 GEMM
    const y_plus = try gpa.alloc(f32, m2 * n);
    defer gpa.free(y_plus);
    cpuDenseMatmulTransB(x_plus, w, y_plus, m2, n, k);
    for (y_plus) |*v| v.* = cpuRoundBf16(v.*);

    // Y_- via INT8 x INT8 -> INT32 GEMM + rescale
    const y_minus = try gpa.alloc(f32, m2 * n);
    defer gpa.free(y_minus);
    for (0..m2) |r| {
        for (0..n) |c| {
            var acc: i32 = 0;
            for (0..k) |t| {
                acc += @as(i32, x_q8[r * k + t]) * @as(i32, w_q8[c * k + t]);
            }
            y_minus[r * n + c] = cpuRoundBf16(@as(f32, @floatFromInt(acc)) * (x_sc[r] * w_sc[c]));
        }
    }

    // Merge: Y_top = Y_+ + Y_-, Y_bot = Y_+ - Y_-
    for (0..m2) |r| {
        for (0..n) |c| {
            const yp = y_plus[r * n + c];
            const ym = y_minus[r * n + c];
            out[r * n + c] = cpuRoundBf16(yp + ym);
            out[(r + m2) * n + c] = cpuRoundBf16(yp - ym);
        }
    }
}

fn cpuRelL2(got: []const f32, ref: []const f32) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return @sqrt(num / @max(den, 1e-30));
}

fn fillRandF32(dst: []f32, seed: u64, scale: f32, round_bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (dst) |*v| {
        // Approximate Gaussian via sum of 3 uniforms in [-1, 1]
        const u = (r.float(f32) * 2.0 - 1.0) + (r.float(f32) * 2.0 - 1.0) + (r.float(f32) * 2.0 - 1.0);
        const val = u * scale;
        v.* = if (round_bf16) cpuRoundBf16(val) else val;
    }
}

test "KS-1 <2,2,2;7> exact FP32 identity on asymmetric non-square transposed shapes" {
    const gpa = std.testing.allocator;
    const shapes = [_][3]usize{
        .{ 18, 26, 22 },
        .{ 30, 14, 34 },
        .{ 24, 40, 16 },
    };
    for (shapes, 0..) |sh, idx| {
        const m = sh[0];
        const n = sh[1];
        const k = sh[2];
        const x = try gpa.alloc(f32, m * k);
        defer gpa.free(x);
        const w = try gpa.alloc(f32, n * k);
        defer gpa.free(w);
        const ref = try gpa.alloc(f32, m * n);
        defer gpa.free(ref);
        const got_cached = try gpa.alloc(f32, m * n);
        defer gpa.free(got_cached);
        const got_1x = try gpa.alloc(f32, m * n);
        defer gpa.free(got_1x);

        fillRandF32(x, 100 + idx, 1.0, false);
        fillRandF32(w, 200 + idx, 0.25, false);
        cpuDenseMatmulTransB(x, w, ref, m, n, k);
        try cpuKs1MatmulTransB(gpa, x, w, got_cached, m, n, k, false, false, false);
        try cpuKs1MatmulTransB(gpa, x, w, got_1x, m, n, k, false, true, false);

        try std.testing.expect(cpuRelL2(got_cached, ref) < 1e-5);
        try std.testing.expect(cpuRelL2(got_1x, ref) < 1e-5);
    }
}

test "KS-1 <2,2,2;7> BF16 accuracy (ks1 1.00x RAM & ks1_cached) and SwiGLU fusion" {
    const gpa = std.testing.allocator;
    const m: usize = 32;
    const n: usize = 48;
    const k: usize = 64;

    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);
    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    const got_f32m = try gpa.alloc(f32, m * n);
    defer gpa.free(got_f32m);
    const got_1x_f32m = try gpa.alloc(f32, m * n);
    defer gpa.free(got_1x_f32m);
    const got_bf16m = try gpa.alloc(f32, m * n);
    defer gpa.free(got_bf16m);

    fillRandF32(x, 42, 0.8, true);
    fillRandF32(w, 43, 0.05, true);
    cpuDenseMatmulTransB(x, w, ref, m, n, k);

    try cpuKs1MatmulTransB(gpa, x, w, got_f32m, m, n, k, true, false, false);
    try cpuKs1MatmulTransB(gpa, x, w, got_1x_f32m, m, n, k, true, true, false);
    try cpuKs1MatmulTransB(gpa, x, w, got_bf16m, m, n, k, true, true, true);

    try std.testing.expect(cpuRelL2(got_f32m, ref) < 5e-3);
    try std.testing.expect(cpuRelL2(got_1x_f32m, ref) < 5e-3);
    try std.testing.expect(cpuRelL2(got_bf16m, ref) < 7e-3);

    // Verify fused FP32 SwiGLU epilogue (silu(g) * v before BF16 round) matches reference.
    const g = try gpa.alloc(f32, m * n);
    defer gpa.free(g);
    fillRandF32(g, 44, 1.0, true);
    const ref_sw = try gpa.alloc(f32, m * n);
    defer gpa.free(ref_sw);
    const got_sw = try gpa.alloc(f32, m * n);
    defer gpa.free(got_sw);
    for (0..m * n) |i| ref_sw[i] = cpuSilu(g[i]) * ref[i];
    try cpuKs1MatmulTransBEx(gpa, x, w, got_sw, m, n, k, true, false, false, g);
    try std.testing.expect(cpuRelL2(got_sw, ref_sw) < 5e-3);
}

test "KS-2 <4,4,4;49> exact FP32 identity & BF16 accuracy on asymmetric non-square shapes" {
    const gpa = std.testing.allocator;
    const m: usize = 20;
    const n: usize = 28;
    const k: usize = 24;

    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);
    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    const got_fp32 = try gpa.alloc(f32, m * n);
    defer gpa.free(got_fp32);

    fillRandF32(x, 301, 1.0, false);
    fillRandF32(w, 302, 0.25, false);
    cpuDenseMatmulTransB(x, w, ref, m, n, k);
    try cpuKs2MatmulTransB(gpa, x, w, got_fp32, m, n, k, false, false);
    try std.testing.expect(cpuRelL2(got_fp32, ref) < 1e-5);

    // BF16 accuracy on larger shape
    const mb: usize = 32;
    const nb: usize = 48;
    const kb: usize = 64;
    const xb = try gpa.alloc(f32, mb * kb);
    defer gpa.free(xb);
    const wb = try gpa.alloc(f32, nb * kb);
    defer gpa.free(wb);
    const refb = try gpa.alloc(f32, mb * nb);
    defer gpa.free(refb);
    const got_bf = try gpa.alloc(f32, mb * nb);
    defer gpa.free(got_bf);

    fillRandF32(xb, 303, 0.8, true);
    fillRandF32(wb, 304, 0.05, true);
    cpuDenseMatmulTransB(xb, wb, refb, mb, nb, kb);
    try cpuKs2MatmulTransB(gpa, xb, wb, got_bf, mb, nb, kb, true, true);
    try std.testing.expect(cpuRelL2(got_bf, refb) < 1.5e-2);
}

test "Per-row FP8 w_scale baking equivalence (prevents cross-row scale corruption)" {
    const gpa = std.testing.allocator;
    const m: usize = 24;
    const n: usize = 32;
    const k: usize = 48;

    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();

    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    fillRandF32(x, 778, 0.8, true);

    const w_fp8 = try gpa.alloc(u8, n * k);
    defer gpa.free(w_fp8);
    const w_scale = try gpa.alloc(f32, n);
    defer gpa.free(w_scale);
    const w_raw = try gpa.alloc(f32, n * k);
    defer gpa.free(w_raw);
    const w_baked = try gpa.alloc(f32, n * k);
    defer gpa.free(w_baked);

    // Deliberately assign wildly different per-row scales across row r vs row r + N/2!
    for (0..n) |r| {
        w_scale[r] = if (r < n / 2) 0.002 else 50.0;
        for (0..k) |c| {
            // Finite e4m3fn bytes (avoid 0x7F / 0xFF NaNs)
            var b = rng.int(u8);
            if ((b & 0x7F) == 0x7F) b = 0x38;
            w_fp8[r * k + c] = b;
            const raw = cpuE4m3ToF32(b);
            w_raw[r * k + c] = raw;
            w_baked[r * k + c] = cpuRoundBf16(raw * w_scale[r]);
        }
    }

    // Exact FP8 + epilogue per-row scale reference
    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    cpuDenseMatmulTransB(x, w_raw, ref, m, n, k);
    for (0..m) |r| {
        for (0..n) |c| ref[r * n + c] *= w_scale[c];
    }

    // Baked KS-1 and KS-2 match reference accurately!
    const got_ks1 = try gpa.alloc(f32, m * n);
    defer gpa.free(got_ks1);
    try cpuKs1MatmulTransB(gpa, x, w_baked, got_ks1, m, n, k, true, false, false);
    try std.testing.expect(cpuRelL2(got_ks1, ref) < 5e-3);

    const got_ks2 = try gpa.alloc(f32, m * n);
    defer gpa.free(got_ks2);
    try cpuKs2MatmulTransB(gpa, x, w_baked, got_ks2, m, n, k, true, false);
    try std.testing.expect(cpuRelL2(got_ks2, ref) < 1.5e-2);

    // Unbaked Strassen + epilogue scale would suffer catastrophic corruption if scales differ!
    // Verify that baking fixed the bug (unbaked KS-1 would mix row r and row r+N/2 BEFORE scaling).
    const bad = try gpa.alloc(f32, m * n);
    defer gpa.free(bad);
    // Simulate unbaked: form W_raw sums, run GEMM, apply w_scale only in epilogue -> wait:
    // linear algebra says sum_s M_s == X @ W_raw^T ONLY if no BF16 dynamic range or if scale is applied AFTER post_c!
    // If scale were applied inside the sub-GEMM epilogue (as baseline dit.zig does on W_00..W_11),
    // M_s multiplies by w_scale[n % (N/2)] which corrupts the bottom half by 50.0 / 0.002 = 25000x!
    cpuDenseMatmulTransB(x, w_raw, bad, m, n, k);
    for (0..m) |r| {
        for (0..n) |c| bad[r * n + c] *= w_scale[c % (n / 2)];
    }
    try std.testing.expect(cpuRelL2(bad, ref) > 0.5);
}

test "Diff4Diff paired-half identity & INT8 error bound (correlated, uncorrelated, identical)" {
    const gpa = std.testing.allocator;
    const m: usize = 32;
    const n: usize = 48;
    const k: usize = 128;

    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);
    fillRandF32(w, 501, 0.05, true);

    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    const got = try gpa.alloc(f32, m * n);
    defer gpa.free(got);

    // Case 1: Completely uncorrelated halves (worst case)
    fillRandF32(x, 502, 0.8, true);
    cpuDenseMatmulTransB(x, w, ref, m, n, k);
    try cpuDiff4DiffMatmulTransB(gpa, x, w, got, m, n, k);
    try std.testing.expect(cpuRelL2(got, ref) < 1e-2);

    // Case 2: Correlated paired halves (like --num-images 2)
    const noise = try gpa.alloc(f32, (m / 2) * k);
    defer gpa.free(noise);
    fillRandF32(noise, 503, 0.8, true);
    for (0..(m / 2) * k) |i| {
        x[(m / 2) * k + i] = cpuRoundBf16(0.85 * x[i] + 0.526 * noise[i]);
    }
    cpuDenseMatmulTransB(x, w, ref, m, n, k);
    try cpuDiff4DiffMatmulTransB(gpa, x, w, got, m, n, k);
    try std.testing.expect(cpuRelL2(got, ref) < 5e-3);

    // Case 3: Identical halves (X_- == 0 -> tests zero-scale safety, zero NaNs!)
    for (0..(m / 2) * k) |i| x[(m / 2) * k + i] = x[i];
    cpuDenseMatmulTransB(x, w, ref, m, n, k);
    try cpuDiff4DiffMatmulTransB(gpa, x, w, got, m, n, k);
    for (got) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(cpuRelL2(got, ref) < 3e-3);
}

test "Odd and non-divisible row peeling (DropKS for M=4125, M=4127, and numerical matmul)" {
    // Verify peelRows on real Ideogram 4.6 prompt lengths
    try std.testing.expectEqual(RowPeel{ .rem = 0, .aligned = 4124 }, peelRows(.ks1, 4124));
    try std.testing.expectEqual(RowPeel{ .rem = 1, .aligned = 4124 }, peelRows(.ks1, 4125));
    try std.testing.expectEqual(RowPeel{ .rem = 1, .aligned = 4126 }, peelRows(.ks1_cached, 4127));
    try std.testing.expectEqual(RowPeel{ .rem = 0, .aligned = 4124 }, peelRows(.ks2_cached, 4124));
    try std.testing.expectEqual(RowPeel{ .rem = 1, .aligned = 4124 }, peelRows(.ks2_cached, 4125));
    try std.testing.expectEqual(RowPeel{ .rem = 3, .aligned = 4124 }, peelRows(.ks2_cached, 4127));
    try std.testing.expectEqual(RowPeel{ .rem = 1, .aligned = 4124 }, peelRows(.diff4diff, 4125));
    try std.testing.expectEqual(RowPeel{ .rem = 3, .aligned = 4124 }, peelRows(.diff4diff_ks1, 4127));
    // Below minM falls back cleanly to dense
    try std.testing.expectEqual(RowPeel{ .rem = 128, .aligned = 0 }, peelRows(.ks1, 128));
    try std.testing.expectEqual(RowPeel{ .rem = 256, .aligned = 0 }, peelRows(.ks2_cached, 256));

    // Numerical verification of row peeling on odd M=35 (KS-1 peels 1, KS-2 peels 3)
    const gpa = std.testing.allocator;
    const m: usize = 35;
    const n: usize = 28;
    const k: usize = 24;
    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);
    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    const got1 = try gpa.alloc(f32, m * n);
    defer gpa.free(got1);
    const got2 = try gpa.alloc(f32, m * n);
    defer gpa.free(got2);

    fillRandF32(x, 601, 1.0, false);
    fillRandF32(w, 602, 0.25, false);
    cpuDenseMatmulTransB(x, w, ref, m, n, k);

    // KS-1 peel 1 row + KS-1 on 34 rows
    const rem1: usize = m % 2;
    cpuDenseMatmulTransB(x[0 .. rem1 * k], w, got1[0 .. rem1 * n], rem1, n, k);
    try cpuKs1MatmulTransB(gpa, x[rem1 * k ..], w, got1[rem1 * n ..], m - rem1, n, k, false, false, false);
    try std.testing.expect(cpuRelL2(got1, ref) < 1e-5);

    // KS-2 peel 3 rows + KS-2 on 32 rows
    const rem2: usize = m % 4;
    cpuDenseMatmulTransB(x[0 .. rem2 * k], w, got2[0 .. rem2 * n], rem2, n, k);
    try cpuKs2MatmulTransB(gpa, x[rem2 * k ..], w, got2[rem2 * n ..], m - rem2, n, k, false, false);
    try std.testing.expect(cpuRelL2(got2, ref) < 1e-5);
}

test "Diff4Diff+KS1 hybrid (BF16 KS-1 on X_+ & INT8 NAX on X_-) numerical accuracy" {
    const gpa = std.testing.allocator;
    const m: usize = 32;
    const n: usize = 48;
    const k: usize = 128;
    const m2 = m / 2;

    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);
    fillRandF32(w, 801, 0.05, true);

    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    fillRandF32(x, 802, 0.8, true);
    // Correlated halves (num_images == 2 regime)
    const noise = try gpa.alloc(f32, m2 * k);
    defer gpa.free(noise);
    fillRandF32(noise, 803, 0.8, true);
    for (0..m2 * k) |i| x[m2 * k + i] = cpuRoundBf16(0.85 * x[i] + 0.526 * noise[i]);

    const ref = try gpa.alloc(f32, m * n);
    defer gpa.free(ref);
    cpuDenseMatmulTransB(x, w, ref, m, n, k);

    // Split X -> X_+ (BF16), X_- (INT8)
    const x_plus = try gpa.alloc(f32, m2 * k);
    defer gpa.free(x_plus);
    const x_q8 = try gpa.alloc(i8, m2 * k);
    defer gpa.free(x_q8);
    const x_sc = try gpa.alloc(f32, m2);
    defer gpa.free(x_sc);
    for (0..m2) |r| {
        var amax: f32 = 0.0;
        for (0..k) |c| {
            const tv = x[r * k + c];
            const bv = x[(r + m2) * k + c];
            x_plus[r * k + c] = cpuRoundBf16(0.5 * (tv + bv));
            amax = @max(amax, @abs(0.5 * (tv - bv)));
        }
        x_sc[r] = amax / 127.0;
        const inv = if (amax > 0.0) 127.0 / amax else 0.0;
        for (0..k) |c| {
            const dm = 0.5 * (x[r * k + c] - x[(r + m2) * k + c]);
            x_q8[r * k + c] = @intFromFloat(std.math.clamp(@round(dm * inv), -127.0, 127.0));
        }
    }

    // Y_+ via KS-1 BF16
    const y_plus = try gpa.alloc(f32, m2 * n);
    defer gpa.free(y_plus);
    try cpuKs1MatmulTransB(gpa, x_plus, w, y_plus, m2, n, k, true, false, true);

    // Y_- via INT8
    const w_q8 = try gpa.alloc(i8, n * k);
    defer gpa.free(w_q8);
    const w_sc = try gpa.alloc(f32, n);
    defer gpa.free(w_sc);
    for (0..n) |r| {
        var amax: f32 = 0.0;
        for (0..k) |c| amax = @max(amax, @abs(w[r * k + c]));
        w_sc[r] = amax / 127.0;
        const inv = if (amax > 0.0) 127.0 / amax else 0.0;
        for (0..k) |c| w_q8[r * k + c] = @intFromFloat(std.math.clamp(@round(w[r * k + c] * inv), -127.0, 127.0));
    }
    const y_minus = try gpa.alloc(f32, m2 * n);
    defer gpa.free(y_minus);
    for (0..m2) |r| {
        for (0..n) |c| {
            var acc: i32 = 0;
            for (0..k) |t| acc += @as(i32, x_q8[r * k + t]) * @as(i32, w_q8[c * k + t]);
            y_minus[r * n + c] = cpuRoundBf16(@as(f32, @floatFromInt(acc)) * (x_sc[r] * w_sc[c]));
        }
    }

    const got = try gpa.alloc(f32, m * n);
    defer gpa.free(got);
    for (0..m2) |r| {
        for (0..n) |c| {
            got[r * n + c] = cpuRoundBf16(y_plus[r * n + c] + y_minus[r * n + c]);
            got[(r + m2) * n + c] = cpuRoundBf16(y_plus[r * n + c] - y_minus[r * n + c]);
        }
    }
    try std.testing.expect(cpuRelL2(got, ref) < 1e-2);
}

test "Mode parsing and fail-loud on invalid NANO_IDEOGRAM_STRASSEN" {
    try std.testing.expectEqual(Mode.off, try parseMode(""));
    try std.testing.expectEqual(Mode.off, try parseMode("0"));
    try std.testing.expectEqual(Mode.off, try parseMode("off"));
    try std.testing.expectEqual(Mode.ks1, try parseMode("ks1"));
    try std.testing.expectEqual(Mode.ks1_cached, try parseMode("ks1_cached"));
    try std.testing.expectEqual(Mode.ks2_cached, try parseMode("ks2_cached"));
    try std.testing.expectEqual(Mode.diff4diff, try parseMode("diff4diff"));
    try std.testing.expectEqual(Mode.diff4diff_ks1, try parseMode("diff4diff_ks1"));
    try std.testing.expectError(error.InvalidStrassenMode, parseMode("ks3_bogus"));
}
