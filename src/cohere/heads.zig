//! The alignment heads of Cohere Transcribe 2.0 Nano, on the host in float32 (Accelerate):
//!
//! - the word timestamp (CTC) head, a linear map (kernel-1 conv) from the output of encoder
//!   block `word_timestamp_layer` (before the final norm) to 14,965 classes per encoder frame;
//! - the word boundary head (`CohereAsrV2AlignmentHeadProjector` + `CohereAsrV2WordBoundaryHead`):
//!   the output of block `word_boundary_layer` projected to 256 and upsampled x8 with per-subframe
//!   embeddings, plus a kernel-5 conv over the normalized log-mel features, then residual blocks
//!   of (GroupNorm(1) -> dilated kernel-5 conv -> GELU -> pointwise conv), then a 2-class
//!   classifier: word-start and word-end logits per spectrogram frame (10 ms).
//!
//! Weights are the converter's float32 copies of the upstream `aux_ctc.*` tensors.
const std = @import("std");
const weights = @import("weights");
const Config = @import("config.zig").Config;

extern fn cblas_sgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
extern fn vvexpf(dst: [*]f32, src: [*]const f32, count: *const c_int) void;
extern fn erff(x: f32) f32;
const row_major = 101;
const no_trans = 111;
const trans = 112;

/// C = A[m,k] * B[n,k]^T (+ C when `accumulate`).
fn gemmNT(m: usize, n: usize, k: usize, a: []const f32, b: []const f32, c: []f32, accumulate: bool) void {
    if (m == 0 or n == 0) return;
    cblas_sgemm(row_major, no_trans, trans, @intCast(m), @intCast(n), @intCast(k), 1.0, a.ptr, @intCast(k), b.ptr, @intCast(k), if (accumulate) 1.0 else 0.0, c.ptr, @intCast(n));
}

pub const Block = struct {
    dilation: usize,
    norm_w: []const f32,
    norm_b: []const f32,
    conv_w: []f32, // per tap: [K][H out][H in] (repacked from the upstream [H out][H in][K])
    conv_b: []const f32,
    pw_w: []const f32, // [H][H]
    pw_b: []const f32,
};

pub const Heads = struct {
    gpa: std.mem.Allocator,
    a: Config.Alignment,
    d: usize, // encoder width (768)
    mels: usize,
    ctc_w: []const f32, // [V][d]
    ctc_b: []const f32,
    enc_w: []const f32, // [H][d]
    enc_b: []const f32,
    sub: []const f32, // [subsampling][H]
    mel_w: []f32, // per tap: [K][H][mels] (repacked from [H][mels][K])
    mel_b: []const f32,
    blocks: []Block,
    out_w: []const f32, // [2][H]
    out_b: []const f32,

    /// Binds the heads' float32 weights in the mapped checkpoint. `error.CheckpointLacksAlignmentHeads`
    /// for checkpoints converted before the converter kept them.
    pub fn init(gpa: std.mem.Allocator, store: *const weights.Store, c: *const Config) !Heads {
        const a = c.alignment orelse return error.CheckpointLacksAlignmentHeads;
        if ((try store.find("aux_ctc.boundary_head.out.weight")) == null) return error.CheckpointLacksAlignmentHeads;
        const d: usize = c.enc_hidden;
        const H: usize = a.hidden;
        const K: usize = a.kernel;
        const V: usize = a.ctc_vocab;
        var buf: [128]u8 = undefined;
        const ctc_prefix = try std.fmt.bufPrint(&buf, "aux_ctc.heads.{d}.net.1", .{a.ctc_layer});
        var buf2: [128]u8 = undefined;
        const h: Heads = .{
            .gpa = gpa,
            .a = a,
            .d = d,
            .mels = c.mels,
            .ctc_w = try f32s(store, try std.fmt.bufPrint(&buf2, "{s}.weight", .{ctc_prefix}), &.{ V, d, 1 }),
            .ctc_b = try f32s(store, try std.fmt.bufPrint(&buf2, "{s}.bias", .{ctc_prefix}), &.{V}),
            .enc_w = try f32s(store, "aux_ctc.boundary_head.enc_proj.weight", &.{ H, d }),
            .enc_b = try f32s(store, "aux_ctc.boundary_head.enc_proj.bias", &.{H}),
            .sub = try f32s(store, "aux_ctc.boundary_head.sub", &.{ a.subsampling, H }),
            .mel_w = try perTap(gpa, try f32s(store, "aux_ctc.boundary_head.mel_proj.weight", &.{ H, c.mels, K }), H, c.mels, K),
            .mel_b = try f32s(store, "aux_ctc.boundary_head.mel_proj.bias", &.{H}),
            .blocks = try gpa.alloc(Block, a.dilations.len),
            .out_w = try f32s(store, "aux_ctc.boundary_head.out.weight", &.{ 2, H, 1 }),
            .out_b = try f32s(store, "aux_ctc.boundary_head.out.bias", &.{2}),
        };
        errdefer gpa.free(h.mel_w);
        errdefer gpa.free(h.blocks);
        var made: usize = 0;
        errdefer for (h.blocks[0..made]) |b| gpa.free(b.conv_w);
        for (h.blocks, a.dilations, 0..) |*b, dil, i| {
            b.* = .{
                .dilation = dil,
                .norm_w = try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.norm.weight", .{i}), &.{H}),
                .norm_b = try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.norm.bias", .{i}), &.{H}),
                .conv_w = try perTap(gpa, try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.conv.weight", .{i}), &.{ H, H, K }), H, H, K),
                .conv_b = try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.conv.bias", .{i}), &.{H}),
                .pw_w = try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.pw.weight", .{i}), &.{ H, H, 1 }),
                .pw_b = try f32s(store, try std.fmt.bufPrint(&buf2, "aux_ctc.boundary_head.blocks.{d}.pw.bias", .{i}), &.{H}),
            };
            made += 1;
        }
        return h;
    }

    pub fn deinit(h: *Heads) void {
        for (h.blocks) |b| h.gpa.free(b.conv_w);
        h.gpa.free(h.blocks);
        h.gpa.free(h.mel_w);
    }

    /// Per-frame log-sum-exp of the CTC head's logits over all classes (the log-softmax's
    /// normalizer), for `T` frames of `hidden` ([T][d], output of block `ctc_layer`).
    /// `scratch` is reused across calls (T x V floats, allocated with `gpa`).
    pub fn ctcLogSumExp(h: *const Heads, gpa: std.mem.Allocator, hidden: []const f32, T: usize, scratch: *std.ArrayList(f32), lse: []f32) !void {
        const V: usize = h.a.ctc_vocab;
        try scratch.resize(gpa, T * V);
        const logits = scratch.items;
        gemmNT(T, V, h.d, hidden, h.ctc_w, logits, false);
        const n: c_int = @intCast(V);
        const body = V - V % 8;
        for (0..T) |t| {
            const row = logits[t * V ..][0..V];
            var mxv: Vf = @splat(-std.math.inf(f32));
            var i: usize = 0;
            while (i < body) : (i += 8) {
                const v = @as(Vf, row[i..][0..8].*) + @as(Vf, h.ctc_b[i..][0..8].*);
                row[i..][0..8].* = v;
                mxv = @max(mxv, v);
            }
            var mx = @reduce(.Max, mxv);
            while (i < V) : (i += 1) {
                row[i] += h.ctc_b[i];
                mx = @max(mx, row[i]);
            }
            i = 0;
            while (i < body) : (i += 8) row[i..][0..8].* = @as(Vf, row[i..][0..8].*) - @as(Vf, @splat(mx));
            while (i < V) : (i += 1) row[i] -= mx;
            vvexpf(row.ptr, row.ptr, &n);
            var sv: Vf = @splat(0);
            i = 0;
            while (i < body) : (i += 8) sv += @as(Vf, row[i..][0..8].*);
            var sum = @reduce(.Add, sv);
            while (i < V) : (i += 1) sum += row[i];
            lse[t] = mx + @log(sum);
        }
    }

    /// Full CTC logits, [T][V] (for checks against the reference).
    pub fn ctcLogits(h: *const Heads, gpa: std.mem.Allocator, hidden: []const f32, T: usize) ![]f32 {
        const V: usize = h.a.ctc_vocab;
        const out = try gpa.alloc(f32, T * V);
        gemmNT(T, V, h.d, hidden, h.ctc_w, out, false);
        for (0..T) |t| for (out[t * V ..][0..V], h.ctc_b) |*v, b| {
            v.* += b;
        };
        return out;
    }

    /// Log-softmax of the CTC head restricted to `classes`: [T][classes.len], `lse` from `ctcLogSumExp`.
    pub fn ctcLogProbs(h: *const Heads, gpa: std.mem.Allocator, hidden: []const f32, T: usize, lse: []const f32, classes: []const u32) ![]f32 {
        const K = classes.len;
        const w = try gpa.alloc(f32, K * h.d);
        defer gpa.free(w);
        for (classes, 0..) |cls, k| @memcpy(w[k * h.d ..][0..h.d], h.ctc_w[cls * h.d ..][0..h.d]);
        const out = try gpa.alloc(f32, T * K);
        gemmNT(T, K, h.d, hidden, w, out, false);
        for (0..T) |t| for (out[t * K ..][0..K], classes) |*v, cls| {
            v.* = (v.* + h.ctc_b[cls]) - lse[t];
        };
        return out;
    }

    /// Word-start and word-end logits, [F][2], for the `F` spectrogram frames of a chunk:
    /// `hidden` [T][d] is the output of block `boundary_layer` (T = ceil(F / subsampling)),
    /// `mel` [F][mels] the normalized log-mel features the encoder read. `gpa` for temporaries.
    pub fn boundaryLogits(h: *const Heads, gpa: std.mem.Allocator, hidden: []const f32, T: usize, mel: []const f32, F: usize, out: []f32) !void {
        const H: usize = h.a.hidden;
        const S: usize = h.a.subsampling;
        const K: usize = h.a.kernel;
        if (T * S < F or mel.len < F * h.mels or hidden.len < T * h.d or out.len != F * 2) return error.InvalidAlignmentInput;

        // projector: encoder states per subframe + kernel-5 conv over the mel features
        const proj = try gpa.alloc(f32, T * H);
        defer gpa.free(proj);
        gemmNT(T, H, h.d, hidden, h.enc_w, proj, false);
        const x = try gpa.alloc(f32, F * H);
        defer gpa.free(x);
        for (0..F) |f| {
            const row = x[f * H ..][0..H];
            const pr = proj[(f / S) * H ..][0..H];
            const sr = h.sub[(f % S) * H ..][0..H];
            var c: usize = 0;
            while (c + 8 <= H) : (c += 8) {
                row[c..][0..8].* = (@as(Vf, pr[c..][0..8].*) + @as(Vf, h.enc_b[c..][0..8].*)) +
                    (@as(Vf, sr[c..][0..8].*) + @as(Vf, h.mel_b[c..][0..8].*));
            }
            while (c < H) : (c += 1) row[c] = pr[c] + h.enc_b[c] + sr[c] + h.mel_b[c];
        }
        convSame(mel, F, h.mels, H, K, 1, h.mel_w, x);

        // residual blocks
        const normed = try gpa.alloc(f32, F * H);
        defer gpa.free(normed);
        const mid = try gpa.alloc(f32, F * H);
        defer gpa.free(mid);
        for (h.blocks) |b| {
            groupNorm1(x, F, H, b.norm_w, b.norm_b, 1e-5, normed);
            for (0..F) |f| @memcpy(mid[f * H ..][0..H], b.conv_b);
            convSame(normed, F, H, H, K, b.dilation, b.conv_w, mid);
            geluInPlace(mid);
            for (0..F) |f| {
                const xr = x[f * H ..][0..H];
                var c: usize = 0;
                while (c + 8 <= H) : (c += 8) {
                    xr[c..][0..8].* = @as(Vf, xr[c..][0..8].*) + @as(Vf, b.pw_b[c..][0..8].*);
                }
                while (c < H) : (c += 1) xr[c] += b.pw_b[c];
            }
            gemmNT(F, H, H, mid, b.pw_w, x, true);
        }
        for (0..F) |f| {
            out[2 * f] = h.out_b[0];
            out[2 * f + 1] = h.out_b[1];
        }
        gemmNT(F, 2, H, x, h.out_w, out, true);
    }
};

fn f32s(store: *const weights.Store, name: []const u8, shape: []const usize) ![]const f32 {
    const w = store.getRaw(name, shape, .f32) catch |err| switch (err) {
        error.MissingWeight => return error.CheckpointLacksAlignmentHeads,
        else => return err,
    };
    if (w.tensor.offset % 4 != 0) return error.UnsupportedTensorLayout;
    var count: usize = 1;
    for (shape) |d| count *= d;
    const base: [*]const u8 = @ptrCast(w.buffer.floats().ptr);
    const p: [*]const f32 = @ptrCast(@alignCast(base + w.tensor.offset));
    return p[0..count];
}

/// [O][C][K] -> [K][O][C], one GEMM operand per tap.
fn perTap(gpa: std.mem.Allocator, w: []const f32, O: usize, C: usize, K: usize) ![]f32 {
    const out = try gpa.alloc(f32, O * C * K);
    for (0..O) |o| for (0..C) |c| for (0..K) |k| {
        out[(k * O + o) * C + c] = w[(o * C + c) * K + k];
    };
    return out;
}

/// y[f] += sum_k x[f + (k - K/2) * dilation] * W_k^T, zero padding outside [0, F): a "same"
/// dilated conv over time as one accumulating GEMM per tap on shifted rows (`w` from `perTap`).
fn convSame(x: []const f32, F: usize, C: usize, O: usize, K: usize, dilation: usize, w: []const f32, y: []f32) void {
    for (0..K) |k| {
        const shift: isize = (@as(isize, @intCast(k)) - @as(isize, @intCast(K / 2))) * @as(isize, @intCast(dilation));
        const f0: usize = @intCast(@max(0, -shift));
        const f1: usize = @intCast(@min(@as(isize, @intCast(F)), @as(isize, @intCast(F)) - shift));
        if (f1 <= f0) continue;
        const src: usize = @intCast(@as(isize, @intCast(f0)) + shift);
        gemmNT(f1 - f0, O, C, x[src * C ..], w[k * O * C ..][0 .. O * C], y[f0 * O ..], true);
    }
}

/// cols[f][c * K + k] = x[f + (k - K/2) * dilation][c], zero outside [0, F): a "same" conv as a GEMM
/// against weights laid out [out][in][K].
fn im2col(x: []const f32, F: usize, C: usize, K: usize, dilation: usize, cols: []f32) void {
    const half: isize = @intCast(K / 2);
    for (0..F) |f| {
        const row = cols[f * C * K ..][0 .. C * K];
        for (0..K) |k| {
            const src: isize = @as(isize, @intCast(f)) + (@as(isize, @intCast(k)) - half) * @as(isize, @intCast(dilation));
            if (src < 0 or src >= @as(isize, @intCast(F))) {
                for (0..C) |c| row[c * K + k] = 0;
            } else {
                const xr = x[@as(usize, @intCast(src)) * C ..][0..C];
                for (xr, 0..) |v, c| row[c * K + k] = v;
            }
        }
    }
}

const Vd = @Vector(8, f64);

/// GroupNorm with one group over [F][C] (statistics over all of it, biased variance), per-channel affine.
pub fn groupNorm1(x: []const f32, F: usize, C: usize, w: []const f32, b: []const f32, eps: f32, out: []f32) void {
    const n = F * C;
    var sv: Vd = @splat(0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const xv: Vd = @floatCast(@as(Vf, x[i..][0..8].*));
        sv += xv;
    }
    var sum: f64 = @reduce(.Add, sv);
    while (i < n) : (i += 1) sum += x[i];
    const mean = sum / @as(f64, @floatFromInt(n));
    const mv_d: Vd = @splat(mean);
    var sqv: Vd = @splat(0);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const dv = @as(Vd, @floatCast(@as(Vf, x[i..][0..8].*))) - mv_d;
        sqv = @mulAdd(Vd, dv, dv, sqv);
    }
    var sq: f64 = @reduce(.Add, sqv);
    while (i < n) : (i += 1) {
        const dv = x[i] - mean;
        sq += dv * dv;
    }
    const variance = sq / @as(f64, @floatFromInt(n));
    const inv: f32 = @floatCast(1.0 / @sqrt(variance + eps));
    const m: f32 = @floatCast(mean);
    const mv: Vf = @splat(m);
    const iv: Vf = @splat(inv);
    for (0..F) |f| {
        const xr = x[f * C ..][0..C];
        const orow = out[f * C ..][0..C];
        var c: usize = 0;
        while (c + 8 <= C) : (c += 8) {
            const normv = (@as(Vf, xr[c..][0..8].*) - mv) * iv;
            orow[c..][0..8].* = @mulAdd(Vf, normv, w[c..][0..8].*, b[c..][0..8].*);
        }
        while (c < C) : (c += 1) {
            orow[c] = (xr[c] - m) * inv * w[c] + b[c];
        }
    }
}

/// Exact (erf) GELU, as torch's default.
fn gelu(v: f32) f32 {
    return 0.5 * v * (1.0 + erff(v * std.math.sqrt1_2));
}

const Vf = @Vector(8, f32);

/// float32 erf as Eigen's / XLA's rational approximation (a few ulp), 8 lanes at a time.
fn erfV(x_in: Vf) Vf {
    const x = @min(@max(x_in, @as(Vf, @splat(-4.0))), @as(Vf, @splat(4.0)));
    const x2 = x * x;
    var p: Vf = @splat(-2.72614225801306e-10);
    inline for (.{ 2.77068142495902e-08, -2.10102402082508e-06, -5.69250639462346e-05, -7.34990630326855e-04, -2.95459980854025e-03, -1.60960333262415e-02 }) |c|
        p = @mulAdd(Vf, x2, p, @splat(c));
    p = x * p;
    var q: Vf = @splat(-1.45660718464996e-05);
    inline for (.{ -2.13374055278905e-04, -1.68282697438203e-03, -7.37332916720468e-03, -1.42647390514189e-02 }) |c|
        q = @mulAdd(Vf, x2, q, @splat(c));
    return p / q;
}

fn geluInPlace(v: []f32) void {
    var i: usize = 0;
    while (i + 8 <= v.len) : (i += 8) {
        const x: Vf = v[i..][0..8].*;
        v[i..][0..8].* = @as(Vf, @splat(0.5)) * x * (@as(Vf, @splat(1.0)) + erfV(x * @as(Vf, @splat(std.math.sqrt1_2))));
    }
    while (i < v.len) : (i += 1) v[i] = gelu(v[i]);
}

test "im2col and groupNorm1 on a tiny input" {
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 }; // F=3, C=2
    var cols: [3 * 2 * 3]f32 = undefined;
    im2col(&x, 3, 2, 3, 1, &cols);
    // frame 0: k=0 -> f=-1 (0), k=1 -> f=0, k=2 -> f=1
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 3, 0, 2, 4 }, cols[0..6]);
    try std.testing.expectEqualSlices(f32, &.{ 3, 5, 0, 4, 6, 0 }, cols[12..18]);
    var out: [6]f32 = undefined;
    groupNorm1(&x, 3, 2, &.{ 1, 2 }, &.{ 0, 1 }, 0, &out);
    // mean 3.5, var 35/12
    const inv: f32 = @floatCast(1.0 / @sqrt(35.0 / 12.0));
    try std.testing.expectApproxEqAbs((1 - 3.5) * inv, out[0], 1e-6);
    try std.testing.expectApproxEqAbs((6 - 3.5) * inv * 2 + 1, out[5], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), gelu(1.0), 1e-6);
    // the vector GELU against libm's erf
    var vals: [64]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 32) * 0.21;
    var fast = vals;
    geluInPlace(&fast);
    for (vals, fast) |v, f| try std.testing.expectApproxEqAbs(gelu(v), f, 2e-6 * @max(1, @abs(v)));
}

test "convSame equals the im2col GEMM" {
    const gpa = std.testing.allocator;
    const F = 11;
    const C = 3;
    const O = 2;
    const K = 5;
    var x: [F * C]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)));
    var w: [O * C * K]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.7);
    for ([_]usize{ 1, 2, 4 }) |dil| {
        var cols: [F * C * K]f32 = undefined;
        im2col(&x, F, C, K, dil, &cols);
        var want: [F * O]f32 = @splat(0);
        gemmNT(F, O, C * K, &cols, &w, &want, true);
        const wt = try perTap(gpa, &w, O, C, K);
        defer gpa.free(wt);
        var got: [F * O]f32 = @splat(0);
        convSame(&x, F, C, O, K, dil, wt, &got);
        for (want, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    }
}
