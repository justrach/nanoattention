//! Parakeet's RNN-T head on the host: the prediction network (an embedding
//! and a stack of LSTM layers over the tokens emitted so far), the joint
//! network, and greedy decoding. Its matrices are small (640 wide), so it
//! runs on the CPU; a GPU launch per decoded symbol would cost more than
//! the arithmetic. Weights are dequantized to float32 once at load
//! (computing on the 8-bit codes in place was measured slower: widening a
//! code costs more than reading a float). The first layer's product with
//! a token's embedding depends only on the token, so it is computed once
//! per token and kept.
//!
//! Greedy RNN-T: at frame t take the best joint output for the current
//! predictor state; blank moves to the next frame, anything else is emitted
//! and advances the predictor. At most `max_symbols` are emitted per frame.
const std = @import("std");
const fire_sampling = @import("fire_sampling");
const Config = @import("config.zig").Config;
const host = @import("host.zig");

const V8 = @Vector(8, f32);

fn scalarArgmax(logits: []const f32) u32 {
    var best: u32 = 0;
    for (logits, 0..) |value, idx| if (value > logits[best]) {
        best = @intCast(idx);
    };
    return best;
}

// Accelerate's LP64 CBLAS ABI uses 32-bit matrix dimensions.
const BlasOrder = enum(c_int) { row_major = 101 };
const BlasTranspose = enum(c_int) { no_transpose = 111 };
extern fn cblas_sgemm(
    order: BlasOrder,
    transpose_a: BlasTranspose,
    transpose_b: BlasTranspose,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

/// Store the joint matrices in input-major order once so projections can use
/// contiguous right-hand sides, even for a short run of frames.
fn transposeWeight(gpa: std.mem.Allocator, weight: *[]f32, inputs: usize) !void {
    const src = weight.*;
    const outputs = src.len / inputs;
    const transposed = try gpa.alloc(f32, src.len);
    for (0..outputs) |o| {
        for (0..inputs) |i| transposed[i * outputs + o] = src[o * inputs + i];
    }
    gpa.free(src);
    weight.* = transposed;
}

fn project(weight: []const f32, bias: []const f32, input: []const f32, output: []f32, rows: usize) void {
    if (rows == 0) return;
    const cols: c_int = @intCast(bias.len);
    const inner: c_int = @intCast(weight.len / bias.len);
    cblas_sgemm(.row_major, .no_transpose, .no_transpose, @intCast(rows), cols, inner, 1, input.ptr, inner, weight.ptr, cols, 0, output.ptr, cols);
    for (0..rows) |row| {
        const yr = output[row * bias.len ..][0..bias.len];
        var c: usize = 0;
        while (c + 8 <= bias.len) : (c += 8) {
            yr[c..][0..8].* = @as(V8, yr[c..][0..8].*) + @as(V8, bias[c..][0..8].*);
        }
        while (c < bias.len) : (c += 1) yr[c] += bias[c];
    }
}

extern fn vvexpf(dst: [*]f32, src: [*]const f32, count: *const c_int) void;
extern fn vvtanhf(dst: [*]f32, src: [*]const f32, count: *const c_int) void;

/// Apply one predictor layer's input, forget, candidate and output gates.
/// The recurrent projection is disposable after this step, so it doubles
/// as scratch for Accelerate's vector math.
fn updateLstm(
    input: []const f32,
    recur: []f32,
    cell: []const f32,
    next_cell: []f32,
    next_hidden: []f32,
) void {
    const h = cell.len;
    const width: c_int = @intCast(h);
    const two_gates: c_int = @intCast(2 * h);
    for (recur[0 .. 2 * h], input[0 .. 2 * h]) |*r, x| r.* = -(x + r.*);
    for (recur[2 * h .. 3 * h], input[2 * h .. 3 * h]) |*r, x| r.* = x + r.*;
    for (recur[3 * h ..], input[3 * h ..]) |*r, x| r.* = -(x + r.*);
    vvexpf(recur.ptr, recur.ptr, &two_gates);
    vvtanhf(recur.ptr + 2 * h, recur.ptr + 2 * h, &width);
    vvexpf(recur.ptr + 3 * h, recur.ptr + 3 * h, &width);
    for (0..h) |i| {
        const in = 1 / (1 + recur[i]);
        const forget = 1 / (1 + recur[h + i]);
        next_cell[i] = forget * cell[i] + in * recur[2 * h + i];
    }
    vvtanhf(next_hidden.ptr, next_cell.ptr, &width);
    for (0..h) |i| {
        const out = 1 / (1 + recur[3 * h + i]);
        next_hidden[i] *= out;
    }
}

pub const max_symbols = 10;
const max_layers = 4;

pub const Decoder = struct {
    gpa: std.mem.Allocator,
    c: *const Config,
    /// [vocab, hidden]: row r is token r.
    embed: []f32,
    /// Per layer: input and recurrent weights [4 * hidden, hidden] (gates
    /// i, f, g, o) and the two PyTorch biases summed.
    wx: [max_layers][]f32 = @splat(&.{}),
    wh: [max_layers][]f32 = @splat(&.{}),
    bias: [max_layers][]f32 = @splat(&.{}),
    /// Layer 0's input gates per token, Wx embed[token] + bias: filled as
    /// tokens are first seen (`seen`).
    first: []f32,
    seen: []bool,
    enc_w: []f32,
    enc_b: []f32,
    pred_w: []f32,
    pred_b: []f32,
    out_w: []f32,
    out_b: []f32,
    /// Shares out the products of a decoding step (`start` it once the
    /// decoder is where it stays).
    pool: host.Pool,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, store: *const host.Store, c: *const Config) !Decoder {
        if (c.pred_layers > max_layers) return error.UnsupportedPredictor;
        const H: usize = c.pred_hidden;
        const J: usize = c.joint_hidden;
        const V: usize = c.vocab_size;
        var d: Decoder = .{
            .gpa = gpa,
            .c = c,
            .embed = &.{},
            .first = &.{},
            .seen = &.{},
            .enc_w = &.{},
            .enc_b = &.{},
            .pred_w = &.{},
            .pred_b = &.{},
            .out_w = &.{},
            .out_b = &.{},
            .pool = .{ .io = io },
        };
        errdefer d.deinit();
        d.embed = try host.tensor(gpa, store, "pred.embed.weight", &.{ V, H });
        for (0..c.pred_layers) |l| {
            var buf: [64]u8 = undefined;
            d.wx[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.wx.weight", .{l}), &.{ 4 * H, H });
            d.wh[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.wh.weight", .{l}), &.{ 4 * H, H });
            d.bias[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.bias", .{l}), &.{4 * H});
        }
        d.first = try gpa.alloc(f32, V * 4 * H);
        d.seen = try gpa.alloc(bool, V);
        @memset(d.seen, false);
        d.enc_w = try host.tensor(gpa, store, "joint.enc.weight", &.{ J, c.d_model });
        d.enc_b = try host.tensor(gpa, store, "joint.enc.bias", &.{J});
        d.pred_w = try host.tensor(gpa, store, "joint.pred.weight", &.{ J, H });
        d.pred_b = try host.tensor(gpa, store, "joint.pred.bias", &.{J});
        d.out_w = try host.tensor(gpa, store, "joint.out.weight", &.{ V, J });
        d.out_b = try host.tensor(gpa, store, "joint.out.bias", &.{V});
        try transposeWeight(gpa, &d.enc_w, c.d_model);
        try transposeWeight(gpa, &d.out_w, J);
        return d;
    }

    pub fn deinit(d: *Decoder) void {
        d.pool.stop();
        const gpa = d.gpa;
        gpa.free(d.embed);
        for (0..max_layers) |l| {
            gpa.free(d.wx[l]);
            gpa.free(d.wh[l]);
            gpa.free(d.bias[l]);
        }
        gpa.free(d.first);
        gpa.free(d.seen);
        gpa.free(d.enc_w);
        gpa.free(d.enc_b);
        gpa.free(d.pred_w);
        gpa.free(d.pred_b);
        gpa.free(d.out_w);
        gpa.free(d.out_b);
    }

    /// Layer 0's input gates for `token` (null: the start, an input of zeros).
    fn firstGates(d: *Decoder, token: ?u32) []const f32 {
        const H: usize = d.c.pred_hidden;
        const tok = token orelse return d.bias[0];
        const row = d.first[tok * 4 * H ..][0 .. 4 * H];
        if (!d.seen[tok]) {
            d.pool.apply(d.wx[0], d.bias[0], d.embed[tok * H ..][0..H], row);
            d.seen[tok] = true;
        }
        return row;
    }

    /// The predictor's memory: each layer's hidden and cell vectors.
    const State = struct {
        h: [max_layers][]f32,
        c: [max_layers][]f32,
    };

    /// The token ids greedy decoding emits for the encoder output
    /// `enc` [T, d_model]. The caller frees them.
    pub fn decode(d: *Decoder, gpa: std.mem.Allocator, enc: []const f32, T: usize) ![]u32 {
        const H: usize = d.c.pred_hidden;
        const J: usize = d.c.joint_hidden;
        const V: usize = d.c.vocab_size;
        const L: usize = d.c.pred_layers;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        // The encoder's side of the joint, for every frame at once.
        const frames = try a.alloc(f32, T * J);
        project(d.enc_w, d.enc_b, enc, frames, T);

        var state: State = undefined;
        var next: State = undefined;
        for (0..L) |l| {
            inline for (.{ &state, &next }) |s| {
                s.h[l] = try a.alloc(f32, H);
                s.c[l] = try a.alloc(f32, H);
                @memset(s.h[l], 0);
                @memset(s.c[l], 0);
            }
        }
        const gates = try a.alloc(f32, 4 * H);
        const recur = try a.alloc(f32, 4 * H);
        const pred = try a.alloc(f32, J);
        const block = 8;
        const hidden = try a.alloc(f32, block * J);
        const logits_batch = try a.alloc(f32, block * V);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        d.pool.begin();
        defer d.pool.end();
        var last: ?u32 = null;
        var stale = true;
        var t: usize = 0;
        var emitted: usize = 0;
        var steps: usize = 0;
        while (t < T) : (steps += 1) {
            if (steps > 16 * T + 1024) return error.DecodeDidNotEnd;
            if (stale) {
                // The predictor for the last token (zeros before the first):
                // its new state is kept only if this step emits.
                var input: []const f32 = &.{};
                for (0..L) |l| {
                    const from_input: []const f32 = if (l == 0) d.firstGates(last) else blk: {
                        d.pool.apply(d.wx[l], d.bias[l], input, gates);
                        break :blk gates;
                    };
                    d.pool.apply(d.wh[l], null, state.h[l], recur);
                    updateLstm(from_input, recur, state.c[l], next.c[l], next.h[l]);
                    input = next.h[l];
                }
                d.pool.apply(d.pred_w, d.pred_b, input, pred);
                stale = false;
            }
            // A blank advances time without changing the predictor. Score
            // the next few frames together, consuming leading blanks only.
            // Any rows after the first emission must be recomputed using
            // its new predictor, including when the per-frame limit fires.
            const rows = @min(T - t, block);
            const zero8: V8 = @splat(0);
            for (0..rows) |i| {
                const row = hidden[i * J ..][0..J];
                const frame_row = frames[(t + i) * J ..][0..J];
                var j: usize = 0;
                while (j + 8 <= J) : (j += 8) {
                    const sum = @as(V8, frame_row[j..][0..8].*) + @as(V8, pred[j..][0..8].*);
                    row[j..][0..8].* = @max(zero8, sum);
                }
                while (j < J) : (j += 1) row[j] = @max(0, frame_row[j] + pred[j]);
            }
            project(d.out_w, d.out_b, hidden, logits_batch, rows);
            var best = d.c.blank;
            for (0..rows) |i| {
                const logits = logits_batch[i * V ..][0..V];
                best = if (fire_sampling.enabled())
                    fire_sampling.greedyRaw(logits) orelse scalarArgmax(logits)
                else
                    scalarArgmax(logits);
                if (best != d.c.blank) break;
                t += 1;
                emitted = 0;
            }
            if (best == d.c.blank) continue;
            try out.append(gpa, best);
            last = best;
            std.mem.swap(State, &state, &next);
            stale = true;
            emitted += 1;
            if (emitted >= max_symbols) {
                t += 1;
                emitted = 0;
            }
        }
        return out.toOwnedSlice(gpa);
    }

    /// The text of token ids: SentencePiece pieces joined, each "▁" a
    /// space, runs of spaces collapsed, the ends trimmed; the unknown piece
    /// is left out. The caller frees it.
    pub fn text(d: *const Decoder, gpa: std.mem.Allocator, tokens: []const u32) ![]u8 {
        return detokenize(gpa, d.c.vocab, d.c.unknown, tokens);
    }
};

pub fn detokenize(gpa: std.mem.Allocator, vocab: []const []const u8, unknown: u32, tokens: []const u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (tokens) |tok| {
        if (tok == unknown or tok >= vocab.len) continue;
        var piece = vocab[tok];
        while (piece.len > 0) {
            if (std.mem.startsWith(u8, piece, "\xe2\x96\x81")) {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                piece = piece[3..];
            } else if (piece[0] == ' ') {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                piece = piece[1..];
            } else {
                try out.append(gpa, piece[0]);
                piece = piece[1..];
            }
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') out.items.len -= 1;
    return out.toOwnedSlice(gpa);
}

test "pieces join into words; the unknown piece and stray spaces go" {
    const gpa = std.testing.allocator;
    const vocab = [_][]const u8{ "<unk>", "\xe2\x96\x81the", "re", "\xe2\x96\x81", ",", "\xe2\x96\x81And", "<blank>" };
    const got = try detokenize(gpa, &vocab, 0, &.{ 5, 4, 3, 3, 1, 2, 0, 1, 99 });
    defer gpa.free(got);
    try std.testing.expectEqualStrings("And, there the", got);
    const empty = try detokenize(gpa, &vocab, 0, &.{ 0, 3 });
    defer gpa.free(empty);
    try std.testing.expectEqualStrings("", empty);
}

test "blank lookahead preserves partial blocks and the per-frame emission cap" {
    // A frame above 1 always emits token 0 (up to the cap); other frames
    // select blank. Two emissions separated by blanks straddle a block.
    var c: Config = undefined;
    c.pred_hidden = 1;
    c.joint_hidden = 1;
    c.pred_layers = 1;
    c.vocab_size = 2;
    c.blank = 1;
    c.d_model = 1;
    var zero = [_]f32{0};
    var one = [_]f32{1};
    var pair = [_]f32{ 0, 0 };
    var gates: [4]f32 = @splat(0);
    var first: [8]f32 = @splat(0);
    var seen = [_]bool{ false, false };
    var joint = [_]f32{ 1, 0 };
    var bias = [_]f32{ 0, 1 };
    var d: Decoder = .{
        .gpa = std.testing.allocator,
        .c = &c,
        .embed = &pair,
        .first = &first,
        .seen = &seen,
        .enc_w = &one,
        .enc_b = &zero,
        .pred_w = &zero,
        .pred_b = &zero,
        .out_w = &joint,
        .out_b = &bias,
        .pool = .{ .io = std.testing.io },
    };
    d.wx[0] = &gates;
    d.wh[0] = &gates;
    d.bias[0] = &gates;
    const input = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2 };
    const cases = [_]struct { frames: usize, emitted: usize }{
        .{ .frames = 0, .emitted = 0 },                       .{ .frames = 1, .emitted = 0 },
        .{ .frames = 8, .emitted = max_symbols },             .{ .frames = 9, .emitted = max_symbols },
        .{ .frames = input.len, .emitted = 2 * max_symbols },
    };
    for (cases) |case| {
        const ids = try d.decode(std.testing.allocator, input[0..case.frames], case.frames);
        defer std.testing.allocator.free(ids);
        try std.testing.expectEqual(case.emitted, ids.len);
        for (ids) |id| try std.testing.expectEqual(@as(u32, 0), id);
    }
}

test "parakeet decoder matches scalar argmax across large tied vocab under Fire" {
    const gpa = std.testing.allocator;
    const V = 1025;
    var c: Config = undefined;
    c.pred_hidden = 8;
    c.joint_hidden = 8;
    c.pred_layers = 1;
    c.vocab_size = V;
    c.blank = 1024;
    c.d_model = 8;

    const embed = try gpa.alloc(f32, V * 8);
    defer gpa.free(embed);
    @memset(embed, 0);
    const gates = try gpa.alloc(f32, 4 * 8 * 8);
    defer gpa.free(gates);
    @memset(gates, 0);
    const gbias = try gpa.alloc(f32, 4 * 8);
    defer gpa.free(gbias);
    @memset(gbias, 0);
    const first = try gpa.alloc(f32, V * 4 * 8);
    defer gpa.free(first);
    const seen = try gpa.alloc(bool, V);
    defer gpa.free(seen);
    @memset(seen, false);
    const enc_w = try gpa.alloc(f32, 8 * 8);
    defer gpa.free(enc_w);
    @memset(enc_w, 0);
    const enc_b = try gpa.alloc(f32, 8);
    defer gpa.free(enc_b);
    @memset(enc_b, 0);
    const pred_w = try gpa.alloc(f32, 8 * 8);
    defer gpa.free(pred_w);
    @memset(pred_w, 0);
    const pred_b = try gpa.alloc(f32, 8);
    defer gpa.free(pred_b);
    @memset(pred_b, 0);
    const out_w = try gpa.alloc(f32, V * 8);
    defer gpa.free(out_w);
    @memset(out_w, 0);
    const out_b = try gpa.alloc(f32, V);
    defer gpa.free(out_b);
    @memset(out_b, -5.0);
    // Earliest winner across a 32-element SIMD boundary (900 == 1000 < blank 1024).
    out_b[900] = 3.5;
    out_b[1000] = 3.5;

    var d: Decoder = .{
        .gpa = gpa,
        .c = &c,
        .embed = embed,
        .first = first,
        .seen = seen,
        .enc_w = enc_w,
        .enc_b = enc_b,
        .pred_w = pred_w,
        .pred_b = pred_b,
        .out_w = out_w,
        .out_b = out_b,
        .pool = .{ .io = std.testing.io },
    };
    d.wx[0] = gates;
    d.wh[0] = gates;
    d.bias[0] = gbias;

    const enc = try gpa.alloc(f32, 2 * 8);
    defer gpa.free(enc);
    @memset(enc, 0);
    const ids = try d.decode(gpa, enc, 2);
    defer gpa.free(ids);
    try std.testing.expectEqual(@as(usize, 2 * max_symbols), ids.len);
    for (ids) |id| try std.testing.expectEqual(@as(u32, 900), id);
}
